//! One D3D12 adapter as a Constellation [`Device`]: buffer table, async
//! compute submissions tracked by fence value, timestamp-based timing.

use super::copy::CopyEngine;
use super::pipeline::{
    self, DISPATCH_DWORDS, PARAMS_DWORDS, ROOT_DISPATCH, ROOT_IN0, ROOT_IN1, ROOT_OUT, ROOT_PARAMS,
};
use super::util::{FenceWait, create_buffer, uav_barrier, wait_fence};
use crate::dispatch;
use constellation_core::device::helpers::check_supported;
use constellation_core::{
    BufferHandle, Completion, CompletionStatus, Device, DeviceInfo, Error, Generation, Result,
    Submission, Ticket,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RANGE,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, ID3D12CommandAllocator,
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12QueryHeap, ID3D12Resource, ID3D12RootSignature,
};
use windows::core::Interface;

/// Completions of abandoned tickets kept for late `wait` calls.
const MAX_DONE: usize = 256;

struct Buf {
    res: ID3D12Resource,
    bytes: u64,
    va: u64,
}

/// Timestamp query heap plus its 16-byte readback buffer.
type Timestamps = (ID3D12QueryHeap, ID3D12Resource);
/// A closed command list with its allocator and optional timestamps.
type Recorded = (
    ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
    Option<Timestamps>,
);

/// GPU objects of one in-flight submission. They must outlive the GPU
/// work, so they are only dropped once the fence value is reached.
struct Pending {
    value: u64,
    generation: Generation,
    started: Instant,
    abandoned: bool,
    timestamps: Option<Timestamps>,
    _allocator: ID3D12CommandAllocator,
    _list: ID3D12GraphicsCommandList,
    _keep: Vec<ID3D12Resource>,
}

#[derive(Default)]
struct State {
    buffers: HashMap<u64, Buf>,
    next_buffer: u64,
    /// Last fence value signalled on the compute queue (= last ticket).
    last_value: u64,
    pending: HashMap<u64, Pending>,
    done: BTreeMap<u64, Completion>,
}

pub(crate) struct D3d12Device {
    info: DeviceInfo,
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    root: ID3D12RootSignature,
    psos: Vec<ID3D12PipelineState>,
    ts_freq: Option<u64>,
    copy: CopyEngine,
    state: Mutex<State>,
}

// SAFETY: D3D12 devices, queues, fences, resources, root signatures and
// PSOs are free-threaded. Command allocators/lists are only created and
// recorded inside one `submit` call and afterwards merely kept alive in
// `State`, which is behind a Mutex.
unsafe impl Send for D3d12Device {}
// SAFETY: see above.
unsafe impl Sync for D3d12Device {}

impl D3d12Device {
    pub(crate) fn create(device: ID3D12Device, mut info: DeviceInfo) -> Result<D3d12Device> {
        let name = info.name.clone();
        let derr =
            |what: &str, e: windows::core::Error| Error::device(&name, format!("{what}: {e}"));
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        // SAFETY: object creation on a live device.
        let (queue, fence) = unsafe {
            let q: ID3D12CommandQueue = device
                .CreateCommandQueue(&desc)
                .map_err(|e| derr("CreateCommandQueue(compute)", e))?;
            let f: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| derr("CreateFence", e))?;
            (q, f)
        };
        let root = pipeline::root_signature(&device)?;
        let psos = pipeline::pipelines(&device, &root)?;
        // SAFETY: plain query on a live queue.
        let ts_freq = unsafe { queue.GetTimestampFrequency() }
            .ok()
            .filter(|&f| f > 0);
        info.caps.device_timestamps = ts_freq.is_some();
        let copy = CopyEngine::new(&device, &name)?;
        Ok(D3d12Device {
            info,
            device,
            queue,
            fence,
            root,
            psos,
            ts_freq,
            copy,
            state: Mutex::new(State {
                next_buffer: 1,
                ..Default::default()
            }),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state
            .lock()
            .map_err(|_| Error::Internal("d3d12 state lock poisoned".into()))
    }

    fn derr(&self, what: &str, e: windows::core::Error) -> Error {
        Error::device(&self.info.name, format!("{what}: {e}"))
    }

    fn removed(&self) -> Option<Error> {
        // SAFETY: plain query on a live device.
        unsafe { self.device.GetDeviceRemovedReason() }
            .err()
            .map(|e| self.derr("device removed", e))
    }

    fn lookup(&self, buf: BufferHandle) -> Result<(ID3D12Resource, u64)> {
        let st = self.lock()?;
        st.buffers
            .get(&buf.0)
            .map(|b| (b.res.clone(), b.bytes))
            .ok_or_else(|| Error::InvalidArgument(format!("d3d12: unknown buffer {}", buf.0)))
    }

    fn check_range(&self, bytes: u64, offset: u64, len: usize) -> Result<()> {
        match offset.checked_add(len as u64) {
            Some(end) if end <= bytes => Ok(()),
            _ => Err(Error::InvalidArgument(format!(
                "d3d12: range {offset}+{len} outside buffer of {bytes} bytes"
            ))),
        }
    }

    /// Current value of the compute queue's timestamp counter.
    fn gpu_now(&self) -> Option<u64> {
        let (mut gpu, mut cpu) = (0u64, 0u64);
        // SAFETY: two valid out-params on a live queue.
        unsafe { self.queue.GetClockCalibration(&mut gpu, &mut cpu) }.ok()?;
        Some(gpu)
    }

    /// Turn a finished submission into its completion.
    fn finish(&self, ticket: u64, p: Pending) -> Completion {
        let collected = p.started.elapsed().as_secs_f64();
        let (mut device_time, mut idle) = (None, None);
        if let (Some((_, readback)), Some(freq)) = (&p.timestamps, self.ts_freq)
            && let Some([begin, end]) = read_timestamps(readback)
        {
            device_time = dispatch::ticks_to_seconds(begin, end, freq);
            idle = self
                .gpu_now()
                .and_then(|now| dispatch::ticks_to_seconds(end, now, freq));
        }
        let host_time = dispatch::completion_host_time(collected, idle, device_time);
        let status = match self.removed() {
            Some(e) => CompletionStatus::Failed(e),
            None => CompletionStatus::Ok,
        };
        Completion::new(Ticket(ticket), p.generation, status, device_time, host_time)
    }

    /// Move finished abandoned submissions to `done` (frees GPU objects).
    fn reap(&self, st: &mut State) {
        // SAFETY: plain fence read.
        let reached = unsafe { self.fence.GetCompletedValue() };
        let ready: Vec<u64> = st
            .pending
            .iter()
            .filter(|(_, p)| p.abandoned && p.value <= reached)
            .map(|(t, _)| *t)
            .collect();
        for t in ready {
            if let Some(p) = st.pending.remove(&t) {
                let c = self.finish(t, p);
                st.done.insert(t, c);
            }
        }
        while st.done.len() > MAX_DONE {
            st.done.pop_first();
        }
    }

    fn record(
        &self,
        work: &Submission,
        bufs: &[(u64, u64, u64)], // (in0 va, in1 va, out va) per launch
    ) -> Result<Recorded> {
        let timestamps = match self.ts_freq {
            Some(_) => self.timestamp_objects().ok(),
            None => None,
        };
        // SAFETY: objects created on this device; every pointer passed to
        // the recording calls refers to a local that outlives the call.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                .map_err(|e| self.derr("CreateCommandAllocator", e))?;
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &allocator,
                    None::<&ID3D12PipelineState>,
                )
                .map_err(|e| self.derr("CreateCommandList", e))?;
            list.SetComputeRootSignature(&self.root);
            if let Some((heap, _)) = &timestamps {
                list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            for (i, (launch, &(va0, va1, vout))) in work.launches.iter().zip(bufs).enumerate() {
                if i > 0 {
                    list.ResourceBarrier(&[uav_barrier()]);
                }
                list.SetPipelineState(&self.psos[launch.kind().code() as usize]);
                list.SetComputeRootUnorderedAccessView(ROOT_IN0, va0);
                list.SetComputeRootUnorderedAccessView(ROOT_IN1, va1);
                list.SetComputeRootUnorderedAccessView(ROOT_OUT, vout);
                let params = launch.op.params(launch.dims);
                list.SetComputeRoot32BitConstants(
                    ROOT_PARAMS,
                    PARAMS_DWORDS,
                    params.as_bytes().as_ptr().cast(),
                    0,
                );
                let g = dispatch::geometry(launch.kind(), launch.dims);
                list.SetComputeRoot32BitConstants(
                    ROOT_DISPATCH,
                    DISPATCH_DWORDS,
                    g.info.as_ptr().cast(),
                    0,
                );
                list.Dispatch(g.groups[0], g.groups[1], g.groups[2]);
            }
            if let Some((heap, readback)) = &timestamps {
                list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, readback, 0);
            }
            list.Close().map_err(|e| self.derr("Close", e))?;
            Ok((allocator, list, timestamps))
        }
    }

    fn timestamp_objects(&self) -> windows::core::Result<Timestamps> {
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid descriptor and out-param.
        unsafe { self.device.CreateQueryHeap(&desc, &mut heap) }?;
        let readback = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            16,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;
        let heap =
            heap.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_POINTER))?;
        Ok((heap, readback))
    }
}

fn read_timestamps(readback: &ID3D12Resource) -> Option<[u64; 2]> {
    let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: 0, End: 16 };
    let none = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: the submission finished (fence reached), the readback buffer
    // holds two resolved u64 timestamps.
    unsafe {
        readback.Map(0, Some(&range), Some(&mut ptr)).ok()?;
        let ts = std::ptr::read_unaligned(ptr.cast::<[u64; 2]>());
        readback.Unmap(0, Some(&none));
        Some(ts)
    }
}

impl Device for D3d12Device {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let oom = || Error::OutOfMemory {
            device: self.info.name.clone(),
            requested: bytes,
        };
        if bytes > self.info.caps.max_buffer_bytes {
            return Err(oom());
        }
        let phys = dispatch::physical_alloc_bytes(bytes).ok_or_else(oom)?;
        let res = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_DEFAULT,
            phys,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )
        // A removed device fails every allocation; that is sticky, not OOM.
        .map_err(|_| self.removed().unwrap_or_else(oom))?;
        // SAFETY: buffer resources always have a GPU virtual address.
        let va = unsafe { res.GetGPUVirtualAddress() };
        let mut st = self.lock()?;
        let id = st.next_buffer;
        st.next_buffer += 1;
        st.buffers.insert(id, Buf { res, bytes, va });
        Ok(BufferHandle(id))
    }

    fn free(&self, buf: BufferHandle) -> Result<()> {
        // In-flight submissions hold their own references (`Pending::_keep`),
        // so dropping the table entry never frees memory the GPU still uses.
        let mut st = self.lock()?;
        st.buffers.remove(&buf.0).map(|_| ()).ok_or_else(|| {
            Error::InvalidArgument(format!("d3d12: free of unknown buffer {}", buf.0))
        })
    }

    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let (res, bytes) = self.lookup(buf)?;
        self.check_range(bytes, offset, data.len())?;
        self.copy.write(&res, offset, data)
    }

    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let (res, bytes) = self.lookup(buf)?;
        self.check_range(bytes, offset, out.len())?;
        self.copy.read(&res, offset, out)
    }

    fn submit(&self, work: Submission) -> Result<Ticket> {
        // Validate everything before recording: root UAVs are unchecked.
        let mut vas = Vec::with_capacity(work.launches.len());
        let mut keep = Vec::new();
        {
            let mut st = self.lock()?;
            self.reap(&mut st);
            for launch in &work.launches {
                check_supported(&self.info, launch)?;
                dispatch::validate_launch(launch, |h| st.buffers.get(&h.0).map(|b| b.bytes))?;
                let get = |h: BufferHandle| &st.buffers[&h.0];
                let out = get(launch.output);
                let in0 = launch.inputs.first().map(|h| get(*h)).unwrap_or(out);
                let in1 = launch.inputs.get(1).map(|h| get(*h)).unwrap_or(out);
                vas.push((in0.va, in1.va, out.va));
                for b in [in0, in1, out] {
                    keep.push(b.res.clone());
                }
            }
        }
        if let Some(e) = self.removed() {
            return Err(e);
        }
        let (allocator, list, timestamps) = self.record(&work, &vas)?;
        let cl: ID3D12CommandList = list.cast().map_err(|e| self.derr("cast", e))?;
        let mut st = self.lock()?;
        let value = st.last_value + 1;
        // SAFETY: the list is closed; signal follows in queue order. The
        // state lock keeps fence values monotonic across threads.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(cl)]);
            self.queue
                .Signal(&self.fence, value)
                .map_err(|e| self.derr("Signal", e))?;
        }
        st.last_value = value;
        st.pending.insert(
            value,
            Pending {
                value,
                generation: work.generation,
                started: Instant::now(),
                abandoned: false,
                timestamps,
                _allocator: allocator,
                _list: list,
                _keep: keep,
            },
        );
        Ok(Ticket(value))
    }

    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        let value = {
            let mut st = self.lock()?;
            if let Some(c) = st.done.remove(&ticket.0) {
                return Ok(c);
            }
            match st.pending.get(&ticket.0) {
                Some(p) => p.value,
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "d3d12: unknown ticket {}",
                        ticket.0
                    )));
                }
            }
        };
        if wait_fence(&self.fence, value, timeout) == FenceWait::TimedOut {
            return Err(Error::Timeout {
                device: self.info.name.clone(),
                after: timeout,
            });
        }
        let mut st = self.lock()?;
        if let Some(c) = st.done.remove(&ticket.0) {
            return Ok(c); // reaped concurrently
        }
        let p = st
            .pending
            .remove(&ticket.0)
            .ok_or_else(|| Error::InvalidArgument(format!("d3d12: unknown ticket {}", ticket.0)))?;
        drop(st);
        Ok(self.finish(ticket.0, p))
    }

    fn synchronize(&self) -> Result<()> {
        let value = self.lock()?.last_value;
        let limit = Duration::from_secs(60);
        if wait_fence(&self.fence, value, limit) == FenceWait::TimedOut {
            return Err(Error::Timeout {
                device: self.info.name.clone(),
                after: limit,
            });
        }
        let mut st = self.lock()?;
        self.reap(&mut st);
        Ok(())
    }

    fn abandon(&self, ticket: Ticket) {
        if let Ok(mut st) = self.lock() {
            if let Some(p) = st.pending.get_mut(&ticket.0) {
                p.abandoned = true;
            }
            self.reap(&mut st);
        }
    }
}

impl Drop for D3d12Device {
    fn drop(&mut self) {
        let Ok(st) = self.state.get_mut() else { return };
        let value = st.last_value;
        if wait_fence(&self.fence, value, Duration::from_secs(2)) == FenceWait::TimedOut {
            // The GPU may still use these objects: leak them rather than
            // release memory under in-flight work.
            for (_, p) in st.pending.drain() {
                std::mem::forget(p);
            }
            // Command lists do not keep these alive.
            std::mem::forget(self.queue.clone());
            std::mem::forget(self.fence.clone());
            std::mem::forget(self.root.clone());
            std::mem::forget(self.psos.clone());
        }
    }
}
