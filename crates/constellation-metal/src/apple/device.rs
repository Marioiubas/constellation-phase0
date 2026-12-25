//! `MetalDevice`: the `constellation_core::Device` implementation.

use super::pipelines::{self, Pipelines};
use super::tracker::Tracker;
use super::{Shared, catch_objc, os_version};
use block2::RcBlock;
use constellation_core::device::helpers::check_supported;
use constellation_core::reference::{input_lens, output_len};
use constellation_core::{
    BackendKind, BufferHandle, Completion, CompletionStatus, Device, DeviceInfo, DeviceKind, Error,
    OpKind, OpSet, Result, Submission, Ticket,
};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLDevice, MTLGPUFamily, MTLResourceOptions,
};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// Metal-specific capabilities beyond [`DeviceInfo`].
#[derive(Debug, Clone, PartialEq)]
pub struct MetalProperties {
    /// `MTLDevice.registryID` (stable across processes on one machine).
    pub registry_id: u64,
    pub unified_memory: bool,
    /// `recommendedMaxWorkingSetSize`: the allocation budget we enforce.
    pub recommended_working_set: u64,
    /// `maxBufferLength`.
    pub max_buffer_length: u64,
    /// `maxThreadsPerThreadgroup.width`.
    pub max_threads_per_threadgroup: u64,
    /// SIMD width reported by the compiled pipelines.
    pub thread_execution_width: u64,
    /// Highest supported family, e.g. `"apple9"`.
    pub gpu_family: Option<String>,
    pub low_power: bool,
    pub os_version: String,
}

struct BufEntry {
    buf: Shared<ProtocolObject<dyn MTLBuffer>>,
    bytes: u64,
}

#[derive(Default)]
struct BufTable {
    next: u64,
    map: HashMap<u64, BufEntry>,
    allocated: u64,
}

/// One Metal GPU. Thread-safe; see the crate docs for the execution model.
pub struct MetalDevice {
    info: DeviceInfo,
    props: MetalProperties,
    device: Shared<ProtocolObject<dyn MTLDevice>>,
    queue: Shared<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: Pipelines,
    buffers: Mutex<BufTable>,
    tracker: Arc<Tracker>,
}

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

fn gpu_family(dev: &ProtocolObject<dyn MTLDevice>) -> Option<String> {
    let apple = [
        (MTLGPUFamily::Apple10, "apple10"),
        (MTLGPUFamily::Apple9, "apple9"),
        (MTLGPUFamily::Apple8, "apple8"),
        (MTLGPUFamily::Apple7, "apple7"),
        (MTLGPUFamily::Apple6, "apple6"),
        (MTLGPUFamily::Mac2, "mac2"),
    ];
    apple
        .into_iter()
        .find(|(f, _)| catch_objc("metal", "supportsFamily", || dev.supportsFamily(*f)) == Ok(true))
        .map(|(_, s)| s.to_string())
}

/// Seed-only performance hints (GFLOP/s, GB/s); calibration replaces them.
/// Rough public figures for the base chips; unknown chips get a generic
/// guess. These are never used as measurements.
fn perf_hints(name: &str) -> (f64, f64) {
    let base = |chip: &str| name.contains(chip);
    if base("M4") {
        (4000.0, 120.0)
    } else if base("M3") || base("M2") {
        (3500.0, 100.0)
    } else if base("M1") {
        (2600.0, 68.0)
    } else {
        (2000.0, 100.0)
    }
}

impl MetalDevice {
    pub(crate) fn new(dev: Retained<ProtocolObject<dyn MTLDevice>>, ordinal: u32) -> Result<Self> {
        autoreleasepool(|_| {
            let name = dev.name().to_string();
            let queue = dev
                .newCommandQueue()
                .ok_or_else(|| Error::device(&name, "newCommandQueue returned nil"))?;
            let pipelines = pipelines::build(&dev, &name)?;
            let registry_id = dev.registryID();
            let unified = dev.hasUnifiedMemory();
            let props = MetalProperties {
                registry_id,
                unified_memory: unified,
                recommended_working_set: dev.recommendedMaxWorkingSetSize(),
                max_buffer_length: dev.maxBufferLength() as u64,
                max_threads_per_threadgroup: dev.maxThreadsPerThreadgroup().width as u64,
                thread_execution_width: pipelines.thread_execution_width,
                gpu_family: gpu_family(&dev),
                low_power: dev.isLowPower(),
                os_version: os_version(),
            };
            let kind = if unified {
                DeviceKind::IntegratedGpu
            } else {
                DeviceKind::DiscreteGpu
            };
            let mut info = DeviceInfo::new(BackendKind::Metal, kind, &name, "Apple", ordinal);
            info.uuid = Some(format!("{registry_id:016x}"));
            info.physical_id = Some(format!("uuid:{registry_id:016x}"));
            info.driver = Some(format!("Metal / macOS {}", props.os_version));
            info.compute_capability = props.gpu_family.clone();
            info.memory_bytes = props.recommended_working_set;
            info.unified_memory = unified;
            info.caps.max_buffer_bytes = props.max_buffer_length;
            info.caps.device_timestamps = true;
            let mm = &pipelines.by_op[OpKind::Matmul.code() as usize];
            if !pipelines::matmul_fits(mm.max_threads) {
                info.caps.ops = OpSet(info.caps.ops.0 & !OpKind::Matmul.bit());
            }
            info.caps.async_submit = true;
            let (gflops, gbs) = perf_hints(&name);
            info.caps.peak_gflops_hint = gflops;
            info.caps.mem_bandwidth_gbs_hint = gbs;
            Ok(MetalDevice {
                info,
                props,
                device: Shared(dev),
                queue: Shared(queue),
                pipelines,
                buffers: Mutex::new(BufTable::default()),
                tracker: Arc::new(Tracker::default()),
            })
        })
    }

    /// Metal-specific capability query.
    pub fn properties(&self) -> &MetalProperties {
        &self.props
    }

    /// `MTLDevice.currentAllocatedSize` (whole process, all allocations).
    pub fn current_allocated_size(&self) -> u64 {
        autoreleasepool(|_| self.device.0.currentAllocatedSize() as u64)
    }

    /// Bytes currently allocated through this device's buffer table.
    pub fn allocated_bytes(&self) -> u64 {
        self.table().allocated
    }

    /// Submissions committed but not yet completed.
    pub fn in_flight(&self) -> usize {
        self.tracker.in_flight()
    }

    fn table(&self) -> MutexGuard<'_, BufTable> {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lookup(&self, t: &BufTable, h: BufferHandle) -> Result<(Buf, u64)> {
        t.map
            .get(&h.0)
            .map(|e| (e.buf.0.clone(), e.bytes))
            .ok_or_else(|| {
                Error::InvalidArgument(format!("{}: unknown buffer {}", self.info.name, h.0))
            })
    }

    fn check_range(&self, h: BufferHandle, size: u64, offset: u64, len: usize) -> Result<()> {
        match offset.checked_add(len as u64) {
            Some(end) if end <= size => Ok(()),
            _ => Err(Error::InvalidArgument(format!(
                "{}: buffer {} range {}+{} exceeds {} bytes",
                self.info.name, h.0, offset, len, size
            ))),
        }
    }

    /// Validate every launch and resolve `[in0, in1, out]` per launch.
    fn resolve(&self, work: &Submission) -> Result<Vec<[Buf; 3]>> {
        let t = self.table();
        let mut out = Vec::with_capacity(work.launches.len());
        for l in &work.launches {
            check_supported(&self.info, l)?;
            let lens = input_lens(&l.op, l.dims);
            if l.inputs.len() != lens.len() {
                return Err(Error::InvalidArgument(format!(
                    "{}: {} takes {} inputs, got {}",
                    self.info.name,
                    l.kind().name(),
                    lens.len(),
                    l.inputs.len()
                )));
            }
            let need = |h: BufferHandle, elems: usize| -> Result<Buf> {
                let (b, size) = self.lookup(&t, h)?;
                self.check_range(h, size, 0, elems.saturating_mul(4))?;
                Ok(b)
            };
            let o = need(l.output, output_len(&l.op, l.dims))?;
            let mut ins = Vec::with_capacity(2);
            for (&h, &len) in l.inputs.iter().zip(&lens) {
                ins.push(need(h, len)?);
            }
            let in0 = ins.first().cloned().unwrap_or_else(|| o.clone());
            let in1 = ins.get(1).cloned().unwrap_or_else(|| o.clone());
            out.push([in0, in1, o]);
        }
        Ok(out)
    }

    fn encode_and_commit(
        &self,
        work: &Submission,
        bufs: &[[Buf; 3]],
        ticket: Ticket,
    ) -> Result<()> {
        let name = self.info.name.clone();
        let cb = self
            .queue
            .0
            .commandBuffer()
            .ok_or_else(|| Error::device(&name, "commandBuffer returned nil"))?;
        let enc = OpenEncoder(
            cb.computeCommandEncoder()
                .ok_or_else(|| Error::device(&name, "computeCommandEncoder returned nil"))?,
        );
        for (l, b) in work.launches.iter().zip(bufs) {
            let p = &self.pipelines.by_op[l.kind().code() as usize];
            pipelines::encode(&enc.0, p, &l.op, l.dims, [&b[0], &b[1], &b[2]]);
        }
        drop(enc); // endEncoding, before the commit

        let tracker = Arc::clone(&self.tracker);
        let handler = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: Metal passes the live command buffer being completed.
            let cb = unsafe { cb.as_ref() };
            autoreleasepool(|_| {
                let (status, dt) = completion_of(cb, &name);
                tracker.complete(ticket, status, dt);
            });
        });
        // SAFETY: Metal copies the block (Block_copy) before returning; the
        // closure only touches `Send + Sync` state (Arc<Tracker>, String).
        unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&handler)) };
        cb.commit();
        Ok(())
    }
}

/// An encoder that is ended when dropped, also when an Objective-C exception
/// or a panic unwinds past it: Metal aborts the process if an encoder is
/// released without `endEncoding`.
struct OpenEncoder(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>);

impl Drop for OpenEncoder {
    fn drop(&mut self) {
        self.0.endEncoding();
    }
}

/// Map a finished command buffer to a status and GPU duration.
fn completion_of(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    name: &str,
) -> (CompletionStatus, Option<f64>) {
    let status = if cb.status() == MTLCommandBufferStatus::Completed {
        CompletionStatus::Ok
    } else {
        let msg = cb
            .error()
            .map(|e| e.localizedDescription().to_string())
            .unwrap_or_else(|| format!("command buffer status {}", cb.status().0));
        CompletionStatus::Failed(Error::device(name, msg))
    };
    let (start, end) = (cb.GPUStartTime(), cb.GPUEndTime());
    let dt = (start > 0.0 && end >= start).then_some(end - start);
    (status, dt)
}

impl Device for MetalDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn alloc(&self, bytes: u64) -> Result<BufferHandle> {
        let oom = || Error::OutOfMemory {
            device: self.info.name.clone(),
            requested: bytes,
        };
        if bytes > self.props.max_buffer_length {
            return Err(oom());
        }
        let mut t = self.table();
        if t.allocated.saturating_add(bytes) > self.props.recommended_working_set {
            return Err(oom());
        }
        // Metal rejects zero-length buffers; keep a 16-byte minimum.
        let len = bytes.max(16) as usize;
        let buf = autoreleasepool(|_| {
            catch_objc(&self.info.name, "newBuffer", || {
                self.device.0.newBufferWithLength_options(
                    len,
                    MTLResourceOptions::StorageModeShared
                        | MTLResourceOptions::HazardTrackingModeDefault,
                )
            })
        })?
        .ok_or_else(oom)?;
        t.next += 1;
        let id = t.next;
        t.allocated += bytes;
        t.map.insert(
            id,
            BufEntry {
                buf: Shared(buf),
                bytes,
            },
        );
        Ok(BufferHandle(id))
    }

    fn free(&self, buf: BufferHandle) -> Result<()> {
        let mut t = self.table();
        match t.map.remove(&buf.0) {
            Some(e) => {
                t.allocated -= e.bytes;
                // In-flight command buffers retain the MTLBuffer, so the
                // memory outlives any submission still using it.
                drop(e);
                Ok(())
            }
            None => Err(Error::InvalidArgument(format!(
                "{}: free of unknown buffer {}",
                self.info.name, buf.0
            ))),
        }
    }

    fn write(&self, buf: BufferHandle, offset: u64, data: &[u8]) -> Result<()> {
        let (b, size) = self.lookup(&self.table(), buf)?;
        self.check_range(buf, size, offset, data.len())?;
        autoreleasepool(|_| {
            // SAFETY: shared-storage buffer of at least `size` bytes; range
            // checked above; the caller guarantees no in-flight user.
            unsafe {
                let dst = b.contents().as_ptr().cast::<u8>().add(offset as usize);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
        });
        Ok(())
    }

    fn read(&self, buf: BufferHandle, offset: u64, out: &mut [u8]) -> Result<()> {
        let (b, size) = self.lookup(&self.table(), buf)?;
        self.check_range(buf, size, offset, out.len())?;
        autoreleasepool(|_| {
            // SAFETY: as in `write`; writers have completed (caller contract),
            // and a plain memcpy never blocks on the queue.
            unsafe {
                let src = b.contents().as_ptr().cast::<u8>().add(offset as usize);
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
            }
        });
        Ok(())
    }

    fn submit(&self, work: Submission) -> Result<Ticket> {
        let bufs = self.resolve(&work)?;
        autoreleasepool(|_| {
            let ticket = self.tracker.begin(work.generation);
            let res = catch_objc(&self.info.name, "encode/commit", || {
                self.encode_and_commit(&work, &bufs, ticket)
            })
            .and_then(|r| r);
            match res {
                Ok(()) => Ok(ticket),
                Err(e) => {
                    self.tracker.cancel(ticket);
                    Err(e)
                }
            }
        })
    }

    fn wait(&self, ticket: Ticket, timeout: Duration) -> Result<Completion> {
        self.tracker.wait(&self.info.name, ticket, timeout)
    }

    fn synchronize(&self) -> Result<()> {
        self.tracker
            .drain(&self.info.name, Duration::from_secs(120))
    }

    fn abandon(&self, ticket: Ticket) {
        self.tracker.abandon(ticket);
    }
}

impl std::fmt::Debug for MetalDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalDevice")
            .field("info", &self.info)
            .field("props", &self.props)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_foundation::{NSArray, NSString};

    /// Metal aborts the process when an encoder is released without
    /// `endEncoding`, so an exception between the two must still end it.
    #[test]
    fn an_exception_while_encoding_is_an_error_not_an_abort() {
        let dev = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device");
        let queue = dev.newCommandQueue().expect("queue");
        let res = autoreleasepool(|_| {
            catch_objc("metal", "encode", || {
                let cb = queue.commandBuffer().expect("command buffer");
                let _enc = OpenEncoder(cb.computeCommandEncoder().expect("encoder"));
                // Raises NSRangeException.
                NSArray::<NSString>::new().objectAtIndex(3);
            })
        });
        assert!(matches!(res, Err(Error::Device { .. })), "{res:?}");
    }
}
