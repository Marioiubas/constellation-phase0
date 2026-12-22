//! Host-immediate `write`/`read` through upload/readback staging buffers on
//! a dedicated COPY queue: never ordered behind queued compute work, and
//! bounded by a deadline so a hung GPU cannot block the caller forever.

use super::util::{FenceWait, copy_timeout, create_buffer, wait_fence};
use constellation_core::{Error, Result};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ, ID3D12CommandAllocator,
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource,
};
use windows::core::Interface;

struct Inner {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Last fence value signalled on the copy queue.
    last: u64,
    /// Resources (staging AND the device buffer) of copies that timed out;
    /// the COPY queue may still touch them, so they are released only once
    /// the copy fence passes `last`.
    graveyard: Vec<ID3D12Resource>,
}

pub(crate) struct CopyEngine {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    inner: Mutex<Inner>,
    name: String,
}

fn dev_err(name: &str, what: &str, e: windows::core::Error) -> Error {
    Error::device(name, format!("{what}: {e}"))
}

impl CopyEngine {
    pub(crate) fn new(device: &ID3D12Device, name: &str) -> Result<CopyEngine> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        };
        // SAFETY: plain object creation on a live device.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&desc)
                .map_err(|e| dev_err(name, "CreateCommandQueue(copy)", e))?;
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| dev_err(name, "CreateFence(copy)", e))?;
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
                .map_err(|e| dev_err(name, "CreateCommandAllocator(copy)", e))?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COPY,
                    &allocator,
                    None::<&ID3D12PipelineState>,
                )
                .map_err(|e| dev_err(name, "CreateCommandList(copy)", e))?;
            list.Close().map_err(|e| dev_err(name, "Close(copy)", e))?;
            Ok(CopyEngine {
                device: device.clone(),
                queue,
                fence,
                inner: Mutex::new(Inner {
                    allocator,
                    list,
                    last: 0,
                    graveyard: Vec::new(),
                }),
                name: name.to_string(),
            })
        }
    }

    fn timeout_err(&self) -> Error {
        Error::Timeout {
            device: self.name.clone(),
            after: copy_timeout(),
        }
    }

    fn removed(&self) -> Option<Error> {
        // SAFETY: plain query on a live device.
        unsafe { self.device.GetDeviceRemovedReason() }
            .err()
            .map(|e| dev_err(&self.name, "device removed", e))
    }

    /// Staging allocation failure: device loss is sticky, not OOM.
    fn staging_err(&self, what: &str, bytes: u64, e: windows::core::Error) -> Error {
        self.removed().unwrap_or_else(|| Error::OutOfMemory {
            device: format!("{} ({what} staging: {e})", self.name),
            requested: bytes,
        })
    }

    /// Record one copy with `record`, execute it and wait (bounded). `keep`
    /// are the resources the copy touches (staging and device buffer): on a
    /// timeout they are retained until the copy fence passes, so neither a
    /// `free` of the device buffer nor dropping the staging buffer releases
    /// memory under in-flight copy work.
    fn run(
        &self,
        keep: [&ID3D12Resource; 2],
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| Error::Internal("d3d12 copy lock poisoned".into()))?;
        // The allocator may only be reset once its previous work finished.
        if wait_fence(&self.fence, inner.last, copy_timeout()) == FenceWait::TimedOut {
            return Err(self.timeout_err());
        }
        // Fence >= last: every earlier copy finished; its resources may go.
        inner.graveyard.clear();
        // SAFETY: allocator idle (fence passed); list closed; objects live.
        unsafe {
            inner
                .allocator
                .Reset()
                .map_err(|e| dev_err(&self.name, "allocator Reset(copy)", e))?;
            inner
                .list
                .Reset(&inner.allocator, None::<&ID3D12PipelineState>)
                .map_err(|e| dev_err(&self.name, "list Reset(copy)", e))?;
            record(&inner.list);
            inner
                .list
                .Close()
                .map_err(|e| dev_err(&self.name, "Close(copy)", e))?;
            let list: ID3D12CommandList = inner
                .list
                .cast()
                .map_err(|e| dev_err(&self.name, "cast(copy)", e))?;
            self.queue.ExecuteCommandLists(&[Some(list)]);
            inner.last += 1;
            self.queue
                .Signal(&self.fence, inner.last)
                .map_err(|e| dev_err(&self.name, "Signal(copy)", e))?;
        }
        if wait_fence(&self.fence, inner.last, copy_timeout()) == FenceWait::TimedOut {
            inner.graveyard.extend(keep.iter().map(|r| (*r).clone()));
            return Err(self.timeout_err());
        }
        // Removal signals every fence to u64::MAX: "reached" does not mean
        // the copy ran, and a `read` would hand back garbage.
        self.removed().map_or(Ok(()), Err)
    }

    /// Upload `data` into `dst` at byte `offset`.
    pub(crate) fn write(&self, dst: &ID3D12Resource, offset: u64, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let len = data.len() as u64;
        let upload = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            len,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .map_err(|e| self.staging_err("upload", len, e))?;
        let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let no_read = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: upload heaps are CPU-mappable; ptr covers `len` bytes.
        unsafe {
            upload
                .Map(0, Some(&no_read), Some(&mut ptr))
                .map_err(|e| dev_err(&self.name, "Map(upload)", e))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            upload.Unmap(0, None);
        }
        self.run([&upload, dst], |list| {
            // SAFETY: both resources live; range checked by the caller.
            unsafe { list.CopyBufferRegion(dst, offset, &upload, 0, len) }
        })
    }

    /// Download `out.len()` bytes from `src` at byte `offset`.
    pub(crate) fn read(&self, src: &ID3D12Resource, offset: u64, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let len = out.len() as u64;
        let readback = create_buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            len,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .map_err(|e| self.staging_err("readback", len, e))?;
        self.run([&readback, src], |list| {
            // SAFETY: both resources live; range checked by the caller.
            unsafe { list.CopyBufferRegion(&readback, 0, src, offset, len) }
        })?;
        let mut ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let read_all = D3D12_RANGE {
            Begin: 0,
            End: out.len(),
        };
        let wrote_none = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: the copy completed (fence reached); readback heaps are
        // CPU-mappable and hold `len` bytes.
        unsafe {
            readback
                .Map(0, Some(&read_all), Some(&mut ptr))
                .map_err(|e| dev_err(&self.name, "Map(readback)", e))?;
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
            readback.Unmap(0, Some(&wrote_none));
        }
        Ok(())
    }
}

impl Drop for CopyEngine {
    /// Bounded wait for the copy queue; if it is still busy, leak (never
    /// release) the queue, allocator, list and graveyard instead of freeing
    /// objects in-flight copy work uses.
    fn drop(&mut self) {
        let Ok(inner) = self.inner.get_mut() else {
            return;
        };
        if wait_fence(&self.fence, inner.last, std::time::Duration::from_secs(2))
            == FenceWait::TimedOut
        {
            std::mem::forget(self.queue.clone());
            std::mem::forget(self.fence.clone());
            std::mem::forget(inner.allocator.clone());
            std::mem::forget(inner.list.clone());
            std::mem::forget(std::mem::take(&mut inner.graveyard));
        }
    }
}
