//! Small D3D12 helpers: committed buffers, fence waits with deadlines and
//! barriers.

use std::mem::ManuallyDrop;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE,
    D3D12_MEMORY_POOL_UNKNOWN, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Fence,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

/// Create a committed buffer resource of `bytes` in heap `heap`.
pub(crate) fn create_buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: descriptors are fully initialised and live for the call.
    unsafe {
        device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
    }?;
    res.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_POINTER))
}

/// A global UAV barrier (all UAV accesses before complete before any after).
pub(crate) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: ManuallyDrop::new(None),
            }),
        },
    }
}

/// Outcome of a bounded fence wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FenceWait {
    Reached,
    TimedOut,
}

/// Wait until `fence` reaches `value`, at most `timeout`. Never blocks
/// indefinitely. Implemented by polling `GetCompletedValue` with backoff
/// rather than `SetEventOnCompletion`: an event registration cannot be
/// cancelled, so after a timeout the runtime would later signal a handle we
/// had already closed (and the OS may have reused).
pub(crate) fn wait_fence(fence: &ID3D12Fence, value: u64, timeout: Duration) -> FenceWait {
    let start = Instant::now();
    let mut spins = 0u32;
    loop {
        // SAFETY: reading a fence value has no preconditions. A removed
        // device reports u64::MAX, which also ends the wait.
        if unsafe { fence.GetCompletedValue() } >= value {
            return FenceWait::Reached;
        }
        let elapsed = start.elapsed();
        if elapsed >= timeout {
            return FenceWait::TimedOut;
        }
        spins += 1;
        if spins < 64 {
            std::thread::yield_now();
        } else {
            let nap = if spins < 1024 { 20 } else { 500 };
            let left = timeout - elapsed;
            std::thread::sleep(Duration::from_micros(nap).min(left));
        }
    }
}

/// Copy timeout for host-immediate `write` / `read`.
pub(crate) fn copy_timeout() -> Duration {
    std::env::var("CST_D3D12_COPY_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(30))
}
