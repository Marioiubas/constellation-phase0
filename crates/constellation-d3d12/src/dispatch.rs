//! Portable (platform-independent) launch logic for the D3D12 backend:
//! dispatch geometry, launch validation and adapter-identity formatting.
//! Everything here is pure Rust so it is unit-tested on every host, even
//! though the kernels themselves only run on Windows.

use constellation_core::op::{Dims, Op, OpKind};
use constellation_core::{BufferHandle, Error, Launch, Result, reference};

/// Threads per group for 1-D kernels (`CST_WG` in the HLSL).
pub const WG: u32 = 256;
/// Matmul tile edge (`CST_TILE` in the HLSL).
pub const TILE: u32 = 16;
/// D3D12 limit on thread groups per dispatch dimension
/// (`D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`).
pub const MAX_GROUPS: u32 = 65_535;

/// Group counts for `Dispatch(x, y, z)` plus the `b4` root constants the
/// kernels use for grid-stride loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub groups: [u32; 3],
    /// `[groups_x, groups_y, 0, 0]` (the `CstDispatch` cbuffer).
    pub info: [u32; 4],
}

fn ceil_div(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

fn clamp_groups(g: u32) -> u32 {
    g.clamp(1, MAX_GROUPS)
}

/// Dispatch geometry for `op` at `dims` (see the table in `core::op`).
pub fn geometry(op: OpKind, d: Dims) -> Geometry {
    let (gx, gy) = match op {
        OpKind::Matmul => (
            clamp_groups(ceil_div(d.n, TILE)),
            clamp_groups(ceil_div(d.m, TILE)),
        ),
        OpKind::ReduceSum => (1, 1),
        OpKind::SoftmaxRows => (clamp_groups(d.m), 1),
        _ => (clamp_groups(ceil_div(d.n, WG)), 1),
    };
    Geometry {
        groups: [gx, gy, 1],
        info: [gx, gy, 0, 0],
    }
}

/// Simulates the HLSL grid-stride loop of the 1-D elementwise kernels and
/// returns how many times each index in `0..n` is visited. Used by tests to
/// prove the geometry covers every element exactly once.
pub fn simulate_elementwise_coverage(n: u32) -> Vec<u8> {
    let g = geometry(OpKind::Add, Dims { m: 1, n, k: 1 });
    let stride = g.info[0] * WG;
    let mut hits = vec![0u8; n as usize];
    for gid in 0..g.groups[0] {
        for tid in 0..WG {
            let mut i = gid * WG + tid;
            while i < n {
                hits[i as usize] = hits[i as usize].saturating_add(1);
                if n - i <= stride {
                    break;
                }
                i += stride;
            }
        }
    }
    hits
}

/// Bytes each input slot and the output must hold for `op` at `dims`
/// (checked: `None` on overflow or beyond the HLSL kernels' u32 indices).
pub fn required_bytes(op: &Op, d: Dims) -> Option<(Vec<u64>, u64)> {
    reference::launch_bytes_u32(op, d)
}

/// Validates a launch before recording it. Root UAV descriptors are not
/// bounds-checked, so an undersized buffer would be an out-of-bounds GPU
/// write (device removal); this rejects it on the host instead.
/// `size_of` returns the logical byte size of a live buffer, or `None`.
pub fn validate_launch(
    launch: &Launch,
    size_of: impl Fn(BufferHandle) -> Option<u64>,
) -> Result<()> {
    let kind = launch.kind();
    if launch.inputs.len() != kind.arity() {
        return Err(Error::InvalidArgument(format!(
            "d3d12 {}: {} inputs, expected {}",
            kind.name(),
            launch.inputs.len(),
            kind.arity()
        )));
    }
    if has_zero_dim(kind, launch.dims) {
        return Err(Error::InvalidArgument(format!(
            "d3d12 {}: invalid dims {:?}",
            kind.name(),
            launch.dims
        )));
    }
    let (need_in, need_out) = required_bytes(&launch.op, launch.dims).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "d3d12 {}: dims {:?} exceed the 32-bit index range of the kernels",
            kind.name(),
            launch.dims
        ))
    })?;
    let check = |h: BufferHandle, need: u64, what: &str| -> Result<()> {
        let have = size_of(h).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "d3d12 {}: unknown {what} buffer {h:?}",
                kind.name()
            ))
        })?;
        if have < need {
            return Err(Error::InvalidArgument(format!(
                "d3d12 {}: {what} buffer {h:?} holds {have} bytes, needs {need}",
                kind.name()
            )));
        }
        Ok(())
    };
    for (h, need) in launch.inputs.iter().zip(need_in) {
        check(*h, need, "input")?;
    }
    check(launch.output, need_out, "output")
}

/// True when a dimension the op uses is zero (nothing to launch; the
/// executor never produces this for a valid graph).
fn has_zero_dim(kind: OpKind, d: Dims) -> bool {
    match kind {
        OpKind::Matmul => d.m == 0 || d.n == 0 || d.k == 0,
        OpKind::SoftmaxRows => d.m == 0 || d.n == 0,
        _ => d.n == 0,
    }
}

/// Vendor name for a PCI vendor id as reported by DXGI.
pub fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x10de => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x1414 => "Microsoft",
        0x5143 => "Qualcomm",
        0x106b => "Apple",
        _ => "unknown",
    }
}

/// `luid:<16 hex digits>` (high part first). LUIDs are only stable for one
/// boot; the Phase 0 probe records them for the same reason.
pub fn luid_physical_id(high: i32, low: u32) -> String {
    format!("luid:{:08x}{:08x}", high as u32, low)
}

/// `pci:dddd:bb:dd.f` in lower-case hex. DXGI/D3DKMT expose bus, device
/// and function but not the PCI domain, so the domain is assumed 0 (true
/// on virtually all Windows desktops; documented in STATUS.md).
pub fn pci_physical_id(bus: u32, device: u32, function: u32) -> String {
    format!("pci:{:04x}:{:02x}:{:02x}.{:x}", 0, bus, device, function)
}

/// `DXGI_ADAPTER_FLAG_SOFTWARE`.
const ADAPTER_FLAG_SOFTWARE: u32 = 2;

/// True for adapters that run on the CPU. The software flag is not enough:
/// on a machine without a GPU, Windows also lists the "Microsoft Basic
/// Render Driver" as a normal adapter without it (seen on Windows Server
/// 2025). Its PCI ids, 0x1414 / 0x8c, are the documented way to know it.
pub fn is_software_adapter(flags: u32, vendor_id: u32, device_id: u32) -> bool {
    flags & ADAPTER_FLAG_SOFTWARE != 0 || (vendor_id == 0x1414 && device_id == 0x8c)
}

/// The address if it can be a PCI one (8-bit bus, 5-bit device, 3-bit
/// function). For adapters that are not on a PCI bus, D3DKMT can succeed
/// and still return all ones or arbitrary values.
pub fn checked_pci_address(bus: u32, device: u32, function: u32) -> Option<(u32, u32, u32)> {
    (bus <= 0xff && device <= 0x1f && function <= 7).then_some((bus, device, function))
}

/// UMD driver version packed by `IDXGIAdapter::CheckInterfaceSupport`.
pub fn driver_version(packed: i64) -> String {
    let v = packed as u64;
    format!(
        "{}.{}.{}.{}",
        (v >> 48) & 0xffff,
        (v >> 32) & 0xffff,
        (v >> 16) & 0xffff,
        v & 0xffff
    )
}

/// `D3D_FEATURE_LEVEL` value (e.g. 0xc100) to `"d3d12_fl_12_1"`.
pub fn feature_level_name(level: i32) -> String {
    format!("d3d12_fl_{}_{}", (level >> 12) & 0xf, (level >> 8) & 0xf)
}

/// Convert a GPU timestamp delta to seconds.
pub fn ticks_to_seconds(begin: u64, end: u64, frequency: u64) -> Option<f64> {
    if frequency == 0 || end < begin {
        return None;
    }
    Some((end - begin) as f64 / frequency as f64)
}

/// Submit-to-completion time of work collected `collected` seconds after
/// its submission. `idle` is the time between the end of the work and its
/// collection (read off the GPU clock); unknown means "just finished".
pub fn completion_host_time(collected: f64, idle: Option<f64>, device_time: Option<f64>) -> f64 {
    let least = device_time.unwrap_or(0.0).min(collected);
    (collected - idle.unwrap_or(0.0)).clamp(least, collected)
}

/// Memory reported for an adapter. An integrated GPU allocates from the
/// shared pool, so its small dedicated carve-out must not cap it.
pub fn adapter_memory_bytes(dedicated: u64, shared: u64, uma: bool) -> u64 {
    if uma {
        dedicated.saturating_add(shared)
    } else if dedicated > 0 {
        dedicated
    } else {
        shared
    }
}

/// Allocation size actually requested from D3D12 for a logical size:
/// at least 256 bytes and a multiple of 256 (root-UAV and copy alignment
/// headroom; the logical size is what bounds checks use).
pub fn physical_alloc_bytes(bytes: u64) -> Option<u64> {
    let b = bytes.max(1);
    b.checked_add(255).map(|v| v & !255)
}
