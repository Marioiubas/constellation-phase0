//! Dispatch geometry and launch validation for the WGSL kernels in
//! `constellation-core/shaders/ops.wgsl`. Pure functions, unit-tested on any
//! host (they do not touch Vulkan).

use constellation_core::{Dims, Error, Launch, Op, OpKind, Result, reference};

/// Workgroup size of the 1-D kernels (elementwise, reduce, softmax).
pub const WG: u32 = 256;
/// Tile edge of `cst_matmul` (workgroup 16x16).
pub const TILE: u32 = 16;

/// Fold `groups` 1-D workgroups into a 2-D grid whose x extent stays within
/// `max_x`. The kernels recover the linear index as `x + y * nwg.x`.
pub fn fold(groups: u64, max: [u32; 3]) -> Result<[u32; 3]> {
    let groups = groups.max(1);
    let max_x = u64::from(max[0].max(1));
    if groups <= max_x {
        return Ok([groups as u32, 1, 1]);
    }
    let y = groups.div_ceil(max_x);
    if y > u64::from(max[1]) {
        return Err(Error::Unsupported(format!(
            "vulkan: {groups} workgroups exceed the device grid limit {max:?}"
        )));
    }
    Ok([max_x as u32, y as u32, 1])
}

/// Workgroup counts for one launch, given the device's
/// `maxComputeWorkGroupCount`.
pub fn group_counts(op: &Op, d: Dims, max: [u32; 3]) -> Result<[u32; 3]> {
    match op.kind() {
        OpKind::ReduceSum => Ok([1, 1, 1]),
        OpKind::SoftmaxRows => fold(u64::from(d.m), max),
        OpKind::Matmul => {
            let gx = d.n.div_ceil(TILE).max(1);
            let gy = d.m.div_ceil(TILE).max(1);
            if gx > max[0] || gy > max[1] {
                return Err(Error::Unsupported(format!(
                    "vulkan: matmul grid {gx}x{gy} exceeds device limit {max:?}"
                )));
            }
            Ok([gx, gy, 1])
        }
        _ => fold(u64::from(d.n).div_ceil(u64::from(WG)), max),
    }
}

/// Byte sizes a launch reads from each input and writes to its output
/// (checked: `None` if the sizes overflow, or if any buffer exceeds
/// `u32::MAX` elements, which the WGSL kernels' u32 indices cannot reach).
pub fn required_bytes(op: &Op, d: Dims) -> Option<(Vec<u64>, u64)> {
    reference::launch_bytes_u32(op, d)
}

/// Validate a launch against buffer sizes (`size_of(handle)`) and the
/// device's maximum storage-buffer range. Returns an error instead of
/// letting a kernel read or write out of bounds.
pub fn check_launch(
    launch: &Launch,
    size_of: impl Fn(u64) -> Option<u64>,
    max_range: u64,
) -> Result<()> {
    let kind = launch.kind();
    if launch.inputs.len() != kind.arity() {
        return Err(Error::InvalidArgument(format!(
            "vulkan: {} takes {} inputs, got {}",
            kind.name(),
            kind.arity(),
            launch.inputs.len()
        )));
    }
    let (ins, out) = required_bytes(&launch.op, launch.dims).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "vulkan: {} at {:?} exceeds the 32-bit index range of the kernels",
            kind.name(),
            launch.dims
        ))
    })?;
    let bufs = launch.inputs.iter().zip(ins).chain([(&launch.output, out)]);
    for (h, need) in bufs {
        let have = size_of(h.0).ok_or_else(|| {
            Error::InvalidArgument(format!("vulkan: unknown buffer handle {}", h.0))
        })?;
        if have < need {
            return Err(Error::InvalidArgument(format!(
                "vulkan: {} needs {need} bytes in buffer {}, it has {have}",
                kind.name(),
                h.0
            )));
        }
        if need > max_range {
            return Err(Error::Unsupported(format!(
                "vulkan: {} binds {need} bytes, above maxStorageBufferRange {max_range}",
                kind.name()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use constellation_core::BufferHandle;

    const MAX: [u32; 3] = [65535, 65535, 65535];

    #[test]
    fn elementwise_folds_into_2d() {
        let d = Dims {
            m: 1,
            n: 1000,
            k: 1,
        };
        assert_eq!(group_counts(&Op::Add, d, MAX).unwrap(), [4, 1, 1]);
        let big = Dims {
            m: 1,
            n: 1 << 26,
            k: 1,
        };
        let g = group_counts(&Op::Relu, big, MAX).unwrap();
        assert_eq!(g[0], 65535);
        assert!(u64::from(g[0]) * u64::from(g[1]) * 256 >= 1 << 26);
    }

    #[test]
    fn matmul_reduce_softmax_geometry() {
        let d = Dims { m: 33, n: 17, k: 5 };
        assert_eq!(group_counts(&Op::Matmul, d, MAX).unwrap(), [2, 3, 1]);
        let r = Dims {
            m: 1,
            n: 1 << 20,
            k: 1,
        };
        assert_eq!(group_counts(&Op::ReduceSum, r, MAX).unwrap(), [1, 1, 1]);
        let s = Dims {
            m: 70000,
            n: 8,
            k: 1,
        };
        assert_eq!(
            group_counts(&Op::SoftmaxRows, s, MAX).unwrap(),
            [65535, 2, 1]
        );
        assert!(fold(u64::MAX / 2, [4, 4, 4]).is_err());
    }

    #[test]
    fn launch_bounds_are_checked() {
        let l = Launch {
            op: Op::Matmul,
            dims: Dims { m: 4, n: 4, k: 8 },
            inputs: vec![BufferHandle(1), BufferHandle(2)],
            output: BufferHandle(3),
        };
        let ok = |h: u64| Some(if h == 3 { 64 } else { 128 });
        assert!(check_launch(&l, ok, u64::MAX).is_ok());
        let short = |h: u64| Some(if h == 2 { 64 } else { 128 });
        assert!(check_launch(&l, short, u64::MAX).is_err());
        assert!(check_launch(&l, |_| None, u64::MAX).is_err());
        assert!(check_launch(&l, ok, 32).is_err());
        // m * n * 4 wraps u64 to 0 at m = n = 2^31: rejected, not accepted.
        let huge = Launch {
            op: Op::SoftmaxRows,
            dims: Dims {
                m: 1 << 31,
                n: 1 << 31,
                k: 1,
            },
            inputs: vec![BufferHandle(1)],
            output: BufferHandle(3),
        };
        assert!(matches!(
            check_launch(&huge, ok, u64::MAX),
            Err(Error::InvalidArgument(_))
        ));
    }
}
