//! Pure helpers (no driver calls): identity normalisation, performance
//! hints and launch validation. Unit-tested on every platform.

use constellation_core::device::Launch;
use constellation_core::reference::launch_bytes;
use constellation_core::{BufferHandle, Error, Result};

/// Normalise a PCI bus id as returned by `cuDeviceGetPCIBusId`
/// (`"0000:65:00.0"`, sometimes with an 8-digit domain) to the runtime's
/// `pci:dddd:bb:dd.f` form (lower-case hex). `None` if unparsable.
pub fn normalize_pci(bus_id: &str) -> Option<String> {
    let s = bus_id.trim().to_ascii_lowercase();
    let mut parts = s.split(':');
    let (domain, bus, devfn) = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(d), Some(b), Some(df), None) => (d, b, df),
        (Some(b), Some(df), None, None) => ("0", b, df),
        _ => return None,
    };
    let (dev, func) = devfn.split_once('.')?;
    let p = |x: &str| u32::from_str_radix(x, 16).ok();
    let (domain, bus, dev, func) = (p(domain)?, p(bus)?, p(dev)?, p(func)?);
    if bus > 0xff || dev > 0x1f || func > 0x7 || domain > 0xffff {
        return None;
    }
    Some(format!("pci:{domain:04x}:{bus:02x}:{dev:02x}.{func:x}"))
}

/// Format a 16-byte device UUID the way `nvidia-smi -L` prints it:
/// `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
pub fn format_uuid(prefix: &str, b: &[u8; 16]) -> String {
    let h: Vec<String> = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "{prefix}{}-{}-{}-{}-{}",
        h[0..4].concat(),
        h[4..6].concat(),
        h[6..8].concat(),
        h[8..10].concat(),
        h[10..16].concat()
    )
}

/// FP32 lanes per streaming multiprocessor by compute capability (seed
/// hint only; refined by calibration).
pub fn cores_per_sm(major: i32, minor: i32) -> u32 {
    match (major, minor) {
        (2, 1) => 48,
        (2, _) => 32,
        (3, _) => 192,
        (5, _) => 128,
        (6, 0) => 64,
        (6, _) => 128,
        (7, _) => 64,
        (8, 0) => 64,
        (8, _) => 128,
        _ => 128,
    }
}

/// Peak FP32 GFLOP/s hint: `sm * lanes * 2 (FMA) * clock`.
pub fn peak_gflops(sms: i32, lanes: u32, clock_khz: i32) -> f64 {
    if sms <= 0 || clock_khz <= 0 {
        return 0.0;
    }
    sms as f64 * lanes as f64 * 2.0 * clock_khz as f64 * 1e3 / 1e9
}

/// Memory bandwidth hint in GB/s: `2 (DDR) * mem_clock * bus_width / 8`.
pub fn bandwidth_gbs(mem_clock_khz: i32, bus_bits: i32) -> f64 {
    if mem_clock_khz <= 0 || bus_bits <= 0 {
        return 0.0;
    }
    2.0 * mem_clock_khz as f64 * 1e3 * (bus_bits as f64 / 8.0) / 1e9
}

/// Validate one launch against the device's buffer table and return the
/// three kernel pointer arguments `[in0, in1, out]` (unused input slots get
/// the output pointer as the dummy, per the frozen kernel ABI).
///
/// `lookup(handle) -> Some((device_ptr, bytes))`. Rejects unknown handles,
/// wrong arity and buffers too small for the op at these dims, so a bad
/// launch can never make a kernel write out of bounds.
pub fn resolve_launch(
    launch: &Launch,
    device: &str,
    lookup: impl Fn(BufferHandle) -> Option<(u64, u64)>,
) -> Result<[u64; 3]> {
    let kind = launch.kind();
    if launch.inputs.len() != kind.arity() {
        return Err(Error::InvalidArgument(format!(
            "{device}: {} takes {} inputs, launch has {}",
            kind.name(),
            kind.arity(),
            launch.inputs.len()
        )));
    }
    let d = launch.dims;
    if d.n == 0 || d.m == 0 || (kind == constellation_core::OpKind::Matmul && d.k == 0) {
        return Err(Error::InvalidArgument(format!(
            "{device}: {} with empty dims {d:?}",
            kind.name()
        )));
    }
    // Checked byte sizes: dims whose byte count overflows u64 are rejected
    // instead of wrapping to a tiny size that passes the checks below.
    let (in_bytes, out_bytes) = launch_bytes(&launch.op, d).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{device}: {} at {d:?} overflows the addressable size",
            kind.name()
        ))
    })?;
    let get = |h: BufferHandle, need: u64, role: &str| -> Result<u64> {
        let (ptr, bytes) = lookup(h).ok_or_else(|| {
            Error::InvalidArgument(format!("{device}: unknown buffer {} ({role})", h.0))
        })?;
        if bytes < need {
            return Err(Error::InvalidArgument(format!(
                "{device}: buffer {} ({role}) holds {bytes} bytes, {} needs {need}",
                h.0,
                kind.name()
            )));
        }
        Ok(ptr)
    };
    let out = get(launch.output, out_bytes, "out")?;
    let mut ptrs = [out, out, out];
    for (i, (&h, &len)) in launch.inputs.iter().zip(&in_bytes).enumerate() {
        ptrs[i] = get(h, len, if i == 0 { "in0" } else { "in1" })?;
    }
    Ok(ptrs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use constellation_core::{Dims, Op};

    #[test]
    fn pci_normalisation() {
        assert_eq!(
            normalize_pci("0000:65:00.0").as_deref(),
            Some("pci:0000:65:00.0")
        );
        assert_eq!(
            normalize_pci("00000000:0A:00.1").as_deref(),
            Some("pci:0000:0a:00.1")
        );
        assert_eq!(
            normalize_pci("03:00.0").as_deref(),
            Some("pci:0000:03:00.0")
        );
        assert_eq!(normalize_pci("garbage"), None);
        assert_eq!(normalize_pci("0000:1ff:00.0"), None);
    }

    #[test]
    fn uuid_format() {
        let b: [u8; 16] = core::array::from_fn(|i| i as u8);
        assert_eq!(
            format_uuid("GPU-", &b),
            "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
        );
    }

    #[test]
    fn hints() {
        assert_eq!(cores_per_sm(8, 9), 128);
        assert_eq!(cores_per_sm(7, 5), 64);
        // 128 SM * 128 lanes * 2 * 2.52 GHz ~ 82.6 TFLOP/s (RTX 4090 class).
        let g = peak_gflops(128, 128, 2_520_000);
        assert!((g - 82_575.36).abs() < 1.0, "{g}");
        assert_eq!(peak_gflops(0, 128, 1), 0.0);
        assert!((bandwidth_gbs(10_501_000, 384) - 1008.096).abs() < 0.01);
    }

    #[test]
    fn launch_resolution() {
        let table = |h: BufferHandle| match h.0 {
            1 => Some((0x1000, 64)),
            2 => Some((0x2000, 64)),
            3 => Some((0x3000, 64)),
            4 => Some((0x4000, 4)),
            _ => None,
        };
        let d = Dims { m: 1, n: 16, k: 1 };
        let add = Launch {
            op: Op::Add,
            dims: d,
            inputs: vec![BufferHandle(1), BufferHandle(2)],
            output: BufferHandle(3),
        };
        assert_eq!(
            resolve_launch(&add, "d", table).unwrap(),
            [0x1000, 0x2000, 0x3000]
        );
        let fill = Launch {
            op: Op::Fill { value: 1.0 },
            dims: d,
            inputs: vec![],
            output: BufferHandle(3),
        };
        assert_eq!(resolve_launch(&fill, "d", table).unwrap(), [0x3000; 3]);
        let reduce = Launch {
            op: Op::ReduceSum,
            dims: d,
            inputs: vec![BufferHandle(1)],
            output: BufferHandle(4),
        };
        assert_eq!(
            resolve_launch(&reduce, "d", table).unwrap(),
            [0x1000, 0x4000, 0x4000]
        );
        let too_small = Launch {
            output: BufferHandle(4),
            ..add.clone()
        };
        assert!(resolve_launch(&too_small, "d", table).is_err());
        let unknown = Launch {
            inputs: vec![BufferHandle(1), BufferHandle(9)],
            ..add.clone()
        };
        assert!(resolve_launch(&unknown, "d", table).is_err());
        let arity = Launch {
            inputs: vec![BufferHandle(1)],
            ..add
        };
        assert!(resolve_launch(&arity, "d", table).is_err());
        // m * n * 4 = 2^64 wraps u64 to 0: must be rejected, not accepted
        // against a 64-byte buffer.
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
            resolve_launch(&huge, "d", table),
            Err(Error::InvalidArgument(_))
        ));
    }
}
