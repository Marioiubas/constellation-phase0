//! Raw-launch hardening of the CPU backend: caller-chosen dims (as the
//! Python `Device.launch` raw API passes them) must produce an error, never
//! a huge allocation that aborts the process.

use constellation_core::device::helpers::f32_bytes;
use constellation_core::op::{Dims, Op};
use constellation_core::{Device, Error, Generation, Launch, Submission};
use constellation_cpu::{CpuDevice, CpuDeviceOptions};
use std::time::Duration;

#[test]
fn in_place_matmul_with_huge_output_is_rejected_before_allocating() {
    let dev = CpuDevice::new(CpuDeviceOptions::real(2));
    // a: m x k = 2^20 x 1, b: k x n = 1 x 2^20 (4 MiB each). The output
    // aliases `a`, but m * n = 2^40 floats (4 TiB): the scratch buffer for
    // the in-place launch must never be requested.
    let n = 1usize << 20;
    let a = dev.alloc(n as u64 * 4).unwrap();
    let b = dev.alloc(n as u64 * 4).unwrap();
    let ones = vec![1.0f32; n];
    dev.write(a, 0, f32_bytes(&ones)).unwrap();
    dev.write(b, 0, f32_bytes(&ones)).unwrap();
    let t = dev
        .submit(Submission {
            generation: Generation(1),
            launches: vec![Launch {
                op: Op::Matmul,
                dims: Dims {
                    m: 1 << 20,
                    n: 1 << 20,
                    k: 1,
                },
                inputs: vec![a, b],
                output: a,
            }],
        })
        .unwrap();
    let c = dev.wait(t, Duration::from_secs(60)).unwrap();
    assert!(!c.is_ok(), "oversized in-place launch must fail");
    let err = format!("{:?}", c.status);
    assert!(err.contains("InvalidArgument"), "{err}");
    // The device stays usable and synchronize returns promptly.
    dev.synchronize().unwrap();
    assert!(matches!(dev.free(a), Ok(())));
    assert!(matches!(dev.free(b), Ok(())));
    assert!(matches!(dev.free(a), Err(Error::InvalidArgument(_))));
}
