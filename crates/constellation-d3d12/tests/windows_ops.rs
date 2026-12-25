//! Hardware test: every op on every D3D12 adapter against the reference.
//! Only compiled on Windows. The tests are `#[ignore]`d: run them with
//! `cargo test -p constellation-d3d12 -- --ignored`; a missing adapter then
//! FAILS. Set `CST_D3D12_WARP=1` to run on the software adapters.
//!
//! CI runs them on the software adapter only. The D3D12 backend stays
//! "implemented, not hardware-validated" until someone runs this on a GPU.
#![cfg(windows)]

use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
use constellation_core::op::{Dims, Op};
use constellation_core::reference::{self, first_mismatch, test_data, tolerance};
use constellation_core::{Backend, Device, DeviceKind, Error, Generation, Launch, Submission};
use constellation_d3d12::D3d12Backend;
use std::sync::Arc;
use std::time::Duration;

/// Hardware tests are `#[ignore]`d and run with `-- --ignored`; a missing
/// adapter is then a FAILURE, never a silent pass.
fn devices() -> Vec<Arc<dyn Device>> {
    match D3d12Backend::new().probe() {
        Ok(d) => d,
        Err(e @ Error::Unavailable { .. }) => {
            panic!("D3D12 device required (or set CST_D3D12_WARP=1): {e}")
        }
        Err(e) => panic!("probe failed: {e:?}"),
    }
}

fn cases() -> Vec<(Op, Dims)> {
    let ew = |n| Dims { m: 1, n, k: 1 };
    vec![
        (Op::Fill { value: 1.5 }, ew(1000)),
        (Op::Copy, ew(4097)),
        (Op::Add, ew(1 << 20)),
        (Op::Mul, ew(33)),
        (Op::Scale { alpha: -0.75 }, ew(70_001)),
        (Op::Saxpy { alpha: 2.0 }, ew(65_535 * 256 + 17)),
        (Op::Relu, ew(12_345)),
        (Op::Matmul, Dims { m: 3, n: 5, k: 7 }),
        (
            Op::Matmul,
            Dims {
                m: 64,
                n: 48,
                k: 512,
            },
        ),
        (
            Op::Matmul,
            Dims {
                m: 129,
                n: 33,
                k: 1031,
            },
        ),
        (Op::ReduceSum, ew(1)),
        (Op::ReduceSum, ew(1 << 20)),
        (Op::ReduceSum, ew((1 << 20) + 3)),
        (Op::SoftmaxRows, Dims { m: 1, n: 1, k: 1 }),
        (
            Op::SoftmaxRows,
            Dims {
                m: 37,
                n: 1000,
                k: 1,
            },
        ),
    ]
}

fn run_case(dev: &dyn Device, op: Op, dims: Dims, seed: u64) {
    let lens = reference::input_lens(&op, dims);
    let inputs: Vec<Vec<f32>> = lens
        .iter()
        .enumerate()
        .map(|(i, &l)| test_data(l, seed + i as u64))
        .collect();
    let out_len = reference::output_len(&op, dims);
    let mut handles = Vec::new();
    for data in &inputs {
        let h = dev.alloc(data.len() as u64 * 4).unwrap();
        dev.write(h, 0, f32_bytes(data)).unwrap();
        handles.push(h);
    }
    let out = dev.alloc(out_len as u64 * 4).unwrap();
    let ticket = dev
        .submit(Submission {
            generation: Generation(7),
            launches: vec![Launch {
                op,
                dims,
                inputs: handles.clone(),
                output: out,
            }],
        })
        .unwrap();
    let c = dev.wait(ticket, Duration::from_secs(60)).unwrap();
    assert!(c.is_ok(), "{op:?}: {:?}", c.status);
    assert_eq!(c.generation, Generation(7));
    let mut got = vec![0f32; out_len];
    dev.read(out, 0, f32_bytes_mut(&mut got)).unwrap();
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let mut want = vec![0f32; out_len];
    reference::execute(&op, dims, &refs, &mut want).unwrap();
    let (rtol, atol) = tolerance(&op, dims, &refs);
    if let Some((i, a, b)) = first_mismatch(&got, &want, rtol, atol) {
        panic!(
            "{} {op:?} {dims:?}: out[{i}] = {a}, reference {b} (rtol {rtol}, atol {atol})",
            dev.info().name
        );
    }
    for h in handles {
        dev.free(h).unwrap();
    }
    dev.free(out).unwrap();
}

/// The Basic Render Driver runs on the CPU: never listed as a GPU, never
/// given a PCI address, and hidden unless asked for.
fn check_identity(devs: &[Arc<dyn Device>], software_allowed: bool) {
    for info in devs.iter().map(|d| d.info()) {
        let id = info.physical_id.as_deref().unwrap_or("");
        if info.name.contains("Basic Render") || info.kind == DeviceKind::Cpu {
            assert!(software_allowed, "software adapter listed: {info:?}");
            assert_eq!(info.kind, DeviceKind::Cpu, "{info:?}");
            assert!(id.starts_with("luid:"), "{info:?}");
        }
        // pci:0000:bb:dd.f is always 16 characters.
        assert!(id.starts_with("luid:") || id.len() == 16, "{info:?}");
    }
}

/// Needs no adapter, so it runs with the normal tests too.
#[test]
fn software_adapters_are_never_listed_as_gpus() {
    let allowed = std::env::var("CST_D3D12_WARP").is_ok_and(|v| v == "1");
    match D3d12Backend::new().probe() {
        Ok(devs) => check_identity(&devs, allowed),
        Err(Error::Unavailable { .. }) => {}
        Err(e) => panic!("probe failed: {e:?}"),
    }
}

#[test]
#[ignore = "needs a D3D12 adapter (or CST_D3D12_WARP=1); run with -- --ignored"]
fn every_op_matches_reference_on_every_adapter() {
    let devs = devices();
    check_identity(&devs, std::env::var("CST_D3D12_WARP").is_ok());
    for dev in &devs {
        eprintln!("D3D12 device: {:?}", dev.info());
        for (i, (op, dims)) in cases().into_iter().enumerate() {
            run_case(dev.as_ref(), op, dims, 100 + i as u64);
        }
    }
}

#[test]
#[ignore = "needs a D3D12 adapter (or CST_D3D12_WARP=1); run with -- --ignored"]
fn chained_submission_and_bad_launches() {
    let devs = devices();
    let dev = &devs[0];
    let n = 4096u32;
    let dims = Dims { m: 1, n, k: 1 };
    let x = test_data(n as usize, 1);
    let a = dev.alloc(n as u64 * 4).unwrap();
    let b = dev.alloc(n as u64 * 4).unwrap();
    dev.write(a, 0, f32_bytes(&x)).unwrap();
    // relu then scale in ONE submission: needs the UAV barrier between them.
    let t = dev
        .submit(Submission {
            generation: Generation(1),
            launches: vec![
                Launch {
                    op: Op::Relu,
                    dims,
                    inputs: vec![a],
                    output: b,
                },
                Launch {
                    op: Op::Scale { alpha: 3.0 },
                    dims,
                    inputs: vec![b],
                    output: a,
                },
            ],
        })
        .unwrap();
    let c = dev.wait(t, Duration::from_secs(30)).unwrap();
    assert!(c.is_ok());
    let mut got = vec![0f32; n as usize];
    dev.read(a, 0, f32_bytes_mut(&mut got)).unwrap();
    for (g, v) in got.iter().zip(&x) {
        assert!((g - 3.0 * v.max(0.0)).abs() <= 1e-6);
    }
    // Out-of-bounds launch is rejected on the host, never recorded.
    let bad = Submission {
        generation: Generation(1),
        launches: vec![Launch {
            op: Op::Copy,
            dims: Dims {
                m: 1,
                n: n + 1,
                k: 1,
            },
            inputs: vec![a],
            output: b,
        }],
    };
    assert!(matches!(dev.submit(bad), Err(Error::InvalidArgument(_))));
    assert!(dev.read(a, 4, &mut vec![0u8; n as usize * 4]).is_err());
    dev.synchronize().unwrap();
    dev.free(a).unwrap();
    dev.free(b).unwrap();
    assert!(dev.free(b).is_err());
}
