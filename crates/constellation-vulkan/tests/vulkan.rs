//! Vulkan backend tests.
//!
//! * SPIR-V generation: every op's WGSL entry point compiles to SPIR-V with
//!   naga, the words parse back (naga spv-in + rspirv), and the round-tripped
//!   module passes the naga validator. Runs on any host.
//! * Runtime detection: without a Vulkan loader `probe` returns
//!   `Error::Unavailable` (never panics).
//! * Hardware: every op against the reference oracle; `#[ignore]` because the
//!   development Mac has no Vulkan driver. Run with
//!   `cargo test -p constellation-vulkan -- --ignored` on a Vulkan machine.

use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
use constellation_core::{
    BackendKind, Dims, Error, Generation, Launch, Op, OpKind, Submission, reference, shaders,
};
use rspirv::spirv::{Capability, ExecutionModel, Op as SpvOp};
use std::time::Duration;

fn spirv_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn every_op_compiles_to_valid_vulkan_spirv() {
    for op in OpKind::ALL {
        let name = op.kernel_name();
        let words = shaders::wgsl_to_spirv(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(words[0], 0x0723_0203, "{name}: SPIR-V magic");
        // SPIR-V 1.0: consumable by Vulkan 1.0 instances/devices too.
        assert_eq!(words[1], 0x0001_0000, "{name}: SPIR-V version");

        // rspirv: exactly one GLCompute entry point named cst_<op>, Shader
        // capability (Vulkan flavour), no Kernel capability.
        let module = rspirv::dr::load_words(&words).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let caps: Vec<Capability> = module
            .capabilities
            .iter()
            .filter_map(|i| match i.operands.first() {
                Some(rspirv::dr::Operand::Capability(c)) => Some(*c),
                _ => None,
            })
            .collect();
        assert!(caps.contains(&Capability::Shader), "{name}: {caps:?}");
        assert!(!caps.contains(&Capability::Kernel), "{name}: {caps:?}");
        assert_eq!(module.entry_points.len(), 1, "{name}");
        let ep = &module.entry_points[0];
        assert_eq!(ep.class.opcode, SpvOp::EntryPoint);
        assert_eq!(
            ep.operands[0],
            rspirv::dr::Operand::ExecutionModel(ExecutionModel::GLCompute)
        );
        assert_eq!(
            ep.operands[2],
            rspirv::dr::Operand::LiteralString(name.to_string())
        );

        // naga round trip: SPIR-V -> IR -> validator.
        let parsed = naga::front::spv::parse_u8_slice(&spirv_bytes(&words), &Default::default())
            .unwrap_or_else(|e| panic!("{name}: spv-in: {e:?}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("{name}: round-trip validation: {e:?}"));
        assert!(parsed.entry_points.iter().any(|e| e.name == name), "{name}");
    }
}

#[test]
fn unknown_entry_point_is_a_compile_error() {
    match shaders::wgsl_to_spirv("cst_nope") {
        Err(Error::KernelCompile { backend, .. }) => assert_eq!(backend, BackendKind::Vulkan),
        other => panic!("expected KernelCompile, got {other:?}"),
    }
}

#[test]
fn wgsl_source_declares_every_entry_point_and_the_uniform_abi() {
    let src = shaders::WGSL_SOURCE;
    for op in OpKind::ALL {
        assert!(src.contains(&format!("fn {}(", op.kernel_name())), "{op:?}");
    }
    for b in 0..4 {
        assert!(src.contains(&format!("@group(0) @binding({b})")));
    }
}

/// `probe` must never panic. On a machine with a Vulkan driver it returns
/// devices; otherwise `Unavailable`.
#[test]
fn probe_reports_unavailable_or_devices_without_panicking() {
    let b = constellation_vulkan::backend();
    assert_eq!(b.kind(), BackendKind::Vulkan);
    match b.probe() {
        Ok(devs) => {
            assert!(!devs.is_empty());
            for d in &devs {
                assert_eq!(d.info().backend, BackendKind::Vulkan);
            }
        }
        Err(Error::Unavailable { backend, reason }) => {
            assert_eq!(backend, BackendKind::Vulkan);
            assert!(!reason.is_empty());
        }
        Err(e) => panic!("probe must return devices or Unavailable, got {e}"),
    }
}

/// On the development Mac (no Vulkan loader) the result is specifically
/// Unavailable. If a loader (e.g. MoltenVK) is installed, the test says so
/// on stderr and checks the general contract instead, so a pass is never
/// silently counted as evidence of Unavailable handling.
#[cfg(target_os = "macos")]
#[test]
fn probe_is_unavailable_on_this_mac_without_a_loader() {
    // SAFETY: only probes whether the loader library can be opened.
    let has_loader = unsafe { ash::Entry::load() }.is_ok();
    let r = constellation_vulkan::backend().probe();
    if has_loader {
        eprintln!(
            "SKIP probe_is_unavailable_on_this_mac_without_a_loader: a Vulkan \
             loader is installed; checking devices-or-Unavailable instead"
        );
        match r {
            Ok(devs) => assert!(!devs.is_empty()),
            Err(Error::Unavailable { .. }) => {}
            Err(e) => panic!("probe must return devices or Unavailable, got {e}"),
        }
    } else {
        assert!(matches!(r, Err(Error::Unavailable { .. })), "{:?}", r.err());
    }
}

fn op_cases() -> Vec<(Op, Dims)> {
    let ew = Dims {
        m: 1,
        n: 100_003,
        k: 1,
    };
    vec![
        (Op::Fill { value: 1.5 }, ew),
        (Op::Copy, ew),
        (Op::Add, ew),
        (Op::Mul, ew),
        (Op::Scale { alpha: -0.75 }, ew),
        (Op::Saxpy { alpha: 2.5 }, ew),
        (Op::Relu, ew),
        (
            Op::Matmul,
            Dims {
                m: 67,
                n: 45,
                k: 520,
            },
        ),
        (
            Op::ReduceSum,
            Dims {
                m: 1,
                n: 1 << 20,
                k: 1,
            },
        ),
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

/// Every op on every Vulkan device against the CPU reference oracle.
#[test]
#[ignore = "needs a Vulkan driver; the development Mac has none (run with --ignored on Vulkan hardware)"]
fn every_op_matches_reference_on_hardware() {
    let devices = constellation_vulkan::backend()
        .probe()
        .expect("Vulkan device required for this test");
    for dev in devices {
        for (i, (op, d)) in op_cases().into_iter().enumerate() {
            let inputs: Vec<Vec<f32>> = reference::input_lens(&op, d)
                .into_iter()
                .enumerate()
                .map(|(j, len)| reference::test_data(len, (i * 7 + j) as u64))
                .collect();
            let ins: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
            let mut want = vec![0.0; reference::output_len(&op, d)];
            reference::execute(&op, d, &ins, &mut want).unwrap();

            let mut handles = Vec::new();
            for v in &inputs {
                let h = dev.alloc(v.len() as u64 * 4).unwrap();
                dev.write(h, 0, f32_bytes(v)).unwrap();
                handles.push(h);
            }
            let out = dev.alloc(want.len() as u64 * 4).unwrap();
            let t = dev
                .submit(Submission {
                    generation: Generation::ZERO,
                    launches: vec![Launch {
                        op,
                        dims: d,
                        inputs: handles.clone(),
                        output: out,
                    }],
                })
                .unwrap();
            let c = dev.wait(t, Duration::from_secs(60)).unwrap();
            assert!(c.is_ok(), "{:?}: {:?}", op.kind(), c.status);
            let mut got = vec![0.0f32; want.len()];
            dev.read(out, 0, f32_bytes_mut(&mut got)).unwrap();
            let (rtol, atol) =
                reference::tolerance_for(&op, d, &ins, reference::Accumulation::Strided256);
            assert!(
                reference::allclose(&got, &want, rtol, atol),
                "{} on {}: first mismatch {:?}",
                op.kind().name(),
                dev.info().name,
                reference::first_mismatch(&got, &want, rtol, atol)
            );
            for h in handles.into_iter().chain([out]) {
                dev.free(h).unwrap();
            }
        }
    }
}
