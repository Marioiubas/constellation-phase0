//! Level Zero backend tests.
//!
//! * Kernel generation (any host): for all 10 ops the rspirv module has the
//!   SPIR-V magic, `OpCapability Kernel` (not `Shader`), Physical64/OpenCL
//!   memory model, one `OpEntryPoint Kernel cst_<op>` with the expected
//!   `LocalSize`, and the 4-argument kernel ABI (3 CrossWorkgroup pointers
//!   + a ByVal params block).
//! * Runtime detection: `probe` returns `Error::Unavailable` without a
//!   ze_loader and never panics.
//! * Hardware: every op against the reference oracle, `#[ignore]`d because
//!   the development Mac has no Level Zero driver.

use constellation_core::device::helpers::{f32_bytes, f32_bytes_mut};
use constellation_core::{
    BackendKind, Dims, Error, Generation, Launch, Op, OpKind, Submission, reference,
};
use constellation_level_zero::kernels::{self, opencl_spirv};
use rspirv::dr::Operand;
use rspirv::spirv::{
    AddressingModel, Capability, Decoration, ExecutionMode, ExecutionModel, MemoryModel,
    Op as SpvOp, StorageClass,
};
use std::time::Duration;

fn caps(m: &rspirv::dr::Module) -> Vec<Capability> {
    m.capabilities
        .iter()
        .filter_map(|i| match i.operands.first() {
            Some(Operand::Capability(c)) => Some(*c),
            _ => None,
        })
        .collect()
}

#[test]
fn every_op_has_a_well_formed_opencl_kernel() {
    for op in OpKind::ALL {
        let name = op.kernel_name();
        let words = opencl_spirv(op).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(words[0], 0x0723_0203, "{name}: magic");
        let m = rspirv::dr::load_words(&words).unwrap_or_else(|e| panic!("{name}: {e:?}"));

        let c = caps(&m);
        assert!(c.contains(&Capability::Kernel), "{name}: {c:?}");
        assert!(c.contains(&Capability::Addresses), "{name}: {c:?}");
        assert!(!c.contains(&Capability::Shader), "{name}: {c:?}");

        let mm = m.memory_model.as_ref().expect("memory model");
        assert_eq!(
            mm.operands[0],
            Operand::AddressingModel(AddressingModel::Physical64)
        );
        assert_eq!(mm.operands[1], Operand::MemoryModel(MemoryModel::OpenCL));

        assert_eq!(m.entry_points.len(), 1, "{name}");
        let ep = &m.entry_points[0];
        assert_eq!(
            ep.operands[0],
            Operand::ExecutionModel(ExecutionModel::Kernel)
        );
        assert_eq!(ep.operands[2], Operand::LiteralString(name.to_string()));

        let ls = m
            .execution_modes
            .iter()
            .find(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(ExecutionMode::LocalSize)))
            .expect("LocalSize");
        let want = kernels::group_size(op);
        let got: Vec<u32> = ls.operands[2..]
            .iter()
            .map(|o| match o {
                Operand::LiteralBit32(v) => *v,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(got, want.to_vec(), "{name}");

        // Kernel ABI: 3 CrossWorkgroup float pointers + ByVal params.
        let f = &m.functions[0];
        assert_eq!(f.parameters.len(), 4, "{name}");
        let ptr_class = |ty: u32| {
            m.types_global_values
                .iter()
                .find(|i| i.result_id == Some(ty) && i.class.opcode == SpvOp::TypePointer)
                .map(|i| i.operands[0].clone())
        };
        for p in &f.parameters[..3] {
            assert_eq!(
                ptr_class(p.result_type.unwrap()),
                Some(Operand::StorageClass(StorageClass::CrossWorkgroup)),
                "{name}"
            );
        }
        let params_id = f.parameters[3].result_id.unwrap();
        assert!(
            m.annotations
                .iter()
                .any(|a| a.operands[0] == Operand::IdRef(params_id)
                    && a.operands[1] == Operand::Decoration(Decoration::FuncParamAttr)),
            "{name}: params must be ByVal"
        );
    }
}

#[test]
fn reference_opencl_source_covers_the_op_set() {
    let src = include_str!("../kernels/ops.cl");
    for op in OpKind::ALL {
        let n = op.kernel_name();
        assert!(
            src.contains(&format!("void {n}(")) || src.contains(&format!("ELEMENTWISE({n},")),
            "{n} missing from kernels/ops.cl"
        );
    }
}

#[test]
fn dispatch_geometry() {
    let d = Dims {
        m: 3,
        n: 1000,
        k: 7,
    };
    assert_eq!(kernels::group_counts(OpKind::Add, d), [4, 1, 1]);
    assert_eq!(kernels::group_counts(OpKind::Matmul, d), [63, 1, 1]);
    assert_eq!(kernels::group_counts(OpKind::ReduceSum, d), [1, 1, 1]);
    assert_eq!(kernels::group_counts(OpKind::SoftmaxRows, d), [3, 1, 1]);
    assert_eq!(kernels::group_size(OpKind::Matmul), [16, 16, 1]);
}

#[test]
fn probe_reports_unavailable_or_devices_without_panicking() {
    let b = constellation_level_zero::backend();
    assert_eq!(b.kind(), BackendKind::LevelZero);
    match b.probe() {
        Ok(devs) => assert!(
            devs.iter()
                .all(|d| d.info().backend == BackendKind::LevelZero)
        ),
        Err(Error::Unavailable { backend, reason }) => {
            assert_eq!(backend, BackendKind::LevelZero);
            assert!(!reason.is_empty());
        }
        Err(e) => panic!("probe must return devices or Unavailable, got {e}"),
    }
}

#[cfg(target_os = "macos")]
#[test]
fn probe_is_unavailable_on_macos() {
    assert!(matches!(
        constellation_level_zero::backend().probe(),
        Err(Error::Unavailable { .. })
    ));
}

#[test]
#[ignore = "needs an Intel GPU with a Level Zero driver; the development Mac has none"]
fn every_op_matches_reference_on_hardware() {
    let devices = constellation_level_zero::backend()
        .probe()
        .expect("Level Zero device required");
    let ew = Dims {
        m: 1,
        n: 100_003,
        k: 1,
    };
    let cases = [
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
    ];
    for dev in devices {
        for (i, (op, d)) in cases.iter().copied().enumerate() {
            let inputs: Vec<Vec<f32>> = reference::input_lens(&op, d)
                .into_iter()
                .enumerate()
                .map(|(j, len)| reference::test_data(len, (i * 7 + j) as u64))
                .collect();
            let ins: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
            let mut want = vec![0.0; reference::output_len(&op, d)];
            reference::execute(&op, d, &ins, &mut want).unwrap();
            let mut hs = Vec::new();
            for v in &inputs {
                let h = dev.alloc(v.len() as u64 * 4).unwrap();
                dev.write(h, 0, f32_bytes(v)).unwrap();
                hs.push(h);
            }
            let out = dev.alloc(want.len() as u64 * 4).unwrap();
            let t = dev
                .submit(Submission {
                    generation: Generation::ZERO,
                    launches: vec![Launch {
                        op,
                        dims: d,
                        inputs: hs.clone(),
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
                "{}: {:?}",
                op.kind().name(),
                reference::first_mismatch(&got, &want, rtol, atol)
            );
            for h in hs.into_iter().chain([out]) {
                dev.free(h).unwrap();
            }
        }
    }
}
