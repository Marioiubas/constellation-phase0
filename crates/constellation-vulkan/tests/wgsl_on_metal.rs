//! Executes the portable WGSL kernels (`constellation-core/shaders/ops.wgsl`,
//! the exact source the Vulkan backend compiles to SPIR-V) on the Apple GPU
//! of the development Mac, by translating them with naga's MSL backend and
//! dispatching them through Metal with the Vulkan backend's own dispatch
//! geometry (`constellation_vulkan::dispatch::group_counts`).
//!
//! What this validates on real hardware: the kernel SEMANTICS (indexing,
//! 2-D grid folding, matmul tiling, single-group tree reduction, softmax
//! passes, uniform layout) against the reference oracle. What it does NOT
//! validate: the Vulkan API path (ash, descriptor sets, SPIR-V consumption
//! by a Vulkan driver) - that remains "implemented, not hardware-validated".
#![cfg(all(target_os = "macos", feature = "metal-check"))]

use constellation_core::{Dims, Op, OpKind, reference, shaders};
use constellation_vulkan::dispatch;
use naga::back::msl;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLMathMode,
    MTLResourceOptions, MTLSize,
};

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

fn module() -> (naga::Module, naga::valid::ModuleInfo) {
    let m = naga::front::wgsl::parse_str(shaders::WGSL_SOURCE).expect("wgsl parse");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&m)
    .expect("wgsl validate");
    (m, info)
}

/// One translated entry point: MSL source, MSL function name, workgroup
/// size, and the byte length of every `threadgroup` kernel argument in the
/// order naga emits them (used globals in handle order). naga emits WGSL
/// `var<workgroup>` as unattributed threadgroup arguments, so the host must
/// size each with `setThreadgroupMemoryLength:atIndex:` (as wgpu does);
/// without it the arrays have length 0 and tiled/reduction kernels read 0.
struct MslEntry {
    src: String,
    name: String,
    wg: [u32; 3],
    threadgroup_bytes: Vec<usize>,
}

/// MSL for one entry point with slots 0..=3 = in0, in1, out, params and
/// slot 4 = naga's runtime-array sizes buffer.
fn msl_for(m: &naga::Module, info: &naga::valid::ModuleInfo, entry: &str) -> MslEntry {
    let mut resources = msl::BindingMap::default();
    for b in 0..4u32 {
        resources.insert(
            naga::ResourceBinding {
                group: 0,
                binding: b,
            },
            msl::BindTarget {
                buffer: Some(b as u8),
                mutable: b == 2,
                ..Default::default()
            },
        );
    }
    let mut options = msl::Options {
        lang_version: (2, 4),
        fake_missing_bindings: false,
        ..Default::default()
    };
    options.per_entry_point_map.insert(
        entry.to_string(),
        msl::EntryPointResources {
            resources,
            immediates_buffer: None,
            sizes_buffer: Some(4),
        },
    );
    let pipeline = msl::PipelineOptions {
        entry_point: Some((naga::ShaderStage::Compute, entry.to_string())),
        ..Default::default()
    };
    let (src, tinfo) = msl::write_string(m, info, &options, &pipeline).expect("msl-out");
    let name = tinfo.entry_point_names[0]
        .clone()
        .expect("entry point name");
    let ep_index = m.entry_points.iter().position(|e| e.name == entry).unwrap();
    let ep_info = info.get_entry_point(ep_index);
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(m.to_ctx()).expect("layout");
    let threadgroup_bytes = m
        .global_variables
        .iter()
        .filter(|(h, g)| g.space == naga::AddressSpace::WorkGroup && !ep_info[*h].is_empty())
        .map(|(_, g)| (layouter[g.ty].size as usize).next_multiple_of(16))
        .collect();
    MslEntry {
        src,
        name,
        wg: m.entry_points[ep_index].workgroup_size,
        threadgroup_bytes,
    }
}

struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Gpu {
    fn buffer_with(&self, bytes: &[u8]) -> Buf {
        let len = bytes.len().max(16);
        let b = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .expect("newBuffer");
        // SAFETY: shared-storage buffer of at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                b.contents().as_ptr().cast(),
                bytes.len(),
            );
        }
        b
    }

    fn run(&self, op: Op, d: Dims, inputs: &[Vec<f32>], out_len: usize) -> Vec<f32> {
        let (m, info) = module();
        let MslEntry {
            src,
            name,
            wg,
            threadgroup_bytes,
        } = msl_for(&m, &info, op.kind().kernel_name());
        if std::env::var_os("CST_DUMP_MSL").is_some() {
            eprintln!("{src}");
        }
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        let lib = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
            .unwrap_or_else(|e| panic!("{name}: MSL compile: {}\n{src}", e.localizedDescription()));
        let func = lib
            .newFunctionWithName(&NSString::from_str(&name))
            .expect("function");
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .expect("pipeline");

        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let out = self.buffer_with(&vec![0u8; out_len * 4]);
        let ins: Vec<Buf> = inputs.iter().map(|v| self.buffer_with(&bytes(v))).collect();
        let in0 = ins.first().unwrap_or(&out);
        let in1 = ins.get(1).unwrap_or(&out);
        let params = self.buffer_with(op.params(d).as_bytes());
        let sizes: Vec<u8> = [in0.length(), in1.length(), out.length()]
            .iter()
            .flat_map(|&l| (l as u32).to_le_bytes())
            .collect();
        let sizes = self.buffer_with(&sizes);

        let groups = dispatch::group_counts(&op, d, [65535, 65535, 65535]).unwrap();
        let cb = self.queue.commandBuffer().expect("command buffer");
        let enc = cb.computeCommandEncoder().expect("encoder");
        enc.setComputePipelineState(&pso);
        // SAFETY: live buffers bound at the slots the MSL was generated for.
        unsafe {
            for (slot, b) in [in0, in1, &out, &params, &sizes].into_iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, slot);
            }
            for (index, &len) in threadgroup_bytes.iter().enumerate() {
                enc.setThreadgroupMemoryLength_atIndex(len, index);
            }
        }
        let size = |v: [u32; 3]| MTLSize {
            width: v[0] as usize,
            height: v[1] as usize,
            depth: v[2] as usize,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(wg));
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert!(cb.error().is_none(), "{name}: command buffer error");
        let mut got = vec![0f32; out_len];
        // SAFETY: the GPU finished; buffer holds out_len floats.
        unsafe {
            std::ptr::copy_nonoverlapping(
                out.contents().as_ptr().cast::<f32>(),
                got.as_mut_ptr(),
                out_len,
            );
        }
        got
    }
}

#[test]
fn wgsl_kernels_match_reference_on_apple_gpu() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        panic!("no Metal device on this Mac");
    };
    let queue = device.newCommandQueue().expect("queue");
    let gpu = Gpu { device, queue };
    let ew = Dims {
        m: 1,
        n: 100_003,
        k: 1,
    };
    // n > 65535 * 256 exercises the 2-D grid fold of the elementwise path.
    let folded = Dims {
        m: 1,
        n: 65535 * 256 + 4099,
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
        (Op::Relu, folded),
        (
            Op::Matmul,
            Dims {
                m: 67,
                n: 45,
                k: 520,
            },
        ),
        (Op::Matmul, Dims { m: 1, n: 1, k: 1 }),
        (
            Op::ReduceSum,
            Dims {
                m: 1,
                n: 1 << 20,
                k: 1,
            },
        ),
        (Op::ReduceSum, Dims { m: 1, n: 3, k: 1 }),
        (
            Op::SoftmaxRows,
            Dims {
                m: 37,
                n: 1000,
                k: 1,
            },
        ),
        (Op::SoftmaxRows, Dims { m: 5, n: 1, k: 1 }),
    ];
    let mut covered = std::collections::BTreeSet::new();
    for (i, (op, d)) in cases.into_iter().enumerate() {
        let inputs: Vec<Vec<f32>> = reference::input_lens(&op, d)
            .into_iter()
            .enumerate()
            .map(|(j, len)| reference::test_data(len, (i * 7 + j) as u64))
            .collect();
        let ins: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
        let mut want = vec![0.0; reference::output_len(&op, d)];
        reference::execute(&op, d, &ins, &mut want).unwrap();
        let got = gpu.run(op, d, &inputs, want.len());
        let (rtol, atol) =
            reference::tolerance_for(&op, d, &ins, reference::Accumulation::Strided256);
        assert!(
            reference::allclose(&got, &want, rtol, atol),
            "{} {d:?}: first mismatch {:?} (rtol {rtol}, atol {atol})",
            op.kind().name(),
            reference::first_mismatch(&got, &want, rtol, atol)
        );
        covered.insert(op.kind());
    }
    assert_eq!(covered.len(), OpKind::ALL.len(), "every op exercised");
}

/// Edge case of the reference contract: a row of all -FLT_MAX has max
/// -FLT_MAX and softmax 1/n (a finite max seed one ulp above -FLT_MAX would
/// produce NaN).
#[test]
fn wgsl_softmax_all_min_row_matches_reference() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        panic!("no Metal device on this Mac");
    };
    let queue = device.newCommandQueue().expect("queue");
    let gpu = Gpu { device, queue };
    let d = Dims { m: 2, n: 300, k: 1 };
    let mut x = vec![f32::MIN; 300];
    x.extend(reference::test_data(300, 5));
    let mut want = vec![0.0; 600];
    reference::execute(&Op::SoftmaxRows, d, &[&x], &mut want).unwrap();
    let got = gpu.run(Op::SoftmaxRows, d, &[x.clone()], want.len());
    assert!(got.iter().all(|v| v.is_finite()), "NaN/inf in output");
    let (rtol, atol) = reference::tolerance_for(
        &Op::SoftmaxRows,
        d,
        &[&x],
        reference::Accumulation::Strided256,
    );
    assert!(
        reference::allclose(&got, &want, rtol, atol),
        "{:?}",
        reference::first_mismatch(&got, &want, rtol, atol)
    );
}
