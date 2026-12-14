//! Portable kernel source for the Vulkan backend: WGSL compiled to
//! Vulkan-flavoured SPIR-V (Capability Shader, GLCompute) with naga
//! (feature `spirv`). Entry points are named `cst_<op>` (see
//! [`crate::OpKind::kernel_name`]); bindings follow the uniform kernel ABI
//! in [`crate::op::KernelParams`]: `@group(0)` binding 0 = in0, 1 = in1,
//! 2 = out (storage buffers), 3 = params (uniform).
//!
//! Level Zero does NOT use this: it needs OpenCL-kernel SPIR-V (Capability
//! Kernel, Physical64), generated in `constellation-level-zero::kernels`.
//! Metal (MSL), CUDA (.cu via NVRTC), HIP (via hiprtc) and D3D12 (HLSL) keep
//! their own sources inside their backend crates.

/// WGSL source of the full op set.
pub const WGSL_SOURCE: &str = include_str!("../shaders/ops.wgsl");

/// Compile one entry point of [`WGSL_SOURCE`] to SPIR-V words.
#[cfg(feature = "spirv")]
pub fn wgsl_to_spirv(entry_point: &str) -> crate::Result<Vec<u32>> {
    use crate::{BackendKind, Error};
    use naga::back::spv;
    use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
    use std::sync::OnceLock;

    // Parse + validate the whole WGSL module once per process; each entry
    // point is then emitted on its own (PipelineOptions) so a pipeline only
    // carries the code it runs.
    static MODULE: OnceLock<std::result::Result<(naga::Module, ModuleInfo), String>> =
        OnceLock::new();
    let compile_err = |message: String| Error::KernelCompile {
        backend: BackendKind::Vulkan,
        message,
    };
    let (module, info) = MODULE
        .get_or_init(|| {
            let module = naga::front::wgsl::parse_str(WGSL_SOURCE)
                .map_err(|e| format!("wgsl parse: {}", e.emit_to_string(WGSL_SOURCE)))?;
            let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .map_err(|e| format!("naga validation: {e:?}"))?;
            Ok((module, info))
        })
        .as_ref()
        .map_err(|e| compile_err(e.clone()))?;
    if !module.entry_points.iter().any(|ep| ep.name == entry_point) {
        return Err(compile_err(format!(
            "entry point `{entry_point}` not found in ops.wgsl"
        )));
    }
    let options = spv::Options {
        // SPIR-V 1.0: valid on every Vulkan version (1.0 devices and
        // instances included; SPIR-V 1.3 would need Vulkan 1.1, and the
        // Vulkan backend still enumerates 1.0 devices). The kernels use
        // nothing newer; naga lowers storage buffers to Uniform+BufferBlock
        // for versions below 1.3.
        lang_version: (1, 0),
        flags: spv::WriterFlags::empty(),
        // No binding map: with this flag naga emits the WGSL
        // @group/@binding numbers verbatim as DescriptorSet/Binding.
        fake_missing_bindings: true,
        ..spv::Options::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry_point.to_string(),
    };
    spv::write_vec(module, info, &options, Some(&pipeline))
        .map_err(|e| compile_err(format!("spv-out `{entry_point}`: {e}")))
}
