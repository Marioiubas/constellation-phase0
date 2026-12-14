//! Root signature and per-op compute pipelines (HLSL compiled at runtime).

use crate::hlsl::{HLSL_SOURCE, HLSL_SOURCE_NAME, HLSL_TARGET};
use constellation_core::{BackendKind, Error, OpKind, Result};
use std::ffi::CString;
use std::mem::ManuallyDrop;
use windows::Win32::Graphics::Direct3D::Fxc::{
    D3DCOMPILE_IEEE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_CONSTANTS,
    D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_UAV,
    D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE,
    D3D12_SHADER_VISIBILITY_ALL, D3D12SerializeRootSignature, ID3D12Device, ID3D12PipelineState,
    ID3D12RootSignature,
};
use windows::core::PCSTR;

/// Root parameter indices (see the table in `hlsl.rs`).
pub(crate) const ROOT_IN0: u32 = 0;
pub(crate) const ROOT_IN1: u32 = 1;
pub(crate) const ROOT_OUT: u32 = 2;
pub(crate) const ROOT_PARAMS: u32 = 3;
pub(crate) const ROOT_DISPATCH: u32 = 4;

/// Number of 32-bit values in `KernelParams` (32 bytes).
pub(crate) const PARAMS_DWORDS: u32 = 8;
/// Number of 32-bit values in the dispatch-info block.
pub(crate) const DISPATCH_DWORDS: u32 = 4;

fn compile_err(message: impl Into<String>) -> Error {
    Error::KernelCompile {
        backend: BackendKind::D3d12,
        message: message.into(),
    }
}

/// Bytes of a blob (copied; blobs are small).
fn blob_bytes(blob: &ID3DBlob) -> Vec<u8> {
    // SAFETY: pointer/size come from the same live blob.
    unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    }
}

fn blob_text(blob: &Option<ID3DBlob>) -> String {
    blob.as_ref()
        .map(|b| String::from_utf8_lossy(&blob_bytes(b)).trim().to_string())
        .unwrap_or_default()
}

/// Serialize and create the single root signature shared by every op.
pub(crate) fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let uav = |reg: u32| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: reg,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let consts = |reg: u32, n: u32| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: reg,
                RegisterSpace: 0,
                Num32BitValues: n,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        uav(0),
        uav(1),
        uav(2),
        consts(3, PARAMS_DWORDS),
        consts(4, DISPATCH_DWORDS),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: desc and params outlive the call; out-params are valid.
    unsafe {
        D3D12SerializeRootSignature(
            &desc,
            D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            Some(&mut errors),
        )
    }
    .map_err(|e| compile_err(format!("root signature: {e} {}", blob_text(&errors))))?;
    let blob = blob.ok_or_else(|| compile_err("root signature: empty blob"))?;
    let bytes = blob_bytes(&blob);
    // SAFETY: bytes are a serialized root signature.
    unsafe { device.CreateRootSignature(0, &bytes) }
        .map_err(|e| compile_err(format!("CreateRootSignature: {e}")))
}

/// Compile one entry point of [`HLSL_SOURCE`] to DXBC.
pub(crate) fn compile_entry(entry: &str) -> Result<Vec<u8>> {
    let entry_c = CString::new(entry).map_err(|e| compile_err(e.to_string()))?;
    let target_c = CString::new(HLSL_TARGET).map_err(|e| compile_err(e.to_string()))?;
    let name_c = CString::new(HLSL_SOURCE_NAME).map_err(|e| compile_err(e.to_string()))?;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: source pointer/len describe a live &'static str; C strings
    // outlive the call; no include handler or macros.
    let r = unsafe {
        D3DCompile(
            HLSL_SOURCE.as_ptr().cast(),
            HLSL_SOURCE.len(),
            PCSTR(name_c.as_ptr().cast()),
            None,
            None,
            PCSTR(entry_c.as_ptr().cast()),
            PCSTR(target_c.as_ptr().cast()),
            D3DCOMPILE_IEEE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = r {
        return Err(compile_err(format!("{entry}: {e}: {}", blob_text(&errors))));
    }
    let code = code.ok_or_else(|| compile_err(format!("{entry}: empty bytecode")))?;
    Ok(blob_bytes(&code))
}

/// One compute PSO per op, indexed by `OpKind::code()`.
pub(crate) fn pipelines(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
) -> Result<Vec<ID3D12PipelineState>> {
    let mut out = Vec::with_capacity(OpKind::ALL.len());
    for kind in OpKind::ALL {
        let dxbc = compile_entry(kind.kernel_name())?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxbc.as_ptr().cast(),
                BytecodeLength: dxbc.len(),
            },
            ..Default::default()
        };
        // SAFETY: desc points at live bytecode and a live root signature.
        let pso = unsafe { device.CreateComputePipelineState(&desc) };
        // Release the extra root-signature reference held by the desc.
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        let pso: ID3D12PipelineState = pso.map_err(|e| {
            compile_err(format!("CreateComputePipelineState({}): {e}", kind.name()))
        })?;
        out.push(pso);
    }
    Ok(out)
}
