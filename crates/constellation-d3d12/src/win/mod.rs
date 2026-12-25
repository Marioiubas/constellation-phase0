//! Windows-only implementation: adapter enumeration and device creation.

mod copy;
mod device;
mod pipeline;
mod util;

use crate::dispatch;
use constellation_core::{
    BackendKind, Device, DeviceCaps, DeviceInfo, DeviceKind, Error, OpSet, Result,
};
use std::sync::Arc;
use windows::Wdk::Graphics::Direct3D::{
    D3DKMT_ADAPTERADDRESS, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID,
    D3DKMT_QUERYADAPTERINFO, D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
    KMTQAITYPE_ADAPTERADDRESS,
};
use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_12_0,
    D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_2,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_FEATURE_DATA_FEATURE_LEVELS,
    D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12_FEATURE_FEATURE_LEVELS,
    D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, D3D12CreateDevice, D3D12GetDebugInterface,
    ID3D12Debug, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ERROR_NOT_FOUND, IDXGIAdapter1, IDXGIDevice,
    IDXGIFactory1,
};
use windows::core::Interface;

fn unavailable(reason: impl Into<String>) -> Error {
    Error::unavailable(BackendKind::D3d12, reason)
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Enumerate DXGI adapters and create one device per usable adapter.
pub(crate) fn probe() -> Result<Vec<Arc<dyn Device>>> {
    if env_flag("CST_D3D12_DEBUG") {
        let mut dbg: Option<ID3D12Debug> = None;
        // SAFETY: plain COM factory call; failure just means no debug layer.
        if unsafe { D3D12GetDebugInterface(&mut dbg) }.is_ok()
            && let Some(d) = dbg
        {
            // SAFETY: must precede device creation, which it does.
            unsafe { d.EnableDebugLayer() };
        }
    }
    let allow_warp = env_flag("CST_D3D12_WARP");
    // SAFETY: COM factory creation has no preconditions.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }
        .map_err(|e| unavailable(format!("CreateDXGIFactory1 failed: {e}")))?;
    let mut devices: Vec<Arc<dyn Device>> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();
    for index in 0u32.. {
        // SAFETY: index enumeration; DXGI_ERROR_NOT_FOUND terminates.
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => {
                skipped.push(format!("adapter {index}: {e}"));
                break;
            }
        };
        // SAFETY: adapter is a valid interface.
        let desc = match unsafe { adapter.GetDesc1() } {
            Ok(d) => d,
            Err(e) => {
                skipped.push(format!("adapter {index}: GetDesc1: {e}"));
                continue;
            }
        };
        let software = dispatch::is_software_adapter(desc.Flags, desc.VendorId, desc.DeviceId);
        if software && !allow_warp {
            skipped.push(format!("{}: software adapter", adapter_name(&desc)));
            continue;
        }
        let ordinal = devices.len() as u32;
        match open_adapter(&adapter, &desc, ordinal, software) {
            Ok(dev) => devices.push(dev),
            Err(e) => skipped.push(format!("{}: {e}", adapter_name(&desc))),
        }
    }
    if devices.is_empty() {
        let why = if skipped.is_empty() {
            "no DXGI adapters".to_string()
        } else {
            skipped.join("; ")
        };
        return Err(unavailable(format!("no usable D3D12 adapter ({why})")));
    }
    Ok(devices)
}

fn adapter_name(desc: &DXGI_ADAPTER_DESC1) -> String {
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    String::from_utf16_lossy(&desc.Description[..end])
}

fn open_adapter(
    adapter: &IDXGIAdapter1,
    desc: &DXGI_ADAPTER_DESC1,
    ordinal: u32,
    software: bool,
) -> Result<Arc<dyn Device>> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: adapter is valid; out-param is a properly typed Option.
    unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }
        .map_err(|e| unavailable(format!("D3D12CreateDevice: {e}")))?;
    let device = device.ok_or_else(|| unavailable("D3D12CreateDevice returned null"))?;
    let info = describe(adapter, desc, &device, ordinal, software);
    let dev = device::D3d12Device::create(device, info)?;
    Ok(Arc::new(dev))
}

fn describe(
    adapter: &IDXGIAdapter1,
    desc: &DXGI_ADAPTER_DESC1,
    device: &ID3D12Device,
    ordinal: u32,
    software: bool,
) -> DeviceInfo {
    let uma = query_uma(device);
    let kind = if software {
        DeviceKind::Cpu
    } else if uma {
        DeviceKind::IntegratedGpu
    } else {
        DeviceKind::DiscreteGpu
    };
    let mut info = DeviceInfo::new(
        BackendKind::D3d12,
        kind,
        adapter_name(desc),
        dispatch::vendor_name(desc.VendorId),
        ordinal,
    );
    let luid = dispatch::luid_physical_id(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);
    info.uuid = Some(luid.clone());
    // A software adapter has no PCI address, whatever the kernel reports.
    let pci = if software {
        None
    } else {
        pci_address(desc.AdapterLuid)
    };
    info.physical_id = Some(
        pci.map(|(b, d, f)| dispatch::pci_physical_id(b, d, f))
            .unwrap_or(luid),
    );
    // SAFETY: GUID pointer is a static IID.
    info.driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .ok()
        .map(dispatch::driver_version);
    info.compute_capability = Some(dispatch::feature_level_name(max_feature_level(device).0));
    info.memory_bytes = dispatch::adapter_memory_bytes(
        desc.DedicatedVideoMemory as u64,
        desc.SharedSystemMemory as u64,
        uma,
    );
    info.unified_memory = uma;
    let mut caps = DeviceCaps::default();
    caps.ops = OpSet::all();
    caps.async_submit = true;
    caps.device_timestamps = false; // set by D3d12Device::create
    let va_cap = max_resource_bytes(device);
    // Structured-buffer indices are uint: at most u32::MAX f32 elements.
    let index_cap = 4 * u32::MAX as u64;
    let mem_cap = if info.memory_bytes > 0 {
        info.memory_bytes
    } else {
        u64::MAX
    };
    caps.max_buffer_bytes = va_cap.min(index_cap).min(mem_cap);
    info.caps = caps;
    info
}

fn query_uma(device: &ID3D12Device) -> bool {
    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: the struct matches the feature id and size passed.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&mut arch as *mut D3D12_FEATURE_DATA_ARCHITECTURE).cast(),
            std::mem::size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
        )
    };
    ok.is_ok() && arch.UMA.as_bool()
}

fn max_feature_level(device: &ID3D12Device) -> D3D_FEATURE_LEVEL {
    let levels = [
        D3D_FEATURE_LEVEL_12_2,
        D3D_FEATURE_LEVEL_12_1,
        D3D_FEATURE_LEVEL_12_0,
        D3D_FEATURE_LEVEL_11_1,
        D3D_FEATURE_LEVEL_11_0,
    ];
    let mut data = D3D12_FEATURE_DATA_FEATURE_LEVELS {
        NumFeatureLevels: levels.len() as u32,
        pFeatureLevelsRequested: levels.as_ptr(),
        MaxSupportedFeatureLevel: D3D_FEATURE_LEVEL_11_0,
    };
    // SAFETY: `levels` outlives the call; struct matches the feature id.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FEATURE_LEVELS,
            (&mut data as *mut D3D12_FEATURE_DATA_FEATURE_LEVELS).cast(),
            std::mem::size_of::<D3D12_FEATURE_DATA_FEATURE_LEVELS>() as u32,
        )
    };
    if ok.is_ok() {
        data.MaxSupportedFeatureLevel
    } else {
        D3D_FEATURE_LEVEL_11_0
    }
}

fn max_resource_bytes(device: &ID3D12Device) -> u64 {
    let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
    // SAFETY: struct matches the feature id and size passed.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT,
            (&mut va as *mut D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT).cast(),
            std::mem::size_of::<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT>() as u32,
        )
    };
    let bits = if ok.is_ok() {
        va.MaxGPUVirtualAddressBitsPerResource
    } else {
        31
    };
    if bits >= 63 {
        u64::MAX
    } else {
        1u64 << bits.max(31)
    }
}

/// PCI bus/device/function of the adapter via D3DKMT (gdi32). `None` when
/// the kernel thunk refuses (e.g. remote sessions) or returns something that
/// is not a PCI address.
fn pci_address(luid: LUID) -> Option<(u32, u32, u32)> {
    let mut open = D3DKMT_OPENADAPTERFROMLUID {
        AdapterLuid: luid,
        hAdapter: 0,
    };
    // SAFETY: `open` is a valid in/out struct.
    if unsafe { D3DKMTOpenAdapterFromLuid(&mut open) }.is_err() {
        return None;
    }
    let mut addr = D3DKMT_ADAPTERADDRESS::default();
    let mut query = D3DKMT_QUERYADAPTERINFO {
        hAdapter: open.hAdapter,
        Type: KMTQAITYPE_ADAPTERADDRESS,
        pPrivateDriverData: (&mut addr as *mut D3DKMT_ADAPTERADDRESS).cast(),
        PrivateDriverDataSize: std::mem::size_of::<D3DKMT_ADAPTERADDRESS>() as u32,
    };
    // SAFETY: the private data pointer/size describe `addr`, alive here.
    let ok = unsafe { D3DKMTQueryAdapterInfo(&mut query) }.is_ok();
    let close = D3DKMT_CLOSEADAPTER {
        hAdapter: open.hAdapter,
    };
    // SAFETY: closes the handle opened above.
    let _ = unsafe { D3DKMTCloseAdapter(&close) };
    if !ok {
        return None;
    }
    dispatch::checked_pci_address(addr.BusNumber, addr.DeviceNumber, addr.FunctionNumber)
}
