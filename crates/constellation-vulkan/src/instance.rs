//! Vulkan loader + instance creation and physical-device description.
//!
//! The loader is opened at runtime with `ash::Entry::load` (feature
//! `loaded`), so the crate links nothing Vulkan-specific: a machine without
//! `libvulkan` (or MoltenVK) gets `Error::Unavailable`, never a panic.

use ash::vk;
use constellation_core::{BackendKind, DeviceInfo, DeviceKind, Error, Result};
use std::ffi::{CStr, c_char};

/// Owns the `VkInstance`; shared (via `Arc`) by every device created from it
/// so that the instance is destroyed only after the last device.
pub struct InstanceHolder {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    /// Instance API version actually requested.
    pub api_version: u32,
}

impl Drop for InstanceHolder {
    fn drop(&mut self) {
        // SAFETY: every child object (VkDevice) holds an Arc to this holder
        // and is destroyed before the last Arc is released.
        unsafe { self.instance.destroy_instance(None) };
    }
}

fn unavailable(reason: impl Into<String>) -> Error {
    Error::unavailable(BackendKind::Vulkan, reason)
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
}

/// Open the loader and create an instance (Vulkan 1.1+ when available).
pub fn create_instance() -> Result<InstanceHolder> {
    // SAFETY: loading the system Vulkan loader; failure is reported, the
    // library's init routines are trusted as for any Vulkan application.
    let entry = unsafe { ash::Entry::load() }
        .map_err(|e| unavailable(format!("Vulkan loader not found: {e}")))?;
    // SAFETY: valid entry; returns None for a 1.0 loader.
    let loader_version = unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .unwrap_or(vk::API_VERSION_1_0);
    let api_version = if loader_version >= vk::API_VERSION_1_1 {
        vk::API_VERSION_1_1
    } else {
        vk::API_VERSION_1_0
    };
    // SAFETY: valid entry, no layer name.
    let exts = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| unavailable(format!("vkEnumerateInstanceExtensionProperties: {e}")))?;
    let mut ext_names: Vec<*const c_char> = Vec::new();
    let mut flags = vk::InstanceCreateFlags::empty();
    // Portability drivers (MoltenVK) are only enumerated when asked for.
    if has_ext(&exts, ash::khr::portability_enumeration::NAME) {
        ext_names.push(ash::khr::portability_enumeration::NAME.as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }
    if api_version < vk::API_VERSION_1_1
        && has_ext(&exts, ash::khr::get_physical_device_properties2::NAME)
    {
        ext_names.push(ash::khr::get_physical_device_properties2::NAME.as_ptr());
    }
    let app = vk::ApplicationInfo::default()
        .application_name(c"constellation")
        .engine_name(c"constellation")
        .api_version(api_version);
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&ext_names)
        .flags(flags);
    // SAFETY: create info and the extension-name pointers outlive the call.
    let instance = unsafe { entry.create_instance(&info, None) }
        .map_err(|e| unavailable(format!("vkCreateInstance: {e}")))?;
    Ok(InstanceHolder {
        entry,
        instance,
        api_version,
    })
}

/// What the backend needs to know about one physical device.
pub struct PhysicalDesc {
    pub physical: vk::PhysicalDevice,
    pub queue_family: u32,
    pub timestamp_bits: u32,
    pub portability_subset: bool,
    pub props: vk::PhysicalDeviceProperties,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub info: DeviceInfo,
}

fn vendor_name(id: u32) -> &'static str {
    match id {
        0x10de => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106b => "Apple",
        0x13b5 => "ARM",
        0x5143 => "Qualcomm",
        0x10005 => "Mesa",
        _ => "unknown",
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `luid:<high><low>`, the format the D3D12 backend uses. Vulkan reports
/// the bytes of a Windows `LUID { LowPart: u32, HighPart: i32 }`.
fn luid_physical_id(l: &[u8; 8]) -> String {
    let low = u32::from_ne_bytes([l[0], l[1], l[2], l[3]]);
    let high = u32::from_ne_bytes([l[4], l[5], l[6], l[7]]);
    format!("luid:{high:08x}{low:08x}")
}

fn uuid_string(u: &[u8; 16]) -> String {
    let h = hex(u);
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

/// Pick the first queue family with compute support (prefer a dedicated
/// compute family without graphics).
fn compute_family(families: &[vk::QueueFamilyProperties]) -> Option<(u32, u32)> {
    let pick = |dedicated: bool| {
        families.iter().enumerate().find(|(_, f)| {
            f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && (!dedicated || !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        })
    };
    pick(true)
        .or_else(|| pick(false))
        .map(|(i, f)| (i as u32, f.timestamp_valid_bits))
}

/// Largest `@workgroup_size` in `ops.wgsl`, in total and along x.
const WORKGROUP_INVOCATIONS: u32 = 256;

/// Enumerate compute-capable physical devices with their `DeviceInfo`.
pub fn enumerate(holder: &InstanceHolder) -> Result<Vec<PhysicalDesc>> {
    let inst = &holder.instance;
    // SAFETY: valid instance.
    let physicals = unsafe { inst.enumerate_physical_devices() }
        .map_err(|e| unavailable(format!("vkEnumeratePhysicalDevices: {e}")))?;
    let mut out = Vec::new();
    for (ordinal, &pd) in physicals.iter().enumerate() {
        // SAFETY: `pd` came from this instance.
        let (props, families, mem, exts) = unsafe {
            (
                inst.get_physical_device_properties(pd),
                inst.get_physical_device_queue_family_properties(pd),
                inst.get_physical_device_memory_properties(pd),
                inst.enumerate_device_extension_properties(pd)
                    .unwrap_or_default(),
            )
        };
        let Some((queue_family, timestamp_bits)) = compute_family(&families) else {
            continue;
        };
        // Vulkan only guarantees 128; the pipelines would be invalid.
        if props.limits.max_compute_work_group_invocations < WORKGROUP_INVOCATIONS
            || props.limits.max_compute_work_group_size[0] < WORKGROUP_INVOCATIONS
        {
            continue;
        }
        let name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Vulkan device".into());
        let kind = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::DiscreteGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::IntegratedGpu,
            vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
            _ => DeviceKind::Virtual,
        };
        let mut info = DeviceInfo::new(
            BackendKind::Vulkan,
            kind,
            name,
            vendor_name(props.vendor_id),
            ordinal as u32,
        );
        info.driver = Some(format!(
            "Vulkan {}.{}.{} (driver 0x{:x})",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
            props.driver_version
        ));
        let heaps = &mem.memory_heaps[..mem.memory_heap_count as usize];
        info.memory_bytes = heaps
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        info.unified_memory = kind == DeviceKind::IntegratedGpu || kind == DeviceKind::Cpu;
        info.caps.max_buffer_bytes = storage_alloc_limit(props.limits.max_storage_buffer_range);
        info.caps.device_timestamps = timestamp_bits > 0 && props.limits.timestamp_period > 0.0;
        info.caps.async_submit = true;
        identify(holder, pd, &props, &exts, &mut info);
        out.push(PhysicalDesc {
            physical: pd,
            queue_family,
            timestamp_bits,
            portability_subset: has_ext(&exts, c"VK_KHR_portability_subset"),
            props,
            mem,
            info,
        });
    }
    Ok(out)
}

/// Fill `uuid` and `physical_id` (PCI address > LUID > device UUID) so the
/// registry can de-duplicate this GPU against CUDA/HIP/D3D12 aliases.
fn identify(
    holder: &InstanceHolder,
    pd: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    exts: &[vk::ExtensionProperties],
    info: &mut DeviceInfo,
) {
    if holder.api_version < vk::API_VERSION_1_1 || props.api_version < vk::API_VERSION_1_1 {
        return;
    }
    let want_pci = has_ext(exts, ash::ext::pci_bus_info::NAME);
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
    if want_pci {
        props2 = props2.push_next(&mut pci);
    }
    // SAFETY: 1.1 instance and device; the pNext chain lives on this stack
    // frame for the duration of the call.
    unsafe {
        holder
            .instance
            .get_physical_device_properties2(pd, &mut props2)
    };
    let uuid = uuid_string(&id_props.device_uuid);
    info.uuid = Some(uuid.clone());
    info.physical_id = Some(if want_pci {
        format!(
            "pci:{:04x}:{:02x}:{:02x}.{:x}",
            pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function
        )
    } else if id_props.device_luid_valid == vk::TRUE {
        luid_physical_id(&id_props.device_luid)
    } else {
        format!("uuid:{uuid}")
    });
}

/// Largest allocation whose 16-byte-rounded buffer size (see
/// `create_buffer`) still fits `maxStorageBufferRange`, so binding the
/// whole buffer as a storage descriptor never exceeds the limit
/// (VUID-VkWriteDescriptorSet-descriptorType-00333).
pub(crate) fn storage_alloc_limit(max_storage_buffer_range: u32) -> u64 {
    u64::from(max_storage_buffer_range) & !15
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_limit_survives_round_up() {
        for range in [u32::MAX, 1 << 27, 134_217_727, 16, 17] {
            let lim = storage_alloc_limit(range);
            assert!(lim.max(16).next_multiple_of(16) <= u64::from(range).max(16));
        }
        assert_eq!(storage_alloc_limit(u32::MAX), 4_294_967_280);
    }

    #[test]
    fn luid_matches_the_d3d12_format() {
        // LowPart 0x0000d3b5, HighPart 1 -> dispatch::luid_physical_id(1, 0xd3b5).
        let mut l = [0u8; 8];
        l[..4].copy_from_slice(&0xd3b5u32.to_ne_bytes());
        l[4..].copy_from_slice(&1i32.to_ne_bytes());
        assert_eq!(luid_physical_id(&l), "luid:000000010000d3b5");
    }

    #[test]
    fn uuid_formatting() {
        let u: [u8; 16] = core::array::from_fn(|i| i as u8 * 17);
        assert_eq!(uuid_string(&u), "00112233-4455-6677-8899-aabbccddeeff");
        assert_eq!(vendor_name(0x10de), "NVIDIA");
    }

    #[test]
    fn compute_family_prefers_dedicated() {
        let gfx = vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            queue_count: 1,
            timestamp_valid_bits: 64,
            ..Default::default()
        };
        let comp = vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::COMPUTE,
            queue_count: 1,
            timestamp_valid_bits: 36,
            ..Default::default()
        };
        assert_eq!(compute_family(&[gfx, comp]), Some((1, 36)));
        assert_eq!(compute_family(&[gfx]), Some((0, 64)));
        assert_eq!(compute_family(&[]), None);
    }
}
