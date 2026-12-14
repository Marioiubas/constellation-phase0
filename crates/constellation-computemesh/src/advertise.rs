//! Topology -> ComputeMesh advertisement (`NodeInfo.tags`, `GpuInfo`) and
//! the reverse mapping of reserved GPU indices (`CMESH_GPUS`) to devices.
//!
//! Index space (mirrors `computemesh::gpu::detect`, which lists NVIDIA GPUs
//! in `nvidia-smi` order, else the Apple GPU, else hand-declared devices):
//!
//! 1. NVIDIA GPUs (CUDA backend, or vendor NVIDIA on another backend) first.
//!    When every one has a `pci:` physical id, index = rank in PCI bus order
//!    (= `nvidia-smi` order with `CUDA_DEVICE_ORDER=PCI_BUS_ID`); otherwise
//!    the CUDA ordinal (non-CUDA NVIDIA aliases after the CUDA ones).
//! 2. Every other GPU (Apple, AMD, Intel, ...) densely after them, in
//!    `DeviceId` order.
//! 3. Devices that share a physical id (one GPU seen through two backends)
//!    share one index; only the first is listed.
//! 4. CPU and virtual devices are never listed and are always allowed.

use crate::GpuInfo;
use constellation_core::{BackendKind, DeviceId, DeviceInfo, DeviceKind, Topology};
use std::collections::BTreeMap;

/// ComputeMesh limits (`NodeInfo` / `GpuInfo`, integration-spec 3.6).
pub const MAX_TAGS: usize = 64;
pub const MAX_TAG_BYTES: usize = 64;
pub const MAX_GPUS: usize = 64;
pub const MAX_NAME_BYTES: usize = 128;
pub const MAX_DETAIL_BYTES: usize = 64;

/// `GpuInfo.kind` values (same strings as `computemesh::gpu`).
pub const KIND_CUDA: &str = "cuda";
pub const KIND_METAL: &str = "metal";
pub const KIND_GENERIC: &str = "generic";

/// Is this a GPU in the ComputeMesh sense (listed in the inventory)?
pub fn is_gpu(info: &DeviceInfo) -> bool {
    matches!(
        info.kind,
        DeviceKind::IntegratedGpu | DeviceKind::DiscreteGpu
    )
}

/// NVIDIA hardware, whichever backend sees it.
pub fn is_nvidia(info: &DeviceInfo) -> bool {
    info.backend == BackendKind::Cuda || info.vendor.to_ascii_lowercase().contains("nvidia")
}

/// Apple Silicon GPU.
pub fn is_apple_gpu(info: &DeviceInfo) -> bool {
    is_gpu(info)
        && (info.backend == BackendKind::Metal
            || info.vendor.to_ascii_lowercase().contains("apple"))
}

/// `GpuInfo.kind` for a device.
pub fn gpu_kind(info: &DeviceInfo) -> &'static str {
    if is_nvidia(info) {
        KIND_CUDA
    } else if is_apple_gpu(info) {
        KIND_METAL
    } else {
        KIND_GENERIC
    }
}

/// One GPU's place in the ComputeMesh index space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexEntry {
    pub device: DeviceId,
    pub index: u32,
    /// False for an alias of an already-listed physical GPU.
    pub listed: bool,
}

/// The ComputeMesh GPU index space of `topology` (GPUs only, sorted by
/// index, aliases included with `listed = false`).
pub fn index_space(topology: &Topology) -> Vec<IndexEntry> {
    let gpus: Vec<(DeviceId, &DeviceInfo)> = topology
        .devices
        .iter()
        .filter(|d| is_gpu(&d.info))
        .map(|d| (d.id, &d.info))
        .collect();
    // Collapse aliases: the first device (by id) per physical id is canonical.
    let mut canonical: Vec<(DeviceId, &DeviceInfo)> = Vec::new();
    let mut alias_of: BTreeMap<DeviceId, DeviceId> = BTreeMap::new();
    for (id, info) in &gpus {
        let twin = info.physical_id.as_ref().and_then(|p| {
            canonical
                .iter()
                .find(|(_, c)| c.physical_id.as_ref() == Some(p))
                .map(|(cid, _)| *cid)
        });
        match twin {
            Some(c) => {
                alias_of.insert(*id, c);
            }
            None => canonical.push((*id, info)),
        }
    }
    let (mut nvidia, others): (Vec<_>, Vec<_>) =
        canonical.into_iter().partition(|(_, i)| is_nvidia(i));
    let all_pci = nvidia.iter().all(|(_, i)| {
        i.physical_id
            .as_deref()
            .is_some_and(|p| p.starts_with("pci:"))
    });
    if all_pci {
        nvidia.sort_by(|a, b| a.1.physical_id.cmp(&b.1.physical_id));
    } else {
        // CUDA devices by ordinal first, then non-CUDA NVIDIA aliases.
        nvidia.sort_by_key(|(id, i)| (i.backend != BackendKind::Cuda, i.ordinal, *id));
    }
    let mut index: BTreeMap<DeviceId, u32> = BTreeMap::new();
    for (n, (id, _)) in nvidia.iter().chain(others.iter()).enumerate() {
        index.insert(*id, n as u32);
    }
    let mut out: Vec<IndexEntry> = gpus
        .iter()
        .map(|(id, _)| match alias_of.get(id) {
            Some(c) => IndexEntry {
                device: *id,
                index: index[c],
                listed: false,
            },
            None => IndexEntry {
                device: *id,
                index: index[id],
                listed: true,
            },
        })
        .collect();
    out.sort_by_key(|e| (e.index, !e.listed, e.device));
    out
}

/// Truncate to at most `max` bytes on a char boundary.
pub fn clip(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn gpu_info(index: u32, info: &DeviceInfo) -> GpuInfo {
    let detail = |o: &Option<String>| o.as_deref().map(|s| clip(s, MAX_DETAIL_BYTES));
    GpuInfo {
        index,
        name: clip(&info.name, MAX_NAME_BYTES),
        // Unified memory is shared with the host: ComputeMesh reports 0.
        vram_mb: if info.unified_memory {
            0
        } else {
            info.memory_bytes / (1024 * 1024)
        },
        kind: gpu_kind(info).to_string(),
        uuid: detail(&info.uuid),
        driver: detail(&info.driver),
        compute_capability: detail(&info.compute_capability),
    }
}

/// GPU inventory in ComputeMesh form (listed GPUs only, at most 64).
pub fn gpu_inventory(topology: &Topology) -> Vec<GpuInfo> {
    index_space(topology)
        .into_iter()
        .filter(|e| e.listed)
        .filter_map(|e| {
            topology
                .device(e.device)
                .map(|d| gpu_info(e.index, &d.info))
        })
        .take(MAX_GPUS)
        .collect()
}

/// `computemesh::gpu::auto_tags` for an inventory.
pub fn auto_tags(gpus: &[GpuInfo]) -> Vec<&'static str> {
    let mut tags = Vec::new();
    let mut add = |t| {
        if !tags.contains(&t) {
            tags.push(t);
        }
    };
    for g in gpus {
        match g.kind.as_str() {
            KIND_CUDA => {
                add("gpu");
                add("cuda");
            }
            KIND_METAL => add("metal"),
            _ => add("gpu"),
        }
    }
    tags
}

/// At least two dissimilar non-virtual devices (different backend, device
/// kind or model name). Virtual devices never count.
pub fn is_heterogeneous(topology: &Topology) -> bool {
    let mut classes: Vec<(BackendKind, u32, &str)> = topology
        .devices
        .iter()
        .filter(|d| d.info.kind != DeviceKind::Virtual)
        .map(|d| (d.info.backend, d.info.kind.code(), d.info.name.as_str()))
        .collect();
    classes.sort();
    classes.dedup();
    classes.len() >= 2
}

/// Full tag list: auto tags, then `constellation`, `cst-<backend>` per
/// backend with a usable device, and `cst-hetero`. Deduplicated, clipped to
/// ComputeMesh limits.
pub fn tags(topology: &Topology, gpus: &[GpuInfo]) -> Vec<String> {
    let mut out: Vec<String> = auto_tags(gpus).into_iter().map(String::from).collect();
    out.push("constellation".into());
    let mut backends: Vec<BackendKind> = topology.devices.iter().map(|d| d.info.backend).collect();
    backends.sort();
    backends.dedup();
    out.extend(backends.iter().map(|b| format!("cst-{}", b.name())));
    if is_heterogeneous(topology) {
        out.push("cst-hetero".into());
    }
    let mut seen = Vec::new();
    for t in out {
        let t = clip(&t, MAX_TAG_BYTES);
        if !t.is_empty() && !seen.contains(&t) && seen.len() < MAX_TAGS {
            seen.push(t);
        }
    }
    seen
}

/// `cmesh worker` flags: one `--tag` per tag (the worker's flag is
/// repeatable, `--tag gpu --tag blender`). On a machine ComputeMesh cannot
/// inspect (no NVIDIA and no Apple GPU), `--gpu-ids` declares the generic
/// GPUs so the indices match this adapter's index space.
pub fn worker_args(tags: &[String], gpus: &[GpuInfo]) -> Vec<String> {
    let mut args = Vec::new();
    for t in tags {
        args.push("--tag".to_string());
        args.push(t.clone());
    }
    let detectable = gpus.iter().any(|g| g.kind != KIND_GENERIC);
    if !detectable && !gpus.is_empty() {
        let ids: Vec<String> = gpus.iter().map(|g| g.index.to_string()).collect();
        args.push("--gpu-ids".into());
        args.push(ids.join(","));
    }
    args
}

/// Devices whose GPU index (or alias index) is reserved, plus every CPU and
/// virtual device. Sorted by id.
pub fn allowed(topology: &Topology, reserved: &[u32]) -> Vec<DeviceId> {
    let space = index_space(topology);
    let mut out: Vec<DeviceId> = topology
        .devices
        .iter()
        .filter(|d| {
            if !is_gpu(&d.info) {
                return true;
            }
            space
                .iter()
                .find(|e| e.device == d.id)
                .is_some_and(|e| reserved.contains(&e.index))
        })
        .map(|d| d.id)
        .collect();
    out.sort();
    out
}

/// Inside a ComputeMesh task with a GPU reservation. ComputeMesh sets
/// `CUDA_VISIBLE_DEVICES` = `CMESH_GPUS`, so the CUDA driver already shows
/// only the reserved NVIDIA GPUs (renumbered from 0): every CUDA device is
/// allowed. A non-CUDA alias of an NVIDIA GPU that CUDA does not see is an
/// unreserved GPU and is excluded. When the machine has NVIDIA GPUs,
/// ComputeMesh only advertised those, so other GPUs are excluded too.
/// Without NVIDIA hardware this is [`allowed`].
pub fn allowed_in_task(topology: &Topology, reserved: &[u32]) -> Vec<DeviceId> {
    let has_cuda = topology
        .devices
        .iter()
        .any(|d| d.info.backend == BackendKind::Cuda && is_gpu(&d.info));
    let has_nvidia = topology
        .devices
        .iter()
        .any(|d| is_gpu(&d.info) && is_nvidia(&d.info));
    if !has_nvidia {
        return allowed(topology, reserved);
    }
    if !has_cuda {
        // No CUDA driver: NVIDIA GPUs keep their PCI-order indices.
        let base = allowed(topology, reserved);
        return base
            .into_iter()
            .filter(|id| {
                topology
                    .device(*id)
                    .is_some_and(|d| !is_gpu(&d.info) || is_nvidia(&d.info))
            })
            .collect();
    }
    let mut out: Vec<DeviceId> = topology
        .devices
        .iter()
        .filter(|d| !is_gpu(&d.info) || d.info.backend == BackendKind::Cuda)
        .map(|d| d.id)
        .collect();
    out.sort();
    out
}
