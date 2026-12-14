//! Tag / inventory / index-space mapping (A11). Pure data: no hardware.

use constellation_computemesh::{GpuInfo, advertise, allowed_devices, submit_command};
use constellation_core::{BackendKind, DeviceId, DeviceInfo, DeviceKind, Topology};

fn dev(backend: BackendKind, kind: DeviceKind, name: &str, vendor: &str, ord: u32) -> DeviceInfo {
    DeviceInfo::new(backend, kind, name, vendor, ord)
}

fn topo(infos: Vec<DeviceInfo>) -> Topology {
    let v: Vec<(DeviceId, DeviceInfo)> = infos
        .into_iter()
        .enumerate()
        .map(|(i, d)| (DeviceId(i as u32), d))
        .collect();
    Topology::seeded("testhost", &v)
}

fn m4() -> DeviceInfo {
    let mut d = dev(
        BackendKind::Metal,
        DeviceKind::IntegratedGpu,
        "Apple M4",
        "Apple",
        0,
    );
    d.unified_memory = true;
    d.memory_bytes = 16 << 30;
    d.physical_id = Some("uuid:abc".into());
    d
}

fn cpu() -> DeviceInfo {
    dev(BackendKind::Cpu, DeviceKind::Cpu, "host cpu", "Apple", 0)
}

fn vcpu(n: u32) -> DeviceInfo {
    dev(
        BackendKind::Cpu,
        DeviceKind::Virtual,
        "vcpu",
        "constellation",
        n,
    )
}

fn cuda(ord: u32, pci: &str) -> DeviceInfo {
    let mut d = dev(
        BackendKind::Cuda,
        DeviceKind::DiscreteGpu,
        "NVIDIA RTX 4090",
        "NVIDIA",
        ord,
    );
    d.memory_bytes = 24 << 30;
    d.physical_id = Some(format!("pci:{pci}"));
    d.uuid = Some(format!("GPU-{ord}"));
    d.compute_capability = Some("8.9".into());
    d
}

#[test]
fn apple_gpu_gets_metal_not_gpu() {
    let a = advertise(&topo(vec![m4(), cpu()]));
    assert_eq!(a.gpus.len(), 1);
    let g = &a.gpus[0];
    assert_eq!((g.index, g.kind.as_str(), g.vram_mb), (0, "metal", 0));
    assert!(a.tags.contains(&"metal".to_string()));
    assert!(!a.tags.contains(&"gpu".to_string()));
    for t in ["constellation", "cst-metal", "cst-cpu", "cst-hetero"] {
        assert!(
            a.tags.contains(&t.to_string()),
            "missing {t} in {:?}",
            a.tags
        );
    }
    assert_eq!(
        a.cmesh_worker_args[..4],
        ["--tag", "metal", "--tag", "constellation"]
    );
    assert!(!a.cmesh_worker_args.contains(&"--gpu-ids".to_string()));
}

#[test]
fn virtual_devices_never_make_hetero() {
    let a = advertise(&topo(vec![cpu(), vcpu(1), vcpu(2)]));
    assert!(!a.tags.contains(&"cst-hetero".to_string()));
    assert!(a.gpus.is_empty());
    assert_eq!(a.tags, ["constellation", "cst-cpu"]);
    // Two identical GPUs are not dissimilar either.
    let b = advertise(&topo(vec![
        cuda(0, "0000:01:00.0"),
        cuda(1, "0000:02:00.0"),
    ]));
    assert!(!b.tags.contains(&"cst-hetero".to_string()));
    assert_eq!(b.tags[..2], ["gpu", "cuda"]);
}

#[test]
fn nvidia_indices_follow_pci_order_and_others_follow() {
    // CUDA ordinal order (fastest first) differs from PCI order.
    let mut amd = dev(
        BackendKind::Vulkan,
        DeviceKind::DiscreteGpu,
        "Radeon",
        "AMD",
        0,
    );
    amd.physical_id = Some("pci:0000:05:00.0".into());
    let t = topo(vec![
        cuda(0, "0000:03:00.0"),
        cuda(1, "0000:01:00.0"),
        amd,
        cpu(),
    ]);
    let a = advertise(&t);
    let idx: Vec<(u32, &str)> = a.gpus.iter().map(|g| (g.index, g.kind.as_str())).collect();
    assert_eq!(idx, [(0, "cuda"), (1, "cuda"), (2, "generic")]);
    assert_eq!(a.gpus[0].uuid.as_deref(), Some("GPU-1")); // pci 01 first
    assert_eq!(a.gpus[0].vram_mb, 24 * 1024);
    assert_eq!(a.gpus[0].compute_capability.as_deref(), Some("8.9"));
    // Reserved index 0 = CUDA ordinal 1 (DeviceId 1); CPU always allowed.
    assert_eq!(allowed_devices(&t, &[0]), [DeviceId(1), DeviceId(3)]);
    assert_eq!(allowed_devices(&t, &[2]), [DeviceId(2), DeviceId(3)]);
    assert_eq!(allowed_devices(&t, &[]), [DeviceId(3)]);
    assert_eq!(allowed_devices(&t, &[99]), [DeviceId(3)]); // unknown ignored
}

#[test]
fn aliases_share_an_index_and_are_listed_once() {
    let mut vk = cuda(0, "0000:01:00.0");
    vk.backend = BackendKind::Vulkan;
    let t = topo(vec![cuda(0, "0000:01:00.0"), vk, cpu()]);
    let a = advertise(&t);
    assert_eq!(a.gpus.len(), 1);
    assert_eq!(
        allowed_devices(&t, &[0]),
        [DeviceId(0), DeviceId(1), DeviceId(2)]
    );
    assert_eq!(allowed_devices(&t, &[1]), [DeviceId(2)]);
}

#[test]
fn in_task_cuda_is_driver_restricted_and_unreserved_aliases_excluded() {
    // Inside a task CUDA_VISIBLE_DEVICES=1 -> CUDA shows one GPU (ordinal 0).
    let mut vk_other = cuda(0, "0000:02:00.0"); // the unreserved GPU via Vulkan
    vk_other.backend = BackendKind::Vulkan;
    let mut intel = dev(
        BackendKind::LevelZero,
        DeviceKind::IntegratedGpu,
        "Intel UHD",
        "Intel",
        0,
    );
    intel.physical_id = Some("pci:0000:00:02.0".into());
    let t = topo(vec![
        cuda(0, "0000:01:00.0"),
        vk_other,
        intel,
        cpu(),
        vcpu(1),
    ]);
    let got = advertise::allowed_in_task(&t, &[1]);
    assert_eq!(got, [DeviceId(0), DeviceId(3), DeviceId(4)]);
    // Without NVIDIA hardware the plain index mapping applies.
    let mac = topo(vec![m4(), cpu()]);
    assert_eq!(
        advertise::allowed_in_task(&mac, &[0]),
        [DeviceId(0), DeviceId(1)]
    );
    assert_eq!(advertise::allowed_in_task(&mac, &[]), [DeviceId(1)]);
}

#[test]
fn generic_only_machines_declare_gpu_ids() {
    let mut a0 = dev(BackendKind::Hip, DeviceKind::DiscreteGpu, "MI300", "AMD", 0);
    a0.memory_bytes = 192 << 30;
    let a1 = dev(BackendKind::Hip, DeviceKind::DiscreteGpu, "MI300", "AMD", 1);
    let a = advertise(&topo(vec![a0, a1, cpu()]));
    assert_eq!(a.tags[0], "gpu");
    assert!(a.tags.contains(&"cst-hip".to_string()));
    let n = a.cmesh_worker_args.len();
    assert_eq!(a.cmesh_worker_args[n - 2..], ["--gpu-ids", "0,1"]);
}

#[test]
fn limits_are_respected() {
    let mut d = m4();
    d.name = "x".repeat(300);
    d.driver = Some("é".repeat(100)); // multibyte: clip on a char boundary
    let a = advertise(&topo(vec![d]));
    assert_eq!(a.gpus[0].name.len(), 128);
    assert!(a.gpus[0].driver.as_ref().unwrap().len() <= 64);
    assert!(a.tags.iter().all(|t| t.len() <= 64));
}

#[test]
fn gpu_info_json_matches_computemesh_field_names() {
    let g = GpuInfo {
        index: 0,
        name: "Apple M4 GPU".into(),
        vram_mb: 0,
        kind: "metal".into(),
        uuid: None,
        driver: None,
        compute_capability: None,
    };
    let v = serde_json::to_value(&g).unwrap();
    assert_eq!(
        v,
        serde_json::json!({"index":0,"name":"Apple M4 GPU","vram_mb":0,"kind":"metal"})
    );
    // ComputeMesh 1.2 payload without the 1.3 fields deserializes.
    let old: GpuInfo = serde_json::from_str(r#"{"index":3,"name":"g"}"#).unwrap();
    assert_eq!((old.index, old.vram_mb, old.kind.as_str()), (3, 0, ""));
}

#[test]
fn submit_command_matches_task_entry_point() {
    let c = submit_command("/data/my graph.json", "in.json");
    assert_eq!(c[..4], ["cmesh", "submit", "--require", "constellation"]);
    assert_eq!(c[4..6], ["--input", "/data/my graph.json:my graph.json"]);
    assert_eq!(c[6..8], ["--input", "in.json:in.json"]);
    assert_eq!(c[8..11], ["--collect", "out/**", "--"]);
    assert_eq!(c.len(), 12);
    assert_eq!(
        c[11],
        "constellation cmesh-task --graph 'my graph.json' --inputs in.json --out out"
    );
}
