# Item 3 — Topology Probe Specification

A single static C++ executable (`constellation-probe.exe`, no admin, no installer) that
enumerates every graphics/compute device view of the system, correlates identities across
APIs, and emits one versioned JSON manifest. The manifest hash is the provenance key for
every benchmark and experiment result in Phase 0.

## Enumeration sources

| API | Mechanism | Fields |
|-----|-----------|--------|
| DXGI | `IDXGIFactory6::EnumAdapterByGpuPreference` + `CheckFeatureSupport` probing (never ordinal assumptions, per blueprint §13) | LUID, description, vendor/device/subsys/revision IDs, dedicated & shared memory, `QueryVideoMemoryInfo` budgets (both segment groups), feature level, shader model, DXR tier, mesh-shader tier, queue support, cross-adapter row-major texture support caps, WDDM version |
| Vulkan | `vkEnumeratePhysicalDevices` + `VkPhysicalDeviceIDProperties` | deviceUUID, deviceLUID (+`deviceLUIDValid`), driverUUID, apiVersion, driver info (`VK_KHR_driver_properties`), device-group enumeration result, external memory/semaphore handle-type support per resource class (`vkGetPhysicalDeviceExternalBufferProperties` etc.), queue families, memory heaps/types |
| CUDA (optional) | Runtime/driver API if present | ordinal, name, compute capability, PCI domain:bus:device, `cudaDeviceCanAccessPeer` matrix, total/free memory |
| PCIe | NVML (`nvmlDeviceGetCurrPcieLinkWidth/Generation` + max variants), AMD ADLX, SetupAPI/CM_* parent-bridge walk | current + max link width and generation, attach classification (CPU-root vs chipset), bridge chain |
| Display | `QueryDisplayConfig` | which adapter owns which output, monitor modes, HDR caps, active refresh |
| Driver | Registry (DriverStore), DXGI `CheckInterfaceSupport`, file versions of UMD DLLs | driver version per adapter, UMD/DXC/Agility SDK versions |

## Correlation rules (blueprint §9, made testable)

1. **DXGI LUID is canonical.** Every device record keys to a LUID.
2. Vulkan physical device joins on `deviceLUID` when `deviceLUIDValid`; otherwise fall back
   to `deviceUUID` ↔ vendor/device ID + heap-size heuristic, and mark the join `weak`.
3. CUDA device joins via PCI bus ID matched to the SetupAPI device instance backing the
   DXGI adapter; corroborate with NVML LUID where the driver exposes it.
4. **The probe never guesses.** An uncorrelatable device is emitted as its own record with
   `correlation: "unresolved"`. Downstream tools must treat unresolved devices as
   ineligible for offload.

## Manifest schema (v0)

```jsonc
{
  "schema": "constellation-topology/0",
  "generated_by": "<probe version + git hash>",
  "host": { "os_build": "...", "cpu": "...", "ram_gb": 0, "vbs": true, "hags": true, "rebar": true },
  "adapters": [{
    "adapter_id": "<uuid5(vendor,device,subsys,LUID,slot_path)>",   // blueprint §9
    "luid": "...", "name": "...",
    "ids": { "vendor": "0x10DE", "device": "...", "subsys": "...", "revision": "..." },
    "role_hint": "primary_present | secondary_compute | secondary_graphics | unsupported",
    "memory": { "dedicated_mb": 0, "budget_now_mb": 0, "shared_budget_mb": 0 },
    "features": { "feature_level": "12_2", "shader_model": "6_8", "dxr_tier": "1_1",
                   "mesh_shaders": true, "cross_adapter_row_major": true },
    "queues": { "graphics": 1, "compute": 0, "copy": 0 },
    "pcie": { "attach": "cpu | chipset | unknown", "cur": "4.0x8", "max": "5.0x8",
               "bridge_chain": ["..."] },
    "display_outputs": [ { "name": "...", "mode": "3840x2160@144", "vrr": true } ],
    "vulkan": { "correlation": "luid | weak | unresolved", "api": "1.3.x",
                 "external_memory_win32": ["opaque", "d3d12_heap", "d3d12_resource"],
                 "external_semaphore_win32": ["opaque", "d3d12_fence"] },
    "cuda":   { "correlation": "pci | unresolved", "ordinal": 0, "cc": "8.9",
                 "peer_access": { "<other adapter_id>": true } },
    "driver_fingerprint": { "version": "...", "wddm": "3.2", "umd_hashes": ["..."],
                             "agility_sdk": "...", "dxc": "..." }
  }],
  "pairs": [{
    "a": "<adapter_id>", "b": "<adapter_id>",
    "d3d12_cross_adapter": { "shared_heaps": true, "shared_fences": true },
    "vulkan_interop": "untested | compatible | incompatible",
    "cuda_peer": "untested | enabled | unavailable",
    "expected_link_bottleneck": "4.0x4-chipset"        // narrowest hop between the pair
  }],
  "integrity": { "manifest_sha256": "..." }
}
```

`expected_link_bottleneck` is a **prediction** to be validated by item 4 measurements —
never a substitute for them (normative correction N2).

## Behavior and quality bars

- Graceful degradation: missing CUDA/NVML/ADLX produces `"unavailable"`, never a crash.
- Deterministic output ordering (sorted by LUID) so manifests diff cleanly.
- `--json` (machine), `--summary` (human table), `--verify <manifest>` (re-run and diff;
  nonzero exit on hardware/driver drift) modes. `--verify` gates every benchmark session.
- Unit tests for every parser/correlator with recorded fixtures from all lab benches,
  including at least one deliberately uncorrelatable fixture.
- Phase 0 signs manifests with a SHA-256 hash only; real signing infrastructure is a
  product-phase concern.
