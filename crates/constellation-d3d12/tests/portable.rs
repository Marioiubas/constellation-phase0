//! Host-independent tests of the D3D12 backend: availability behaviour,
//! HLSL entry points, dispatch geometry, launch validation and identity
//! formatting. These run on every platform (including the macOS dev host).

use constellation_core::op::{Dims, KernelParams, Op, OpKind};
use constellation_core::{Backend, BackendKind, BufferHandle, Error, Launch};
use constellation_d3d12::dispatch::{self, MAX_GROUPS, TILE, WG};
use constellation_d3d12::{D3d12Backend, backend, hlsl};
use std::collections::HashMap;

#[cfg(not(windows))]
#[test]
fn probe_reports_unavailable_off_windows() {
    let b = D3d12Backend::new();
    assert_eq!(b.kind(), BackendKind::D3d12);
    match b.probe() {
        Err(Error::Unavailable { backend, .. }) => assert_eq!(backend, BackendKind::D3d12),
        Err(e) => panic!("expected Unavailable, got {e:?}"),
        Ok(_) => panic!("D3D12 must not enumerate devices off Windows"),
    }
    const { assert!(!constellation_d3d12::COMPILED_IN) };
    assert!(backend().describe().contains("not compiled"));
}

#[cfg(windows)]
#[test]
fn probe_never_panics_on_windows() {
    assert_eq!(D3d12Backend::new().kind(), BackendKind::D3d12);
    assert!(backend().describe().contains("D3DCompile"));
    match D3d12Backend::new().probe() {
        Ok(devs) => assert!(!devs.is_empty()),
        Err(Error::Unavailable { .. }) => {}
        Err(e) => panic!("probe must return devices or Unavailable, got {e:?}"),
    }
}

#[test]
fn hlsl_defines_every_entry_point_once() {
    let src = hlsl::HLSL_SOURCE;
    assert_eq!(hlsl::entry_points().count(), 10);
    for name in hlsl::entry_points() {
        let decl = format!("void {name}(");
        assert_eq!(src.matches(&decl).count(), 1, "{name} defined exactly once");
        // The declaration must be preceded by a [numthreads] attribute.
        let at = src.find(&decl).unwrap();
        let before = &src[..at];
        let attr = before.rfind("[numthreads(").expect("numthreads");
        assert!(
            !before[attr..].contains('}'),
            "{name}: numthreads not adjacent"
        );
    }
    for reg in [
        "register(u0)",
        "register(u1)",
        "register(u2)",
        "register(b3)",
        "register(b4)",
    ] {
        assert!(src.contains(reg), "missing {reg}");
    }
    assert_eq!(hlsl::HLSL_TARGET, "cs_5_0");
    // Guarded loads only: no ternary that reads a buffer.
    for line in src.lines() {
        if line.contains('?') {
            assert!(!line.contains("cst_in"), "ternary load: {line}");
        }
    }
}

#[test]
fn kernel_params_match_root_constant_count() {
    assert_eq!(std::mem::size_of::<KernelParams>(), 8 * 4);
    let p = Op::Saxpy { alpha: 2.5 }.params(Dims { m: 1, n: 7, k: 1 });
    let b = p.as_bytes();
    assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 7);
    assert_eq!(f32::from_le_bytes(b[16..20].try_into().unwrap()), 2.5);
}

fn d(m: u32, n: u32, k: u32) -> Dims {
    Dims { m, n, k }
}

#[test]
fn geometry_respects_d3d12_group_limit() {
    for kind in OpKind::ALL {
        for dims in [
            d(1, 1, 1),
            d(3, 5, 7),
            d(70_000, 70_000, 9),
            d(1, u32::MAX, 1),
        ] {
            let g = dispatch::geometry(kind, dims);
            for (i, &c) in g.groups.iter().enumerate() {
                assert!(
                    (1..=MAX_GROUPS).contains(&c),
                    "{kind:?} {dims:?} dim {i}: {c}"
                );
            }
            assert_eq!(g.info[0], g.groups[0]);
            assert_eq!(g.info[1], g.groups[1]);
        }
    }
    assert_eq!(
        dispatch::geometry(OpKind::ReduceSum, d(1, 1 << 24, 1)).groups,
        [1, 1, 1]
    );
    assert_eq!(
        dispatch::geometry(OpKind::SoftmaxRows, d(9, 4, 1)).groups,
        [9, 1, 1]
    );
    assert_eq!(
        dispatch::geometry(OpKind::Matmul, d(33, 17, 512)).groups,
        [2, 3, 1]
    );
}

#[test]
fn elementwise_grid_stride_covers_each_index_once() {
    let big = MAX_GROUPS * WG + 1000; // forces more than one stride
    for n in [1, 2, 255, 256, 257, 1000, 4097, big] {
        let hits = dispatch::simulate_elementwise_coverage(n);
        assert!(hits.iter().all(|&h| h == 1), "n={n}");
    }
}

#[test]
fn grid_stride_index_never_wraps_near_u32_max() {
    let n = u32::MAX;
    let g = dispatch::geometry(OpKind::Add, d(1, n, 1));
    let stride = g.info[0] * WG;
    // The last thread of the last group: emulate the HLSL loop with checked
    // arithmetic; the "break when remaining <= stride" form must never wrap.
    let mut i = (g.groups[0] - 1) * WG + (WG - 1);
    let mut steps = 0u64;
    while i < n {
        steps += 1;
        if n - i <= stride {
            break;
        }
        i = i.checked_add(stride).expect("index wrapped");
    }
    assert!(steps > 1);
}

#[test]
fn matmul_tile_loops_cover_all_tiles() {
    for (m, n) in [(1, 1), (16, 16), (17, 33), (2_000_000, 1)] {
        let g = dispatch::geometry(OpKind::Matmul, d(m, n, 4));
        let tiles_m = m.div_ceil(TILE);
        let tiles_n = n.div_ceil(TILE);
        let mut covered_rows = 0u64;
        for gy in 0..g.groups[1] {
            covered_rows += (gy..tiles_m).step_by(g.info[1] as usize).count() as u64;
        }
        let mut covered_cols = 0u64;
        for gx in 0..g.groups[0] {
            covered_cols += (gx..tiles_n).step_by(g.info[0] as usize).count() as u64;
        }
        assert_eq!(covered_rows, tiles_m as u64, "rows m={m}");
        assert_eq!(covered_cols, tiles_n as u64, "cols n={n}");
    }
}

fn launch(op: Op, dims: Dims, inputs: &[u64], output: u64) -> Launch {
    Launch {
        op,
        dims,
        inputs: inputs.iter().map(|&h| BufferHandle(h)).collect(),
        output: BufferHandle(output),
    }
}

#[test]
fn validate_launch_rejects_out_of_bounds_and_bad_arity() {
    let sizes: HashMap<u64, u64> = [(1, 64 * 4), (2, 64 * 4), (3, 64 * 4), (4, 4)].into();
    let size_of = |h: BufferHandle| sizes.get(&h.0).copied();
    let ok = launch(Op::Add, d(1, 64, 1), &[1, 2], 3);
    dispatch::validate_launch(&ok, size_of).unwrap();
    let reduce = launch(Op::ReduceSum, d(1, 64, 1), &[1], 4);
    dispatch::validate_launch(&reduce, size_of).unwrap();

    let too_big = launch(Op::Add, d(1, 65, 1), &[1, 2], 3);
    assert!(matches!(
        dispatch::validate_launch(&too_big, size_of),
        Err(Error::InvalidArgument(_))
    ));
    let arity = launch(Op::Add, d(1, 8, 1), &[1], 3);
    assert!(dispatch::validate_launch(&arity, size_of).is_err());
    let unknown = launch(Op::Relu, d(1, 8, 1), &[99], 3);
    assert!(dispatch::validate_launch(&unknown, size_of).is_err());
    // matmul 8x8 * 8x8 = 64 floats per operand: fits; 9x8 does not.
    dispatch::validate_launch(&launch(Op::Matmul, d(8, 8, 8), &[1, 2], 3), size_of).unwrap();
    assert!(
        dispatch::validate_launch(&launch(Op::Matmul, d(9, 8, 8), &[1, 2], 3), size_of).is_err()
    );
    let zero = launch(Op::Fill { value: 1.0 }, d(1, 0, 1), &[], 3);
    assert!(dispatch::validate_launch(&zero, size_of).is_err());
}

#[test]
fn software_adapters_are_recognised_with_and_without_the_flag() {
    let soft = dispatch::is_software_adapter;
    assert!(soft(2, 0x1414, 0x8c), "flagged WARP");
    assert!(
        soft(0, 0x1414, 0x8c),
        "Basic Render Driver without the flag"
    );
    assert!(soft(2 | 1, 0x10de, 0x2684), "the flag alone decides");
    // Hardware stays hardware, also with other flags or half a match.
    assert!(!soft(0, 0x10de, 0x2684));
    assert!(!soft(1, 0x1002, 0x744c));
    assert!(!soft(0, 0x8086, 0x3e92));
    assert!(!soft(0, 0x8086, 0x8c));
    assert!(!soft(0, 0x1414, 0x8d));
}

#[test]
fn only_possible_pci_addresses_are_accepted() {
    let pci = dispatch::checked_pci_address;
    for real in [(0, 2, 0), (1, 0, 0), (0x41, 0, 1), (0xff, 0x1f, 7)] {
        assert_eq!(pci(real.0, real.1, real.2), Some(real));
    }
    // Both were returned by Windows for the software renderer.
    assert_eq!(pci(u32::MAX, 0xffff, 0xffff), None);
    assert_eq!(pci(0, 0x5620, 0xe0c7), None);
    for bad in [(0x100, 0, 0), (0, 0x20, 0), (0, 0, 8)] {
        assert_eq!(pci(bad.0, bad.1, bad.2), None);
    }
}

#[test]
fn identity_and_version_formatting() {
    assert_eq!(
        dispatch::luid_physical_id(0, 0x1234),
        "luid:0000000000001234"
    );
    assert_eq!(dispatch::luid_physical_id(-1, 1), "luid:ffffffff00000001");
    assert_eq!(dispatch::pci_physical_id(0x41, 0, 0), "pci:0000:41:00.0");
    assert_eq!(dispatch::pci_physical_id(1, 0x1f, 3), "pci:0000:01:1f.3");
    let packed = (31i64 << 48) | (15i64 << 16) | 5014;
    assert_eq!(dispatch::driver_version(packed), "31.0.15.5014");
    assert_eq!(dispatch::feature_level_name(0xc100), "d3d12_fl_12_1");
    assert_eq!(dispatch::feature_level_name(0xb000), "d3d12_fl_11_0");
    assert_eq!(dispatch::vendor_name(0x10de), "NVIDIA");
    assert_eq!(dispatch::vendor_name(0x1002), "AMD");
    assert_eq!(dispatch::vendor_name(0x8086), "Intel");
    assert_eq!(dispatch::ticks_to_seconds(10, 1010, 1000), Some(1.0));
    assert_eq!(dispatch::ticks_to_seconds(10, 5, 1000), None);
    // Collected 1 s after submission, finished 0.75 s before that.
    let host = dispatch::completion_host_time;
    assert_eq!(host(1.0, Some(0.75), Some(0.125)), 0.25);
    assert_eq!(host(1.0, None, Some(0.125)), 1.0);
    // Clock noise never yields less than the GPU time or a negative value.
    assert_eq!(host(1.0, Some(0.95), Some(0.125)), 0.125);
    assert_eq!(host(1.0, Some(2.0), None), 0.0);
    assert_eq!(host(0.1, Some(0.0), Some(0.2)), 0.1);
    // Integrated: the shared pool counts; discrete: dedicated memory only.
    let mem = dispatch::adapter_memory_bytes;
    assert_eq!(mem(128, 8192, true), 8320);
    assert_eq!(mem(8192, 16384, false), 8192);
    assert_eq!(mem(0, 4096, false), 4096);
    assert_eq!(dispatch::physical_alloc_bytes(0), Some(256));
    assert_eq!(dispatch::physical_alloc_bytes(257), Some(512));
    assert_eq!(dispatch::physical_alloc_bytes(u64::MAX), None);
}
