// Constellation portable kernels (WGSL). Owned by the Vulkan backend
// builder (B6); compiled to Vulkan SPIR-V (Capability Shader, GLCompute) by
// constellation_core::shaders::wgsl_to_spirv (naga wgsl-in -> spv-out).
//
// Uniform kernel ABI (core::op::KernelParams), identical for every entry
// point so that one descriptor-set layout serves all ops:
//   @group(0) @binding(0) in0    storage, read
//   @group(0) @binding(1) in1    storage, read (dummy-bound when unused)
//   @group(0) @binding(2) out    storage, read_write
//   @group(0) @binding(3) params uniform, 32 bytes (std140)
//
// Dispatch geometry (owned by the Vulkan backend, constellation-vulkan
// dispatch.rs):
//   elementwise ops: workgroup 256; groups = ceil(n / 256), folded into a
//     2-D grid (x <= 65535) when larger; linear index = x + y * nwg.x * 256.
//   cst_matmul: workgroup 16x16, groups = (ceil(n/16), ceil(m/16)).
//   cst_reduce_sum: exactly ONE workgroup of 256 (strided loop + tree).
//   cst_softmax_rows: one workgroup of 256 per row; rows folded into a 2-D
//     grid like the elementwise ops.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad0: u32,
    alpha: f32,
    value: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<storage, read> in0: array<f32>;
@group(0) @binding(1) var<storage, read> in1: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const WG: u32 = 256u;
const TILE: u32 = 16u;

// Linear element index for the folded 1-D/2-D elementwise grid.
fn linear(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * WG;
}

@compute @workgroup_size(256)
fn cst_fill(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        out[i] = params.value;
    }
}

@compute @workgroup_size(256)
fn cst_copy(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        out[i] = in0[i];
    }
}

@compute @workgroup_size(256)
fn cst_add(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        out[i] = in0[i] + in1[i];
    }
}

@compute @workgroup_size(256)
fn cst_mul(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        out[i] = in0[i] * in1[i];
    }
}

@compute @workgroup_size(256)
fn cst_scale(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        out[i] = params.alpha * in0[i];
    }
}

// saxpy: out = alpha * x + y (x = in0, y = in1).
@compute @workgroup_size(256)
fn cst_saxpy(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        out[i] = params.alpha * in0[i] + in1[i];
    }
}

// relu: x > 0 ? x : 0 (NaN -> 0, matching the reference oracle).
@compute @workgroup_size(256)
fn cst_relu(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear(gid, nwg);
    if (i < params.n) {
        let x = in0[i];
        out[i] = select(0.0, x, x > 0.0);
    }
}

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

// matmul: out[m,n] = a[m,k] . b[k,n], 16x16 shared-memory tiles.
@compute @workgroup_size(16, 16)
fn cst_matmul(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>) {
    let m = params.m;
    let n = params.n;
    let k = params.k;
    let col = gid.x;
    let row = gid.y;
    let tiles = (k + TILE - 1u) / TILE;
    var acc = 0.0;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let ak = t * TILE + lid.x;
        let bk = t * TILE + lid.y;
        var av = 0.0;
        if (row < m && ak < k) {
            av = in0[row * k + ak];
        }
        var bv = 0.0;
        if (col < n && bk < k) {
            bv = in1[bk * n + col];
        }
        tile_a[lid.y * TILE + lid.x] = av;
        tile_b[lid.y * TILE + lid.x] = bv;
        workgroupBarrier();
        for (var p = 0u; p < TILE; p = p + 1u) {
            acc = fma(tile_a[lid.y * TILE + p], tile_b[p * TILE + lid.x], acc);
        }
        workgroupBarrier();
    }
    if (row < m && col < n) {
        out[row * n + col] = acc;
    }
}

var<workgroup> scratch: array<f32, 256>;

// reduce_sum: ONE workgroup; strided loop over n, then a tree reduction in
// workgroup memory (WGSL has no f32 atomics).
@compute @workgroup_size(256)
fn cst_reduce_sum(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = params.n;
    var acc = 0.0;
    for (var i = lid.x; i < n; i = i + WG) {
        acc = acc + in0[i];
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = scratch[lid.x] + scratch[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        out[0] = scratch[0];
    }
}

// softmax_rows: one workgroup per row; max-subtracted, two tree passes.
@compute @workgroup_size(256)
fn cst_softmax_rows(@builtin(workgroup_id) wid: vec3<u32>,
                    @builtin(num_workgroups) nwg: vec3<u32>,
                    @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x + wid.y * nwg.x;
    let m = params.m;
    let n = params.n;
    // `row` is workgroup-uniform, so every invocation takes the same path
    // and the barriers below stay in uniform control flow.
    let live_row = row < m;
    let base = row * n;

    // Seed from the row's first element (the reference folds from -inf;
    // max(-inf, x0) = x0). A finite seed such as -3.402823e+38 rounds one
    // ulp above -FLT_MAX and turns an all -FLT_MAX row into NaN.
    var mx = -3.402823e+38;
    if (live_row && n > 0u) {
        mx = in0[base];
        for (var j = lid.x; j < n; j = j + WG) {
            mx = max(mx, in0[base + j]);
        }
    }
    scratch[lid.x] = mx;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = max(scratch[lid.x], scratch[lid.x + s]);
        }
        workgroupBarrier();
    }
    let row_max = scratch[0];
    workgroupBarrier();

    var sum = 0.0;
    if (live_row) {
        for (var j = lid.x; j < n; j = j + WG) {
            sum = sum + exp(in0[base + j] - row_max);
        }
    }
    scratch[lid.x] = sum;
    workgroupBarrier();
    for (var s = WG / 2u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            scratch[lid.x] = scratch[lid.x] + scratch[lid.x + s];
        }
        workgroupBarrier();
    }
    let total = scratch[0];

    if (live_row) {
        let inv = 1.0 / total;
        for (var j = lid.x; j < n; j = j + WG) {
            out[base + j] = exp(in0[base + j] - row_max) * inv;
        }
    }
}
