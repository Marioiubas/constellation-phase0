//! HLSL compute kernels for the full portable op set, compiled at runtime
//! with `D3DCompile` (target [`HLSL_TARGET`] = `cs_5_0`).
//!
//! Binding layout ("or equivalent" to the frozen t0/t1/u2/b3 ABI): every
//! buffer is bound as a root UAV, because all device buffers live in the
//! UNORDERED_ACCESS-compatible COMMON state and the dummy input slot may
//! alias the output. Register numbers keep the kernel ABI indices:
//!
//! | root param | register | content                                   |
//! |------------|----------|-------------------------------------------|
//! | 0          | `u0`     | in0 (`BINDING_IN0`)                       |
//! | 1          | `u1`     | in1 (`BINDING_IN1`; dummy = output)       |
//! | 2          | `u2`     | out (`BINDING_OUT`)                       |
//! | 3          | `b3`     | `KernelParams` as 8 root constants        |
//! | 4          | `b4`     | dispatch info (groups_x, groups_y) as 4   |
//!
//! Root descriptors are NOT bounds-checked by the hardware, so the host
//! validates every launch against buffer sizes before recording
//! ([`crate::dispatch::validate_launch`]). Loads are guarded with `if`
//! statements, never `?:` (HLSL's ternary evaluates both operands).
//!
//! Large launches use grid-stride loops: D3D12 caps a dispatch at 65535
//! groups per dimension, and the dispatch info constants carry the real
//! group counts (see [`crate::dispatch`]). Loop increments are written as
//! "break when the remaining distance is <= stride" so a `uint` index never
//! wraps for tensors near `u32::MAX` elements.

/// Shader model / profile passed to `D3DCompile`.
pub const HLSL_TARGET: &str = "cs_5_0";

/// Source name reported in compiler diagnostics.
pub const HLSL_SOURCE_NAME: &str = "constellation_ops.hlsl";

/// All kernels; one entry point per op, named `cst_<op>`.
pub const HLSL_SOURCE: &str = r#"
// Constellation D3D12 kernels (cs_5_0). See hlsl.rs for the binding table.
RWStructuredBuffer<float> cst_in0 : register(u0);
RWStructuredBuffer<float> cst_in1 : register(u1);
RWStructuredBuffer<float> cst_out : register(u2);

cbuffer CstParams : register(b3)
{
    uint p_m;
    uint p_n;
    uint p_k;
    uint p_pad0;
    float p_alpha;
    float p_value;
    float2 p_pad1;
};

cbuffer CstDispatch : register(b4)
{
    uint d_groups_x;
    uint d_groups_y;
    uint2 d_pad;
};

#define CST_WG 256
#define CST_TILE 16

groupshared float cst_red[CST_WG];
groupshared float cst_ta[CST_TILE][CST_TILE];
groupshared float cst_tb[CST_TILE][CST_TILE];

uint cst_ceil_div(uint a, uint b)
{
    return a / b + ((a % b) != 0 ? 1u : 0u);
}

// ---- elementwise: grid-stride over n ------------------------------------

[numthreads(CST_WG, 1, 1)]
void cst_fill(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        cst_out[i] = p_value;
        if (p_n - i <= stride) break;
        i += stride;
    }
}

[numthreads(CST_WG, 1, 1)]
void cst_copy(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        cst_out[i] = cst_in0[i];
        if (p_n - i <= stride) break;
        i += stride;
    }
}

[numthreads(CST_WG, 1, 1)]
void cst_add(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        cst_out[i] = cst_in0[i] + cst_in1[i];
        if (p_n - i <= stride) break;
        i += stride;
    }
}

[numthreads(CST_WG, 1, 1)]
void cst_mul(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        cst_out[i] = cst_in0[i] * cst_in1[i];
        if (p_n - i <= stride) break;
        i += stride;
    }
}

[numthreads(CST_WG, 1, 1)]
void cst_scale(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        cst_out[i] = p_alpha * cst_in0[i];
        if (p_n - i <= stride) break;
        i += stride;
    }
}

[numthreads(CST_WG, 1, 1)]
void cst_saxpy(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        cst_out[i] = p_alpha * cst_in0[i] + cst_in1[i];
        if (p_n - i <= stride) break;
        i += stride;
    }
}

[numthreads(CST_WG, 1, 1)]
void cst_relu(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint stride = d_groups_x * CST_WG;
    uint i = gid.x * CST_WG + tid.x;
    [loop] while (i < p_n) {
        float a = cst_in0[i];
        cst_out[i] = a > 0.0f ? a : 0.0f;
        if (p_n - i <= stride) break;
        i += stride;
    }
}

// ---- matmul: out[m,n] = a[m,k] * b[k,n], 16x16 shared-memory tiles -------
// Every loop that contains a barrier has a trip count computed from cbuffer
// values only (never from SV_GroupID), so FXC's uniformity analysis cannot
// reject the barriers (X3663). Out-of-range tiles are masked with `live`;
// only loads/stores are guarded, never the barriers.

[numthreads(CST_TILE, CST_TILE, 1)]
void cst_matmul(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint tiles_m = cst_ceil_div(p_m, CST_TILE);
    uint tiles_n = cst_ceil_div(p_n, CST_TILE);
    uint tiles_k = cst_ceil_div(p_k, CST_TILE);
    uint iters_m = cst_ceil_div(tiles_m, d_groups_y);
    uint iters_n = cst_ceil_div(tiles_n, d_groups_x);
    [loop] for (uint im = 0; im < iters_m; ++im) {
        uint tr = gid.y + im * d_groups_y;
        [loop] for (uint jn = 0; jn < iters_n; ++jn) {
            uint tc = gid.x + jn * d_groups_x;
            bool live = tr < tiles_m && tc < tiles_n;
            uint row = tr * CST_TILE + tid.y;
            uint col = tc * CST_TILE + tid.x;
            float acc = 0.0f;
            [loop] for (uint t = 0; t < tiles_k; ++t) {
                uint ac = t * CST_TILE + tid.x;
                uint br = t * CST_TILE + tid.y;
                float av = 0.0f;
                float bv = 0.0f;
                if (live && row < p_m && ac < p_k) { av = cst_in0[row * p_k + ac]; }
                if (live && br < p_k && col < p_n) { bv = cst_in1[br * p_n + col]; }
                cst_ta[tid.y][tid.x] = av;
                cst_tb[tid.y][tid.x] = bv;
                GroupMemoryBarrierWithGroupSync();
                [unroll] for (uint q = 0; q < CST_TILE; ++q) {
                    acc += cst_ta[tid.y][q] * cst_tb[q][tid.x];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            if (live && row < p_m && col < p_n) { cst_out[row * p_n + col] = acc; }
        }
    }
}

// ---- reduce_sum: ONE group, strided Kahan loop, shared tree reduction ----

[numthreads(CST_WG, 1, 1)]
void cst_reduce_sum(uint3 tid : SV_GroupThreadID)
{
    precise float sum = 0.0f;
    precise float comp = 0.0f;
    uint i = tid.x;
    [loop] while (i < p_n) {
        precise float y = cst_in0[i] - comp;
        precise float t = sum + y;
        comp = (t - sum) - y;
        sum = t;
        if (p_n - i <= CST_WG) break;
        i += CST_WG;
    }
    cst_red[tid.x] = sum;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = CST_WG / 2; s > 0; s >>= 1) {
        if (tid.x < s) { cst_red[tid.x] += cst_red[tid.x + s]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid.x == 0) { cst_out[0] = cst_red[0]; }
}

// ---- softmax_rows: one group per row (grid-stride over rows), max-subtracted

[numthreads(CST_WG, 1, 1)]
void cst_softmax_rows(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    // Trip count from cbuffer values only (uniform barriers, see matmul).
    uint iters = cst_ceil_div(p_m, d_groups_x);
    [loop] for (uint it = 0; it < iters; ++it) {
        uint r = gid.x + it * d_groups_x;
        bool live = r < p_m;
        uint base = r * p_n;
        float mx = asfloat(0xff800000u); // -inf, as the reference fold
        uint j = tid.x;
        [loop] while (live && j < p_n) {
            mx = max(mx, cst_in0[base + j]);
            if (p_n - j <= CST_WG) break;
            j += CST_WG;
        }
        cst_red[tid.x] = mx;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint s = CST_WG / 2; s > 0; s >>= 1) {
            if (tid.x < s) { cst_red[tid.x] = max(cst_red[tid.x], cst_red[tid.x + s]); }
            GroupMemoryBarrierWithGroupSync();
        }
        mx = cst_red[0];
        GroupMemoryBarrierWithGroupSync();

        float sum = 0.0f;
        j = tid.x;
        [loop] while (live && j < p_n) {
            sum += exp(cst_in0[base + j] - mx);
            if (p_n - j <= CST_WG) break;
            j += CST_WG;
        }
        cst_red[tid.x] = sum;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint s2 = CST_WG / 2; s2 > 0; s2 >>= 1) {
            if (tid.x < s2) { cst_red[tid.x] += cst_red[tid.x + s2]; }
            GroupMemoryBarrierWithGroupSync();
        }
        sum = cst_red[0];
        GroupMemoryBarrierWithGroupSync();

        j = tid.x;
        [loop] while (live && j < p_n) {
            cst_out[base + j] = exp(cst_in0[base + j] - mx) / sum;
            if (p_n - j <= CST_WG) break;
            j += CST_WG;
        }
    }
}
"#;

/// Entry-point names present in [`HLSL_SOURCE`], in `OpKind::ALL` order.
pub fn entry_points() -> impl Iterator<Item = &'static str> {
    constellation_core::OpKind::ALL
        .into_iter()
        .map(|k| k.kernel_name())
}
