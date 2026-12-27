/*
 * cst_check.h - shared helpers for the Constellation C ABI examples:
 * status checking, deterministic test data and CPU reference kernels.
 * Header-only; every function is static.
 */
#ifndef CST_CHECK_H
#define CST_CHECK_H

#include "constellation.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Layout checks against the Rust side (crates/constellation-ffi/src/abi.rs). */
#if UINTPTR_MAX == 0xffffffffffffffffu
_Static_assert(sizeof(cst_device_info) == 240, "cst_device_info layout");
_Static_assert(sizeof(cst_backend_status) == 272, "cst_backend_status layout");
_Static_assert(sizeof(cst_tensor_data) == 24, "cst_tensor_data layout");
_Static_assert(sizeof(cst_run_options) == 32, "cst_run_options layout");
_Static_assert(sizeof(cst_run_report) == 72, "cst_run_report layout");
_Static_assert(sizeof(cst_context_options) == 40, "cst_context_options layout");
#endif

static int g_failures = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                   \
            fprintf(stderr, " (last error: %s)\n", cst_last_error());       \
            g_failures++;                                                   \
        }                                                                   \
    } while (0)

/* Call this before anything else. Struct sizes and function signatures may
 * differ between ABI versions, so a mismatch ends the program (exit 3)
 * instead of being reported and carried on with. */
static inline void require_abi(void) {
    if (cst_abi_version() != CST_ABI_VERSION) {
        fprintf(stderr, "FATAL: built for constellation ABI %u, library has ABI %u\n",
                (unsigned)CST_ABI_VERSION, (unsigned)cst_abi_version());
        exit(3);
    }
}

/* Abort the program on a failed call whose result later steps depend on. */
#define MUST(call)                                                          \
    do {                                                                    \
        cst_status s_ = (call);                                             \
        if (s_ != CST_OK) {                                                 \
            fprintf(stderr, "FATAL %s:%d: %s -> %d: %s\n", __FILE__,        \
                    __LINE__, #call, (int)s_, cst_last_error());            \
            exit(2);                                                        \
        }                                                                   \
    } while (0)

static inline const char *backend_name(uint32_t b) {
    static const char *names[] = {"cpu", "metal", "cuda", "hip", "level-zero", "vulkan", "d3d12"};
    return b < 7 ? names[b] : "?";
}

static inline const char *kind_name(uint32_t k) {
    static const char *names[] = {"cpu", "integrated-gpu", "discrete-gpu", "virtual"};
    return k < 4 ? names[k] : "?";
}

/* Deterministic values in [-1, 1). */
static inline void test_data(float *out, size_t n, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out[i] = (float)((double)(x & 0xffffff) / (double)0x800000 - 1.0);
    }
}

static inline int close_enough(const float *got, const float *want, size_t n, float rtol, float atol,
                        const char *what) {
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(got[i] - want[i]);
        if (!(d <= atol + rtol * fabsf(want[i]))) {
            fprintf(stderr, "mismatch in %s at %zu: got %g want %g\n", what, i, got[i], want[i]);
            return 0;
        }
    }
    return 1;
}

static inline void ref_matmul(const float *a, const float *b, float *c, size_t m, size_t k, size_t n) {
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t p = 0; p < k; p++) s += (double)a[i * k + p] * (double)b[p * n + j];
            c[i * n + j] = (float)s;
        }
}

static inline void ref_softmax_rows(float *x, size_t m, size_t n) {
    for (size_t i = 0; i < m; i++) {
        float *r = x + i * n;
        float mx = r[0];
        for (size_t j = 1; j < n; j++) mx = r[j] > mx ? r[j] : mx;
        double s = 0.0;
        for (size_t j = 0; j < n; j++) s += exp((double)(r[j] - mx));
        for (size_t j = 0; j < n; j++) r[j] = (float)(exp((double)(r[j] - mx)) / s);
    }
}

static inline void print_devices(const cst_context *ctx) {
    size_t n = cst_device_count(ctx);
    for (size_t i = 0; i < n; i++) {
        cst_device_info info;
        CST_INIT(cst_device_info, info);
        MUST(cst_device_info_get(ctx, i, &info));
        printf("  device %u: %-40s backend=%-10s kind=%-14s ops=0x%03x mem=%llu MiB%s%s %s\n",
               info.id, info.name, backend_name(info.backend), kind_name(info.kind),
               info.supported_ops, (unsigned long long)(info.memory_bytes >> 20),
               info.unified_memory ? " unified" : "", info.quarantined ? " QUARANTINED" : "",
               info.physical_id[0] ? info.physical_id : "");
    }
}

static inline void print_report(const char *label, const cst_run_report *r) {
    printf("  [%s] wall=%.3f ms predicted=%.3f ms devices_used=%u cross=%u admitted=%u "
           "faults=%u stale=%u replans=%u abandoned=%u peak=%llu naive=%llu\n",
           label, r->wall_time_s * 1e3, r->predicted_makespan_s * 1e3, r->devices_used,
           r->cross_device_transfers, r->admitted, r->faults, r->stale_rejected, r->replans,
           r->abandoned, (unsigned long long)r->peak_bytes, (unsigned long long)r->naive_bytes);
}

#endif /* CST_CHECK_H */
