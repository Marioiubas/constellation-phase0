/*
 * Stand-in for the CUDA driver library, for testing tools without an NVIDIA
 * GPU. "Device" memory is malloc'd. It models one thing on purpose: a copy
 * from or to PINNED memory happens only when the stream is synchronised, so
 * a caller that forgets to wait gets wrong bytes. Nothing here says anything
 * about real CUDA behaviour or speed.
 *
 * Env: STUB_CORRUPT=1       flip one byte of every device-to-host copy
 *      STUB_PINNED_LIMIT=N  cuMemHostAlloc fails above N bytes
 * At exit it prints what was called to stderr.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OK = 0, BAD_VALUE = 1, NO_MEMORY = 2 };

static char *pinned;
static size_t pinned_len;
static struct { void *dst; const void *src; size_t n; int d2h; } pending;
static int n_pinned[2], n_pageable[2], live;

static void report(void) {
    fprintf(stderr, "stub: pinned h2d=%d d2h=%d pageable h2d=%d d2h=%d live=%d\n", n_pinned[0],
            n_pinned[1], n_pageable[0], n_pageable[1], live);
}

static void run_pending(void) {
    if (!pending.n) return;
    memcpy(pending.dst, pending.src, pending.n);
    if (pending.d2h && getenv("STUB_CORRUPT")) ((char *)pending.dst)[pending.n / 2] ^= 1;
    pending.n = 0;
}

static int copy(void *dst, const void *src, const void *host, size_t n, int d2h) {
    const char *h = host;
    run_pending();
    pending.dst = dst; pending.src = src; pending.n = n; pending.d2h = d2h;
    if (pinned && h >= pinned && h + n <= pinned + pinned_len) {
        n_pinned[d2h]++;
    } else {
        n_pageable[d2h]++;
        run_pending();
    }
    return OK;
}

int cuInit(unsigned f) { atexit(report); return f ? BAD_VALUE : OK; }
int cuDriverGetVersion(int *v) { *v = 12090; return OK; }
int cuGetErrorString(int c, const char **s) { *s = c == NO_MEMORY ? "out of memory" : "error"; return OK; }
int cuDeviceGetCount(int *n) { *n = 1; return OK; }
int cuDeviceGet(int *d, int i) { *d = i; return i ? BAD_VALUE : OK; }
int cuDeviceGetName(char *b, int n, int d) { (void)d; snprintf(b, (size_t)n, "Stub GPU"); return OK; }
int cuDeviceTotalMem_v2(size_t *n, int d) { (void)d; *n = (size_t)8 << 30; return OK; }
int cuDeviceGetAttribute(int *v, int a, int d) { (void)d; *v = a == 75 ? 6 : 1; return OK; }
int cuDeviceGetUuid(void *u, int d) { (void)d; memset(u, 0, 16); return OK; }
int cuDeviceGetPCIBusId(char *b, int n, int d) { (void)d; snprintf(b, (size_t)n, "0000:01:00.0"); return OK; }
int cuDevicePrimaryCtxRetain(void **c, int d) { (void)d; *c = &live; return OK; }
int cuDevicePrimaryCtxRelease_v2(int d) { (void)d; return OK; }
int cuCtxSetCurrent(void *c) { return c ? OK : BAD_VALUE; }
int cuMemAlloc_v2(uint64_t *p, size_t n) { void *m = malloc(n); *p = (uint64_t)(uintptr_t)m; live++; return m ? OK : NO_MEMORY; }
int cuMemFree_v2(uint64_t p) { free((void *)(uintptr_t)p); live--; return OK; }
int cuMemHostAlloc(void **p, size_t n, unsigned f) {
    const char *limit = getenv("STUB_PINNED_LIMIT");
    (void)f;
    *p = NULL;
    if (limit && n > strtoull(limit, NULL, 10)) return NO_MEMORY;
    pinned = malloc(n); pinned_len = n; *p = pinned; live++;
    return pinned ? OK : NO_MEMORY;
}
int cuMemFreeHost(void *p) { free(p); pinned = NULL; live--; return OK; }
int cuMemcpyHtoDAsync_v2(uint64_t d, const void *h, size_t n, void *s) { (void)s; return copy((void *)(uintptr_t)d, h, h, n, 0); }
int cuMemcpyDtoHAsync_v2(void *h, uint64_t d, size_t n, void *s) { (void)s; return copy(h, (void *)(uintptr_t)d, h, n, 1); }
int cuStreamCreate(void **s, unsigned f) { (void)f; *s = &pending; return OK; }
int cuStreamDestroy_v2(void *s) { (void)s; return OK; }
int cuStreamQuery(void *s) { (void)s; run_pending(); return OK; }
int cuStreamSynchronize(void *s) { (void)s; run_pending(); return OK; }

/* Resolved by the loader, never called by the tools under test. */
#define UNUSED(name) int name(void) { fprintf(stderr, "stub: %s called\n", #name); abort(); }
UNUSED(cuModuleLoadData) UNUSED(cuModuleGetFunction) UNUSED(cuModuleUnload)
UNUSED(cuEventCreate) UNUSED(cuEventRecord) UNUSED(cuEventSynchronize)
UNUSED(cuEventElapsedTime) UNUSED(cuEventDestroy_v2) UNUSED(cuLaunchKernel)
