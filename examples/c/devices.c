/*
 * devices.c - C ABI example: versioning, context creation, device and
 * backend enumeration, graph construction and argument-validation error
 * paths. Does not execute a graph (see smoke.c). Exits 0 on success.
 */
#include "cst_check.h"

#include <string.h>

int main(void) {
    CHECK(cst_abi_version() == CST_ABI_VERSION, "abi %u", cst_abi_version());
    CHECK(cst_version() != NULL && cst_version()[0] != '\0', "empty version");
    printf("constellation %s (abi %u)\n", cst_version(), cst_abi_version());

    /* NULL handles / out pointers are rejected, never crash. */
    CHECK(cst_context_create(NULL) == CST_ERR_INVALID_ARG, "NULL out");
    CHECK(cst_last_error()[0] != '\0', "no last error after failure");
    CHECK(cst_device_count(NULL) == 0, "count(NULL)");
    CHECK(cst_calibrate(NULL) == CST_ERR_INVALID_ARG, "calibrate(NULL)");
    cst_context_destroy(NULL);
    cst_graph_destroy(NULL);

    /* struct_size smaller than v1 is rejected (frozen extensibility rule). */
    cst_context_options bad;
    CST_INIT(cst_context_options, bad);
    bad.struct_size = 4;
    cst_context *ctx = (cst_context *)0x1;
    CHECK(cst_context_create_ex(&bad, &ctx) == CST_ERR_INVALID_ARG, "small struct_size");
    CHECK(ctx == NULL, "out not cleared on failure");

    /* Malformed options are rejected. */
    cst_context_options o;
    CST_INIT(cst_context_options, o);
    o.inject_fault = "0:x:explode";
    CHECK(cst_context_create_ex(&o, &ctx) == CST_ERR_INVALID_ARG, "bad inject_fault");
    CST_INIT(cst_context_options, o);
    o.only_backends = "not-a-backend";
    CHECK(cst_context_create_ex(&o, &ctx) == CST_ERR_INVALID_ARG, "bad only_backends");

    /* Real context: every compiled backend + one throttled virtual CPU. */
    CST_INIT(cst_context_options, o);
    o.virtual_cpus = "slow:3";
    MUST(cst_context_create_ex(&o, &ctx));
    size_t nd = cst_device_count(ctx);
    size_t nb = cst_backend_count(ctx);
    printf("%zu devices, %zu backends\n", nd, nb);
    CHECK(nd >= 2, "expected real CPU + virtual CPU, got %zu", nd);
    print_devices(ctx);

    int saw_cpu = 0, saw_virtual = 0;
    for (size_t i = 0; i < nd; i++) {
        cst_device_info info;
        CST_INIT(cst_device_info, info);
        MUST(cst_device_info_get(ctx, i, &info));
        CHECK(info.id == (uint32_t)i, "id %u at index %zu", info.id, i);
        CHECK(info.supported_ops != 0, "device %zu supports no ops", i);
        CHECK(info.name[0] != '\0', "device %zu has no name", i);
        CHECK(info.quarantined == 0, "fresh device %zu quarantined", i);
        saw_cpu |= info.backend == CST_BACKEND_CPU && info.kind == CST_DEVICE_CPU;
        saw_virtual |= info.kind == CST_DEVICE_VIRTUAL;
    }
    CHECK(saw_cpu && saw_virtual, "cpu=%d virtual=%d", saw_cpu, saw_virtual);

    int cpu_available = 0;
    for (size_t i = 0; i < nb; i++) {
        cst_backend_status s;
        CST_INIT(cst_backend_status, s);
        MUST(cst_backend_status_get(ctx, i, &s));
        printf("  backend %-10s available=%u devices=%u  %s\n", backend_name(s.backend),
               s.available, s.devices, s.detail);
        if (s.backend == CST_BACKEND_CPU) cpu_available = (int)s.available;
        if (!s.available) CHECK(s.devices == 0, "unavailable backend with devices");
    }
    CHECK(cpu_available, "CPU backend not available");
#ifdef __APPLE__
    {
        int metal = 0;
        for (size_t i = 0; i < nb; i++) {
            cst_backend_status s;
            CST_INIT(cst_backend_status, s);
            MUST(cst_backend_status_get(ctx, i, &s));
            if (s.backend == CST_BACKEND_METAL) metal = (int)s.available;
        }
        printf("  metal available on this Mac: %d\n", metal);
    }
#endif

    cst_device_info info;
    CST_INIT(cst_device_info, info);
    CHECK(cst_device_info_get(ctx, nd, &info) == CST_ERR_INVALID_ARG, "index out of range");
    info.struct_size = 8;
    CHECK(cst_device_info_get(ctx, 0, &info) == CST_ERR_INVALID_ARG, "small device_info");
    CHECK(cst_device_restore(ctx, 9999) == CST_ERR_INVALID_ARG, "restore unknown device");
    CHECK(cst_device_restore(ctx, 0) == CST_OK, "restore healthy device");

    /* Graph construction and its validation errors. */
    cst_graph *g = NULL;
    MUST(cst_graph_create(&g));
    uint32_t shape_a[2] = {8, 16}, shape_b[1] = {32}, a, b, t;
    MUST(cst_graph_input(g, "a", shape_a, 2, &a));
    MUST(cst_graph_input(g, "b", shape_b, 1, &b));
    uint32_t ab[2] = {a, b};
    CHECK(cst_graph_op(g, CST_OP_ADD, ab, 2, NULL, 0, NULL, 0, &t) != CST_OK, "shape mismatch");
    CHECK(cst_graph_op(g, CST_OP_ADD, &a, 1, NULL, 0, NULL, 0, &t) == CST_ERR_INVALID_ARG, "arity");
    CHECK(cst_graph_op(g, CST_OP_SCALE, &a, 1, NULL, 0, NULL, 0, &t) == CST_ERR_INVALID_ARG,
          "scale without alpha");
    CHECK(cst_graph_op(g, 42, &a, 1, NULL, 0, NULL, 0, &t) == CST_ERR_INVALID_ARG, "bad op code");
    CHECK(cst_graph_op(g, CST_OP_FILL, NULL, 0, NULL, 0, shape_b, 1, &t) == CST_ERR_INVALID_ARG,
          "fill without value");
    float half = 0.5f;
    CHECK(cst_graph_op(g, CST_OP_FILL, NULL, 0, &half, 1, NULL, 0, &t) == CST_ERR_INVALID_ARG,
          "fill without shape");
    uint32_t aa[2] = {a, a};
    MUST(cst_graph_op(g, CST_OP_MUL, aa, 2, NULL, 0, NULL, 0, &t));
    size_t len = 0;
    MUST(cst_graph_tensor_len(g, t, &len));
    CHECK(len == 128, "len %zu", len);
    CHECK(cst_graph_tensor_len(g, 999, &len) == CST_ERR_INVALID_ARG, "unknown tensor");
    CHECK(cst_graph_output(g, 999) != CST_OK, "unknown output");
    MUST(cst_graph_output(g, t));

    /* Run-time argument errors (no execution happens). */
    float abuf[128] = {0}, out[128];
    cst_tensor_data in[1] = {{a, abuf, 128}};
    cst_tensor_data o1[1] = {{t, out, 128}};
    CHECK(cst_run(ctx, g, NULL, 0, o1, 1, NULL, NULL) == CST_ERR_INVALID_ARG, "missing input");
    cst_tensor_data short_in[1] = {{a, abuf, 7}};
    CHECK(cst_run(ctx, g, short_in, 1, o1, 1, NULL, NULL) == CST_ERR_INVALID_ARG, "short input");
    cst_tensor_data bad_out[1] = {{a, out, 128}};
    CHECK(cst_run(ctx, g, in, 1, bad_out, 1, NULL, NULL) == CST_ERR_INVALID_ARG, "non-output");
    cst_run_options ro;
    CST_INIT(cst_run_options, ro);
    ro.struct_size = 4;
    CHECK(cst_run(ctx, g, in, 1, o1, 1, &ro, NULL) == CST_ERR_INVALID_ARG, "small run_options");
    CST_INIT(cst_run_options, ro);
    ro.mode = 77;
    CHECK(cst_run(ctx, g, in, 1, o1, 1, &ro, NULL) == CST_ERR_INVALID_ARG, "bad mode");

    cst_graph_destroy(g);
    cst_context_destroy(ctx);
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("devices.c: OK\n");
    return 0;
}
