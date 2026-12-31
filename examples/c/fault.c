/*
 * fault.c - C ABI fault-tolerance example (A5 through the ABI): a device
 * wrapped with fault injection hangs (or fails) mid-graph; the run must
 * still return the correct result on the remaining device, report the
 * fault and the stale late completion, and leave the device quarantined
 * until cst_device_restore. Uses only CPU devices so it runs anywhere.
 * Exits 0 on success.
 */
#include "cst_check.h"

#include <string.h>

enum { L = 2048 };

static float a[L], b[L], want[L];

static cst_graph *build(uint32_t *ia, uint32_t *ib, uint32_t *out) {
    cst_graph *g = NULL;
    MUST(cst_graph_create(&g));
    uint32_t sv[1] = {L};
    MUST(cst_graph_input(g, "a", sv, 1, ia));
    MUST(cst_graph_input(g, "b", sv, 1, ib));
    const float alpha = 0.25f, two = 2.0f;
    uint32_t t, ins[2] = {*ia, *ib};
    MUST(cst_graph_op(g, CST_OP_ADD, ins, 2, NULL, 0, NULL, 0, &t));         /* a + b      */
    MUST(cst_graph_op(g, CST_OP_RELU, &t, 1, NULL, 0, NULL, 0, &t));         /* relu       */
    MUST(cst_graph_op(g, CST_OP_SCALE, &t, 1, &two, 1, NULL, 0, &t));        /* * 2        */
    uint32_t s[2] = {*ia, t};
    MUST(cst_graph_op(g, CST_OP_SAXPY, s, 2, &alpha, 1, NULL, 0, &t));      /* .25a + t   */
    uint32_t m[2] = {t, *ib};
    MUST(cst_graph_op(g, CST_OP_MUL, m, 2, NULL, 0, NULL, 0, out));          /* * b        */
    MUST(cst_graph_output(g, *out));
    for (size_t i = 0; i < L; i++) {
        float r = a[i] + b[i];
        r = r > 0 ? r : 0;
        want[i] = (0.25f * a[i] + 2.0f * r) * b[i];
    }
    return g;
}

static void scenario(const char *fault, int expect_stale) {
    printf("scenario inject_fault=%s\n", fault);
    cst_context_options o;
    CST_INIT(cst_context_options, o);
    o.only_backends = "cpu";
    o.virtual_cpus = "spare:2";
    o.inject_fault = fault; /* device 0 = the real CPU device */
    o.timeout_ms = 300;
    cst_context *ctx = NULL;
    MUST(cst_context_create_ex(&o, &ctx));
    CHECK(cst_device_count(ctx) == 2, "devices %zu", cst_device_count(ctx));
    print_devices(ctx);

    uint32_t ia, ib, io;
    cst_graph *g = build(&ia, &ib, &io);
    float got[L];
    memset(got, 0, sizeof got);
    cst_tensor_data in[2] = {{ia, a, L}, {ib, b, L}};
    cst_tensor_data out[1] = {{io, got, L}};
    cst_run_options ro;
    CST_INIT(cst_run_options, ro);
    ro.mode = CST_SCHEDULE_SINGLE_DEVICE; /* everything starts on the faulty device */
    ro.device = 0;
    cst_run_report rep;
    CST_INIT(cst_run_report, rep);
    cst_status s = cst_run(ctx, g, in, 2, out, 1, &ro, &rep);
    CHECK(s == CST_OK, "faulted run -> %d", (int)s);
    if (s == CST_OK) {
        print_report(fault, &rep);
        CHECK(close_enough(got, want, L, 1e-5f, 1e-5f, "recovered result"), "%s", fault);
        CHECK(rep.faults >= 1, "faults %u", rep.faults);
        CHECK(rep.replans >= 1, "replans %u", rep.replans);
        if (expect_stale) CHECK(rep.stale_rejected >= 1, "stale_rejected %u", rep.stale_rejected);
    }

    cst_device_info info;
    CST_INIT(cst_device_info, info);
    MUST(cst_device_info_get(ctx, 0, &info));
    CHECK(info.quarantined == 1, "device 0 not quarantined after fault");

    /* A run restricted to the healthy device works while 0 is quarantined. */
    uint32_t healthy = 1;
    CST_INIT(cst_run_options, ro);
    ro.devices = &healthy;
    ro.n_devices = 1;
    memset(got, 0, sizeof got);
    CHECK(cst_run(ctx, g, in, 2, out, 1, &ro, NULL) == CST_OK, "healthy-only run");
    CHECK(close_enough(got, want, L, 1e-5f, 1e-5f, "healthy-only result"), "%s", fault);

    CHECK(cst_device_restore(ctx, 0) == CST_OK, "restore");
    CST_INIT(cst_device_info, info);
    MUST(cst_device_info_get(ctx, 0, &info));
    CHECK(info.quarantined == 0, "device 0 still quarantined after restore");

    cst_graph_destroy(g);
    cst_context_destroy(ctx);
}

/* A device that fails during calibration must not be reported as success. */
static void calibration_failure(void) {
    cst_context_options o;
    CST_INIT(cst_context_options, o);
    o.only_backends = "cpu";
    o.virtual_cpus = "spare:2";
    o.inject_fault = "1:0:fail";
    cst_context *ctx = NULL;
    MUST(cst_context_create_ex(&o, &ctx));
    CHECK(cst_calibrate(ctx) == CST_ERR_DEVICE, "calibrate with a failing device");
    CHECK(strstr(cst_last_error(), "calibration failed") != NULL, "%s", cst_last_error());
    cst_context_destroy(ctx);
}

int main(void) {
    require_abi();
    test_data(a, L, 11);
    test_data(b, L, 12);
    scenario("0:1:hang", 1);
    scenario("0:1:fail", 0);
    calibration_failure();
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("fault.c: OK\n");
    return 0;
}
