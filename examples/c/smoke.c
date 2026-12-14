/*
 * smoke.c - C ABI acceptance example (A7): create a context, enumerate
 * devices, build a multi-op graph covering every op, run it heterogeneously
 * (forced), automatically and on a single device, and check each result
 * against a CPU reference computed here. Exits 0 on success.
 */
#include "cst_check.h"

#include <string.h>

enum { M = 64, K = 96, N = 48, L = 4096 };

typedef struct {
    uint32_t x, w, a, b;       /* inputs  */
    uint32_t soft, total, sum; /* outputs */
} graph_ids;

static uint32_t op1(cst_graph *g, uint32_t op, uint32_t in, const float *p) {
    uint32_t t;
    MUST(cst_graph_op(g, op, &in, 1, p, p ? 1 : 0, NULL, 0, &t));
    return t;
}

static uint32_t op2(cst_graph *g, uint32_t op, uint32_t a, uint32_t b, const float *p) {
    uint32_t t, ins[2] = {a, b};
    MUST(cst_graph_op(g, op, ins, 2, p, p ? 1 : 0, NULL, 0, &t));
    return t;
}

/* soft  = softmax_rows(relu(x @ w))
 * c     = saxpy(0.5, a, b);  d = scale(c * a, 2) + copy(b)
 * sum   = d + fill(1.5);     total = reduce_sum(d)                       */
static cst_graph *build(graph_ids *id) {
    cst_graph *g = NULL;
    MUST(cst_graph_create(&g));
    uint32_t sx[2] = {M, K}, sw[2] = {K, N}, sv[1] = {L};
    MUST(cst_graph_input(g, "x", sx, 2, &id->x));
    MUST(cst_graph_input(g, "w", sw, 2, &id->w));
    MUST(cst_graph_input(g, "a", sv, 1, &id->a));
    MUST(cst_graph_input(g, "b", sv, 1, &id->b));
    uint32_t h = op1(g, CST_OP_RELU, op2(g, CST_OP_MATMUL, id->x, id->w, NULL), NULL);
    id->soft = op1(g, CST_OP_SOFTMAX_ROWS, h, NULL);
    const float half = 0.5f, two = 2.0f, fill = 1.5f;
    uint32_t c = op2(g, CST_OP_SAXPY, id->a, id->b, &half);
    uint32_t e = op1(g, CST_OP_SCALE, op2(g, CST_OP_MUL, c, id->a, NULL), &two);
    uint32_t d = op2(g, CST_OP_ADD, e, op1(g, CST_OP_COPY, id->b, NULL), NULL);
    uint32_t f;
    MUST(cst_graph_op(g, CST_OP_FILL, NULL, 0, &fill, 1, sv, 1, &f));
    id->sum = op2(g, CST_OP_ADD, d, f, NULL);
    id->total = op1(g, CST_OP_REDUCE_SUM, d, NULL);
    MUST(cst_graph_output(g, id->soft));
    MUST(cst_graph_output(g, id->total));
    MUST(cst_graph_output(g, id->sum));
    return g;
}

static float x[M * K], w[K * N], a[L], b[L];
static float want_soft[M * N], want_sum[L], want_total;

static void reference(void) {
    ref_matmul(x, w, want_soft, M, K, N);
    for (size_t i = 0; i < M * N; i++) want_soft[i] = want_soft[i] > 0 ? want_soft[i] : 0;
    ref_softmax_rows(want_soft, M, N);
    double t = 0.0;
    for (size_t i = 0; i < L; i++) {
        float c = 0.5f * a[i] + b[i];
        float d = 2.0f * (c * a[i]) + b[i];
        want_sum[i] = d + 1.5f;
        t += d;
    }
    want_total = (float)t;
}

static void run_and_check(cst_context *ctx, const cst_graph *g, const graph_ids *id,
                          uint32_t mode, uint32_t device, const char *label,
                          cst_run_report *rep) {
    static float soft[M * N], sum[L], total;
    memset(soft, 0, sizeof soft);
    memset(sum, 0, sizeof sum);
    total = 0;
    cst_tensor_data in[4] = {{id->x, x, M * K}, {id->w, w, K * N}, {id->a, a, L}, {id->b, b, L}};
    cst_tensor_data out[3] = {{id->soft, soft, M * N}, {id->total, &total, 1}, {id->sum, sum, L}};
    cst_run_options opts;
    CST_INIT(cst_run_options, opts);
    opts.mode = mode;
    opts.device = device;
    CST_INIT(cst_run_report, *rep);
    cst_status s = cst_run(ctx, g, in, 4, out, 3, &opts, rep);
    CHECK(s == CST_OK, "%s: cst_run -> %d", label, (int)s);
    if (s != CST_OK) return;
    print_report(label, rep);
    CHECK(close_enough(soft, want_soft, M * N, 1e-4f, 1e-5f, "softmax(relu(matmul))"), "%s", label);
    CHECK(close_enough(sum, want_sum, L, 1e-5f, 1e-5f, "elementwise chain"), "%s", label);
    CHECK(close_enough(&total, &want_total, 1, 1e-4f, 1e-3f, "reduce_sum"), "%s", label);
    CHECK(rep->devices_used >= 1, "%s: devices_used %u", label, rep->devices_used);
    CHECK(rep->faults == 0 && rep->stale_rejected == 0, "%s: unexpected faults", label);
    CHECK(rep->peak_bytes <= rep->naive_bytes, "%s: peak %llu > naive %llu", label,
          (unsigned long long)rep->peak_bytes, (unsigned long long)rep->naive_bytes);
}

int main(void) {
    printf("constellation %s (abi %u)\n", cst_version(), cst_abi_version());
    CHECK(cst_abi_version() == CST_ABI_VERSION, "abi mismatch");

    cst_context_options o;
    CST_INIT(cst_context_options, o);
    o.virtual_cpus = "slow:3"; /* guarantees >= 2 dissimilar devices */
    cst_context *ctx = NULL;
    MUST(cst_context_create_ex(&o, &ctx));
    size_t nd = cst_device_count(ctx);
    printf("%zu devices:\n", nd);
    print_devices(ctx);
    CHECK(nd >= 2, "need >= 2 devices, got %zu", nd);

    test_data(x, M * K, 1);
    test_data(w, K * N, 2);
    test_data(a, L, 3);
    test_data(b, L, 4);
    reference();

    graph_ids id;
    cst_graph *g = build(&id);
    cst_run_report rep;

    run_and_check(ctx, g, &id, CST_SCHEDULE_FORCE_HETEROGENEOUS, 0, "forced-hetero", &rep);
    if (nd >= 2) CHECK(rep.devices_used >= 2, "forced plan used %u device(s)", rep.devices_used);

    run_and_check(ctx, g, &id, CST_SCHEDULE_AUTO, 0, "auto", &rep);

    for (size_t i = 0; i < nd; i++) {
        char label[32];
        snprintf(label, sizeof label, "single-device-%zu", i);
        run_and_check(ctx, g, &id, CST_SCHEDULE_SINGLE_DEVICE, (uint32_t)i, label, &rep);
        CHECK(rep.devices_used == 1, "%s used %u devices", label, rep.devices_used);
    }

    /* Allow-list: restrict the run to the last device only. */
    {
        float soft[M * N], sum[L], total;
        uint32_t only = (uint32_t)(nd - 1);
        cst_tensor_data in[4] = {{id.x, x, M * K}, {id.w, w, K * N}, {id.a, a, L}, {id.b, b, L}};
        cst_tensor_data out[3] = {{id.soft, soft, M * N}, {id.total, &total, 1}, {id.sum, sum, L}};
        cst_run_options opts;
        CST_INIT(cst_run_options, opts);
        opts.mode = CST_SCHEDULE_FORCE_HETEROGENEOUS;
        opts.devices = &only;
        opts.n_devices = 1;
        CST_INIT(cst_run_report, rep);
        cst_status s = cst_run(ctx, g, in, 4, out, 3, &opts, &rep);
        CHECK(s == CST_OK, "allow-list run -> %d", (int)s);
        if (s == CST_OK) {
            CHECK(rep.devices_used == 1, "allow-list used %u devices", rep.devices_used);
            CHECK(close_enough(sum, want_sum, L, 1e-5f, 1e-5f, "allow-list sum"), "allow-list");
        }
    }

    /* Calibration refines the cost model; a run afterwards still matches. */
    CHECK(cst_calibrate(ctx) == CST_OK, "calibrate");
    run_and_check(ctx, g, &id, CST_SCHEDULE_AUTO, 0, "auto-after-calibrate", &rep);

    cst_graph_destroy(g);
    cst_context_destroy(ctx);
    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("smoke.c: OK\n");
    return 0;
}
