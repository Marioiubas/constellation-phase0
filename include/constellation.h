/*
 * constellation.h - stable C ABI of the Constellation heterogeneous
 * multi-GPU runtime (v0.1). Implemented by crates/constellation-ffi
 * (libconstellation_ffi.{dylib,so,dll,a}). Worked examples, compiled and
 * run by `cargo test -p constellation-ffi`: examples/c/{devices,smoke,fault}.c.
 *
 * Conventions
 *  - Every fallible call returns cst_status; CST_OK (0) is success. Nonzero
 *    values equal constellation_core::Error::code(). The message of the
 *    last failure on the calling thread is available from cst_last_error().
 *  - Objects are opaque and owned by the caller once created; destroy them
 *    with the matching *_destroy. Destroy functions accept NULL.
 *  - Tensors are f32, row-major. Tensor ids are uint32_t handles local to a
 *    graph. Shapes are uint32_t arrays.
 *  - No call ever aborts the process on a missing driver: backends that are
 *    absent are reported as unavailable.
 *  - Extensibility (frozen rule): every struct passed across the boundary
 *    starts with `uint32_t struct_size`, which the CALLER sets to
 *    sizeof(the struct as it knows it). The library reads/writes only the
 *    first struct_size bytes and rejects struct_size smaller than the v1
 *    size with CST_ERR_INVALID_ARG. New fields are only ever APPENDED; new
 *    behaviour otherwise arrives only as new functions. Use the
 *    CST_INIT(type, var) macro to zero a struct and set its size.
 *  - Thread safety: a cst_context may be used from many threads at once
 *    (runs are serialized internally). A cst_graph is not thread-safe; use
 *    one per thread or synchronize. Destroying a context or graph while a
 *    call on it is in progress is undefined behaviour.
 */
#ifndef CONSTELLATION_H
#define CONSTELLATION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CST_ABI_VERSION 1

#include <string.h>
/* Zero a struct and set its struct_size field. */
#define CST_INIT(type, var) \
    do { memset(&(var), 0, sizeof(type)); (var).struct_size = (uint32_t)sizeof(type); } while (0)

typedef int32_t cst_status;
#define CST_OK                 0
#define CST_ERR_UNAVAILABLE    1
#define CST_ERR_UNSUPPORTED    2
#define CST_ERR_INVALID_GRAPH  3
#define CST_ERR_INVALID_ARG    4
#define CST_ERR_OUT_OF_MEMORY  5
#define CST_ERR_DEVICE         6
#define CST_ERR_KERNEL_COMPILE 7
#define CST_ERR_TIMEOUT        8
#define CST_ERR_STALE          9
#define CST_ERR_QUARANTINED    10
#define CST_ERR_NO_DEVICES     11
#define CST_ERR_IO             12
#define CST_ERR_INTERNAL       13
#define CST_ERR_PANIC          99

/* constellation_core::BackendKind::code() */
typedef enum cst_backend_kind {
    CST_BACKEND_CPU = 0,
    CST_BACKEND_METAL = 1,
    CST_BACKEND_CUDA = 2,
    CST_BACKEND_HIP = 3,
    CST_BACKEND_LEVEL_ZERO = 4,
    CST_BACKEND_VULKAN = 5,
    CST_BACKEND_D3D12 = 6
} cst_backend_kind;

/* constellation_core::DeviceKind::code() */
typedef enum cst_device_kind {
    CST_DEVICE_CPU = 0,
    CST_DEVICE_INTEGRATED_GPU = 1,
    CST_DEVICE_DISCRETE_GPU = 2,
    CST_DEVICE_VIRTUAL = 3
} cst_device_kind;

/* constellation_core::OpKind::code() (index in OpKind::ALL) */
typedef enum cst_op_kind {
    CST_OP_FILL = 0,         /* params[0] = value; shape required          */
    CST_OP_COPY = 1,
    CST_OP_ADD = 2,
    CST_OP_MUL = 3,
    CST_OP_SCALE = 4,        /* params[0] = alpha                          */
    CST_OP_SAXPY = 5,        /* params[0] = alpha; out = alpha*x + y       */
    CST_OP_RELU = 6,
    CST_OP_MATMUL = 7,       /* a[m,k] x b[k,n]                            */
    CST_OP_REDUCE_SUM = 8,   /* -> [1]                                     */
    CST_OP_SOFTMAX_ROWS = 9  /* rank-2 input                               */
} cst_op_kind;

typedef enum cst_schedule_mode {
    CST_SCHEDULE_AUTO = 0,               /* net-margin admission decides */
    CST_SCHEDULE_SINGLE_DEVICE = 1,      /* uses cst_run_options.device  */
    CST_SCHEDULE_FORCE_HETEROGENEOUS = 2
} cst_schedule_mode;

typedef struct cst_context cst_context;
typedef struct cst_graph cst_graph;

typedef struct cst_device_info {
    uint32_t struct_size;      /* = sizeof(cst_device_info)               */
    uint32_t id;               /* runtime device id                       */
    uint32_t backend;          /* cst_backend_kind                        */
    uint32_t kind;             /* cst_device_kind                         */
    uint32_t supported_ops;    /* bitmask: 1u << cst_op_kind              */
    uint64_t memory_bytes;
    uint32_t unified_memory;   /* 0/1                                     */
    uint32_t ordinal;          /* backend-local ordinal                   */
    uint32_t quarantined;      /* 0/1 (current state)                     */
    char name[128];            /* NUL-terminated, truncated               */
    char physical_id[64];      /* "" when unknown                         */
} cst_device_info;

typedef struct cst_backend_status {
    uint32_t struct_size;      /* = sizeof(cst_backend_status)            */
    uint32_t backend;          /* cst_backend_kind                        */
    uint32_t available;        /* 0/1                                     */
    uint32_t devices;
    char detail[256];          /* driver description or unavailable reason */
} cst_backend_status;

/* Caller-owned tensor buffer for inputs (read) and outputs (written). */
typedef struct cst_tensor_data {
    uint32_t tensor;           /* tensor id                               */
    float *data;
    size_t len;                /* elements                                */
} cst_tensor_data;

typedef struct cst_run_options {
    uint32_t struct_size;      /* = sizeof(cst_run_options)               */
    uint32_t mode;             /* cst_schedule_mode                       */
    uint32_t device;           /* for CST_SCHEDULE_SINGLE_DEVICE          */
    uint32_t timeout_ms;       /* per-submission deadline; 0 = default    */
    const uint32_t *devices;   /* allow-list of device ids; NULL = all    */
    size_t n_devices;
} cst_run_options;

typedef struct cst_run_report {
    uint32_t struct_size;      /* = sizeof(cst_run_report)                */
    double wall_time_s;
    double predicted_makespan_s;
    uint32_t devices_used;
    uint32_t cross_device_transfers;
    uint32_t admitted;         /* 1 if a heterogeneous plan was admitted  */
    uint32_t faults;
    uint32_t stale_rejected;
    uint64_t peak_bytes;
    uint64_t naive_bytes;
    uint32_t replans;
    uint32_t abandoned;
} cst_run_report;

/* Context creation options (cst_context_create_ex). */
typedef struct cst_context_options {
    uint32_t struct_size;      /* = sizeof(cst_context_options)           */
    /* Throttled virtual CPU devices, constellation_cpu::CpuConfig::parse
     * syntax ("2,4" or "slow:4,slower:8"); "" = none. Non-NULL overrides
     * the CONSTELLATION_VIRTUAL_CPUS environment variable; NULL uses it. */
    const char *virtual_cpus;
    /* Default per-submission deadline in ms; 0 = runtime default.        */
    uint32_t timeout_ms;
    /* Fault injection for testing (A5): "<device_index>:<after>:<fail|hang>"
     * wraps that device (index in probe order) with
     * constellation_core::FaultyDevice; NULL or "" = off. */
    const char *inject_fault;
    /* Comma list of backend names to probe ("metal,cpu"); NULL = all.     */
    const char *only_backends;
} cst_context_options;

/* ---- library ---------------------------------------------------------- */
uint32_t cst_abi_version(void);
/* Static NUL-terminated version string, e.g. "0.1.0". */
const char *cst_version(void);
/* Message of the last failed call on this thread ("" if none). Successful
 * calls do not clear it. Valid until the next failing call on this thread. */
const char *cst_last_error(void);

/* ---- context ---------------------------------------------------------- */
/* Probe every compiled backend. Fails with CST_ERR_NO_DEVICES only if no
 * backend (not even CPU) is usable. */
cst_status cst_context_create(cst_context **out);
/* As cst_context_create, with options (opts may be NULL = defaults). */
cst_status cst_context_create_ex(const cst_context_options *opts, cst_context **out);
void cst_context_destroy(cst_context *ctx);
size_t cst_device_count(const cst_context *ctx);
cst_status cst_device_info_get(const cst_context *ctx, size_t index, cst_device_info *out);
size_t cst_backend_count(const cst_context *ctx);
cst_status cst_backend_status_get(const cst_context *ctx, size_t index, cst_backend_status *out);
/* Run quick calibration of every device (cost model + links). Returns
 * CST_ERR_DEVICE if it failed on any device (see cst_last_error); the
 * others are calibrated and the context stays usable. */
cst_status cst_calibrate(cst_context *ctx);
/* Lift the quarantine of a device (its generation is not rolled back) and
 * free the memory its earlier work left behind. If the device fails at that,
 * the error is returned and it is quarantined again; calling again is safe. */
cst_status cst_device_restore(cst_context *ctx, uint32_t device);

/* ---- graph ------------------------------------------------------------ */
cst_status cst_graph_create(cst_graph **out);
void cst_graph_destroy(cst_graph *g);
cst_status cst_graph_input(cst_graph *g, const char *name, const uint32_t *shape, size_t rank,
                           uint32_t *out_tensor);
/* Append an op. `shape`/`rank` only for CST_OP_FILL (else NULL/0). */
cst_status cst_graph_op(cst_graph *g, uint32_t op, const uint32_t *inputs, size_t n_inputs,
                        const float *params, size_t n_params, const uint32_t *shape, size_t rank,
                        uint32_t *out_tensor);
cst_status cst_graph_output(cst_graph *g, uint32_t tensor);
/* Number of elements of a tensor. */
cst_status cst_graph_tensor_len(const cst_graph *g, uint32_t tensor, size_t *out_len);

/* ---- execution -------------------------------------------------------- */
/* Execute. `opts->struct_size` / `report->struct_size` must be set by the
 * caller (CST_INIT). `inputs` must cover every graph input; `outputs` lists the
 * tensors to read back (each must be a graph output) with caller buffers of
 * exactly the tensor's length. `opts` and `report` may be NULL. */
cst_status cst_run(cst_context *ctx, const cst_graph *g, const cst_tensor_data *inputs, size_t n_inputs,
                   cst_tensor_data *outputs, size_t n_outputs, const cst_run_options *opts,
                   cst_run_report *report);

#ifdef __cplusplus
}
#endif
#endif /* CONSTELLATION_H */
