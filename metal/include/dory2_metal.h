#ifndef DORY2_METAL_H
#define DORY2_METAL_H

#include "dory2_common.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Pure-C11 Metal 4 runtime wrapper for Apple M5 Pro (64 GiB unified memory)
 * ZERO .m/.mm/.py, ZERO Obj-C blocks, ZERO MLX/ggml/llama.cpp/PyTorch/ONNX.
 * Drives Metal.framework via <objc/runtime.h> + <objc/message.h> directly.
 *
 * macOS 26.5 / M5 Pro scar-tissue invariants baked in:
 *   1. Default to MTLCommandQueue (avoids MTL4CommandQueue silent watchdog abort)
 *      paired with MTLLanguageVersion4_0 shaders (NAX matmul2d) and real
 *      GPUStartTime/GPUEndTime + MTLCommandBuffer.error checks.
 *   2. Avoid MTLResidencySet requestResidency on MTLCommandQueue (per-CB
 *      setBuffer: avoids +8.99 GiB compressor churn and -7.5% DRAM BW).
 *   3. Shared buffers >= 1 MiB use mmap(MAP_PRIVATE|MAP_ANON) +
 *      newBufferWithBytesNoCopy: so release+munmap immediately frees phys_footprint.
 *   4. Enforce 16 KiB Apple Silicon page alignment before newBufferWithBytesNoCopy:.
 *   5. Chunk F_RDADVISE strictly at <= 512 MiB (prevents int32_t ra_count overflow).
 *   6. Guard empty CB commits (encoder_count == 0).
 * -------------------------------------------------------------------------- */

#define DORY2_METAL_MAX_BUFFERS_BIND 31u
#define DORY2_METAL_PAGE_BYTES       16384u
#define DORY2_METAL_RDADVISE_CHUNK   (512ULL * 1024ULL * 1024ULL)

typedef struct dory2_metal_ctx   dory2_metal_ctx_t;
typedef struct dory2_metal_buf   dory2_metal_buf_t;
typedef struct dory2_metal_pipe  dory2_metal_pipe_t;
typedef struct dory2_metal_cmd   dory2_metal_cmd_t;
typedef struct dory2_metal_event dory2_metal_event_t;
typedef struct dory2_metal_enc   dory2_metal_enc_t;

typedef struct dory2_metal_caps {
    char     device_name[128];
    uint32_t gpu_core_count;
    uint32_t apple_gpu_family;
    bool     has_unified_memory;
    bool     has_metal4;
    bool     has_nax_tensor_ops;
    bool     has_system_scope_fence;
    uint64_t physical_mem_bytes;
    uint64_t recommended_working_set;
    uint64_t max_buffer_length;
    uint64_t max_threadgroup_mem_bytes;
    uint32_t max_threads_per_tg;
    uint32_t macos_major;
    uint32_t macos_minor;
} dory2_metal_caps_t;

typedef enum dory2_mem_flags {
    DORY2_MEM_SHARED      = 0,
    DORY2_MEM_PRIVATE     = 1,
    DORY2_MEM_NOCOPY_RO   = 2,
    DORY2_MEM_NOCOPY_RW   = 3,
    DORY2_MEM_TRACKED_OFF = (1u << 8)
} dory2_mem_flags_t;

typedef struct dory2_dim3 {
    uint32_t x;
    uint32_t y;
    uint32_t z;
} dory2_dim3_t;

static inline dory2_dim3_t dory2_d3(uint32_t x, uint32_t y, uint32_t z) {
    dory2_dim3_t d = { x, y, z };
    return d;
}

typedef struct dory2_metal_compile_opts {
    const char *extra_flags;     /* e.g. "-DDORY2_HAS_SYSTEM_SCOPE_FENCE=1" */
    bool        fast_math;       /* false -> MTLMathModeSafe */
    bool        use_metal4_lang; /* true -> MTLLanguageVersion4_0 */
} dory2_metal_compile_opts_t;

typedef struct dory2_metal_fn_const {
    uint32_t    index;
    uint32_t    type;            /* 0=bool, 1=int32, 2=uint32, 3=float */
    const void *value;
} dory2_metal_fn_const_t;

typedef struct dory2_metal_sys_env {
    uint64_t free_ram_bytes;
    uint64_t inactive_ram_bytes;
    uint64_t swap_total_bytes;
    uint64_t swap_used_bytes;
    uint64_t rss_bytes;
    uint64_t phys_footprint_bytes;
    int32_t  thermal_state;      /* 0=nominal, 1=fair, 2=serious, 3=critical */
} dory2_metal_sys_env_t;

/* Context lifecycle */
dory2_status_t dory2_metal_init(dory2_metal_ctx_t **out_ctx, uint64_t mem_budget_bytes);
void           dory2_metal_destroy(dory2_metal_ctx_t *ctx);
const dory2_metal_caps_t *dory2_metal_caps(const dory2_metal_ctx_t *ctx);
void           dory2_metal_set_mem_budget(dory2_metal_ctx_t *ctx, uint64_t mem_budget_bytes);

/* Buffer allocation (enforces mem_budget_bytes when > 0), mmap wrap, residency */
dory2_status_t dory2_metal_buf_alloc(dory2_metal_ctx_t *ctx, size_t size, uint32_t flags, dory2_metal_buf_t **out_buf);
dory2_status_t dory2_metal_buf_wrap_nocopy(dory2_metal_ctx_t *ctx, void *aligned_ptr, size_t aligned_len, bool readonly, dory2_metal_buf_t **out_buf);
void           dory2_metal_buf_free(dory2_metal_ctx_t *ctx, dory2_metal_buf_t *buf);
void          *dory2_metal_buf_ptr(const dory2_metal_buf_t *buf);
uint64_t       dory2_metal_buf_gpu_addr(const dory2_metal_buf_t *buf);
size_t         dory2_metal_buf_size(const dory2_metal_buf_t *buf);

dory2_status_t dory2_metal_buf_write(dory2_metal_buf_t *dst, size_t dst_off, const void *src, size_t len);
dory2_status_t dory2_metal_buf_read(void *dst, const dory2_metal_buf_t *src, size_t src_off, size_t len);
dory2_status_t dory2_metal_residency_kick_release(dory2_metal_ctx_t *ctx);

/* Shader loading: runtime MSL 4.0 compile (CLT 26.5) OR precompiled .metallib */
dory2_status_t dory2_metal_compile_library_file(
    dory2_metal_ctx_t                *ctx,
    const char                       *lib_name,
    const char                       *msl_path,
    const char                       *include_dir,
    const dory2_metal_compile_opts_t *opts);

dory2_status_t dory2_metal_compile_library_src(
    dory2_metal_ctx_t                *ctx,
    const char                       *lib_name,
    const char                       *msl_src,
    const dory2_metal_compile_opts_t *opts);

dory2_status_t dory2_metal_load_metallib_file(
    dory2_metal_ctx_t *ctx,
    const char        *lib_name,
    const char        *metallib_path);

dory2_status_t dory2_metal_get_pipeline(
    dory2_metal_ctx_t   *ctx,
    const char          *lib_name,
    const char          *fn_name,
    uint32_t             max_threads_per_tg,
    dory2_metal_pipe_t **out_pipe);

dory2_status_t dory2_metal_get_pipeline_fc(
    dory2_metal_ctx_t            *ctx,
    const char                   *lib_name,
    const char                   *fn_name,
    const dory2_metal_fn_const_t *consts,
    size_t                        n_consts,
    uint32_t                      max_threads_per_tg,
    dory2_metal_pipe_t          **out_pipe);

/* Events */
dory2_status_t dory2_metal_event_create(dory2_metal_ctx_t *ctx, dory2_metal_event_t **out_ev);
void           dory2_metal_event_destroy(dory2_metal_event_t *ev);
uint64_t       dory2_metal_event_value(const dory2_metal_event_t *ev);
void           dory2_metal_event_signal_cpu(dory2_metal_event_t *ev, uint64_t val);
bool           dory2_metal_event_wait_cpu(dory2_metal_event_t *ev, uint64_t val, uint64_t timeout_ns);

/* Command recording */
dory2_status_t dory2_metal_cmd_begin(dory2_metal_ctx_t *ctx, dory2_metal_cmd_t **out_cmd);
dory2_status_t dory2_metal_cmd_begin_compute(dory2_metal_cmd_t *cmd, bool concurrent, dory2_metal_enc_t **out_enc);
void           dory2_metal_enc_set_pipe(dory2_metal_enc_t *enc, dory2_metal_pipe_t *pipe);
void           dory2_metal_enc_set_buf(dory2_metal_enc_t *enc, uint32_t slot, dory2_metal_buf_t *buf, size_t offset);
void           dory2_metal_enc_set_bytes(dory2_metal_enc_t *enc, uint32_t slot, const void *data, size_t len);
void           dory2_metal_enc_set_tg_mem(dory2_metal_enc_t *enc, uint32_t index, size_t bytes);
void           dory2_metal_enc_barrier(dory2_metal_enc_t *enc);
void           dory2_metal_enc_dispatch(dory2_metal_enc_t *enc, dory2_dim3_t grid_tgs, dory2_dim3_t tg_threads);
void           dory2_metal_enc_end(dory2_metal_enc_t *enc);

typedef struct dory2_metal_copy_desc {
    dory2_metal_buf_t *src;
    size_t             src_off;
    dory2_metal_buf_t *dst;
    size_t             dst_off;
    size_t             len;
} dory2_metal_copy_desc_t;

dory2_status_t dory2_metal_cmd_copy(
    dory2_metal_cmd_t *cmd,
    dory2_metal_buf_t *src, size_t src_off,
    dory2_metal_buf_t *dst, size_t dst_off,
    size_t len);
dory2_status_t dory2_metal_cmd_copy_batch(
    dory2_metal_cmd_t             *cmd,
    const dory2_metal_copy_desc_t *copies,
    size_t                         n_copies);
dory2_status_t dory2_metal_cmd_wait_event(dory2_metal_cmd_t *cmd, dory2_metal_event_t *ev, uint64_t val);
dory2_status_t dory2_metal_cmd_signal_event(dory2_metal_cmd_t *cmd, dory2_metal_event_t *ev, uint64_t val);
dory2_status_t dory2_metal_cmd_commit(dory2_metal_cmd_t *cmd, bool wait_completed);
dory2_status_t dory2_metal_cmd_wait(dory2_metal_cmd_t *cmd);
double         dory2_metal_cmd_gpu_time_ms(const dory2_metal_cmd_t *cmd);
dory2_status_t dory2_metal_cmd_error_status(const dory2_metal_cmd_t *cmd);
void           dory2_metal_cmd_release(dory2_metal_cmd_t *cmd);

/* Telemetry & OS memory/storage advice */
uint64_t       dory2_metal_allocated_bytes(const dory2_metal_ctx_t *ctx);
uint64_t       dory2_metal_budget_bytes(const dory2_metal_ctx_t *ctx);
uint64_t       dory2_metal_driver_alloc_bytes(const dory2_metal_ctx_t *ctx);
void           dory2_metal_query_sys_env(dory2_metal_sys_env_t *out);
void           dory2_metal_advise_file_read(int fd, uint64_t offset, uint64_t len);
void           dory2_metal_offload_region(void *aligned_ptr, size_t aligned_len);
void           dory2_metal_onload_region(int fd, uint64_t file_off, void *aligned_ptr, size_t aligned_len, bool writable);
bool           dory2_metal_query_low_power_mode(void);

#ifdef __cplusplus
}
#endif

#endif /* DORY2_METAL_H */
