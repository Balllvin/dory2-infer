#define _DARWIN_C_SOURCE 1

#include "dory2_metal.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <fcntl.h>
#include <libproc.h>
#include <mach/mach.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>

extern id MTLCreateSystemDefaultDevice(void);

typedef struct dory2_mtl_size {
    uint64_t width;
    uint64_t height;
    uint64_t depth;
} dory2_mtl_size_t;

#define D2_MTL_LANG_V4_0        (4UL << 16)
#define D2_MTL_LANG_V3_2        ((3UL << 16) | 2UL)
#define D2_MTL_MATH_MODE_SAFE   0L
#define D2_MTL_MATH_MODE_FAST   2L
#define D2_MTL_STORAGE_SHARED   (0UL << 4)
#define D2_MTL_STORAGE_PRIVATE  (2UL << 4)
#define D2_MTL_HAZARD_UNTRACKED (1UL << 8)
#define D2_MTL_FAMILY_APPLE9    1009L
#define D2_MTL_FAMILY_APPLE10   1010L
#define D2_MTL_FAMILY_METAL4    5002L
#define D2_MTL_CMD_STATUS_ERROR 5UL
#define D2_MTL_DTYPE_FLOAT      3UL
#define D2_MTL_DTYPE_INT        29UL
#define D2_MTL_DTYPE_UINT       33UL
#define D2_MTL_DTYPE_BOOL       53UL
#define D2_MMAP_BUF_THRESHOLD   (1UL * 1024UL * 1024UL)
#define D2_DISPATCH_SERIAL      0UL
#define D2_DISPATCH_CONCURRENT  1UL

#define M_ID(o, s)                             ((id (*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_ID_1(o, s, T1, a)                    ((id (*)(id, SEL, T1))objc_msgSend)((o), sel_registerName(s), (a))
#define M_ID_2(o, s, T1, a, T2, b)             ((id (*)(id, SEL, T1, T2))objc_msgSend)((o), sel_registerName(s), (a), (b))
#define M_ID_3(o, s, T1, a, T2, b, T3, c)      ((id (*)(id, SEL, T1, T2, T3))objc_msgSend)((o), sel_registerName(s), (a), (b), (c))
#define M_ID_4(o, s, T1, a, T2, b, T3, c, T4, d) ((id (*)(id, SEL, T1, T2, T3, T4))objc_msgSend)((o), sel_registerName(s), (a), (b), (c), (d))
#define M_VOID(o, s)                           ((void (*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_VOID_1(o, s, T1, a)                  ((void (*)(id, SEL, T1))objc_msgSend)((o), sel_registerName(s), (a))
#define M_VOID_2(o, s, T1, a, T2, b)           ((void (*)(id, SEL, T1, T2))objc_msgSend)((o), sel_registerName(s), (a), (b))
#define M_VOID_3(o, s, T1, a, T2, b, T3, c)    ((void (*)(id, SEL, T1, T2, T3))objc_msgSend)((o), sel_registerName(s), (a), (b), (c))
#define M_VOID_5(o, s, T1, a, T2, b, T3, c, T4, d, T5, e) ((void (*)(id, SEL, T1, T2, T3, T4, T5))objc_msgSend)((o), sel_registerName(s), (a), (b), (c), (d), (e))
#define M_U64(o, s)                            ((uint64_t (*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_I64(o, s)                            ((int64_t (*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_BOOL(o, s)                           ((bool (*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_BOOL_1(o, s, T1, a)                  ((bool (*)(id, SEL, T1))objc_msgSend)((o), sel_registerName(s), (a))
#define M_PTR(o, s)                            ((void *(*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_F64(o, s)                            ((double (*)(id, SEL))objc_msgSend)((o), sel_registerName(s))
#define M_CSTR(o, s)                           ((const char *(*)(id, SEL))objc_msgSend)((o), sel_registerName(s))

static id cls_alloc_init(const char *name) {
    Class c = objc_getClass(name);
    if (!c) return NULL;
    id o = ((id (*)(Class, SEL))objc_msgSend)(c, sel_registerName("alloc"));
    return o ? M_ID(o, "init") : NULL;
}

static id ns_str(const char *s) {
    return ((id (*)(Class, SEL, const char *))objc_msgSend)(
        objc_getClass("NSString"), sel_registerName("stringWithUTF8String:"), s ? s : "");
}

static id ns_file_url(const char *path) {
    return ((id (*)(Class, SEL, id))objc_msgSend)(
        objc_getClass("NSURL"), sel_registerName("fileURLWithPath:"), ns_str(path));
}

static id pool_push(void) { return cls_alloc_init("NSAutoreleasePool"); }
static void pool_pop(id p) { if (p) M_VOID(p, "drain"); }
static void obj_rel(id o) { if (o) M_VOID(o, "release"); }
static bool obj_resp(id o, const char *sel) {
    return o && M_BOOL_1(o, "respondsToSelector:", SEL, sel_registerName(sel));
}

static void log_err(const char *msg, id err) {
    const char *s = "unknown";
    if (err) {
        id d = M_ID(err, "localizedDescription");
        if (d) {
            const char *cs = M_CSTR(d, "UTF8String");
            if (cs) s = cs;
        }
    }
    fprintf(stderr, "[dory2_metal] %s: %s\n", msg, s);
}

struct dory2_metal_buf {
    id       mtl_buf;
    void    *cpu_ptr;
    void    *mmap_ptr;
    size_t   mmap_len;
    uint64_t gpu_addr;
    size_t   size;
    uint32_t flags;
    bool     is_nocopy;
};

struct dory2_metal_pipe {
    char     lib_name[64];
    char     fn_name[128];
    uint32_t max_threads_per_tg;
    uint64_t fc_hash;
    id       pso;
};

typedef struct dory2_lib_entry {
    char name[64];
    id   lib;
} dory2_lib_entry_t;

struct dory2_metal_event {
    id mtl_ev;
};

struct dory2_metal_cmd {
    dory2_metal_ctx_t *ctx;
    id                 cb;
    uint32_t           encoder_count;
    bool               committed;
    bool               completed;
    double             gpu_ms;
    dory2_status_t     err_status;
};

struct dory2_metal_enc {
    dory2_metal_cmd_t *cmd;
    id                 enc;
    id                 last_pso;
    id                 bound_bufs[DORY2_METAL_MAX_BUFFERS_BIND];
    size_t             bound_offs[DORY2_METAL_MAX_BUFFERS_BIND];
    bool               buf_valid[DORY2_METAL_MAX_BUFFERS_BIND];
    bool               ended;
};

struct dory2_metal_ctx {
    id                   device;
    id                   queue;
    id                   kick_pso;
    id                   kick_buf;
    dory2_metal_caps_t   caps;
    uint64_t             mem_budget_bytes;
    pthread_mutex_t      mu;
    uint64_t             allocated_bytes;
    dory2_lib_entry_t   *libs;
    size_t               n_libs;
    size_t               cap_libs;
    dory2_metal_pipe_t **pipes;
    size_t               n_pipes;
    size_t               cap_pipes;
};

static uint32_t probe_gpu_cores(void) {
    io_service_t svc = IOServiceGetMatchingService(0, IOServiceMatching("AGXAccelerator"));
    if (!svc) return 0u;
    CFTypeRef v = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    IOObjectRelease(svc);
    if (!v) return 0u;
    uint32_t c = 0u;
    if (CFGetTypeID(v) == CFNumberGetTypeID()) {
        int32_t iv = 0;
        if (CFNumberGetValue((CFNumberRef)v, kCFNumberSInt32Type, &iv) && iv > 0) c = (uint32_t)iv;
    }
    CFRelease(v);
    return c;
}

static void probe_macos(uint32_t *maj, uint32_t *min) {
    *maj = 0u;
    *min = 0u;
    char buf[64];
    size_t sz = sizeof(buf);
    if (sysctlbyname("kern.osproductversion", buf, &sz, NULL, 0) == 0) {
        unsigned a = 0u, b = 0u;
        if (sscanf(buf, "%u.%u", &a, &b) >= 1) {
            *maj = a;
            *min = b;
        }
    }
}

static id compile_msl(id dev, const char *src, uint64_t lang_ver, bool fast_math,
                      const char *extra_flags, bool silent) {
    id pool = pool_push();
    id opts = cls_alloc_init("MTLCompileOptions");
    if (!opts) { pool_pop(pool); return NULL; }
    M_VOID_1(opts, "setLanguageVersion:", uint64_t, lang_ver);
    if (obj_resp(opts, "setMathMode:")) {
        M_VOID_1(opts, "setMathMode:", long, fast_math ? D2_MTL_MATH_MODE_FAST : D2_MTL_MATH_MODE_SAFE);
    }
    if (extra_flags && extra_flags[0]) {
        id dict = cls_alloc_init("NSMutableDictionary");
        char *copy = strdup(extra_flags);
        if (dict && copy) {
            char *sp = NULL;
            for (char *tok = strtok_r(copy, " \t\r\n", &sp); tok; tok = strtok_r(NULL, " \t\r\n", &sp)) {
                if (tok[0] == '-' && tok[1] == 'D' && tok[2]) {
                    char *kv = tok + 2;
                    char *eq = strchr(kv, '=');
                    if (eq) {
                        *eq = '\0';
                        M_VOID_2(dict, "setObject:forKey:", id, ns_str(eq + 1), id, ns_str(kv));
                    } else {
                        M_VOID_2(dict, "setObject:forKey:", id, ns_str("1"), id, ns_str(kv));
                    }
                }
            }
            if (M_U64(dict, "count") > 0u) {
                M_VOID_1(opts, "setPreprocessorMacros:", id, dict);
            }
        }
        free(copy);
        obj_rel(dict);
    }
    id err = NULL;
    id lib = M_ID_3(dev, "newLibraryWithSource:options:error:", id, ns_str(src), id, opts, id *, &err);
    if (!lib && !silent) log_err("MSL compile failed", err);
    obj_rel(opts);
    pool_pop(pool);
    return lib;
}

static bool probe_nax(id dev) {
    static const char *k_src =
        "#include <metal_stdlib>\n"
        "#include <metal_tensor>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\n"
        "using namespace mpp::tensor_ops;\n"
        "kernel void d2_nax_probe(device half *a [[buffer(0)]], device half *b [[buffer(1)]], device float *c [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]]) {\n"
        "  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(a, dextents<int32_t, 2>(16, 16));\n"
        "  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(b, dextents<int32_t, 2>(16, 16));\n"
        "  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(c, dextents<int32_t, 2>(16, 16));\n"
        "  constexpr auto desc = matmul2d_descriptor(16, 16, 16, false, false, false);\n"
        "  matmul2d<desc, execution_simdgroups<1>> mm;\n"
        "  mm.run(tA, tB, tC);\n"
        "  (void)tg;\n"
        "}\n";
    id lib = compile_msl(dev, k_src, D2_MTL_LANG_V4_0, false, NULL, true);
    if (!lib) return false;
    obj_rel(lib);
    return true;
}

static void init_kick_kernel(dory2_metal_ctx_t *ctx) {
    static const char *k_src =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "kernel void d2_kick(device uint *x [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
        "  if (tid == 0) x[0] = 1u;\n"
        "}\n";
    id lib = compile_msl(ctx->device, k_src, D2_MTL_LANG_V3_2, false, NULL, true);
    if (!lib) return;
    id fn = M_ID_1(lib, "newFunctionWithName:", id, ns_str("d2_kick"));
    if (fn) {
        id err = NULL;
        ctx->kick_pso = M_ID_2(ctx->device, "newComputePipelineStateWithFunction:error:", id, fn, id *, &err);
        obj_rel(fn);
    }
    obj_rel(lib);
    ctx->kick_buf = M_ID_2(ctx->device, "newBufferWithLength:options:", uint64_t, 64u, uint64_t, D2_MTL_STORAGE_SHARED);
}

dory2_status_t dory2_metal_init(dory2_metal_ctx_t **out_ctx, uint64_t mem_budget_bytes) {
    if (!out_ctx) return DORY2_ERR_INVALID_ARG;
    *out_ctx = NULL;
    id pool = pool_push();
    id dev = MTLCreateSystemDefaultDevice();
    if (!dev) { pool_pop(pool); return DORY2_ERR_BACKEND; }

    dory2_metal_ctx_t *ctx = (dory2_metal_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) { obj_rel(dev); pool_pop(pool); return DORY2_ERR_NOMEM; }

    ctx->device = dev;
    ctx->queue  = M_ID(dev, "newCommandQueue");
    if (!ctx->queue) {
        obj_rel(dev);
        free(ctx);
        pool_pop(pool);
        return DORY2_ERR_BACKEND;
    }
    ctx->mem_budget_bytes = mem_budget_bytes;
    pthread_mutex_init(&ctx->mu, NULL);

    id name_ns = M_ID(dev, "name");
    if (name_ns) {
        const char *cs = M_CSTR(name_ns, "UTF8String");
        if (cs) strncpy(ctx->caps.device_name, cs, sizeof(ctx->caps.device_name) - 1u);
    }
    ctx->caps.gpu_core_count         = probe_gpu_cores();
    ctx->caps.has_unified_memory     = obj_resp(dev, "hasUnifiedMemory") ? M_BOOL(dev, "hasUnifiedMemory") : true;
    ctx->caps.has_metal4             = obj_resp(dev, "supportsFamily:") && M_BOOL_1(dev, "supportsFamily:", long, D2_MTL_FAMILY_METAL4);
    ctx->caps.has_nax_tensor_ops     = probe_nax(dev);
    ctx->caps.has_system_scope_fence = true;
    if (obj_resp(dev, "supportsFamily:")) {
        if (M_BOOL_1(dev, "supportsFamily:", long, D2_MTL_FAMILY_APPLE10)) ctx->caps.apple_gpu_family = 10u;
        else if (M_BOOL_1(dev, "supportsFamily:", long, D2_MTL_FAMILY_APPLE9)) ctx->caps.apple_gpu_family = 9u;
    }
    uint64_t memsz = 0u;
    size_t sz = sizeof(memsz);
    if (sysctlbyname("hw.memsize", &memsz, &sz, NULL, 0) == 0) ctx->caps.physical_mem_bytes = memsz;
    if (obj_resp(dev, "recommendedMaxWorkingSetSize")) {
        ctx->caps.recommended_working_set = M_U64(dev, "recommendedMaxWorkingSetSize");
    }
    if (obj_resp(dev, "maxBufferLength")) {
        ctx->caps.max_buffer_length = M_U64(dev, "maxBufferLength");
    }
    if (obj_resp(dev, "maxThreadgroupMemoryLength")) {
        ctx->caps.max_threadgroup_mem_bytes = M_U64(dev, "maxThreadgroupMemoryLength");
    }
    if (obj_resp(dev, "maxThreadsPerThreadgroup")) {
        dory2_mtl_size_t s = ((dory2_mtl_size_t (*)(id, SEL))objc_msgSend)(dev, sel_registerName("maxThreadsPerThreadgroup"));
        ctx->caps.max_threads_per_tg = (uint32_t)s.width;
    }
    probe_macos(&ctx->caps.macos_major, &ctx->caps.macos_minor);
    init_kick_kernel(ctx);

    pool_pop(pool);
    *out_ctx = ctx;
    return DORY2_OK;
}

void dory2_metal_destroy(dory2_metal_ctx_t *ctx) {
    if (!ctx) return;
    id pool = pool_push();
    for (size_t i = 0u; i < ctx->n_pipes; ++i) {
        if (ctx->pipes[i]) {
            obj_rel(ctx->pipes[i]->pso);
            free(ctx->pipes[i]);
        }
    }
    free(ctx->pipes);
    for (size_t i = 0u; i < ctx->n_libs; ++i) obj_rel(ctx->libs[i].lib);
    free(ctx->libs);
    obj_rel(ctx->kick_buf);
    obj_rel(ctx->kick_pso);
    obj_rel(ctx->queue);
    obj_rel(ctx->device);
    pthread_mutex_destroy(&ctx->mu);
    free(ctx);
    pool_pop(pool);
}

const dory2_metal_caps_t *dory2_metal_caps(const dory2_metal_ctx_t *ctx) {
    return ctx ? &ctx->caps : NULL;
}

void dory2_metal_set_mem_budget(dory2_metal_ctx_t *ctx, uint64_t mem_budget_bytes) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->mu);
    ctx->mem_budget_bytes = mem_budget_bytes;
    pthread_mutex_unlock(&ctx->mu);
}

dory2_status_t dory2_metal_buf_alloc(dory2_metal_ctx_t *ctx, size_t size, uint32_t flags, dory2_metal_buf_t **out_buf) {
    if (!ctx || !out_buf || size == 0u) return DORY2_ERR_INVALID_ARG;
    *out_buf = NULL;
    uint32_t mode = flags & 0xFFu;
    size_t alloc_sz = dory2_align_up(size, DORY2_ALIGNMENT_BYTES);

    pthread_mutex_lock(&ctx->mu);
    if (ctx->mem_budget_bytes > 0u && ctx->allocated_bytes + (uint64_t)alloc_sz > ctx->mem_budget_bytes) {
        pthread_mutex_unlock(&ctx->mu);
        return DORY2_ERR_BUDGET;
    }
    ctx->allocated_bytes += (uint64_t)alloc_sz;
    pthread_mutex_unlock(&ctx->mu);

    dory2_metal_buf_t *b = (dory2_metal_buf_t *)calloc(1u, sizeof(*b));
    if (!b) goto fail_acct;

    id pool = pool_push();
    uint64_t opts = (mode == DORY2_MEM_PRIVATE) ? D2_MTL_STORAGE_PRIVATE : D2_MTL_STORAGE_SHARED;
    if (flags & DORY2_MEM_TRACKED_OFF) opts |= D2_MTL_HAZARD_UNTRACKED;

    /* Per apple-metal-scar-tissue.md: mmap+nocopy for >= 1 MiB shared buffers
     * so release+munmap immediately frees phys_footprint. */
    if (mode != DORY2_MEM_PRIVATE && alloc_sz >= D2_MMAP_BUF_THRESHOLD) {
        size_t pg_sz = dory2_align_up(alloc_sz, DORY2_METAL_PAGE_BYTES);
        void *p = mmap(NULL, pg_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p != MAP_FAILED) {
            id mb = M_ID_4(ctx->device, "newBufferWithBytesNoCopy:length:options:deallocator:",
                           void *, p, uint64_t, (uint64_t)pg_sz, uint64_t, opts, id, NULL);
            if (mb) {
                b->mtl_buf   = mb;
                b->cpu_ptr   = p;
                b->mmap_ptr  = p;
                b->mmap_len  = pg_sz;
                b->is_nocopy = true;
            } else {
                munmap(p, pg_sz);
            }
        }
    }
    if (!b->mtl_buf) {
        b->mtl_buf = M_ID_2(ctx->device, "newBufferWithLength:options:",
                            uint64_t, (uint64_t)alloc_sz, uint64_t, opts);
        if (b->mtl_buf && mode != DORY2_MEM_PRIVATE) {
            b->cpu_ptr = M_PTR(b->mtl_buf, "contents");
        }
    }
    if (!b->mtl_buf) {
        pool_pop(pool);
        free(b);
        goto fail_acct;
    }
    if (obj_resp(b->mtl_buf, "gpuAddress")) b->gpu_addr = M_U64(b->mtl_buf, "gpuAddress");
    b->size  = alloc_sz;
    b->flags = flags;
    pool_pop(pool);
    *out_buf = b;
    return DORY2_OK;

fail_acct:
    pthread_mutex_lock(&ctx->mu);
    ctx->allocated_bytes = (ctx->allocated_bytes >= (uint64_t)alloc_sz) ? (ctx->allocated_bytes - (uint64_t)alloc_sz) : 0u;
    pthread_mutex_unlock(&ctx->mu);
    return DORY2_ERR_NOMEM;
}

dory2_status_t dory2_metal_buf_wrap_nocopy(dory2_metal_ctx_t *ctx, void *aligned_ptr, size_t aligned_len,
                                           bool readonly, dory2_metal_buf_t **out_buf) {
    if (!ctx || !out_buf || !aligned_ptr || aligned_len == 0u) return DORY2_ERR_INVALID_ARG;
    *out_buf = NULL;
    if (((uintptr_t)aligned_ptr & (DORY2_METAL_PAGE_BYTES - 1u)) != 0u ||
        (aligned_len & (DORY2_METAL_PAGE_BYTES - 1u)) != 0u) {
        return DORY2_ERR_INVALID_ARG;
    }
    dory2_metal_buf_t *b = (dory2_metal_buf_t *)calloc(1u, sizeof(*b));
    if (!b) return DORY2_ERR_NOMEM;
    id pool = pool_push();
    id mb = M_ID_4(ctx->device, "newBufferWithBytesNoCopy:length:options:deallocator:",
                   void *, aligned_ptr, uint64_t, (uint64_t)aligned_len,
                   uint64_t, D2_MTL_STORAGE_SHARED, id, NULL);
    if (!mb) { pool_pop(pool); free(b); return DORY2_ERR_BACKEND; }
    b->mtl_buf   = mb;
    b->cpu_ptr   = aligned_ptr;
    b->gpu_addr  = obj_resp(mb, "gpuAddress") ? M_U64(mb, "gpuAddress") : 0u;
    b->size      = aligned_len;
    b->flags     = readonly ? DORY2_MEM_NOCOPY_RO : DORY2_MEM_NOCOPY_RW;
    b->is_nocopy = true;
    pool_pop(pool);
    *out_buf = b;
    return DORY2_OK;
}

void dory2_metal_buf_free(dory2_metal_ctx_t *ctx, dory2_metal_buf_t *buf) {
    if (!buf) return;
    size_t sz = buf->size;
    bool owned = (buf->flags & 0xFFu) != DORY2_MEM_NOCOPY_RO && (buf->flags & 0xFFu) != DORY2_MEM_NOCOPY_RW;
    id pool = pool_push();
    obj_rel(buf->mtl_buf);
    buf->mtl_buf = NULL;
    pool_pop(pool);
    if (buf->mmap_ptr && buf->mmap_len > 0u) munmap(buf->mmap_ptr, buf->mmap_len);
    free(buf);
    if (ctx && owned) {
        pthread_mutex_lock(&ctx->mu);
        ctx->allocated_bytes = (ctx->allocated_bytes >= (uint64_t)sz) ? (ctx->allocated_bytes - (uint64_t)sz) : 0u;
        pthread_mutex_unlock(&ctx->mu);
    }
}

void    *dory2_metal_buf_ptr(const dory2_metal_buf_t *buf) { return buf ? buf->cpu_ptr : NULL; }
uint64_t dory2_metal_buf_gpu_addr(const dory2_metal_buf_t *buf) { return buf ? buf->gpu_addr : 0u; }
size_t   dory2_metal_buf_size(const dory2_metal_buf_t *buf) { return buf ? buf->size : 0u; }

dory2_status_t dory2_metal_buf_write(dory2_metal_buf_t *dst, size_t dst_off, const void *src, size_t len) {
    if (!dst || (!src && len > 0u)) return DORY2_ERR_INVALID_ARG;
    if (len == 0u) return DORY2_OK;
    if (dst_off > dst->size || len > dst->size - dst_off || !dst->cpu_ptr) return DORY2_ERR_CAPACITY;
    memcpy((uint8_t *)dst->cpu_ptr + dst_off, src, len);
    return DORY2_OK;
}

dory2_status_t dory2_metal_buf_read(void *dst, const dory2_metal_buf_t *src, size_t src_off, size_t len) {
    if ((!dst && len > 0u) || !src) return DORY2_ERR_INVALID_ARG;
    if (len == 0u) return DORY2_OK;
    if (src_off > src->size || len > src->size - src_off || !src->cpu_ptr) return DORY2_ERR_CAPACITY;
    memcpy(dst, (const uint8_t *)src->cpu_ptr + src_off, len);
    return DORY2_OK;
}

dory2_status_t dory2_metal_residency_kick_release(dory2_metal_ctx_t *ctx) {
    if (!ctx || !ctx->kick_pso || !ctx->kick_buf) return DORY2_OK;
    id pool = pool_push();
    id cb = M_ID(ctx->queue, "commandBuffer");
    if (cb) {
        id enc = M_ID(cb, "computeCommandEncoder");
        if (enc) {
            M_VOID_1(enc, "setComputePipelineState:", id, ctx->kick_pso);
            M_VOID_3(enc, "setBuffer:offset:atIndex:", id, ctx->kick_buf, uint64_t, 0u, uint64_t, 0u);
            dory2_mtl_size_t g = { 1u, 1u, 1u };
            ((void (*)(id, SEL, dory2_mtl_size_t, dory2_mtl_size_t))objc_msgSend)(
                enc, sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"), g, g);
            M_VOID(enc, "endEncoding");
        }
        M_VOID(cb, "commit");
        M_VOID(cb, "waitUntilCompleted");
    }
    pool_pop(pool);
    return DORY2_OK;
}

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static dory2_status_t expand_includes(const char *src, const char *inc_dir, char **out_buf, size_t *out_len, int depth) {
    if (depth > 8) return DORY2_ERR_FORMAT;
    size_t cap = strlen(src) + 4096u;
    size_t len = 0u;
    char *res = (char *)malloc(cap);
    if (!res) return DORY2_ERR_NOMEM;
    res[0] = '\0';

    const char *p = src;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t lsz = nl ? (size_t)(nl - p + 1) : strlen(p);
        const char *inc = (lsz > 12u && strncmp(p, "#include \"", 10) == 0 && inc_dir) ? (p + 10) : NULL;
        if (inc) {
            const char *endq = (const char *)memchr(inc, '"', lsz - 10u);
            if (endq) {
                char fname[256];
                size_t fnlen = (size_t)(endq - inc);
                if (fnlen < sizeof(fname)) {
                    memcpy(fname, inc, fnlen);
                    fname[fnlen] = '\0';
                    char full[1024];
                    snprintf(full, sizeof(full), "%s/%s", inc_dir, fname);
                    size_t raw_len = 0u;
                    char *raw = read_text_file(full, &raw_len);
                    if (raw) {
                        char *exp = NULL;
                        size_t exp_len = 0u;
                        dory2_status_t st = expand_includes(raw, inc_dir, &exp, &exp_len, depth + 1);
                        free(raw);
                        if (st != DORY2_OK) { free(res); return st; }
                        while (len + exp_len + 2u > cap) {
                            cap *= 2u;
                            char *nr = (char *)realloc(res, cap);
                            if (!nr) { free(exp); free(res); return DORY2_ERR_NOMEM; }
                            res = nr;
                        }
                        memcpy(res + len, exp, exp_len);
                        len += exp_len;
                        res[len++] = '\n';
                        res[len] = '\0';
                        free(exp);
                        p += lsz;
                        continue;
                    }
                }
            }
        }
        while (len + lsz + 1u > cap) {
            cap *= 2u;
            char *nr = (char *)realloc(res, cap);
            if (!nr) { free(res); return DORY2_ERR_NOMEM; }
            res = nr;
        }
        memcpy(res + len, p, lsz);
        len += lsz;
        res[len] = '\0';
        p += lsz;
    }
    *out_buf = res;
    if (out_len) *out_len = len;
    return DORY2_OK;
}

static dory2_status_t store_lib(dory2_metal_ctx_t *ctx, const char *name, id lib) {
    pthread_mutex_lock(&ctx->mu);
    for (size_t i = 0u; i < ctx->n_libs; ++i) {
        if (strcmp(ctx->libs[i].name, name) == 0) {
            obj_rel(ctx->libs[i].lib);
            ctx->libs[i].lib = lib;
            pthread_mutex_unlock(&ctx->mu);
            return DORY2_OK;
        }
    }
    if (ctx->n_libs == ctx->cap_libs) {
        size_t nc = ctx->cap_libs ? ctx->cap_libs * 2u : 16u;
        dory2_lib_entry_t *nl = (dory2_lib_entry_t *)realloc(ctx->libs, nc * sizeof(*nl));
        if (!nl) { pthread_mutex_unlock(&ctx->mu); return DORY2_ERR_NOMEM; }
        ctx->libs = nl;
        ctx->cap_libs = nc;
    }
    memset(&ctx->libs[ctx->n_libs], 0, sizeof(ctx->libs[0]));
    strncpy(ctx->libs[ctx->n_libs].name, name, sizeof(ctx->libs[0].name) - 1u);
    ctx->libs[ctx->n_libs].lib = lib;
    ctx->n_libs++;
    pthread_mutex_unlock(&ctx->mu);
    return DORY2_OK;
}

dory2_status_t dory2_metal_compile_library_src(dory2_metal_ctx_t *ctx, const char *lib_name,
                                               const char *msl_src, const dory2_metal_compile_opts_t *opts) {
    if (!ctx || !lib_name || !msl_src) return DORY2_ERR_INVALID_ARG;
    bool fast_math = opts ? opts->fast_math : false;
    uint64_t lv = (opts && !opts->use_metal4_lang) ? D2_MTL_LANG_V3_2 : D2_MTL_LANG_V4_0;
    const char *ef = opts ? opts->extra_flags : NULL;
    id lib = compile_msl(ctx->device, msl_src, lv, fast_math, ef, false);
    if (!lib) return DORY2_ERR_BACKEND;
    dory2_status_t st = store_lib(ctx, lib_name, lib);
    if (st != DORY2_OK) obj_rel(lib);
    return st;
}

dory2_status_t dory2_metal_compile_library_file(dory2_metal_ctx_t *ctx, const char *lib_name,
                                                const char *msl_path, const char *include_dir,
                                                const dory2_metal_compile_opts_t *opts) {
    if (!ctx || !lib_name || !msl_path) return DORY2_ERR_INVALID_ARG;
    size_t raw_len = 0u;
    char *raw = read_text_file(msl_path, &raw_len);
    if (!raw) return DORY2_ERR_IO;
    char *exp = NULL;
    size_t exp_len = 0u;
    dory2_status_t st = expand_includes(raw, include_dir, &exp, &exp_len, 0);
    free(raw);
    if (st != DORY2_OK) return st;
    st = dory2_metal_compile_library_src(ctx, lib_name, exp, opts);
    free(exp);
    return st;
}

dory2_status_t dory2_metal_load_metallib_file(dory2_metal_ctx_t *ctx, const char *lib_name,
                                              const char *metallib_path) {
    if (!ctx || !lib_name || !metallib_path) return DORY2_ERR_INVALID_ARG;
    id pool = pool_push();
    id url = ns_file_url(metallib_path);
    id err = NULL;
    id lib = M_ID_2(ctx->device, "newLibraryWithURL:error:", id, url, id *, &err);
    if (!lib) {
        log_err("load metallib failed", err);
        pool_pop(pool);
        return DORY2_ERR_IO;
    }
    pool_pop(pool);
    dory2_status_t st = store_lib(ctx, lib_name, lib);
    if (st != DORY2_OK) obj_rel(lib);
    return st;
}

static dory2_status_t get_pipe_internal(dory2_metal_ctx_t *ctx, const char *lib_name, const char *fn_name,
                                        const dory2_metal_fn_const_t *consts, size_t n_consts,
                                        uint32_t max_tptg, dory2_metal_pipe_t **out_pipe) {
    if (!ctx || !lib_name || !fn_name || !out_pipe) return DORY2_ERR_INVALID_ARG;
    *out_pipe = NULL;

    uint64_t fch = 0u;
    if (consts && n_consts > 0u) {
        dory2_hash128_t h = dory2_hash128_bytes(consts, n_consts * sizeof(*consts), UINT64_C(0x12345678));
        for (size_t i = 0u; i < n_consts; ++i) {
            size_t vsz = (consts[i].type == 0u) ? 1u : 4u;
            h = dory2_hash128_chain(h, consts[i].value, vsz);
        }
        fch = h.lo ^ h.hi;
    }

    pthread_mutex_lock(&ctx->mu);
    for (size_t i = 0u; i < ctx->n_pipes; ++i) {
        dory2_metal_pipe_t *p = ctx->pipes[i];
        if (strcmp(p->lib_name, lib_name) == 0 && strcmp(p->fn_name, fn_name) == 0 &&
            p->max_threads_per_tg == max_tptg && p->fc_hash == fch) {
            *out_pipe = p;
            pthread_mutex_unlock(&ctx->mu);
            return DORY2_OK;
        }
    }
    id lib = NULL;
    for (size_t i = 0u; i < ctx->n_libs; ++i) {
        if (strcmp(ctx->libs[i].name, lib_name) == 0) { lib = ctx->libs[i].lib; break; }
    }
    pthread_mutex_unlock(&ctx->mu);
    if (!lib) return DORY2_ERR_NOT_FOUND;

    id pool = pool_push();
    id err = NULL;
    id fn = NULL;
    if (consts && n_consts > 0u) {
        id fc = cls_alloc_init("MTLFunctionConstantValues");
        for (size_t i = 0u; i < n_consts; ++i) {
            uint64_t dt = D2_MTL_DTYPE_UINT;
            if (consts[i].type == 0u) dt = D2_MTL_DTYPE_BOOL;
            else if (consts[i].type == 1u) dt = D2_MTL_DTYPE_INT;
            else if (consts[i].type == 3u) dt = D2_MTL_DTYPE_FLOAT;
            M_VOID_3(fc, "setConstantValue:type:atIndex:",
                     const void *, consts[i].value, uint64_t, dt, uint64_t, (uint64_t)consts[i].index);
        }
        fn = M_ID_3(lib, "newFunctionWithName:constantValues:error:", id, ns_str(fn_name), id, fc, id *, &err);
        obj_rel(fc);
    } else {
        fn = M_ID_1(lib, "newFunctionWithName:", id, ns_str(fn_name));
    }
    if (!fn) {
        if (err) log_err("newFunctionWithName failed", err);
        pool_pop(pool);
        return DORY2_ERR_NOT_FOUND;
    }

    id pso = NULL;
    if (max_tptg > 0u) {
        id desc = cls_alloc_init("MTLComputePipelineDescriptor");
        M_VOID_1(desc, "setComputeFunction:", id, fn);
        M_VOID_1(desc, "setMaxTotalThreadsPerThreadgroup:", uint64_t, (uint64_t)max_tptg);
        pso = M_ID_4(ctx->device, "newComputePipelineStateWithDescriptor:options:reflection:error:",
                     id, desc, uint64_t, 0u, id *, NULL, id *, &err);
        obj_rel(desc);
    } else {
        pso = M_ID_2(ctx->device, "newComputePipelineStateWithFunction:error:", id, fn, id *, &err);
    }
    obj_rel(fn);
    if (!pso) {
        log_err("newComputePipelineState failed", err);
        pool_pop(pool);
        return DORY2_ERR_BACKEND;
    }

    dory2_metal_pipe_t *pipe = (dory2_metal_pipe_t *)calloc(1u, sizeof(*pipe));
    if (!pipe) { obj_rel(pso); pool_pop(pool); return DORY2_ERR_NOMEM; }
    strncpy(pipe->lib_name, lib_name, sizeof(pipe->lib_name) - 1u);
    strncpy(pipe->fn_name, fn_name, sizeof(pipe->fn_name) - 1u);
    pipe->max_threads_per_tg = max_tptg;
    pipe->fc_hash = fch;
    pipe->pso = pso;

    pthread_mutex_lock(&ctx->mu);
    if (ctx->n_pipes == ctx->cap_pipes) {
        size_t nc = ctx->cap_pipes ? ctx->cap_pipes * 2u : 64u;
        dory2_metal_pipe_t **np = (dory2_metal_pipe_t **)realloc(ctx->pipes, nc * sizeof(*np));
        if (!np) { pthread_mutex_unlock(&ctx->mu); obj_rel(pso); free(pipe); pool_pop(pool); return DORY2_ERR_NOMEM; }
        ctx->pipes = np;
        ctx->cap_pipes = nc;
    }
    ctx->pipes[ctx->n_pipes++] = pipe;
    pthread_mutex_unlock(&ctx->mu);
    pool_pop(pool);
    *out_pipe = pipe;
    return DORY2_OK;
}

dory2_status_t dory2_metal_get_pipeline(dory2_metal_ctx_t *ctx, const char *lib_name, const char *fn_name,
                                        uint32_t max_tptg, dory2_metal_pipe_t **out_pipe) {
    return get_pipe_internal(ctx, lib_name, fn_name, NULL, 0u, max_tptg, out_pipe);
}

dory2_status_t dory2_metal_get_pipeline_fc(dory2_metal_ctx_t *ctx, const char *lib_name, const char *fn_name,
                                           const dory2_metal_fn_const_t *consts, size_t n_consts,
                                           uint32_t max_tptg, dory2_metal_pipe_t **out_pipe) {
    return get_pipe_internal(ctx, lib_name, fn_name, consts, n_consts, max_tptg, out_pipe);
}

dory2_status_t dory2_metal_event_create(dory2_metal_ctx_t *ctx, dory2_metal_event_t **out_ev) {
    if (!ctx || !out_ev) return DORY2_ERR_INVALID_ARG;
    id pool = pool_push();
    id mev = M_ID(ctx->device, "newSharedEvent");
    if (!mev) { pool_pop(pool); return DORY2_ERR_BACKEND; }
    dory2_metal_event_t *ev = (dory2_metal_event_t *)calloc(1u, sizeof(*ev));
    if (!ev) { obj_rel(mev); pool_pop(pool); return DORY2_ERR_NOMEM; }
    ev->mtl_ev = mev;
    pool_pop(pool);
    *out_ev = ev;
    return DORY2_OK;
}

void dory2_metal_event_destroy(dory2_metal_event_t *ev) {
    if (!ev) return;
    id pool = pool_push();
    obj_rel(ev->mtl_ev);
    pool_pop(pool);
    free(ev);
}

uint64_t dory2_metal_event_value(const dory2_metal_event_t *ev) {
    return (ev && ev->mtl_ev) ? M_U64(ev->mtl_ev, "signaledValue") : 0u;
}

void dory2_metal_event_signal_cpu(dory2_metal_event_t *ev, uint64_t val) {
    if (ev && ev->mtl_ev) M_VOID_1(ev->mtl_ev, "setSignaledValue:", uint64_t, val);
}

bool dory2_metal_event_wait_cpu(dory2_metal_event_t *ev, uint64_t val, uint64_t timeout_ns) {
    if (!ev || !ev->mtl_ev) return false;
    uint64_t t0 = dory2_now_ns();
    uint32_t spins = 0u;
    while (M_U64(ev->mtl_ev, "signaledValue") < val) {
        if (timeout_ns > 0u && (dory2_now_ns() - t0) >= timeout_ns) return false;
        if (++spins > 256u) usleep(25);
    }
    return true;
}

dory2_status_t dory2_metal_cmd_begin(dory2_metal_ctx_t *ctx, dory2_metal_cmd_t **out_cmd) {
    if (!ctx || !out_cmd) return DORY2_ERR_INVALID_ARG;
    *out_cmd = NULL;
    id pool = pool_push();
    id cb = M_ID(ctx->queue, "commandBuffer");
    if (!cb) { pool_pop(pool); return DORY2_ERR_BACKEND; }
    M_ID(cb, "retain");
    dory2_metal_cmd_t *cmd = (dory2_metal_cmd_t *)calloc(1u, sizeof(*cmd));
    if (!cmd) { obj_rel(cb); pool_pop(pool); return DORY2_ERR_NOMEM; }
    cmd->ctx = ctx;
    cmd->cb  = cb;
    pool_pop(pool);
    *out_cmd = cmd;
    return DORY2_OK;
}

dory2_status_t dory2_metal_cmd_begin_compute(dory2_metal_cmd_t *cmd, bool concurrent, dory2_metal_enc_t **out_enc) {
    if (!cmd || !cmd->cb || !out_enc) return DORY2_ERR_INVALID_ARG;
    *out_enc = NULL;
    id pool = pool_push();
    id enc = M_ID_1(cmd->cb, "computeCommandEncoderWithDispatchType:",
                    uint64_t, concurrent ? D2_DISPATCH_CONCURRENT : D2_DISPATCH_SERIAL);
    if (!enc) enc = M_ID(cmd->cb, "computeCommandEncoder");
    if (!enc) { pool_pop(pool); return DORY2_ERR_BACKEND; }
    M_ID(enc, "retain");
    dory2_metal_enc_t *e = (dory2_metal_enc_t *)calloc(1u, sizeof(*e));
    if (!e) { M_VOID(enc, "endEncoding"); obj_rel(enc); pool_pop(pool); return DORY2_ERR_NOMEM; }
    e->cmd = cmd;
    e->enc = enc;
    cmd->encoder_count++;
    pool_pop(pool);
    *out_enc = e;
    return DORY2_OK;
}

void dory2_metal_enc_set_pipe(dory2_metal_enc_t *enc, dory2_metal_pipe_t *pipe) {
    if (!enc || !pipe || !pipe->pso) return;
    if (enc->last_pso != pipe->pso) {
        M_VOID_1(enc->enc, "setComputePipelineState:", id, pipe->pso);
        enc->last_pso = pipe->pso;
    }
}

void dory2_metal_enc_set_buf(dory2_metal_enc_t *enc, uint32_t slot, dory2_metal_buf_t *buf, size_t offset) {
    if (!enc || slot >= DORY2_METAL_MAX_BUFFERS_BIND) return;
    id mb = buf ? buf->mtl_buf : NULL;
    if (enc->buf_valid[slot] && enc->bound_bufs[slot] == mb && enc->bound_offs[slot] == offset) return;
    M_VOID_3(enc->enc, "setBuffer:offset:atIndex:", id, mb, uint64_t, (uint64_t)offset, uint64_t, (uint64_t)slot);
    enc->bound_bufs[slot] = mb;
    enc->bound_offs[slot] = offset;
    enc->buf_valid[slot]  = true;
}

void dory2_metal_enc_set_bytes(dory2_metal_enc_t *enc, uint32_t slot, const void *data, size_t len) {
    if (!enc || slot >= DORY2_METAL_MAX_BUFFERS_BIND || !data || len == 0u) return;
    M_VOID_3(enc->enc, "setBytes:length:atIndex:", const void *, data, uint64_t, (uint64_t)len, uint64_t, (uint64_t)slot);
    enc->buf_valid[slot] = false;
}

void dory2_metal_enc_set_tg_mem(dory2_metal_enc_t *enc, uint32_t index, size_t bytes) {
    if (!enc) return;
    M_VOID_2(enc->enc, "setThreadgroupMemoryLength:atIndex:", uint64_t, (uint64_t)bytes, uint64_t, (uint64_t)index);
}

void dory2_metal_enc_barrier(dory2_metal_enc_t *enc) {
    if (!enc) return;
    M_VOID_1(enc->enc, "memoryBarrierWithScope:", uint64_t, 1UL);
}

void dory2_metal_enc_dispatch(dory2_metal_enc_t *enc, dory2_dim3_t grid_tgs, dory2_dim3_t tg_threads) {
    if (!enc) return;
    dory2_mtl_size_t g = { grid_tgs.x, grid_tgs.y, grid_tgs.z };
    dory2_mtl_size_t t = { tg_threads.x, tg_threads.y, tg_threads.z };
    ((void (*)(id, SEL, dory2_mtl_size_t, dory2_mtl_size_t))objc_msgSend)(
        enc->enc, sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"), g, t);
}

void dory2_metal_enc_end(dory2_metal_enc_t *enc) {
    if (!enc) return;
    if (!enc->ended) {
        M_VOID(enc->enc, "endEncoding");
        enc->ended = true;
    }
    id pool = pool_push();
    obj_rel(enc->enc);
    pool_pop(pool);
    free(enc);
}

dory2_status_t dory2_metal_cmd_copy(dory2_metal_cmd_t *cmd,
                                    dory2_metal_buf_t *src, size_t src_off,
                                    dory2_metal_buf_t *dst, size_t dst_off, size_t len) {
    dory2_metal_copy_desc_t d = { src, src_off, dst, dst_off, len };
    return dory2_metal_cmd_copy_batch(cmd, &d, 1u);
}

dory2_status_t dory2_metal_cmd_copy_batch(dory2_metal_cmd_t *cmd,
                                          const dory2_metal_copy_desc_t *copies,
                                          size_t n_copies) {
    if (!cmd || !cmd->cb || !copies || n_copies == 0u) return DORY2_ERR_INVALID_ARG;
    id pool = pool_push();
    id blit = M_ID(cmd->cb, "blitCommandEncoder");
    if (!blit) { pool_pop(pool); return DORY2_ERR_BACKEND; }
    for (size_t i = 0u; i < n_copies; ++i) {
        if (!copies[i].src || !copies[i].dst || copies[i].len == 0u) continue;
        M_VOID_5(blit, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:",
                 id, copies[i].src->mtl_buf, uint64_t, (uint64_t)copies[i].src_off,
                 id, copies[i].dst->mtl_buf, uint64_t, (uint64_t)copies[i].dst_off,
                 uint64_t, (uint64_t)copies[i].len);
    }
    M_VOID(blit, "endEncoding");
    cmd->encoder_count++;
    pool_pop(pool);
    return DORY2_OK;
}

dory2_status_t dory2_metal_cmd_wait_event(dory2_metal_cmd_t *cmd, dory2_metal_event_t *ev, uint64_t val) {
    if (!cmd || !cmd->cb || !ev || !ev->mtl_ev) return DORY2_ERR_INVALID_ARG;
    M_VOID_2(cmd->cb, "encodeWaitForEvent:value:", id, ev->mtl_ev, uint64_t, val);
    return DORY2_OK;
}

dory2_status_t dory2_metal_cmd_signal_event(dory2_metal_cmd_t *cmd, dory2_metal_event_t *ev, uint64_t val) {
    if (!cmd || !cmd->cb || !ev || !ev->mtl_ev) return DORY2_ERR_INVALID_ARG;
    M_VOID_2(cmd->cb, "encodeSignalEvent:value:", id, ev->mtl_ev, uint64_t, val);
    return DORY2_OK;
}

dory2_status_t dory2_metal_cmd_commit(dory2_metal_cmd_t *cmd, bool wait_completed) {
    if (!cmd || !cmd->cb) return DORY2_ERR_INVALID_ARG;
    if (cmd->committed) return DORY2_OK;
    if (cmd->encoder_count == 0u) {
        cmd->committed = true;
        cmd->completed = true;
        return DORY2_OK;
    }
    M_VOID(cmd->cb, "commit");
    cmd->committed = true;
    return wait_completed ? dory2_metal_cmd_wait(cmd) : DORY2_OK;
}

dory2_status_t dory2_metal_cmd_wait(dory2_metal_cmd_t *cmd) {
    if (!cmd || !cmd->cb) return DORY2_ERR_INVALID_ARG;
    if (cmd->completed) return cmd->err_status;
    if (!cmd->committed) {
        dory2_status_t st = dory2_metal_cmd_commit(cmd, false);
        if (st != DORY2_OK) return st;
    }
    M_VOID(cmd->cb, "waitUntilCompleted");
    cmd->completed = true;
    uint64_t st = M_U64(cmd->cb, "status");
    if (st == D2_MTL_CMD_STATUS_ERROR) {
        id err = M_ID(cmd->cb, "error");
        log_err("MTLCommandBuffer failed", err);
        cmd->err_status = DORY2_ERR_BACKEND;
        return DORY2_ERR_BACKEND;
    }
    if (obj_resp(cmd->cb, "GPUStartTime") && obj_resp(cmd->cb, "GPUEndTime")) {
        double t0 = M_F64(cmd->cb, "GPUStartTime");
        double t1 = M_F64(cmd->cb, "GPUEndTime");
        if (t1 >= t0 && t0 > 0.0) cmd->gpu_ms = (t1 - t0) * 1000.0;
    }
    return DORY2_OK;
}

double dory2_metal_cmd_gpu_time_ms(const dory2_metal_cmd_t *cmd) {
    return cmd ? cmd->gpu_ms : 0.0;
}

dory2_status_t dory2_metal_cmd_error_status(const dory2_metal_cmd_t *cmd) {
    return cmd ? cmd->err_status : DORY2_ERR_INVALID_ARG;
}

void dory2_metal_cmd_release(dory2_metal_cmd_t *cmd) {
    if (!cmd) return;
    id pool = pool_push();
    obj_rel(cmd->cb);
    pool_pop(pool);
    free(cmd);
}

uint64_t dory2_metal_allocated_bytes(const dory2_metal_ctx_t *ctx) {
    if (!ctx) return 0u;
    pthread_mutex_lock(&((dory2_metal_ctx_t *)ctx)->mu);
    uint64_t v = ctx->allocated_bytes;
    pthread_mutex_unlock(&((dory2_metal_ctx_t *)ctx)->mu);
    return v;
}

uint64_t dory2_metal_budget_bytes(const dory2_metal_ctx_t *ctx) {
    return ctx ? ctx->mem_budget_bytes : 0u;
}

uint64_t dory2_metal_driver_alloc_bytes(const dory2_metal_ctx_t *ctx) {
    if (!ctx || !ctx->device || !obj_resp(ctx->device, "currentAllocatedSize")) return 0u;
    return M_U64(ctx->device, "currentAllocatedSize");
}

void dory2_metal_query_sys_env(dory2_metal_sys_env_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_statistics64_data_t vmstat;
    vm_size_t pg = 0u;
    mach_port_t hp = mach_host_self();
    if (host_page_size(hp, &pg) == KERN_SUCCESS &&
        host_statistics64(hp, HOST_VM_INFO64, (host_info64_t)&vmstat, &count) == KERN_SUCCESS) {
        out->free_ram_bytes     = (uint64_t)(vmstat.free_count + vmstat.speculative_count) * (uint64_t)pg;
        out->inactive_ram_bytes = (uint64_t)vmstat.inactive_count * (uint64_t)pg;
    }
    struct xsw_usage sw;
    size_t swsz = sizeof(sw);
    if (sysctlbyname("vm.swapusage", &sw, &swsz, NULL, 0) == 0) {
        out->swap_total_bytes = sw.xsu_total;
        out->swap_used_bytes  = sw.xsu_used;
    }
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) == 0) {
        out->rss_bytes            = ri.ri_resident_size;
        out->phys_footprint_bytes = ri.ri_phys_footprint;
    }
    id pool = pool_push();
    Class pi_cls = objc_getClass("NSProcessInfo");
    if (pi_cls) {
        id pi = ((id (*)(Class, SEL))objc_msgSend)(pi_cls, sel_registerName("processInfo"));
        if (pi && obj_resp(pi, "thermalState")) {
            out->thermal_state = (int32_t)M_I64(pi, "thermalState");
        }
    }
    pool_pop(pool);
}

void dory2_metal_advise_file_read(int fd, uint64_t offset, uint64_t len) {
    if (fd < 0 || len == 0u) return;
    dory2_metal_sys_env_t env;
    dory2_metal_query_sys_env(&env);
    uint64_t avail = env.free_ram_bytes + env.inactive_ram_bytes;
    double swap_ratio = (env.swap_total_bytes > 0u) ? ((double)env.swap_used_bytes / (double)env.swap_total_bytes) : 0.0;
    /* Per apple-metal-scar-tissue.md: skip F_RDADVISE under tight RAM or heavy swap */
    if (avail < DORY2_METAL_RDADVISE_CHUNK || swap_ratio >= 0.80) return;

    uint64_t rem = len;
    uint64_t cur = offset;
    while (rem > 0u) {
        uint64_t chunk = (rem > DORY2_METAL_RDADVISE_CHUNK) ? DORY2_METAL_RDADVISE_CHUNK : rem;
        struct radvisory ra;
        ra.ra_offset = (off_t)cur;
        ra.ra_count  = (int)chunk; /* strictly <= 512 MiB, prevents int32 overflow */
        (void)fcntl(fd, F_RDADVISE, &ra);
        cur += chunk;
        rem -= chunk;
    }
}

void dory2_metal_offload_region(void *aligned_ptr, size_t aligned_len) {
    if (!aligned_ptr || aligned_len == 0u) return;
    if (((uintptr_t)aligned_ptr & (DORY2_METAL_PAGE_BYTES - 1u)) != 0u) return;
    (void)madvise(aligned_ptr, aligned_len, MADV_FREE_REUSABLE);
    (void)madvise(aligned_ptr, aligned_len, MADV_DONTNEED);
    (void)mprotect(aligned_ptr, aligned_len, PROT_NONE);
}

void dory2_metal_onload_region(int fd, uint64_t file_off, void *aligned_ptr, size_t aligned_len, bool writable) {
    if (!aligned_ptr || aligned_len == 0u) return;
    if (((uintptr_t)aligned_ptr & (DORY2_METAL_PAGE_BYTES - 1u)) != 0u) return;
    (void)mprotect(aligned_ptr, aligned_len, writable ? (PROT_READ | PROT_WRITE) : PROT_READ);
    if (fd >= 0) dory2_metal_advise_file_read(fd, file_off, (uint64_t)aligned_len);
}

bool dory2_metal_query_low_power_mode(void) {
    bool lp = false;
    id pool = pool_push();
    Class pi_cls = objc_getClass("NSProcessInfo");
    if (pi_cls) {
        id pi = ((id (*)(Class, SEL))objc_msgSend)(pi_cls, sel_registerName("processInfo"));
        if (pi && obj_resp(pi, "isLowPowerModeEnabled")) {
            lp = M_BOOL(pi, "isLowPowerModeEnabled");
        }
    }
    pool_pop(pool);
    return lp;
}
