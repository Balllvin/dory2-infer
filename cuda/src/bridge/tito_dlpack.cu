// SM89 (NVIDIA L4) Split-V (64 x 2048) Exact Online Log-Softmax + Stateless Philox-4x32-10
// Gumbel Sampler + Zero-Copy DLManagedTensorVersioned Ring Slab.
// Compiled WITHOUT --use_fast_math and with ZERO atomicAdd for bit-exact deterministic TITO parity.

#include "dory_l4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace dory_l4 {

// ============================================================================
// Self-contained DLPack v1.0 C ABI structures (zero external header dependency)
// ============================================================================
struct DLPackVersion {
  uint32_t major;
  uint32_t minor;
};

struct DLDevice {
  int32_t device_type;  // kDLCUDA = 2
  int32_t device_id;
};

struct DLDataType {
  uint8_t  code;   // kDLUInt = 1 (opaque 16-byte structured record view as [N, 16] uint8)
  uint8_t  bits;
  uint16_t lanes;
};

struct DLTensor {
  void*      data;
  DLDevice   device;
  int32_t    ndim;
  DLDataType dtype;
  int64_t*   shape;
  int64_t*   strides;
  uint64_t   byte_offset;
};

struct DLManagedTensorVersioned {
  DLPackVersion version;
  void*         manager_ctx;
  void (*deleter)(struct DLManagedTensorVersioned* self);
  uint64_t      flags;
  DLTensor      dl_tensor;
};

namespace {

__device__ __forceinline__ uint32_t philox4x32_10_first(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;

  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(M0, c0);
    const uint32_t lo0 = M0 * c0;
    const uint32_t hi1 = __umulhi(M1, c2);
    const uint32_t lo1 = M1 * c2;

    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;

    k0 += W0;
    k1 += W1;
  }
  return c0;
}

__device__ __forceinline__ float u32_to_open01(uint32_t u) {
  const uint32_t mant = u >> 9;
  return (static_cast<float>(mant) + 0.5f) * (1.0f / 8388608.0f);
}

__device__ __forceinline__ SplitVPartial merge_partials(
    const SplitVPartial& a, const SplitVPartial& b) {
  SplitVPartial out{};
  if (a.max_l >= b.max_l) {
    const float sc = (b.max_l == -INFINITY) ? 0.0f : expf(b.max_l - a.max_l);
    out.max_l     = a.max_l;
    out.sum_exp   = a.sum_exp + b.sum_exp * sc;
    out.sum_l_exp = a.sum_l_exp + b.sum_l_exp * sc;
  } else {
    const float sc = (a.max_l == -INFINITY) ? 0.0f : expf(a.max_l - b.max_l);
    out.max_l     = b.max_l;
    out.sum_exp   = b.sum_exp + a.sum_exp * sc;
    out.sum_l_exp = b.sum_l_exp + a.sum_l_exp * sc;
  }
  if (a.best_gumbel > b.best_gumbel ||
      (a.best_gumbel == b.best_gumbel && a.best_tok < b.best_tok)) {
    out.best_gumbel = a.best_gumbel;
    out.best_tok    = a.best_tok;
  } else {
    out.best_gumbel = b.best_gumbel;
    out.best_tok    = b.best_tok;
  }
  return out;
}

}  // namespace

// ============================================================================
// Stage-1: Split-V (64 chunks x 2048 tokens) Online Log-Softmax + Philox Gumbel
// Grid: (64, bucket_batch), Block: 256 threads (8 tokens/thread = 2048/CTA)
// ============================================================================
__global__ void __launch_bounds__(256, 4) tito_split_v_stage1_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ logits_bf16,
    SplitVPartial* __restrict__ partials) {
  const int chunk_id = static_cast<int>(blockIdx.x);  // 0..63
  const int b        = static_cast<int>(blockIdx.y);  // 0..B-1
  const int tid      = static_cast<int>(threadIdx.x); // 0..255
  if (b >= meta->active_batch) return;

  const uint32_t seq_id = static_cast<uint32_t>(meta->slot_ids ? meta->slot_ids[b] : b);
  const uint32_t step_lo = static_cast<uint32_t>(meta->step_id);
  const uint32_t step_hi = static_cast<uint32_t>(meta->step_id >> 32);
  const uint32_t key_lo  = static_cast<uint32_t>(meta->rng_seed);
  const uint32_t key_hi  = static_cast<uint32_t>(meta->rng_seed >> 32);

  const int v_base = chunk_id * DORY_L4_SPLIT_V_WIDTH;
  const __nv_bfloat16* row = logits_bf16 + static_cast<size_t>(b) * DORY2_VOCAB_SIZE;

  SplitVPartial acc{};
  acc.max_l       = -INFINITY;
  acc.sum_exp     = 0.0f;
  acc.sum_l_exp   = 0.0f;
  acc.best_gumbel = -INFINITY;
  acc.best_tok    = v_base + tid;

  #pragma unroll 4
  for (int i = 0; i < 8; ++i) {
    const int tok = v_base + tid + i * 256;
    const float x = __bfloat162float(row[tok]);

    if (x > acc.max_l) {
      const float sc = (acc.max_l == -INFINITY) ? 0.0f : expf(acc.max_l - x);
      acc.sum_exp   = acc.sum_exp * sc + 1.0f;
      acc.sum_l_exp = acc.sum_l_exp * sc + x;
      acc.max_l     = x;
    } else {
      const float e = expf(x - acc.max_l);
      acc.sum_exp   += e;
      acc.sum_l_exp += x * e;
    }

    const uint32_t u32 = philox4x32_10_first(
        static_cast<uint32_t>(tok), seq_id, step_lo, step_hi, key_lo, key_hi);
    const float g = x - logf(-logf(u32_to_open01(u32)));
    if (g > acc.best_gumbel || (g == acc.best_gumbel && tok < acc.best_tok)) {
      acc.best_gumbel = g;
      acc.best_tok    = tok;
    }
  }

  // Deterministic SMEM binary tree reduction across 256 threads (zero atomicAdd).
  __shared__ SplitVPartial s_tree[256];
  s_tree[tid] = acc;
  __syncthreads();

  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      s_tree[tid] = merge_partials(s_tree[tid], s_tree[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    partials[static_cast<size_t>(b) * DORY_L4_SPLIT_V_CHUNKS + chunk_id] = s_tree[0];
  }
}

// ============================================================================
// Stage-2: Deterministic 64-Way Tree Reduction -> TitoTokenRecord Ring Slab
// Grid: (bucket_batch), Block: 64 threads
// ============================================================================
__global__ void __launch_bounds__(64, 4) tito_split_v_stage2_reduce_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ logits_bf16,
    const SplitVPartial* __restrict__ partials,
    TitoTokenRecord* __restrict__ ring_slab,
    int32_t ring_write_idx,
    int32_t bucket_batch,
    const uint8_t* __restrict__ exec_depths) {
  const int b   = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  if (b >= meta->active_batch) return;

  __shared__ SplitVPartial s_tree[DORY_L4_SPLIT_V_CHUNKS];
  s_tree[tid] = partials[static_cast<size_t>(b) * DORY_L4_SPLIT_V_CHUNKS + tid];
  __syncthreads();

  for (int stride = 32; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      s_tree[tid] = merge_partials(s_tree[tid], s_tree[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    const SplitVPartial root = s_tree[0];
    const float log_z      = root.max_l + logf(root.sum_exp);
    const float expected_l = root.sum_l_exp / root.sum_exp;
    const float tok_logit  = __bfloat162float(logits_bf16[static_cast<size_t>(b) * DORY2_VOCAB_SIZE + root.best_tok]);

    TitoTokenRecord rec{};
    rec.token_id         = root.best_tok;
    rec.behavior_logprob = tok_logit - log_z;
    rec.entropy          = log_z - expected_l;
    rec.exec_depth       = exec_depths ? exec_depths[b] : static_cast<uint8_t>(meta->target_k > 0 ? meta->target_k : 4);
    rec.exit_reason      = static_cast<uint8_t>(DORY2_EXIT_NORMAL);
    rec.flags            = static_cast<uint16_t>(DORY2_TITO_FLAG_RING_COMMITTED);

    ring_slab[static_cast<size_t>(ring_write_idx) * static_cast<size_t>(bucket_batch) + b] = rec;
  }
}

cudaError_t launch_tito_split_v_sample(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* logits_bf16,
    SplitVPartial* partials,
    TitoTokenRecord* ring_slab,
    int32_t ring_write_idx,
    int32_t bucket_batch,
    const uint8_t* exec_depths,
    cudaStream_t stream) {
  dim3 grid1(DORY_L4_SPLIT_V_CHUNKS, static_cast<unsigned int>(bucket_batch), 1);
  dim3 block1(256, 1, 1);
  tito_split_v_stage1_kernel<<<grid1, block1, 0, stream>>>(d_meta, logits_bf16, partials);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  dim3 grid2(static_cast<unsigned int>(bucket_batch), 1, 1);
  dim3 block2(DORY_L4_SPLIT_V_CHUNKS, 1, 1);
  tito_split_v_stage2_reduce_kernel<<<grid2, block2, 0, stream>>>(
      d_meta, logits_bf16, partials, ring_slab, ring_write_idx, bucket_batch, exec_depths);
  return cudaGetLastError();
}

// ============================================================================
// Zero-Copy DLManagedTensorVersioned Ring Slab Manager + Event Handoff
// ============================================================================
struct TitoRingDlpackCtx {
  int64_t shape[2];
  int64_t strides[2];
};

static void tito_dlpack_deleter(DLManagedTensorVersioned* self) {
  if (!self) return;
  // Underlying ring slab is owned by TitoDlpackRing; deleter frees only descriptor metadata.
  free(self->manager_ctx);
  free(self);
}

class TitoDlpackRing {
 public:
  cudaError_t init(int32_t ring_slots, int32_t max_batch, int32_t device_id) {
    ring_slots_ = ring_slots;
    max_batch_  = max_batch;
    device_id_  = device_id;
    const size_t bytes = static_cast<size_t>(ring_slots) * max_batch * sizeof(TitoTokenRecord);
    cudaError_t err = cudaMalloc(&slab_, bytes);
    if (err != cudaSuccess) return err;
    err = cudaEventCreateWithFlags(&handoff_event_, cudaEventDisableTiming);
    return err;
  }

  void destroy() {
    if (handoff_event_) {
      cudaEventDestroy(handoff_event_);
      handoff_event_ = nullptr;
    }
    if (slab_) {
      cudaFree(slab_);
      slab_ = nullptr;
    }
  }

  // Producer records handoff event on engine stream; consumer stream waits zero-copy!
  cudaError_t record_producer_ready(cudaStream_t producer_stream) const {
    return cudaEventRecord(handoff_event_, producer_stream);
  }

  cudaError_t wait_consumer_stream(cudaStream_t consumer_stream) const {
    return cudaStreamWaitEvent(consumer_stream, handoff_event_, 0);
  }

  // Exports a single ring slice [active_batch, 16] uint8 as zero-copy DLManagedTensorVersioned.
  DLManagedTensorVersioned* export_slice_dlpack(int32_t ring_idx, int32_t active_batch) const {
    if (!slab_ || ring_idx < 0 || ring_idx >= ring_slots_) return nullptr;
    auto* dl = static_cast<DLManagedTensorVersioned*>(calloc(1, sizeof(DLManagedTensorVersioned)));
    auto* ctx = static_cast<TitoRingDlpackCtx*>(calloc(1, sizeof(TitoRingDlpackCtx)));
    if (!dl || !ctx) {
      free(dl);
      free(ctx);
      return nullptr;
    }
    ctx->shape[0]   = active_batch;
    ctx->shape[1]   = static_cast<int64_t>(sizeof(TitoTokenRecord));  // 16 bytes
    ctx->strides[0] = static_cast<int64_t>(sizeof(TitoTokenRecord));
    ctx->strides[1] = 1;

    dl->version.major          = 1;
    dl->version.minor          = 0;
    dl->manager_ctx            = ctx;
    dl->deleter                = &tito_dlpack_deleter;
    dl->flags                  = 0;
    dl->dl_tensor.data         = slab_ + static_cast<size_t>(ring_idx) * max_batch_;
    dl->dl_tensor.device       = DLDevice{2 /* kDLCUDA */, device_id_};
    dl->dl_tensor.ndim         = 2;
    dl->dl_tensor.dtype        = DLDataType{1 /* kDLUInt */, 8, 1};
    dl->dl_tensor.shape        = ctx->shape;
    dl->dl_tensor.strides      = ctx->strides;
    dl->dl_tensor.byte_offset  = 0;
    return dl;
  }

  TitoTokenRecord* slab() const noexcept { return slab_; }

 private:
  TitoTokenRecord* slab_ = nullptr;
  cudaEvent_t handoff_event_ = nullptr;
  int32_t ring_slots_ = 0;
  int32_t max_batch_ = 0;
  int32_t device_id_ = 0;
};

}  // namespace dory_l4
