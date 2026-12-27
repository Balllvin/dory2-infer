// SM89 (NVIDIA L4) NoPE FlashAttention-2 / FlashDecoding with SoA Q8_0 Keys + Q4_0 Values
// Compiled WITHOUT --use_fast_math for exact LSE softmax merging.

#include "dory_l4_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace dory_l4 {

namespace {

constexpr float kNoPeScale = 0.08838834764831844f;  // 1 / sqrt(128)

// Exact PTX IEEE-754 0x6400 magic-bias half2 dequantization for Q4_0:
//   OR-ing nibble u in [0..15] into 0x6400 (1024.0h) -> (1024 + u);
//   subtracting 0x6408 (1032.0h) -> signed (u - 8) in [-8, +7] as half2.
__device__ __forceinline__ __half2 dequant_q4_pair_ptx(uint32_t packed_byte) {
  uint32_t h2_bits;
  constexpr uint32_t kMagicBias   = 0x64006400u;
  constexpr uint32_t kSubZeroBias = 0x64086408u;
  const uint32_t lo_nib = (packed_byte & 0x0Fu);
  const uint32_t hi_nib = ((packed_byte >> 4) & 0x0Fu) << 16;
  const uint32_t nibs = lo_nib | hi_nib;
  asm("lop3.b32 %0, %1, %2, 0, 0xFC;\n\t"
      "sub.f16x2 %0, %0, %3;\n\t"
      : "=r"(h2_bits)
      : "r"(nibs), "r"(kMagicBias), "r"(kSubZeroBias));
  return *reinterpret_cast<const __half2*>(&h2_bits);
}

// Exact PTX IEEE-754 0x6400 magic-bias half2 dequantization for Q8_0:
//   u = (int8 ^ 0x80) in [0..255]; (0x6400 | u) - 0x6480 = (1024 + u) - 1152 = s in [-128, 127].
__device__ __forceinline__ __half2 dequant_q8_pair_ptx(int8_t s0, int8_t s1) {
  uint32_t h2_bits;
  constexpr uint32_t kMagicBias   = 0x64006400u;
  constexpr uint32_t kSubZeroBias = 0x64806480u;
  const uint32_t u0 = static_cast<uint32_t>(static_cast<uint8_t>(s0) ^ 0x80u);
  const uint32_t u1 = static_cast<uint32_t>(static_cast<uint8_t>(s1) ^ 0x80u);
  const uint32_t packed = u0 | (u1 << 16);
  asm("lop3.b32 %0, %1, %2, 0, 0xFC;\n\t"
      "sub.f16x2 %0, %0, %3;\n\t"
      : "=r"(h2_bits)
      : "r"(packed), "r"(kMagicBias), "r"(kSubZeroBias));
  return *reinterpret_cast<const __half2*>(&h2_bits);
}

__device__ __forceinline__ void cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float warp_sum32(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float warp_max32(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

}  // namespace

__global__ void __launch_bounds__(128, 4) kv_quantize_write_q84_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    PagedKvQ84Pool pool,
    int32_t l_tok,
    bool commit_to_paged) {
  const int b    = static_cast<int>(blockIdx.x);
  const int tok  = static_cast<int>(blockIdx.y);
  const int h_kv = static_cast<int>(blockIdx.z);
  const int d    = static_cast<int>(threadIdx.x);
  const int grp  = d >> 5;
  const int lane = d & 31;

  if (b >= meta->active_batch) return;

  const size_t in_off = (((static_cast<size_t>(b) * l_tok + tok) * DORY2_GQA_N_KV_HEADS + h_kv) *
                         DORY2_GQA_HEAD_DIM) +
                        d;

  if (!commit_to_paged && pool.transient_k_bf16 && pool.transient_v_bf16) {
    pool.transient_k_bf16[in_off] = k_in[in_off];
    pool.transient_v_bf16[in_off] = v_in[in_off];
    return;
  }

  const int32_t seq_pos = (meta->kv_seq_lens ? meta->kv_seq_lens[b] : 0) + tok;
  const int32_t page_idx = seq_pos / DORY2_KV_PAGE_SIZE;
  const int32_t page_off = seq_pos % DORY2_KV_PAGE_SIZE;
  const int32_t phys_page =
      meta->kv_page_table ? meta->kv_page_table[b * meta->kv_page_stride + page_idx] : page_idx;
  if (phys_page < 0 || phys_page >= pool.num_pages) return;

  const float kv = __bfloat162float(k_in[in_off]);
  const float vv = __bfloat162float(v_in[in_off]);

  const float k_amax = warp_max32(fabsf(kv));
  const float k_sc = (k_amax > 1e-8f) ? (k_amax / 127.0f) : 1.0f;
  const int32_t kq = max(-127, min(127, __float2int_rn(kv / k_sc)));

  const size_t page_head_base =
      (static_cast<size_t>(phys_page) * DORY2_GQA_N_KV_HEADS + h_kv) * DORY2_KV_PAGE_SIZE + page_off;
  pool.k_q8[page_head_base * DORY2_GQA_HEAD_DIM + d] = static_cast<int8_t>(kq);
  if (lane == 0) {
    pool.k_scale[page_head_base * 4u + grp] = __float2half(k_sc);
  }

  const float v_amax = warp_max32(fabsf(vv));
  const float v_sc = (v_amax > 1e-8f) ? (v_amax / 7.0f) : 1.0f;
  const uint32_t vq = static_cast<uint32_t>(max(-8, min(7, __float2int_rn(vv / v_sc))) + 8);
  const uint32_t vq_hi = __shfl_down_sync(0xffffffffu, vq, 1);

  if ((d & 1) == 0) {
    pool.v_q4[page_head_base * (DORY2_GQA_HEAD_DIM / 2) + (d >> 1)] =
        static_cast<uint8_t>((vq & 0xFu) | ((vq_hi & 0xFu) << 4));
  }
  if (lane == 0) {
    pool.v_scale[page_head_base * 4u + grp] = __float2half(v_sc);
  }
}

__global__ void __launch_bounds__(128, 4) nope_fa2_q84_split_kv_kernel(
    const HostStepMeta* __restrict__ meta,
    const __nv_bfloat16* __restrict__ q_in,
    PagedKvQ84Pool pool,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int32_t max_splits,
    bool has_shared_prefix) {
  const int b        = static_cast<int>(blockIdx.x);
  const int h_q      = static_cast<int>(blockIdx.y);
  const int split_id = static_cast<int>(blockIdx.z);
  const int tid      = static_cast<int>(threadIdx.x);
  const int h_kv     = h_q / DORY2_GQA_GROUP_SIZE;

  if (b >= meta->active_batch) return;

  const int32_t total_len  = meta->kv_seq_lens ? meta->kv_seq_lens[b] : 0;
  const int32_t prefix_len = has_shared_prefix ? min(meta->shared_prefix_len, total_len) : 0;

  int32_t tok_start = 0;
  int32_t tok_end   = 0;
  bool use_shared_table = false;

  if (has_shared_prefix && split_id == 0) {
    tok_start = 0;
    tok_end   = prefix_len;
    use_shared_table = (meta->shared_prefix_pages != nullptr);
  } else {
    const int32_t suffix_splits = has_shared_prefix ? max(1, max_splits - 1) : max_splits;
    const int32_t s_idx         = has_shared_prefix ? (split_id - 1) : split_id;
    const int32_t suffix_len    = max(0, total_len - prefix_len);
    const int32_t chunk         = (suffix_len + suffix_splits - 1) / suffix_splits;
    tok_start = prefix_len + s_idx * chunk;
    tok_end   = min(total_len, tok_start + chunk);
  }

  const size_t meta_idx = (static_cast<size_t>(b) * DORY2_GQA_N_HEADS + h_q) * max_splits + split_id;
  if (tok_start >= tok_end) {
    if (tid == 0) {
      split_m[meta_idx] = -INFINITY;
      split_l[meta_idx] = 0.0f;
    }
    split_o[meta_idx * DORY2_GQA_HEAD_DIM + tid] = 0.0f;
    return;
  }

  __shared__ __align__(16) int8_t  s_k_q8[DORY2_KV_PAGE_SIZE][DORY2_GQA_HEAD_DIM];
  __shared__ __align__(16) uint8_t s_v_q4[DORY2_KV_PAGE_SIZE][DORY2_GQA_HEAD_DIM / 2];
  __shared__ __align__(16) __half  s_k_sc[DORY2_KV_PAGE_SIZE][4];
  __shared__ __align__(16) __half  s_v_sc[DORY2_KV_PAGE_SIZE][4];
  __shared__ float s_dot_partials[4];

  const float q_val = __bfloat162float(
      q_in[(static_cast<size_t>(b) * DORY2_GQA_N_HEADS + h_q) * DORY2_GQA_HEAD_DIM + tid]) * kNoPeScale;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o_i = 0.0f;

  const int32_t first_page = tok_start / DORY2_KV_PAGE_SIZE;
  const int32_t last_page  = (tok_end - 1) / DORY2_KV_PAGE_SIZE;

  for (int32_t p_logical = first_page; p_logical <= last_page; ++p_logical) {
    const int32_t phys_page =
        use_shared_table
            ? meta->shared_prefix_pages[p_logical]
            : (meta->kv_page_table ? meta->kv_page_table[b * meta->kv_page_stride + p_logical] : p_logical);
    if (phys_page < 0 || phys_page >= pool.num_pages) continue;

    const size_t page_h_tok0 =
        (static_cast<size_t>(phys_page) * DORY2_GQA_N_KV_HEADS + h_kv) * DORY2_KV_PAGE_SIZE;
    cp_async_16b(&s_k_q8[0][0] + tid * 16, pool.k_q8 + page_h_tok0 * DORY2_GQA_HEAD_DIM + tid * 16);
    if (tid < 64) {
      cp_async_16b(&s_v_q4[0][0] + tid * 16, pool.v_q4 + page_h_tok0 * (DORY2_GQA_HEAD_DIM / 2) + tid * 16);
    }
    if (tid < 8) {
      cp_async_16b(&s_k_sc[0][0] + tid * 8, pool.k_scale + page_h_tok0 * 4u + tid * 8);
      cp_async_16b(&s_v_sc[0][0] + tid * 8, pool.v_scale + page_h_tok0 * 4u + tid * 8);
    }
    cp_async_commit_wait();
    __syncthreads();

    const int32_t t_lo = max(0, tok_start - p_logical * DORY2_KV_PAGE_SIZE);
    const int32_t t_hi = min(DORY2_KV_PAGE_SIZE, tok_end - p_logical * DORY2_KV_PAGE_SIZE);
    const int grp  = tid >> 5;
    const int lane = tid & 31;

    for (int32_t t = t_lo; t < t_hi; ++t) {
      const int pair_base = tid & ~1;
      const __half2 kh2 = dequant_q8_pair_ptx(s_k_q8[t][pair_base], s_k_q8[t][pair_base + 1]);
      const float2 kf2  = __half22float2(kh2);
      const float k_f   = ((tid & 1) == 0 ? kf2.x : kf2.y) * __half2float(s_k_sc[t][grp]);

      const float wsum = warp_sum32(q_val * k_f);
      if (lane == 0) s_dot_partials[grp] = wsum;
      __syncthreads();
      const float score = s_dot_partials[0] + s_dot_partials[1] + s_dot_partials[2] + s_dot_partials[3];

      const __half2 vh2 = dequant_q4_pair_ptx(s_v_q4[t][tid >> 1]);
      const float2 vf2  = __half22float2(vh2);
      const float v_f   = ((tid & 1) == 0 ? vf2.x : vf2.y) * __half2float(s_v_sc[t][grp]);

      const float m_new = fmaxf(m_i, score);
      const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
      const float p     = expf(score - m_new);
      l_i = l_i * alpha + p;
      o_i = o_i * alpha + p * v_f;
      m_i = m_new;
      __syncthreads();
    }
  }

  if (tid == 0) {
    split_m[meta_idx] = m_i;
    split_l[meta_idx] = l_i;
  }
  split_o[meta_idx * DORY2_GQA_HEAD_DIM + tid] = o_i;
}

__global__ void __launch_bounds__(128, 4) nope_fa2_lse_merge_kernel(
    const HostStepMeta* __restrict__ meta,
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    __nv_bfloat16* __restrict__ out_o,
    int32_t max_splits) {
  const int b   = static_cast<int>(blockIdx.x);
  const int h_q = static_cast<int>(blockIdx.y);
  const int d   = static_cast<int>(threadIdx.x);
  if (b >= meta->active_batch) return;

  const size_t base = (static_cast<size_t>(b) * DORY2_GQA_N_HEADS + h_q) * max_splits;
  float m_global = -INFINITY;
  for (int s = 0; s < max_splits; ++s) {
    m_global = fmaxf(m_global, split_m[base + s]);
  }
  float l_global = 0.0f;
  float o_global = 0.0f;
  for (int s = 0; s < max_splits; ++s) {
    const float ms = split_m[base + s];
    const float ls = split_l[base + s];
    if (ls > 0.0f && ms > -INFINITY) {
      const float w = expf(ms - m_global);
      l_global += ls * w;
      o_global = fmaf(split_o[(base + s) * DORY2_GQA_HEAD_DIM + d], w, o_global);
    }
  }
  const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
  out_o[(static_cast<size_t>(b) * DORY2_GQA_N_HEADS + h_q) * DORY2_GQA_HEAD_DIM + d] =
      __float2bfloat16(o_global * inv_l);
}

cudaError_t launch_kv_quantize_write_q84(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    PagedKvQ84Pool pool,
    int32_t bucket_batch,
    int32_t l_tok,
    bool commit_to_paged,
    cudaStream_t stream) {
  dim3 grid(static_cast<unsigned int>(bucket_batch),
            static_cast<unsigned int>(l_tok),
            DORY2_GQA_N_KV_HEADS);
  dim3 block(DORY2_GQA_HEAD_DIM, 1, 1);
  kv_quantize_write_q84_kernel<<<grid, block, 0, stream>>>(
      d_meta, k_in, v_in, pool, l_tok, commit_to_paged);
  return cudaGetLastError();
}

cudaError_t launch_nope_fa2_q84_decode(
    const HostStepMeta* d_meta,
    const __nv_bfloat16* q_in,
    PagedKvQ84Pool pool,
    float* split_o,
    float* split_m,
    float* split_l,
    __nv_bfloat16* out_o,
    int32_t bucket_batch,
    int32_t max_splits,
    bool has_shared_prefix,
    cudaStream_t stream) {
  dim3 grid1(static_cast<unsigned int>(bucket_batch),
             DORY2_GQA_N_HEADS,
             static_cast<unsigned int>(max_splits));
  dim3 block(DORY2_GQA_HEAD_DIM, 1, 1);
  nope_fa2_q84_split_kv_kernel<<<grid1, block, 0, stream>>>(
      d_meta, q_in, pool, split_o, split_m, split_l, max_splits, has_shared_prefix);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  dim3 grid2(static_cast<unsigned int>(bucket_batch), DORY2_GQA_N_HEADS, 1);
  nope_fa2_lse_merge_kernel<<<grid2, block, 0, stream>>>(
      d_meta, split_o, split_m, split_l, out_o, max_splits);
  return cudaGetLastError();
}

}  // namespace dory_l4
