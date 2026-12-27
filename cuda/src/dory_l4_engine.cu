// Standalone SM89 (NVIDIA L4) Dory 2.0 4B Inference Engine C++/C Facade

#include "cdb_refill.h"
#include "dory_l4_abi.h"
#include "dory_l4_kernels.cuh"

#include <cuda_runtime.h>
#include <memory>
#include <stdint.h>
#include <string.h>

namespace dory_l4 {

class DoryL4Engine {
 public:
  explicit DoryL4Engine(const Dory2AbiHeader& abi, int32_t max_batch, int32_t total_kv_pages)
      : abi_(abi),
        scheduler_(CdbRefillConfig{
            max_batch,
            1,
            abi.gdp_shared_1loop != 0,
            static_cast<Dory2KvMode>(abi.kv_mode),
            max_batch}),
        kv_alloc_(total_kv_pages) {
    if (abi_.quant_backend_id == DORY2_QUANT_MARLIN_W4A16) {
      linear_backend_ = std::make_unique<MarlinW4A16Backend>();
    } else {
      linear_backend_ = std::make_unique<Fitq2AdapterBackend>();
    }
  }

  ~DoryL4Engine() { shutdown_cuda(); }

  cudaError_t init_cuda(int32_t device_id) {
    device_id_ = device_id;
    cudaError_t err = cudaSetDevice(device_id_);
    if (err != cudaSuccess) return err;
    err = cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) return err;
    err = init_cond_film_lut_slab(&lut_slab_, compute_stream_);
    if (err != cudaSuccess) return err;
    err = pin_cond_luts_in_l2(lut_slab_, compute_stream_);
    if (err != cudaSuccess && err != cudaErrorNotSupported) return err;
    cuda_initialized_ = true;
    return cudaSuccess;
  }

  void shutdown_cuda() {
    if (!cuda_initialized_) return;
    destroy_cond_film_lut_slab(&lut_slab_);
    if (compute_stream_) {
      cudaStreamDestroy(compute_stream_);
      compute_stream_ = nullptr;
    }
    cuda_initialized_ = false;
  }

  const Dory2AbiHeader& abi() const noexcept { return abi_; }
  CdbRefillScheduler& scheduler() noexcept { return scheduler_; }
  SharedPrefixKvAllocator& kv_allocator() noexcept { return kv_alloc_; }
  const IQuantLinearBackend& linear_backend() const noexcept { return *linear_backend_; }
  const CondFilmLutSlab& lut_slab() const noexcept { return lut_slab_; }
  bool is_cuda_initialized() const noexcept { return cuda_initialized_; }

 private:
  Dory2AbiHeader                       abi_;
  CdbRefillScheduler                   scheduler_;
  SharedPrefixKvAllocator                kv_alloc_;
  std::unique_ptr<IQuantLinearBackend> linear_backend_;
  CondFilmLutSlab                      lut_slab_{};
  cudaStream_t                         compute_stream_ = nullptr;
  int32_t                              device_id_ = 0;
  bool                                 cuda_initialized_ = false;
};

}  // namespace dory_l4

// ============================================================================
// C ABI Exports for Python ctypes / DLPack Bridge
// ============================================================================
extern "C" {

void dory_l4_default_abi(Dory2AbiHeader* out_abi) {
  if (!out_abi) return;
  *out_abi = dory2_default_abi_header();
}

int32_t dory_l4_abi_size(void) {
  return static_cast<int32_t>(sizeof(Dory2AbiHeader));
}

int32_t dory_l4_tito_record_size(void) {
  return static_cast<int32_t>(sizeof(TitoTokenRecord));
}

int32_t dory_l4_core_lut_index(int32_t loop_idx, int32_t k) {
  return dory_l4::core_lut_index(loop_idx, k);
}

int32_t dory_l4_coda_lut_index(int32_t k) {
  return dory_l4::coda_lut_index(k);
}

int32_t dory_l4_compute_k_acc(int32_t W, int32_t is_compute_bound, int32_t is_bimodal) {
  return dory_l4::compute_k_acc_threshold(W, is_compute_bound != 0, is_bimodal != 0);
}

void* dory_l4_engine_create(const Dory2AbiHeader* abi, int32_t max_batch, int32_t total_kv_pages) {
  Dory2AbiHeader hdr = abi ? *abi : dory2_default_abi_header();
  return new dory_l4::DoryL4Engine(hdr, max_batch, total_kv_pages);
}

void dory_l4_engine_destroy(void* handle) {
  delete static_cast<dory_l4::DoryL4Engine*>(handle);
}

int32_t dory_l4_engine_init_cuda(void* handle, int32_t device_id) {
  if (!handle) return static_cast<int32_t>(cudaErrorInvalidValue);
  return static_cast<int32_t>(static_cast<dory_l4::DoryL4Engine*>(handle)->init_cuda(device_id));
}

int32_t dory_l4_plan_linear(
    void* handle,
    int32_t m_tokens,
    int32_t n_out,
    int32_t k_in,
    int32_t* out_use_fp8_tc,
    int32_t* out_split_k,
    int32_t* out_stream_k_tiles) {
  if (!handle) return -1;
  auto* eng = static_cast<dory_l4::DoryL4Engine*>(handle);
  const auto plan = eng->linear_backend().plan(m_tokens, n_out, k_in);
  if (out_use_fp8_tc) *out_use_fp8_tc = plan.use_fp8_tc ? 1 : 0;
  if (out_split_k) *out_split_k = plan.split_k;
  if (out_stream_k_tiles) *out_stream_k_tiles = plan.stream_k_tiles;
  return static_cast<int32_t>(eng->linear_backend().id());
}

int32_t dory_l4_host_step_meta_size(void) {
  return static_cast<int32_t>(sizeof(HostStepMeta));
}

int32_t dory_l4_cuda_memcpy_h2d(void* dst_dev, const void* src_host, size_t nbytes, void* stream) {
  if (!dst_dev || !src_host || nbytes == 0) return static_cast<int32_t>(cudaErrorInvalidValue);
  return static_cast<int32_t>(cudaMemcpyAsync(
      dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_gdp_m3_decode_verify(
    const void* d_meta,
    const void* qkv_raw,
    const void* z_raw,
    const void* b_raw,
    const void* a_raw,
    const void* conv_w,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* conv_state,
    void* ssm_state,
    void* out_y,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t max_loops,
    int32_t state_bf16_io,
    int32_t beta_scale2,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_gdp_m3_decode_verify(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(qkv_raw),
      static_cast<const __nv_bfloat16*>(z_raw),
      static_cast<const __nv_bfloat16*>(b_raw),
      static_cast<const __nv_bfloat16*>(a_raw),
      static_cast<const __nv_bfloat16*>(conv_w),
      static_cast<const float*>(A_log),
      static_cast<const float*>(dt_bias),
      static_cast<const __nv_bfloat16*>(norm_w),
      static_cast<__nv_bfloat16*>(conv_state),
      ssm_state,
      static_cast<__nv_bfloat16*>(out_y),
      bucket_batch,
      l_tok,
      max_loops,
      state_bf16_io != 0,
      beta_scale2 != 0,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_gdp_m3_decode_verify_sketch(
    const void* d_meta,
    const void* qkv_raw,
    const void* z_raw,
    const void* b_raw,
    const void* a_raw,
    const void* conv_w,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* conv_state,
    void* ssm_state,
    void* out_y,
    void* sketch_out,
    float g_lo,
    float g_hi,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t max_loops,
    int32_t state_bf16_io,
    int32_t beta_scale2,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_gdp_m3_decode_verify_sketch(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(qkv_raw),
      static_cast<const __nv_bfloat16*>(z_raw),
      static_cast<const __nv_bfloat16*>(b_raw),
      static_cast<const __nv_bfloat16*>(a_raw),
      static_cast<const __nv_bfloat16*>(conv_w),
      static_cast<const float*>(A_log),
      static_cast<const float*>(dt_bias),
      static_cast<const __nv_bfloat16*>(norm_w),
      static_cast<__nv_bfloat16*>(conv_state),
      ssm_state,
      static_cast<__nv_bfloat16*>(out_y),
      static_cast<float*>(sketch_out),
      g_lo,
      g_hi,
      bucket_batch,
      l_tok,
      max_loops,
      state_bf16_io != 0,
      beta_scale2 != 0,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_gdp_decode_m3_sketch_f32(
    const void* d_meta,
    const void* qkv_raw,
    const void* z_raw,
    const void* b_raw,
    const void* a_raw,
    const void* conv_w,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* conv_state,
    void* ssm_state,
    void* out_y,
    void* sketch_out,
    float g_lo,
    float g_hi,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t max_loops,
    int32_t beta_scale2,
    void* stream) {
  return dory_l4_launch_gdp_m3_decode_verify_sketch(
      d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias, norm_w,
      conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi,
      bucket_batch, l_tok, max_loops, 0, beta_scale2, stream);
}

int32_t dory_l4_gdp_decode_m3_sketch_bf16(
    const void* d_meta,
    const void* qkv_raw,
    const void* z_raw,
    const void* b_raw,
    const void* a_raw,
    const void* conv_w,
    const void* A_log,
    const void* dt_bias,
    const void* norm_w,
    void* conv_state,
    void* ssm_state,
    void* out_y,
    void* sketch_out,
    float g_lo,
    float g_hi,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t max_loops,
    int32_t beta_scale2,
    void* stream) {
  return dory_l4_launch_gdp_m3_decode_verify_sketch(
      d_meta, qkv_raw, z_raw, b_raw, a_raw, conv_w, A_log, dt_bias, norm_w,
      conv_state, ssm_state, out_y, sketch_out, g_lo, g_hi,
      bucket_batch, l_tok, max_loops, 1, beta_scale2, stream);
}

void dory_l4_gdp_sketch_hash(
    uint32_t head,
    uint32_t row,
    uint32_t col,
    int32_t* out_bucket,
    float* out_sign) {
  const uint32_t h = dory2_gdp_sketch_hash32(head, row, col);
  if (out_bucket) *out_bucket = static_cast<int32_t>(h & 255u);
  if (out_sign)   *out_sign   = (h & 0x80000000u) ? -1.0f : 1.0f;
}

int32_t dory_l4_launch_gdp_m3_chunked_wy_prefill(
    const void* v_conv,
    const void* k_conv,
    const void* q_conv,
    const void* beta_in,
    const void* log_g,
    void* ssm_state,
    void* out_o,
    int32_t batch,
    int32_t seq_len,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_gdp_m3_chunked_wy_prefill(
      static_cast<const float*>(v_conv),
      static_cast<const float*>(k_conv),
      static_cast<const float*>(q_conv),
      static_cast<const float*>(beta_in),
      static_cast<const float*>(log_g),
      static_cast<float*>(ssm_state),
      static_cast<float*>(out_o),
      batch,
      seq_len,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_build_cond_luts_range(
    const void* cond_vecs,
    const void* gamma_w,
    const void* gamma_b,
    const void* beta_w,
    const void* beta_b,
    const void* gate_w,
    const void* gate_b,
    const void* agate_w,
    const void* agate_b,
    void* film_lut_out,
    void* gate_lut_out,
    int32_t n_layers,
    int32_t n_lut,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_build_cond_luts_range(
      static_cast<const __nv_bfloat16*>(cond_vecs),
      static_cast<const __nv_bfloat16*>(gamma_w),
      static_cast<const __nv_bfloat16*>(gamma_b),
      static_cast<const __nv_bfloat16*>(beta_w),
      static_cast<const __nv_bfloat16*>(beta_b),
      static_cast<const __nv_bfloat16*>(gate_w),
      static_cast<const __nv_bfloat16*>(gate_b),
      static_cast<const __nv_bfloat16*>(agate_w),
      static_cast<const __nv_bfloat16*>(agate_b),
      static_cast<__nv_bfloat16*>(film_lut_out),
      static_cast<__nv_bfloat16*>(gate_lut_out),
      n_layers,
      n_lut,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_rmsnorm_film_lora_down(
    const void* d_meta,
    const void* x_in,
    const void* rms_w,
    const void* film_lut,
    const void* gate_lut,
    const void* down_proj_w,
    void* y_film_out,
    void* h_rank_out,
    int32_t m_tokens,
    float rms_eps,
    int32_t gate_post_b,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_rmsnorm_film_lora_down(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(x_in),
      static_cast<const __nv_bfloat16*>(rms_w),
      static_cast<const __nv_bfloat16*>(film_lut),
      static_cast<const __nv_bfloat16*>(gate_lut),
      static_cast<const __nv_bfloat16*>(down_proj_w),
      static_cast<__nv_bfloat16*>(y_film_out),
      static_cast<__nv_bfloat16*>(h_rank_out),
      m_tokens,
      rms_eps,
      gate_post_b != 0,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_lora_up_add_seam_epilogue(
    const void* d_meta,
    const void* x_res,
    const void* mixer_out,
    const void* h_rank,
    const void* up_proj_w,
    const void* film_lut,
    const void* prev_state,
    const void* beta_state,
    const void* seam_lut,
    void* out_state,
    int32_t m_tokens,
    int32_t apply_seam,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_lora_up_add_seam_epilogue(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(x_res),
      static_cast<const __nv_bfloat16*>(mixer_out),
      static_cast<const __nv_bfloat16*>(h_rank),
      static_cast<const __nv_bfloat16*>(up_proj_w),
      static_cast<const __nv_bfloat16*>(film_lut),
      static_cast<const __nv_bfloat16*>(prev_state),
      static_cast<const __nv_bfloat16*>(beta_state),
      static_cast<const __nv_bfloat16*>(seam_lut),
      static_cast<__nv_bfloat16*>(out_state),
      m_tokens,
      apply_seam != 0,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_kv_quantize_write_q84(
    const void* d_meta,
    const void* k_in,
    const void* v_in,
    void* k_q8,
    void* k_scale,
    void* v_q4,
    void* v_scale,
    int32_t num_pages,
    int32_t bucket_batch,
    int32_t l_tok,
    int32_t commit_to_paged,
    void* stream) {
  dory_l4::PagedKvQ84Pool pool{};
  pool.k_q8 = static_cast<int8_t*>(k_q8);
  pool.k_scale = static_cast<__half*>(k_scale);
  pool.v_q4 = static_cast<uint8_t*>(v_q4);
  pool.v_scale = static_cast<__half*>(v_scale);
  pool.num_pages = num_pages;
  return static_cast<int32_t>(dory_l4::launch_kv_quantize_write_q84(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(k_in),
      static_cast<const __nv_bfloat16*>(v_in),
      pool,
      bucket_batch,
      l_tok,
      commit_to_paged != 0,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_nope_fa2_q84_decode(
    const void* d_meta,
    const void* q_in,
    void* k_q8,
    void* k_scale,
    void* v_q4,
    void* v_scale,
    int32_t num_pages,
    void* split_o,
    void* split_m,
    void* split_l,
    void* out_o,
    int32_t bucket_batch,
    int32_t max_splits,
    int32_t has_shared_prefix,
    void* stream) {
  dory_l4::PagedKvQ84Pool pool{};
  pool.k_q8 = static_cast<int8_t*>(k_q8);
  pool.k_scale = static_cast<__half*>(k_scale);
  pool.v_q4 = static_cast<uint8_t*>(v_q4);
  pool.v_scale = static_cast<__half*>(v_scale);
  pool.num_pages = num_pages;
  return static_cast<int32_t>(dory_l4::launch_nope_fa2_q84_decode(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(q_in),
      pool,
      static_cast<float*>(split_o),
      static_cast<float*>(split_m),
      static_cast<float*>(split_l),
      static_cast<__nv_bfloat16*>(out_o),
      bucket_batch,
      max_splits,
      has_shared_prefix != 0,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_launch_tito_split_v_sample(
    const void* d_meta,
    const void* logits_bf16,
    void* partials,
    void* ring_slab,
    int32_t ring_write_idx,
    int32_t bucket_batch,
    const void* exec_depths,
    void* stream) {
  return static_cast<int32_t>(dory_l4::launch_tito_split_v_sample(
      static_cast<const HostStepMeta*>(d_meta),
      static_cast<const __nv_bfloat16*>(logits_bf16),
      static_cast<dory_l4::SplitVPartial*>(partials),
      static_cast<TitoTokenRecord*>(ring_slab),
      ring_write_idx,
      bucket_batch,
      static_cast<const uint8_t*>(exec_depths),
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_relu2_union_pack_f16(
    const void* z_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    void*       stream) {
  return static_cast<int32_t>(dory_l4::launch_relu2_union_pack_f16(
      static_cast<const __half*>(z_f16),
      static_cast<__half*>(a_packed_f16),
      static_cast<int32_t*>(active_k),
      static_cast<int32_t*>(num_active),
      batch,
      d_ff,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_sp_union_down_proj_f16(
    const void* a_packed_f16,
    const void* active_k,
    const void* num_active,
    const void* w_down_f16,
    void*       out_f16,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       stream) {
  return static_cast<int32_t>(dory_l4::launch_sp_union_down_proj_f16(
      static_cast<const __half*>(a_packed_f16),
      static_cast<const int32_t*>(active_k),
      static_cast<const int32_t*>(num_active),
      static_cast<const __half*>(w_down_f16),
      static_cast<__half*>(out_f16),
      batch,
      d_ff,
      d_model,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_relu2_sparse_down_f16(
    const void* z_f16,
    const void* w_down_f16,
    void*       out_f16,
    void*       a_packed_f16,
    void*       active_k,
    void*       num_active,
    int32_t     batch,
    int32_t     d_ff,
    int32_t     d_model,
    void*       stream) {
  return static_cast<int32_t>(dory_l4::launch_relu2_sparse_down_f16(
      static_cast<const __half*>(z_f16),
      static_cast<const __half*>(w_down_f16),
      static_cast<__half*>(out_f16),
      static_cast<__half*>(a_packed_f16),
      static_cast<int32_t*>(active_k),
      static_cast<int32_t*>(num_active),
      batch,
      d_ff,
      d_model,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_m3_treewy_verify_f32(
    const void* s0_f32,
    const void* parent_i32,
    const void* q_f32,
    const void* k_f32,
    const void* v_f32,
    const void* beta_f32,
    const void* log_g_f32,
    void*       out_f32,
    void*       v_tilde_f32,
    int32_t     batch,
    int32_t     num_nodes,
    void*       stream) {
  return static_cast<int32_t>(dory_l4::launch_m3_treewy_verify_f32(
      static_cast<const float*>(s0_f32),
      static_cast<const int32_t*>(parent_i32),
      static_cast<const float*>(q_f32),
      static_cast<const float*>(k_f32),
      static_cast<const float*>(v_f32),
      static_cast<const float*>(beta_f32),
      static_cast<const float*>(log_g_f32),
      static_cast<float*>(out_f32),
      static_cast<float*>(v_tilde_f32),
      batch,
      num_nodes,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_m3_treewy_reconstruct_state_f32(
    const void* s0_f32,
    const void* v_tilde_f32,
    const void* k_f32,
    const void* log_g_f32,
    const void* parent_i32,
    const void* accepted_nodes_i32,
    void*       s_out_f32,
    int32_t     batch,
    int32_t     num_nodes,
    void*       stream) {
  return static_cast<int32_t>(dory_l4::launch_m3_treewy_reconstruct_state_f32(
      static_cast<const float*>(s0_f32),
      static_cast<const float*>(v_tilde_f32),
      static_cast<const float*>(k_f32),
      static_cast<const float*>(log_g_f32),
      static_cast<const int32_t*>(parent_i32),
      static_cast<const int32_t*>(accepted_nodes_i32),
      static_cast<float*>(s_out_f32),
      batch,
      num_nodes,
      static_cast<cudaStream_t>(stream)));
}

int32_t dory_l4_router_v2_decide_f16(
    const void* h13_f16,
    const void* w_proj_f16,
    const void* proj_b_f32,
    const void* bn_w_f32,
    const void* bn_b_f32,
    const void* gate_w_f16,
    const void* gate_b_f32,
    const void* out_w_f16,
    const void* depth_values_f32,
    void*       workspace_f32,
    void*       out_score_f32,
    void*       out_routed_k_i32,
    int32_t     prompt_len,
    int32_t     d_model,
    int32_t     d_mid,
    int32_t     n_classes,
    float       alpha_ema,
    float       rms_eps,
    float       router_tau,
    float       tail_weight,
    int32_t     tail_window,
    float       tau_12,
    float       tau_24,
    int32_t     hard_pin_ctx_tokens,
    int32_t     is_compaction_turn,
    void*       stream) {
  return static_cast<int32_t>(dory_l4::launch_router_v2_decide_f16(
      static_cast<const __half*>(h13_f16),
      static_cast<const __half*>(w_proj_f16),
      static_cast<const float*>(proj_b_f32),
      static_cast<const float*>(bn_w_f32),
      static_cast<const float*>(bn_b_f32),
      static_cast<const __half*>(gate_w_f16),
      static_cast<const float*>(gate_b_f32),
      static_cast<const __half*>(out_w_f16),
      static_cast<const float*>(depth_values_f32),
      static_cast<float*>(workspace_f32),
      static_cast<float*>(out_score_f32),
      static_cast<int32_t*>(out_routed_k_i32),
      prompt_len,
      d_model,
      d_mid,
      n_classes,
      alpha_ema,
      rms_eps,
      router_tau,
      tail_weight,
      tail_window,
      tau_12,
      tau_24,
      hard_pin_ctx_tokens,
      is_compaction_turn,
      static_cast<cudaStream_t>(stream)));
}

}  // extern "C"

