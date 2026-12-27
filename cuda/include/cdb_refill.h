#ifndef DORY_L4_CDB_REFILL_H
#define DORY_L4_CDB_REFILL_H

#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_set>
#include <vector>

#include "dory_l4_abi.h"

namespace dory_l4 {

// ============================================================================
// Stateless Philox-4x32-10 PRNG (exact match between host C++20 and SM89 CUDA)
// ============================================================================
struct Philox4x32Out {
  uint32_t v[4];
};

inline Philox4x32Out philox4x32_10_host(uint32_t c0, uint32_t c1, uint32_t c2,
                                        uint32_t c3, uint32_t k0, uint32_t k1) noexcept {
  constexpr uint32_t M0 = 0xD2511F53u;
  constexpr uint32_t M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u;
  constexpr uint32_t W1 = 0xBB67AE85u;

  for (int r = 0; r < 10; ++r) {
    uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
    uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
    uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    uint32_t lo0 = static_cast<uint32_t>(p0);
    uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    uint32_t lo1 = static_cast<uint32_t>(p1);

    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;

    k0 += W0;
    k1 += W1;
  }
  return Philox4x32Out{{c0, c1, c2, c3}};
}

// Uniform open-interval (0, 1) float32 from uint32 (safe for -log(-log(u)) Gumbel).
inline float uint32_to_uniform_open01(uint32_t u) noexcept {
  const uint32_t mant = u >> 9;  // 23 bits in [0, 2^23 - 1]; (mant + 0.5) is exact in FP32
  return (static_cast<float>(mant) + 0.5f) * (1.0f / 8388608.0f);
}

// ============================================================================
// Shared-Prefix Paged KV Block Allocator (PAGE_SIZE = 16)
// ============================================================================
struct SharedPrefixHandle {
  int32_t prefix_id = -1;
  int32_t num_tokens = 0;
  std::vector<int32_t> pages;
};

struct SeqKvPages {
  int32_t seq_id = -1;
  int32_t shared_prefix_tokens = 0;
  int32_t total_tokens = 0;
  std::vector<int32_t> shared_pages;  // Ref-counted, read-only shared prompt pages
  std::vector<int32_t> suffix_pages;  // Private per-rollout suffix pages
};

class SharedPrefixKvAllocator {
 public:
  static constexpr int32_t kPageSize = DORY2_KV_PAGE_SIZE;  // 16

  explicit SharedPrefixKvAllocator(int32_t total_physical_pages);

  // Allocates ref-counted shared prompt pages (initial ref_count = 1).
  SharedPrefixHandle allocate_shared_prefix(int32_t prompt_tokens);

  // Zero-copy fork: increments ref_count on every shared page, allocates 0 pages.
  SeqKvPages fork_rollout(int32_t seq_id, const SharedPrefixHandle& prefix);

  // Appends generated tokens to a rollout private suffix pages.
  bool append_tokens(SeqKvPages& seq, int32_t n_tokens);

  // Frees private suffix pages and decrements ref_counts on shared prompt pages.
  void free_sequence(SeqKvPages& seq);

  // Releases the owner reference held by SharedPrefixHandle itself.
  void release_prefix_handle(SharedPrefixHandle& prefix);

  int32_t free_page_count() const noexcept { return static_cast<int32_t>(free_pages_.size()); }
  int32_t total_page_count() const noexcept { return total_pages_; }
  int32_t page_ref_count(int32_t page_id) const noexcept;

  // Materializes flat page table row for device upload [shared..., suffix...].
  void materialize_page_table(const SeqKvPages& seq, int32_t* dst, int32_t stride) const noexcept;

 private:
  int32_t alloc_one_page();
  void dec_ref_page(int32_t page_id);

  int32_t total_pages_ = 0;
  int32_t next_prefix_id_ = 1;
  std::vector<int32_t> free_pages_;
  std::vector<int32_t> ref_counts_;
};

// ============================================================================
// 4-Stage Asynchronous CDB Refill Scheduler (Q_P, Q_I, Q_R, Q_C)
// ============================================================================
struct SeqScheduleState {
  int32_t seq_id = -1;
  int32_t slot_id = -1;
  int32_t target_k = 4;            // Depth budget k in [1..4]
  int32_t cur_loop = 0;            // Next Core loop index i to execute
  int32_t last_written_loop = 0;   // Highest loop slot written by previous token
  int32_t tokens_remaining = 0;    // Remaining decode steps
  int32_t kv_len = 0;
  bool    is_prefill = false;
  bool    finished = false;
};

struct CdbRefillConfig {
  int32_t max_batch_W = 128;        // Active wave capacity W
  int32_t seq_tokens_L = 1;         // 1 = pure decode, >1 = verify/prefill
  bool    gdp_shared_1loop = false; // 1-loop shared GDP state mode toggle
  Dory2KvMode kv_mode = DORY2_KV_PER_LOOP;
  int32_t max_slots = 256;
};

struct CdbWaveStep {
  Dory2GraphFamily family = DORY2_GRAPH_CORE_G_R;
  int32_t active_batch = 0;
  int32_t bucket_batch = 0;
  int32_t loop_idx = 0;
  int32_t k_acc_threshold = 0;
  bool    refill_triggered = false;
  std::vector<int32_t> slot_ids;
  std::vector<int32_t> gdp_rd_loop;
  std::vector<int32_t> gdp_wr_loop;
  std::vector<int32_t> slot_lut_indices;
};

// Boundary-amortized K_acc(W) policy:
//   - Automatic No-Refill fallback (returns 0) when W <= 16 and histogram is bimodal.
//   - Bandwidth-bound (decode B <= 128, L == 1): clamp(W/2, 16, 64), capped at W.
//   - Compute-bound (verify/prefill L > 1 or B > 128): max(1, W/4).
int32_t compute_k_acc_threshold(int32_t W, bool is_compute_bound, bool is_bimodal_hist) noexcept;

// Rounds active batch size to fixed CUDA Graph bucket sizes {16, 32, 64, 128, 256}.
int32_t select_graph_bucket(int32_t active_batch, int32_t max_bucket = 256) noexcept;

class CdbRefillScheduler {
 public:
  explicit CdbRefillScheduler(const CdbRefillConfig& cfg);

  int32_t enqueue_sequence(int32_t target_k, int32_t prompt_len, int32_t max_gen_tokens);
  void set_sequence_depth(int32_t seq_id, int32_t target_k);

  // GDP state carry-forward pointer redirect:
  //   gdp_shared_1loop ? 0 : min(loop_idx, last_written_loop[seq_id])
  int32_t gdp_read_loop(int32_t seq_id, int32_t loop_idx) const noexcept;
  int32_t gdp_write_loop(int32_t seq_id, int32_t loop_idx) const noexcept;

  // Commits executed loop depth k for seq_id at end of token (sets last_written_loop = k - 1).
  void commit_gdp_token_depth(int32_t seq_id, int32_t exec_depth) noexcept;

  void set_gdp_shared_1loop(bool enabled) noexcept { cfg_.gdp_shared_1loop = enabled; }
  bool gdp_shared_1loop() const noexcept { return cfg_.gdp_shared_1loop; }

  bool is_bimodal_histogram() const noexcept;
  bool schedule_next_wave(CdbWaveStep& out_step);

  // Double-buffered HostStepMeta[2] zero-stall lookahead preparation.
  HostStepMeta& prepare_next_host_meta(const CdbWaveStep& wave, uint64_t step_id, uint64_t rng_seed) noexcept;
  const HostStepMeta& active_host_meta() const noexcept { return meta_ring_[active_meta_idx_]; }
  int32_t active_meta_buffer_index() const noexcept { return active_meta_idx_; }

  size_t q_p_size() const noexcept { return q_p_.size(); }
  size_t q_i_size() const noexcept { return q_i_.size(); }
  size_t q_r_size() const noexcept { return q_r_.size(); }
  size_t q_c_size() const noexcept { return q_c_.size(); }

  const SeqScheduleState* get_seq(int32_t seq_id) const noexcept;

 private:
  CdbRefillConfig cfg_;
  std::vector<SeqScheduleState> seqs_;
  std::vector<int32_t> free_slots_;

  std::deque<int32_t> q_p_;
  std::vector<int32_t> q_i_;
  std::vector<int32_t> q_r_;
  std::vector<int32_t> q_c_;

  int32_t accumulated_free_slots_ = 0;
  HostStepMeta meta_ring_[2]{};
  int32_t active_meta_idx_ = 0;
};

// ============================================================================
// Monte Carlo Throughput / Wave-Utilization Evaluator for CDB Refill Policies
// ============================================================================
struct CdbMonteCarloResult {
  double lockstep_effective_util;
  double refill_k1_effective_util;
  double refill_k_half_effective_util;
  double lockstep_total_cost;
  double refill_k1_total_cost;
  double refill_k_half_total_cost;
};

CdbMonteCarloResult run_cdb_refill_monte_carlo(
    int32_t W,
    int32_t num_tokens_to_emit,
    const float depth_probs[4],
    double boundary_overhead_cost,
    uint64_t seed);

// ============================================================================
// Exact Post-Temperature DRY Sampler & Split-V Log-Softmax Host Reference
// Order: top_k -> top_p -> min_p -> temperature -> DRY(strict m > allowed) -> Philox-4x32-10
// ============================================================================
struct DrySamplerParams {
  int32_t top_k = 0;
  float   top_p = 1.0f;
  float   min_p = 0.0f;
  float   temperature = 1.0f;
  float   dry_multiplier = 0.0f;
  float   dry_base = 1.75f;
  int32_t dry_allowed_length = 2;  // Penalty ONLY when strict m > dry_allowed_length
  int32_t dry_penalty_last_n = 256;
  std::unordered_set<int32_t> sequence_breakers;
};

struct SampleResult {
  int32_t token_id = -1;
  float   behavior_logprob = 0.0f;
  float   entropy = 0.0f;
  int32_t max_dry_match_len = 0;
  bool    dry_applied = false;
};

int32_t compute_dry_match_length(
    const int32_t* history,
    size_t history_len,
    int32_t candidate_token,
    int32_t penalty_last_n,
    const std::unordered_set<int32_t>& sequence_breakers) noexcept;

SampleResult sample_post_temp_dry_host(
    const float* logits,
    int32_t vocab_size,
    const int32_t* history,
    size_t history_len,
    const DrySamplerParams& params,
    uint64_t rng_seed,
    uint64_t step_id,
    uint32_t seq_id);

SampleResult split_v_gumbel_sample_host(
    const float* logits,
    int32_t vocab_size,
    uint64_t rng_seed,
    uint64_t step_id,
    uint32_t seq_id);

}  // namespace dory_l4

#endif  // DORY_L4_CDB_REFILL_H
