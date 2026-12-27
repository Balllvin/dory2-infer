#include "cdb_refill.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace dory_l4 {

SharedPrefixKvAllocator::SharedPrefixKvAllocator(int32_t total_physical_pages)
    : total_pages_(std::max(0, total_physical_pages)),
      ref_counts_(static_cast<size_t>(std::max(0, total_physical_pages)), 0) {
  free_pages_.reserve(static_cast<size_t>(total_pages_));
  for (int32_t p = total_pages_ - 1; p >= 0; --p) {
    free_pages_.push_back(p);
  }
}

int32_t SharedPrefixKvAllocator::alloc_one_page() {
  if (free_pages_.empty()) {
    return -1;
  }
  int32_t p = free_pages_.back();
  free_pages_.pop_back();
  ref_counts_[static_cast<size_t>(p)] = 1;
  return p;
}

void SharedPrefixKvAllocator::dec_ref_page(int32_t page_id) {
  if (page_id < 0 || page_id >= total_pages_) {
    return;
  }
  int32_t& rc = ref_counts_[static_cast<size_t>(page_id)];
  if (rc > 0) {
    --rc;
    if (rc == 0) {
      free_pages_.push_back(page_id);
    }
  }
}

int32_t SharedPrefixKvAllocator::page_ref_count(int32_t page_id) const noexcept {
  if (page_id < 0 || page_id >= total_pages_) {
    return 0;
  }
  return ref_counts_[static_cast<size_t>(page_id)];
}

SharedPrefixHandle SharedPrefixKvAllocator::allocate_shared_prefix(int32_t prompt_tokens) {
  SharedPrefixHandle h;
  if (prompt_tokens <= 0) {
    h.prefix_id = next_prefix_id_++;
    h.num_tokens = 0;
    return h;
  }
  const int32_t n_pages = (prompt_tokens + kPageSize - 1) / kPageSize;
  if (free_page_count() < n_pages) {
    return h;
  }
  h.prefix_id = next_prefix_id_++;
  h.num_tokens = prompt_tokens;
  h.pages.reserve(static_cast<size_t>(n_pages));
  for (int32_t i = 0; i < n_pages; ++i) {
    h.pages.push_back(alloc_one_page());
  }
  return h;
}

SeqKvPages SharedPrefixKvAllocator::fork_rollout(int32_t seq_id, const SharedPrefixHandle& prefix) {
  SeqKvPages seq;
  seq.seq_id = seq_id;
  seq.shared_prefix_tokens = prefix.num_tokens;
  seq.total_tokens = prefix.num_tokens;
  seq.shared_pages = prefix.pages;
  for (int32_t p : seq.shared_pages) {
    if (p >= 0 && p < total_pages_) {
      ++ref_counts_[static_cast<size_t>(p)];
    }
  }
  return seq;
}

bool SharedPrefixKvAllocator::append_tokens(SeqKvPages& seq, int32_t n_tokens) {
  if (n_tokens <= 0) {
    return true;
  }
  const int32_t cur_suffix_tokens = seq.total_tokens - seq.shared_prefix_tokens;
  const int32_t new_suffix_tokens = cur_suffix_tokens + n_tokens;
  const int32_t cur_suffix_pages = static_cast<int32_t>(seq.suffix_pages.size());
  const int32_t need_suffix_pages = (new_suffix_tokens + kPageSize - 1) / kPageSize;
  const int32_t extra = need_suffix_pages - cur_suffix_pages;
  if (extra > free_page_count()) {
    return false;
  }
  for (int32_t i = 0; i < extra; ++i) {
    seq.suffix_pages.push_back(alloc_one_page());
  }
  seq.total_tokens += n_tokens;
  return true;
}

void SharedPrefixKvAllocator::free_sequence(SeqKvPages& seq) {
  for (int32_t p : seq.suffix_pages) {
    dec_ref_page(p);
  }
  seq.suffix_pages.clear();
  for (int32_t p : seq.shared_pages) {
    dec_ref_page(p);
  }
  seq.shared_pages.clear();
  seq.shared_prefix_tokens = 0;
  seq.total_tokens = 0;
}

void SharedPrefixKvAllocator::release_prefix_handle(SharedPrefixHandle& prefix) {
  for (int32_t p : prefix.pages) {
    dec_ref_page(p);
  }
  prefix.pages.clear();
  prefix.num_tokens = 0;
  prefix.prefix_id = -1;
}

void SharedPrefixKvAllocator::materialize_page_table(
    const SeqKvPages& seq, int32_t* dst, int32_t stride) const noexcept {
  int32_t pos = 0;
  for (int32_t p : seq.shared_pages) {
    if (pos >= stride) break;
    dst[pos++] = p;
  }
  for (int32_t p : seq.suffix_pages) {
    if (pos >= stride) break;
    dst[pos++] = p;
  }
  while (pos < stride) {
    dst[pos++] = -1;
  }
}

int32_t compute_k_acc_threshold(int32_t W, bool is_compute_bound, bool is_bimodal_hist) noexcept {
  if (W <= 0) {
    return 0;
  }
  if (W <= 16 && is_bimodal_hist) {
    return 0;
  }
  if (is_compute_bound) {
    return std::max<int32_t>(1, W / 4);
  }
  const int32_t half_w = W / 2;
  const int32_t clamped = std::clamp<int32_t>(half_w, 16, 64);
  return std::min<int32_t>(clamped, W);
}

int32_t select_graph_bucket(int32_t active_batch, int32_t max_bucket) noexcept {
  static constexpr int32_t kBuckets[] = {16, 32, 64, 128, 256};
  for (int32_t b : kBuckets) {
    if (b > max_bucket) break;
    if (active_batch <= b) return b;
  }
  return max_bucket;
}

CdbRefillScheduler::CdbRefillScheduler(const CdbRefillConfig& cfg) : cfg_(cfg) {
  free_slots_.reserve(static_cast<size_t>(cfg_.max_slots));
  for (int32_t s = cfg_.max_slots - 1; s >= 0; --s) {
    free_slots_.push_back(s);
  }
}

int32_t CdbRefillScheduler::enqueue_sequence(
    int32_t target_k, int32_t prompt_len, int32_t max_gen_tokens) {
  SeqScheduleState st;
  st.seq_id = static_cast<int32_t>(seqs_.size());
  st.slot_id = -1;
  st.target_k = std::clamp<int32_t>(target_k, 1, DORY2_MAX_LOOPS);
  st.cur_loop = 0;
  st.last_written_loop = 0;
  st.tokens_remaining = std::max<int32_t>(1, max_gen_tokens);
  st.kv_len = std::max<int32_t>(0, prompt_len);
  st.is_prefill = (prompt_len > 1);
  st.finished = false;
  seqs_.push_back(st);
  q_p_.push_back(st.seq_id);
  return st.seq_id;
}

void CdbRefillScheduler::set_sequence_depth(int32_t seq_id, int32_t target_k) {
  if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) return;
  seqs_[static_cast<size_t>(seq_id)].target_k = std::clamp<int32_t>(target_k, 1, DORY2_MAX_LOOPS);
}

int32_t CdbRefillScheduler::gdp_read_loop(int32_t seq_id, int32_t loop_idx) const noexcept {
  if (cfg_.gdp_shared_1loop) {
    return 0;
  }
  if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
    return 0;
  }
  const int32_t last_w = seqs_[static_cast<size_t>(seq_id)].last_written_loop;
  return std::min<int32_t>(std::max<int32_t>(0, loop_idx), std::max<int32_t>(0, last_w));
}

int32_t CdbRefillScheduler::gdp_write_loop(int32_t /*seq_id*/, int32_t loop_idx) const noexcept {
  if (cfg_.gdp_shared_1loop) {
    return 0;
  }
  return std::clamp<int32_t>(loop_idx, 0, DORY2_MAX_LOOPS - 1);
}

void CdbRefillScheduler::commit_gdp_token_depth(int32_t seq_id, int32_t exec_depth) noexcept {
  if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
    return;
  }
  if (cfg_.gdp_shared_1loop) {
    seqs_[static_cast<size_t>(seq_id)].last_written_loop = 0;
    return;
  }
  const int32_t clamped_k = std::clamp<int32_t>(exec_depth, 1, DORY2_MAX_LOOPS);
  seqs_[static_cast<size_t>(seq_id)].last_written_loop = clamped_k - 1;
}

bool CdbRefillScheduler::is_bimodal_histogram() const noexcept {
  int32_t counts[4] = {0, 0, 0, 0};
  int32_t total = 0;
  auto count_vec = [&](const std::vector<int32_t>& v) {
    for (int32_t sid : v) {
      const int32_t k = seqs_[static_cast<size_t>(sid)].target_k;
      if (k >= 1 && k <= 4) {
        ++counts[k - 1];
        ++total;
      }
    }
  };
  count_vec(q_i_);
  count_vec(q_r_);
  if (total < 4) return false;
  const int32_t extremes = counts[0] + counts[3];
  return counts[0] > 0 && counts[3] > 0 && (extremes * 5 >= total * 4);
}

const SeqScheduleState* CdbRefillScheduler::get_seq(int32_t seq_id) const noexcept {
  if (seq_id < 0 || static_cast<size_t>(seq_id) >= seqs_.size()) {
    return nullptr;
  }
  return &seqs_[static_cast<size_t>(seq_id)];
}

bool CdbRefillScheduler::schedule_next_wave(CdbWaveStep& out_step) {
  out_step = CdbWaveStep{};
  const int32_t W = cfg_.max_batch_W;
  const bool compute_bound = (cfg_.seq_tokens_L > 1) || (W > 128);
  const int32_t k_acc = compute_k_acc_threshold(W, compute_bound, is_bimodal_histogram());
  out_step.k_acc_threshold = k_acc;

  if (!q_c_.empty() && (q_r_.empty() || (k_acc > 0 && static_cast<int32_t>(q_c_.size()) >= k_acc))) {
    out_step.family = DORY2_GRAPH_OUTPUT_G_C;
    out_step.active_batch = static_cast<int32_t>(q_c_.size());
    out_step.bucket_batch = select_graph_bucket(out_step.active_batch, cfg_.max_slots);
    for (int32_t sid : q_c_) {
      auto& s = seqs_[static_cast<size_t>(sid)];
      out_step.slot_ids.push_back(s.slot_id);
      out_step.gdp_rd_loop.push_back(0);
      out_step.gdp_wr_loop.push_back(0);
      out_step.slot_lut_indices.push_back(coda_lut_index(s.target_k));

      commit_gdp_token_depth(sid, s.target_k);
      s.cur_loop = 0;
      s.kv_len += cfg_.seq_tokens_L;
      s.tokens_remaining -= 1;
      if (s.tokens_remaining <= 0) {
        s.finished = true;
        if (s.slot_id >= 0) {
          free_slots_.push_back(s.slot_id);
          s.slot_id = -1;
        }
        ++accumulated_free_slots_;
      } else {
        q_i_.push_back(sid);
      }
    }
    q_c_.clear();
    return true;
  }

  const int32_t active_in_flight = static_cast<int32_t>(q_i_.size() + q_r_.size() + q_c_.size());
  const bool should_refill =
      !q_p_.empty() &&
      !free_slots_.empty() &&
      active_in_flight < W &&
      (q_r_.empty() || (k_acc > 0 && (accumulated_free_slots_ >= k_acc || (W - active_in_flight) >= k_acc)));

  if (should_refill) {
    while (!q_p_.empty() && !free_slots_.empty() &&
           static_cast<int32_t>(q_i_.size() + q_r_.size() + q_c_.size()) < W) {
      int32_t sid = q_p_.front();
      q_p_.pop_front();
      int32_t slot = free_slots_.back();
      free_slots_.pop_back();
      seqs_[static_cast<size_t>(sid)].slot_id = slot;
      seqs_[static_cast<size_t>(sid)].cur_loop = 0;
      q_i_.push_back(sid);
      out_step.refill_triggered = true;
    }
    accumulated_free_slots_ = 0;
  }

  if (!q_i_.empty() && (q_r_.empty() || out_step.refill_triggered ||
                        (k_acc > 0 && static_cast<int32_t>(q_i_.size()) >= k_acc))) {
    out_step.family = DORY2_GRAPH_INPUT_G_I;
    out_step.active_batch = static_cast<int32_t>(q_i_.size());
    out_step.bucket_batch = select_graph_bucket(out_step.active_batch, cfg_.max_slots);
    for (int32_t sid : q_i_) {
      auto& s = seqs_[static_cast<size_t>(sid)];
      out_step.slot_ids.push_back(s.slot_id);
      out_step.gdp_rd_loop.push_back(0);
      out_step.gdp_wr_loop.push_back(0);
      out_step.slot_lut_indices.push_back(0);
      s.cur_loop = 0;
      q_r_.push_back(sid);
    }
    q_i_.clear();
    return true;
  }

  if (!q_r_.empty()) {
    out_step.family = DORY2_GRAPH_CORE_G_R;
    out_step.active_batch = static_cast<int32_t>(q_r_.size());
    out_step.bucket_batch = select_graph_bucket(out_step.active_batch, cfg_.max_slots);
    int32_t min_loop = DORY2_MAX_LOOPS;
    std::vector<int32_t> next_q_r;
    next_q_r.reserve(q_r_.size());
    for (int32_t sid : q_r_) {
      auto& s = seqs_[static_cast<size_t>(sid)];
      min_loop = std::min(min_loop, s.cur_loop);
      out_step.slot_ids.push_back(s.slot_id);
      out_step.gdp_rd_loop.push_back(gdp_read_loop(sid, s.cur_loop));
      out_step.gdp_wr_loop.push_back(gdp_write_loop(sid, s.cur_loop));
      out_step.slot_lut_indices.push_back(core_lut_index(s.cur_loop, s.target_k));

      s.cur_loop += 1;
      if (s.cur_loop >= s.target_k) {
        q_c_.push_back(sid);
      } else {
        next_q_r.push_back(sid);
      }
    }
    out_step.loop_idx = min_loop;
    q_r_.swap(next_q_r);
    return true;
  }

  return false;
}

HostStepMeta& CdbRefillScheduler::prepare_next_host_meta(
    const CdbWaveStep& wave, uint64_t step_id, uint64_t rng_seed) noexcept {
  active_meta_idx_ ^= 1;
  HostStepMeta& m = meta_ring_[active_meta_idx_];
  m.step_id = step_id;
  m.rng_seed = rng_seed;
  m.active_batch = wave.active_batch;
  m.bucket_batch = wave.bucket_batch;
  m.seq_tokens = cfg_.seq_tokens_L;
  m.loop_idx = wave.loop_idx;
  m.target_k = 0;
  m.lut_idx_core = wave.slot_lut_indices.empty() ? 0 : wave.slot_lut_indices[0];
  m.lut_idx_coda = wave.slot_lut_indices.empty() ? 0 : wave.slot_lut_indices[0];
  m.kv_mode = static_cast<int32_t>(cfg_.kv_mode);
  m.gdp_shared_1loop = cfg_.gdp_shared_1loop ? 1 : 0;
  m.graph_family = static_cast<int32_t>(wave.family);
  return m;
}

CdbMonteCarloResult run_cdb_refill_monte_carlo(
    int32_t W,
    int32_t num_tokens_to_emit,
    const float depth_probs[4],
    double boundary_overhead_cost,
    uint64_t seed) {
  auto draw_k = [&](uint64_t idx) -> int32_t {
    auto r = philox4x32_10_host(static_cast<uint32_t>(idx),
                                static_cast<uint32_t>(idx >> 32), 0xC0B0u, 0u,
                                static_cast<uint32_t>(seed),
                                static_cast<uint32_t>(seed >> 32));
    float u = uint32_to_uniform_open01(r.v[0]);
    float cdf = 0.0f;
    for (int k = 1; k <= 4; ++k) {
      cdf += depth_probs[k - 1];
      if (u <= cdf) return k;
    }
    return 4;
  };

  std::vector<int32_t> stream(static_cast<size_t>(num_tokens_to_emit + W * 2));
  for (size_t i = 0; i < stream.size(); ++i) {
    stream[i] = draw_k(static_cast<uint64_t>(i));
  }

  auto simulate_policy = [&](int32_t mode, double& out_total_cost) -> double {
    const int32_t k_acc = (mode == 1) ? 1 : compute_k_acc_threshold(W, false, false);
    size_t cursor = 0;
    std::vector<int32_t> rem(static_cast<size_t>(W), 0);
    for (int32_t s = 0; s < W; ++s) {
      rem[static_cast<size_t>(s)] = stream[cursor++];
    }

    int32_t emitted = 0;
    double useful_loop_work = 0.0;
    double total_cost = boundary_overhead_cost;

    if (mode == 0) {
      while (emitted < num_tokens_to_emit) {
        int32_t k_max = 0;
        for (int32_t s = 0; s < W; ++s) {
          k_max = std::max(k_max, rem[static_cast<size_t>(s)]);
          useful_loop_work += static_cast<double>(rem[static_cast<size_t>(s)]);
        }
        total_cost += static_cast<double>(k_max);
        emitted += W;
        if (emitted < num_tokens_to_emit) {
          total_cost += boundary_overhead_cost;
          for (int32_t s = 0; s < W; ++s) {
            rem[static_cast<size_t>(s)] = stream[cursor++];
          }
        }
      }
      total_cost += boundary_overhead_cost * 0.5;
      out_total_cost = total_cost;
      return useful_loop_work / (static_cast<double>(W) * total_cost);
    }

    int32_t exited_acc = 0;
    while (emitted < num_tokens_to_emit) {
      int32_t active = 0;
      for (int32_t s = 0; s < W; ++s) {
        if (rem[static_cast<size_t>(s)] > 0) {
          ++active;
          --rem[static_cast<size_t>(s)];
          if (rem[static_cast<size_t>(s)] == 0) {
            ++exited_acc;
          }
        }
      }
      if (active > 0) {
        useful_loop_work += static_cast<double>(active);
        total_cost += 1.0;
      }
      if (exited_acc >= k_acc || (active == 0 && exited_acc > 0)) {
        total_cost += boundary_overhead_cost;
        emitted += exited_acc;
        for (int32_t s = 0; s < W; ++s) {
          if (rem[static_cast<size_t>(s)] == 0 && cursor < stream.size()) {
            rem[static_cast<size_t>(s)] = stream[cursor++];
          }
        }
        exited_acc = 0;
      }
    }
    out_total_cost = total_cost;
    return useful_loop_work / (static_cast<double>(W) * total_cost);
  };

  CdbMonteCarloResult res{};
  res.lockstep_effective_util = simulate_policy(0, res.lockstep_total_cost);
  res.refill_k1_effective_util = simulate_policy(1, res.refill_k1_total_cost);
  res.refill_k_half_effective_util = simulate_policy(2, res.refill_k_half_total_cost);
  return res;
}

int32_t compute_dry_match_length(
    const int32_t* history,
    size_t history_len,
    int32_t candidate_token,
    int32_t penalty_last_n,
    const std::unordered_set<int32_t>& sequence_breakers) noexcept {
  if (!history || history_len == 0) {
    return 0;
  }
  if (sequence_breakers.count(candidate_token) > 0) {
    return 0;
  }
  const size_t window = (penalty_last_n > 0)
                            ? std::min<size_t>(history_len, static_cast<size_t>(penalty_last_n))
                            : history_len;
  const size_t start = history_len - window;
  int32_t best_m = 0;

  for (size_t j = start; j < history_len; ++j) {
    if (history[j] != candidate_token) {
      continue;
    }
    int32_t m = 1;
    size_t p_prev = j;
    size_t p_tail = history_len;
    while (p_prev > start && p_tail > start) {
      --p_prev;
      --p_tail;
      const int32_t tok = history[p_tail];
      if (sequence_breakers.count(tok) > 0) {
        break;
      }
      if (history[p_prev] != tok) {
        break;
      }
      ++m;
    }
    if (m > best_m) {
      best_m = m;
    }
  }
  return best_m;
}

SampleResult sample_post_temp_dry_host(
    const float* logits,
    int32_t vocab_size,
    const int32_t* history,
    size_t history_len,
    const DrySamplerParams& params,
    uint64_t rng_seed,
    uint64_t step_id,
    uint32_t seq_id) {
  SampleResult res{};
  if (!logits || vocab_size <= 0) {
    return res;
  }

  std::vector<int32_t> idx(static_cast<size_t>(vocab_size));
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<float> work(logits, logits + vocab_size);

  // 1. top_k
  int32_t active_n = vocab_size;
  if (params.top_k > 0 && params.top_k < active_n) {
    std::nth_element(idx.begin(), idx.begin() + params.top_k, idx.end(),
                     [&](int32_t a, int32_t b) { return work[a] > work[b]; });
    active_n = params.top_k;
  }
  std::sort(idx.begin(), idx.begin() + active_n,
            [&](int32_t a, int32_t b) {
              return (work[a] != work[b]) ? (work[a] > work[b]) : (a < b);
            });

  auto compute_probs = [&](int32_t n, std::vector<float>& probs) {
    probs.resize(static_cast<size_t>(n));
    float max_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n; ++i) max_v = std::max(max_v, work[idx[i]]);
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      double e = std::exp(static_cast<double>(work[idx[i]] - max_v));
      probs[static_cast<size_t>(i)] = static_cast<float>(e);
      sum += e;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int32_t i = 0; i < n; ++i) {
      probs[static_cast<size_t>(i)] = static_cast<float>(probs[static_cast<size_t>(i)] * inv);
    }
  };

  std::vector<float> probs;
  // 2. top_p
  if (params.top_p < 1.0f && active_n > 1) {
    compute_probs(active_n, probs);
    double cum = 0.0;
    int32_t keep = 1;
    for (int32_t i = 0; i < active_n; ++i) {
      cum += static_cast<double>(probs[static_cast<size_t>(i)]);
      keep = i + 1;
      if (cum >= static_cast<double>(params.top_p)) break;
    }
    active_n = keep;
  }

  // 3. min_p
  if (params.min_p > 0.0f && active_n > 1) {
    compute_probs(active_n, probs);
    const float thresh = params.min_p * probs[0];
    int32_t keep = 1;
    for (int32_t i = 1; i < active_n; ++i) {
      if (probs[static_cast<size_t>(i)] >= thresh) {
        keep = i + 1;
      } else {
        break;
      }
    }
    active_n = keep;
  }

  // 4. temperature
  const float inv_temp = (params.temperature > 1e-6f) ? (1.0f / params.temperature) : 1.0f;
  for (int32_t i = 0; i < active_n; ++i) {
    work[idx[i]] *= inv_temp;
  }

  // 5. Post-temperature DRY penalty (STRICT m > dry_allowed_length)
  if (params.dry_multiplier > 0.0f && history && history_len > 0) {
    for (int32_t i = 0; i < active_n; ++i) {
      const int32_t tok = idx[i];
      const int32_t m = compute_dry_match_length(
          history, history_len, tok, params.dry_penalty_last_n, params.sequence_breakers);
      if (m > res.max_dry_match_len) res.max_dry_match_len = m;
      if (m > params.dry_allowed_length) {
        const float pen = params.dry_multiplier *
                          std::pow(params.dry_base, static_cast<float>(m - params.dry_allowed_length));
        work[tok] -= pen;
        res.dry_applied = true;
      }
    }
  }

  // 6. Exact log-softmax + Shannon entropy + Philox-4x32-10 Gumbel-max sampling
  double max_l = -std::numeric_limits<double>::infinity();
  for (int32_t i = 0; i < active_n; ++i) {
    max_l = std::max(max_l, static_cast<double>(work[idx[i]]));
  }
  double sum_exp = 0.0;
  for (int32_t i = 0; i < active_n; ++i) {
    sum_exp += std::exp(static_cast<double>(work[idx[i]]) - max_l);
  }
  const double log_z = max_l + std::log(sum_exp);

  double ent = 0.0;
  float best_score = -std::numeric_limits<float>::infinity();
  int32_t best_tok = idx[0];
  double best_logp = 0.0;

  for (int32_t i = 0; i < active_n; ++i) {
    const int32_t tok = idx[i];
    const double lp = static_cast<double>(work[tok]) - log_z;
    const double p = std::exp(lp);
    ent -= p * lp;

    const auto r = philox4x32_10_host(
        static_cast<uint32_t>(tok),
        seq_id,
        static_cast<uint32_t>(step_id),
        static_cast<uint32_t>(step_id >> 32),
        static_cast<uint32_t>(rng_seed),
        static_cast<uint32_t>(rng_seed >> 32));
    const float u = uint32_to_uniform_open01(r.v[0]);
    const float gumbel = -std::log(-std::log(u));
    const float score = work[tok] + gumbel;
    if (score > best_score || (score == best_score && tok < best_tok)) {
      best_score = score;
      best_tok = tok;
      best_logp = lp;
    }
  }

  res.token_id = best_tok;
  res.behavior_logprob = static_cast<float>(best_logp);
  res.entropy = static_cast<float>(ent);
  return res;
}

SampleResult split_v_gumbel_sample_host(
    const float* logits,
    int32_t vocab_size,
    uint64_t rng_seed,
    uint64_t step_id,
    uint32_t seq_id) {
  SampleResult res{};
  if (!logits || vocab_size <= 0) return res;

  constexpr int32_t kChunks = DORY_L4_SPLIT_V_CHUNKS;  // 64
  const int32_t chunk_w = (vocab_size + kChunks - 1) / kChunks;

  struct ChunkStats {
    float max_l;
    float sum_exp;
    float sum_l_exp;
    float best_gumbel;
    int32_t best_tok;
  };
  ChunkStats cs[kChunks];

  auto merge_cs = [](const ChunkStats& a, const ChunkStats& b) -> ChunkStats {
    ChunkStats merged{};
    if (a.max_l >= b.max_l) {
      const float sc = (b.max_l == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(b.max_l - a.max_l);
      merged.max_l = a.max_l;
      merged.sum_exp = a.sum_exp + b.sum_exp * sc;
      merged.sum_l_exp = a.sum_l_exp + b.sum_l_exp * sc;
    } else {
      const float sc = (a.max_l == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(a.max_l - b.max_l);
      merged.max_l = b.max_l;
      merged.sum_exp = b.sum_exp + a.sum_exp * sc;
      merged.sum_l_exp = b.sum_l_exp + a.sum_l_exp * sc;
    }
    if (a.best_gumbel > b.best_gumbel ||
        (a.best_gumbel == b.best_gumbel && a.best_tok < b.best_tok)) {
      merged.best_gumbel = a.best_gumbel;
      merged.best_tok = a.best_tok;
    } else {
      merged.best_gumbel = b.best_gumbel;
      merged.best_tok = b.best_tok;
    }
    return merged;
  };

  // Mirrors tito_split_v_stage1_kernel exact 256-lane x 8-token pairwise binary tree reduction.
  ChunkStats lane_tree[256];
  for (int32_t c = 0; c < kChunks; ++c) {
    const int32_t v0 = c * chunk_w;
    const int32_t v1 = std::min(vocab_size, v0 + chunk_w);
    for (int32_t tid = 0; tid < 256; ++tid) {
      float m = -std::numeric_limits<float>::infinity();
      float s = 0.0f;
      float sl = 0.0f;
      float bg = -std::numeric_limits<float>::infinity();
      int32_t bt = v0 + tid;
      for (int32_t tok = v0 + tid; tok < v1; tok += 256) {
        const float x = logits[tok];
        if (x > m) {
          const float scale = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - x);
          s = s * scale + 1.0f;
          sl = sl * scale + x;
          m = x;
        } else {
          const float e = std::exp(x - m);
          s += e;
          sl += x * e;
        }
        const auto r = philox4x32_10_host(
            static_cast<uint32_t>(tok),
            seq_id,
            static_cast<uint32_t>(step_id),
            static_cast<uint32_t>(step_id >> 32),
            static_cast<uint32_t>(rng_seed),
            static_cast<uint32_t>(rng_seed >> 32));
        const float u = uint32_to_uniform_open01(r.v[0]);
        const float g = x - std::log(-std::log(u));
        if (g > bg || (g == bg && tok < bt)) {
          bg = g;
          bt = tok;
        }
      }
      lane_tree[tid] = ChunkStats{m, s, sl, bg, bt};
    }
    for (int32_t stride = 128; stride >= 1; stride >>= 1) {
      for (int32_t tid = 0; tid < stride; ++tid) {
        lane_tree[tid] = merge_cs(lane_tree[tid], lane_tree[tid + stride]);
      }
    }
    cs[c] = lane_tree[0];
  }

  for (int32_t stride = 1; stride < kChunks; stride <<= 1) {
    for (int32_t c = 0; c < kChunks; c += (stride << 1)) {
      const ChunkStats& a = cs[c];
      const ChunkStats& b = cs[c + stride];
      ChunkStats merged{};
      if (a.max_l >= b.max_l) {
        const float sc = (b.max_l == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(b.max_l - a.max_l);
        merged.max_l = a.max_l;
        merged.sum_exp = a.sum_exp + b.sum_exp * sc;
        merged.sum_l_exp = a.sum_l_exp + b.sum_l_exp * sc;
      } else {
        const float sc = (a.max_l == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(a.max_l - b.max_l);
        merged.max_l = b.max_l;
        merged.sum_exp = b.sum_exp + a.sum_exp * sc;
        merged.sum_l_exp = b.sum_l_exp + a.sum_l_exp * sc;
      }
      if (a.best_gumbel > b.best_gumbel ||
          (a.best_gumbel == b.best_gumbel && a.best_tok < b.best_tok)) {
        merged.best_gumbel = a.best_gumbel;
        merged.best_tok = a.best_tok;
      } else {
        merged.best_gumbel = b.best_gumbel;
        merged.best_tok = b.best_tok;
      }
      cs[c] = merged;
    }
  }

  const ChunkStats& root = cs[0];
  const float log_z = root.max_l + std::log(root.sum_exp);
  const float expected_l = root.sum_l_exp / root.sum_exp;
  res.token_id = root.best_tok;
  res.behavior_logprob = logits[root.best_tok] - log_z;
  res.entropy = log_z - expected_l;
  return res;
}

}  // namespace dory_l4
