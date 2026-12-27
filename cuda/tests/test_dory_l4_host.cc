#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "cdb_refill.h"
#include "dory_l4_abi.h"

namespace {

int g_tests_run = 0;
int g_tests_passed = 0;

#define CHECK(cond, msg)                                                                \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));            \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)

#define RUN_TEST(fn)                                    \
  do {                                                  \
    ++g_tests_run;                                      \
    fn();                                               \
    ++g_tests_passed;                                   \
    std::printf("  [PASS] %s\n", #fn);                  \
  } while (0)

void test_abi_header_and_tito_record() {
  static_assert(sizeof(Dory2AbiHeader) == 128, "ABI header must be 128B");
  static_assert(sizeof(TitoTokenRecord) == 16, "TitoTokenRecord must be 16B");
  static_assert(alignof(TitoTokenRecord) == 16, "TitoTokenRecord must be 16B aligned");

  Dory2AbiHeader hdr = dory2_default_abi_header();
  CHECK(hdr.magic == 0x444F5232u, "magic must be 0x444F5232");
  CHECK(hdr.header_bytes == 128u, "header_bytes must be 128");
  CHECK(hdr.max_loops == 4u, "max_loops must be 4");
  CHECK(hdr.window_W == 1024u, "window_W must be 1024");
  CHECK(hdr.sinks_S == 32u, "sinks_S must be 32");
  CHECK(hdr.prng_algo == 1u, "prng_algo must be 1 (Philox-4x32-10)");
  CHECK(hdr.beta_scale2 == 0u, "BETA_SCALE2 default must be false");
  CHECK(hdr.gate_post_b == 0u, "GATE_POST_B default must be false");
  CHECK(hdr.vocab_size == 131072u, "vocab_size must be 131072");
  CHECK(hdr.hidden_size == 3072u, "hidden_size must be 3072");

  // Verify exact GDP conv_dim = 11264 in [v(9216), k(1536), q(512)] order.
  CHECK(DORY2_GDP_V_OFFSET == 0, "GDP V offset must be 0");
  CHECK(DORY2_GDP_K_OFFSET == 9216, "GDP K offset must be 9216");
  CHECK(DORY2_GDP_Q_OFFSET == 10752, "GDP Q offset must be 10752");
  CHECK(DORY2_GDP_CONV_DIM == 11264, "GDP conv_dim must be 11264");
  CHECK(DORY2_GDP_B_PROJ_DIM == 288, "GDP b_proj dim must be 288");
}

void test_exact_52_layer_map() {
  int total_gdp = 0, total_gqa = 0, total_mlp = 0;
  int pre_gdp = 0, pre_gqa = 0, pre_mlp = 0;
  int core_gdp = 0, core_gqa = 0, core_mlp = 0;
  int coda_gdp = 0, coda_gqa = 0, coda_mlp = 0;

  for (int i = 0; i < DORY2_TOTAL_LAYERS; ++i) {
    uint8_t t = DORY2_LAYER_TYPES[i];
    if (t == DORY2_LAYER_GDP) ++total_gdp;
    else if (t == DORY2_LAYER_GQA) ++total_gqa;
    else if (t == DORY2_LAYER_MLP) ++total_mlp;
    else CHECK(false, "Unknown layer type");

    if (i < DORY2_PRELUDE_N) {
      if (t == DORY2_LAYER_GDP) ++pre_gdp;
      else if (t == DORY2_LAYER_GQA) ++pre_gqa;
      else ++pre_mlp;
    } else if (i < DORY2_PRELUDE_N + DORY2_CORE_N) {
      if (t == DORY2_LAYER_GDP) ++core_gdp;
      else if (t == DORY2_LAYER_GQA) ++core_gqa;
      else ++core_mlp;
    } else {
      if (t == DORY2_LAYER_GDP) ++coda_gdp;
      else if (t == DORY2_LAYER_GQA) ++coda_gqa;
      else ++coda_mlp;
    }
  }

  CHECK(total_gdp == DORY2_N_GDP && total_gdp == 23, "Total GDP layers must be 23");
  CHECK(total_gqa == DORY2_N_GQA && total_gqa == 6, "Total GQA layers must be 6");
  CHECK(total_mlp == DORY2_N_MLP && total_mlp == 23, "Total MLP layers must be 23");
  CHECK(pre_gdp == 6 && pre_mlp == 6 && pre_gqa == 2, "Prelude must be 6 GDP / 6 MLP / 2 GQA");
  CHECK(core_gdp == 11 && core_mlp == 10 && core_gqa == 3, "Core must be 11 GDP / 10 MLP / 3 GQA");
  CHECK(coda_gdp == 6 && coda_mlp == 7 && coda_gqa == 1, "Coda must be 6 GDP / 7 MLP / 1 GQA");

  // Exact index spot checks from specs/dory2_bf16/config.json:
  const int gqa_idx[] = {5, 12, 19, 26, 33, 42};
  for (int idx : gqa_idx) {
    CHECK(DORY2_LAYER_TYPES[idx] == DORY2_LAYER_GQA, "GQA layer index mismatch");
  }
  const int pre_gdp_idx[] = {0, 2, 4, 7, 9, 11};
  for (int idx : pre_gdp_idx) {
    CHECK(DORY2_LAYER_TYPES[idx] == DORY2_LAYER_GDP, "Prelude GDP index mismatch");
  }
  const int core_gdp_idx[] = {14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37};
  for (int idx : core_gdp_idx) {
    CHECK(DORY2_LAYER_TYPES[idx] == DORY2_LAYER_GDP, "Core GDP index mismatch");
  }
  const int coda_gdp_idx[] = {39, 41, 44, 46, 48, 50};
  for (int idx : coda_gdp_idx) {
    CHECK(DORY2_LAYER_TYPES[idx] == DORY2_LAYER_GDP, "Coda GDP index mismatch");
  }
}

void test_cond_lut_indexing_and_size() {
  int expected = 0;
  for (int k = 1; k <= 4; ++k) {
    for (int i = 0; i < k; ++i) {
      CHECK(dory_l4::core_lut_index(i, k) == expected, "core_lut_index mismatch");
      ++expected;
    }
    CHECK(dory_l4::core_lut_index(k, k) == -1, "invalid loop_idx == k must return -1");
    CHECK(dory_l4::coda_lut_index(k) == k - 1, "coda_lut_index mismatch");
  }
  CHECK(expected == DORY2_CORE_LUT_ENTRIES && expected == 10, "Must have 10 Core LUT entries");
  CHECK(dory_l4::core_lut_index(0, 0) == -1 && dory_l4::coda_lut_index(5) == -1, "Bounds check failed");

  // Verify exact 5.58 MiB LUT slab size (5,853,184 B)
  const size_t total_bytes =
      (24u * 10u * 3u * 3072u +
       14u * 4u * 3u * 3072u +
       24u * 10u * 256u +
       14u * 4u * 256u +
       10u * 4u * 3072u) * 2u;
  CHECK(total_bytes == 5853184u, "LUT slab must be exact 5,853,184 B (5.58 MiB)");
}

void test_cdb_refill_policy_and_monte_carlo() {
  // Bandwidth-bound pure decode: clamp(W/2, 16, 64)
  CHECK(dory_l4::compute_k_acc_threshold(64, false, false) == 32, "W=64 BW-bound -> K_acc=32");
  CHECK(dory_l4::compute_k_acc_threshold(128, false, false) == 64, "W=128 BW-bound -> K_acc=64");
  CHECK(dory_l4::compute_k_acc_threshold(256, false, false) == 64, "W=256 BW-bound -> K_acc=64");
  CHECK(dory_l4::compute_k_acc_threshold(24, false, false) == 16, "W=24 BW-bound -> K_acc=16");
  // Compute-bound (verify/prefill): W/4
  CHECK(dory_l4::compute_k_acc_threshold(128, true, false) == 32, "W=128 compute-bound -> K_acc=32");
  CHECK(dory_l4::compute_k_acc_threshold(256, true, false) == 64, "W=256 compute-bound -> K_acc=64");
  // Automatic No-Refill fallback for W <= 16 bimodal histogram:
  CHECK(dory_l4::compute_k_acc_threshold(16, false, true) == 0, "W<=16 bimodal -> No-Refill (0)");
  CHECK(dory_l4::compute_k_acc_threshold(8, false, true) == 0, "W=8 bimodal -> No-Refill (0)");

  // Monte Carlo: realistic elastic depth distribution (50% k=1, 20% k=2, 15% k=3, 15% k=4)
  // with boundary Prelude+Coda+LM-head cost = 1.4x Core pass.
  // Prove K_acc = W/2 strictly beats BOTH K_acc = 1 AND Lockstep CB!
  const float probs[4] = {0.50f, 0.20f, 0.15f, 0.15f};
  const auto mc = dory_l4::run_cdb_refill_monte_carlo(128, 8192, probs, 1.40, 0xD0B2CAFE1234ULL);
  CHECK(mc.refill_k_half_effective_util > mc.lockstep_effective_util,
        "K_acc=W/2 must beat Lockstep CB on effective utilization");
  CHECK(mc.refill_k_half_effective_util > mc.refill_k1_effective_util,
        "K_acc=W/2 must beat K_acc=1 on effective utilization");
  CHECK(mc.refill_k_half_total_cost < mc.lockstep_total_cost,
        "K_acc=W/2 must have lower total cost than Lockstep CB");
  CHECK(mc.refill_k_half_total_cost < mc.refill_k1_total_cost,
        "K_acc=W/2 must have lower total cost than K_acc=1");
  std::printf("    Monte Carlo (W=128, 8192 toks): util Lockstep=%.3f, K_acc=1=%.3f, K_acc=W/2=%.3f\n",
              mc.lockstep_effective_util, mc.refill_k1_effective_util, mc.refill_k_half_effective_util);
}

void test_shared_prefix_kv_allocator() {
  dory_l4::SharedPrefixKvAllocator alloc(64);
  CHECK(alloc.free_page_count() == 64, "Initial free pages must be 64");

  // Allocate shared prompt of 50 tokens -> ceil(50/16) = 4 pages.
  auto prefix = alloc.allocate_shared_prefix(50);
  CHECK(prefix.prefix_id > 0 && prefix.pages.size() == 4, "Shared prefix should take 4 pages");
  CHECK(alloc.free_page_count() == 60, "60 free pages remaining");
  for (int32_t p : prefix.pages) {
    CHECK(alloc.page_ref_count(p) == 1, "Initial shared page ref_count must be 1");
  }

  // Fork 8 shared-prefix sequences with ZERO extra page allocations!
  std::vector<dory_l4::SeqKvPages> rollouts;
  for (int r = 0; r < 8; ++r) {
    rollouts.push_back(alloc.fork_rollout(r, prefix));
  }
  CHECK(alloc.free_page_count() == 60, "Zero-copy fork must allocate 0 physical pages");
  for (int32_t p : prefix.pages) {
    CHECK(alloc.page_ref_count(p) == 9, "Shared page ref_count must be 1 owner + 8 rollouts = 9");
  }

  // Append 20 private tokens to rollout 0 (2 suffix pages) and 5 tokens to rollout 1 (1 suffix page).
  CHECK(alloc.append_tokens(rollouts[0], 20), "Append 20 tokens should succeed");
  CHECK(rollouts[0].suffix_pages.size() == 2 && rollouts[0].total_tokens == 70, "Rollout 0 suffix pages");
  CHECK(alloc.append_tokens(rollouts[1], 5), "Append 5 tokens should succeed");
  CHECK(rollouts[1].suffix_pages.size() == 1 && rollouts[1].total_tokens == 55, "Rollout 1 suffix pages");
  CHECK(alloc.free_page_count() == 57, "3 private suffix pages consumed");

  // Materialize page table for rollout 0: 4 shared + 2 suffix = 6 valid entries.
  int32_t pt[10];
  alloc.materialize_page_table(rollouts[0], pt, 10);
  for (int i = 0; i < 4; ++i) CHECK(pt[i] == prefix.pages[static_cast<size_t>(i)], "Shared pt mismatch");
  for (int i = 0; i < 2; ++i) CHECK(pt[4 + i] == rollouts[0].suffix_pages[static_cast<size_t>(i)], "Suffix pt mismatch");
  CHECK(pt[6] == -1, "Unused page table entries must be -1");

  // Release prefix owner early: pages stay alive while rollouts hold references!
  const auto saved_pages = prefix.pages;
  alloc.release_prefix_handle(prefix);
  CHECK(alloc.free_page_count() == 57, "Shared pages must remain pinned while rollouts active");
  for (int32_t p : saved_pages) CHECK(alloc.page_ref_count(p) == 8, "ref_count must be 8");

  // Free all rollouts: every private + shared page must be reclaimed cleanly (0 leaks).
  for (auto& ro : rollouts) {
    alloc.free_sequence(ro);
  }
  CHECK(alloc.free_page_count() == 64, "All 64 pages must be reclaimed with zero leaks");
  for (int32_t p : saved_pages) CHECK(alloc.page_ref_count(p) == 0, "ref_count must return to 0");
}

void test_gdp_carry_forward_and_double_buffered_meta() {
  dory_l4::CdbRefillConfig cfg{};
  cfg.max_batch_W = 32;
  cfg.max_slots = 64;
  cfg.gdp_shared_1loop = false;
  dory_l4::CdbRefillScheduler sched(cfg);

  const int32_t sid = sched.enqueue_sequence(1, 16, 4);
  // Initial last_written_loop == 0 -> all loop reads redirect to 0.
  CHECK(sched.gdp_read_loop(sid, 0) == 0, "Initial rd_loop(0) == 0");
  CHECK(sched.gdp_read_loop(sid, 3) == 0, "Initial rd_loop(3) redirects to min(3,0)=0");

  // Token 1 executes k=2 (loops 0,1) -> commits last_written_loop = 1.
  sched.commit_gdp_token_depth(sid, 2);
  CHECK(sched.gdp_read_loop(sid, 0) == 0, "After k=2: rd(0)==0");
  CHECK(sched.gdp_read_loop(sid, 1) == 1, "After k=2: rd(1)==1");
  CHECK(sched.gdp_read_loop(sid, 2) == 1, "After k=2: rd(2) redirects to min(2,1)=1");
  CHECK(sched.gdp_read_loop(sid, 3) == 1, "After k=2: rd(3) redirects to min(3,1)=1");
  CHECK(sched.gdp_write_loop(sid, 3) == 3, "Per-loop wr(3)==3");

  // Token 2 executes k=4 -> commits last_written_loop = 3.
  sched.commit_gdp_token_depth(sid, 4);
  CHECK(sched.gdp_read_loop(sid, 3) == 3, "After k=4: rd(3)==3");

  // Token 3 drops back to k=1 -> commits last_written_loop = 0 (prevents stale slot read on token 4!).
  sched.commit_gdp_token_depth(sid, 1);
  CHECK(sched.gdp_read_loop(sid, 2) == 0, "After k=1: rd(2) resets to 0");

  // Toggle 1-loop shared GDP state mode: always rd=0, wr=0.
  sched.set_gdp_shared_1loop(true);
  sched.commit_gdp_token_depth(sid, 4);
  CHECK(sched.gdp_read_loop(sid, 3) == 0 && sched.gdp_write_loop(sid, 3) == 0,
        "1-loop shared GDP mode must force rd=0, wr=0");

  // Test 4-stage pipeline transitions & double-buffered HostStepMeta[2] alternation.
  dory_l4::CdbWaveStep wave{};
  CHECK(sched.schedule_next_wave(wave), "First wave must schedule Prelude G_I");
  CHECK(wave.family == DORY2_GRAPH_INPUT_G_I, "Wave 1 must be G_I");
  const int32_t idx0 = sched.active_meta_buffer_index();
  sched.prepare_next_host_meta(wave, 100, 0x1234ULL);
  const int32_t idx1 = sched.active_meta_buffer_index();
  CHECK(idx1 == (idx0 ^ 1), "Double-buffered HostStepMeta must toggle 0 <-> 1");
  CHECK(sched.schedule_next_wave(wave) && wave.family == DORY2_GRAPH_CORE_G_R,
        "Wave 2 must be Core G_R");
  sched.prepare_next_host_meta(wave, 101, 0x1234ULL);
  CHECK(sched.active_meta_buffer_index() == idx0, "Double-buffered HostStepMeta must toggle back");
  CHECK(sched.schedule_next_wave(wave) && wave.family == DORY2_GRAPH_OUTPUT_G_C,
        "Wave 3 must be Coda G_C for k=1");
}

void test_philox_and_split_v_logsoftmax_exactness() {
  // Philox-4x32-10 determinism & open-interval bounds.
  const auto r1 = dory_l4::philox4x32_10_host(42u, 7u, 100u, 0u, 0xDEADBEEFu, 0xCAFEBABEu);
  const auto r2 = dory_l4::philox4x32_10_host(42u, 7u, 100u, 0u, 0xDEADBEEFu, 0xCAFEBABEu);
  const auto r3 = dory_l4::philox4x32_10_host(43u, 7u, 100u, 0u, 0xDEADBEEFu, 0xCAFEBABEu);
  CHECK(r1.v[0] == r2.v[0] && r1.v[1] == r2.v[1] && r1.v[2] == r2.v[2] && r1.v[3] == r2.v[3],
        "Philox-4x32-10 must be bit-deterministic");
  CHECK(r1.v[0] != r3.v[0], "Adjacent counters must produce distinct outputs");
  const float u0 = dory_l4::uint32_to_uniform_open01(0u);
  const float umax = dory_l4::uint32_to_uniform_open01(0xFFFFFFFFu);
  CHECK(u0 > 0.0f && u0 < 1.0f && umax > 0.0f && umax < 1.0f, "Uniform mapping must be strictly in (0,1)");

  // Full 131,072 vocab Split-V (64 x 2048) online log-softmax vs FP64 ground truth (< 1e-6).
  constexpr int32_t V = DORY2_VOCAB_SIZE;
  std::vector<float> logits(static_cast<size_t>(V));
  for (int32_t i = 0; i < V; ++i) {
    // Deterministic realistic logit spread in [-12, +10] with several sharp peaks.
    const auto p = dory_l4::philox4x32_10_host(static_cast<uint32_t>(i), 0u, 0u, 0u, 0x1111u, 0x2222u);
    float u = dory_l4::uint32_to_uniform_open01(p.v[0]);
    logits[static_cast<size_t>(i)] = -8.0f + 16.0f * u;
  }
  logits[12345] = 11.25f;
  logits[99999] = 10.90f;

  const auto sv = dory_l4::split_v_gumbel_sample_host(logits.data(), V, 0x9988776655443322ULL, 17ULL, 3u);
  const auto sv2 = dory_l4::split_v_gumbel_sample_host(logits.data(), V, 0x9988776655443322ULL, 17ULL, 3u);
  CHECK(sv.token_id == sv2.token_id && sv.behavior_logprob == sv2.behavior_logprob,
        "Split-V sampling must be bit-deterministic");

  // Compute FP64 exact log-softmax & entropy.
  double max_l = -std::numeric_limits<double>::infinity();
  for (int32_t i = 0; i < V; ++i) max_l = std::max(max_l, static_cast<double>(logits[static_cast<size_t>(i)]));
  double sum_e = 0.0;
  for (int32_t i = 0; i < V; ++i) sum_e += std::exp(static_cast<double>(logits[static_cast<size_t>(i)]) - max_l);
  const double log_z = max_l + std::log(sum_e);
  const double exact_lp = static_cast<double>(logits[static_cast<size_t>(sv.token_id)]) - log_z;
  double exact_ent = 0.0;
  for (int32_t i = 0; i < V; ++i) {
    const double lp = static_cast<double>(logits[static_cast<size_t>(i)]) - log_z;
    exact_ent -= std::exp(lp) * lp;
  }

  const double lp_err = std::fabs(static_cast<double>(sv.behavior_logprob) - exact_lp);
  const double ent_err = std::fabs(static_cast<double>(sv.entropy) - exact_ent);
  std::printf("    Split-V (V=131072): logprob_err=%.2e, entropy_err=%.2e\n", lp_err, ent_err);
  CHECK(lp_err < 1e-6, "Split-V behavior_logprob error must be < 1e-6 vs FP64");
  CHECK(ent_err < 2e-5, "Split-V entropy error must be tight vs FP64");
}

void test_post_temperature_dry_strict_boundary() {
  // History: [10, 20, 30, 40, 10, 20]
  // Candidate 30 matches suffix [10, 20] + [30] -> exact match length m = 3.
  // Candidate 20 matches [20] -> m = 1 (or [10,20]? prev 20 preceded by 10, tail is 20 != 10 -> m=1).
  const int32_t history[] = {10, 20, 30, 40, 10, 20};
  const std::unordered_set<int32_t> empty_breakers;

  CHECK(dory_l4::compute_dry_match_length(history, 6, 30, 256, empty_breakers) == 3,
        "Candidate 30 must have exact DRY match length m=3");
  CHECK(dory_l4::compute_dry_match_length(history, 6, 40, 256, empty_breakers) == 1,
        "Candidate 40 must have exact DRY match length m=1");

  // Sequence breaker on token 20 must cut match length to 1 for candidate 30.
  const std::unordered_set<int32_t> breaker_20 = {20};
  CHECK(dory_l4::compute_dry_match_length(history, 6, 30, 256, breaker_20) == 1,
        "Sequence breaker must truncate DRY match length");

  // Build logits strongly favoring token 30 (logit 10.0 vs 5.0 for token 40).
  std::vector<float> logits(64, -20.0f);
  logits[30] = 10.0f;
  logits[40] = 5.0f;

  // Case A: allowed_length == 3 -> strict m > 3 is FALSE (3 > 3 is false!) -> ZERO DRY penalty!
  dory_l4::DrySamplerParams p_eq{};
  p_eq.top_k = 4;
  p_eq.top_p = 1.0f;
  p_eq.min_p = 0.0f;
  p_eq.temperature = 0.5f;  // post-temp logits: tok30 = 20.0, tok40 = 10.0
  p_eq.dry_multiplier = 20.0f;
  p_eq.dry_base = 2.0f;
  p_eq.dry_allowed_length = 3;
  p_eq.dry_penalty_last_n = 256;

  const auto res_eq = dory_l4::sample_post_temp_dry_host(
      logits.data(), 64, history, 6, p_eq, 0xABCDULL, 1ULL, 0u);
  CHECK(res_eq.max_dry_match_len == 3, "Match length must be 3");
  CHECK(!res_eq.dry_applied, "DRY must NOT apply when m == allowed_length (strict m > allowed_length)");
  CHECK(res_eq.token_id == 30, "Token 30 must remain unpenalized at m == allowed_length");

  // Case B: allowed_length == 2 -> strict m > 2 is TRUE (3 > 2!) -> post-temp penalty = 20 * 2^(3-2) = 40.0!
  // Token 30 drops from 20.0 to -20.0, so token 40 (10.0) wins decisively!
  dory_l4::DrySamplerParams p_gt = p_eq;
  p_gt.dry_allowed_length = 2;
  const auto res_gt = dory_l4::sample_post_temp_dry_host(
      logits.data(), 64, history, 6, p_gt, 0xABCDULL, 1ULL, 0u);
  CHECK(res_gt.dry_applied, "DRY MUST apply when m > allowed_length");
  CHECK(res_gt.token_id == 40, "Post-temperature DRY penalty must suppress repeated token 30");
}

}  // namespace

int main() {
  std::printf("Running dory-l4 host verification suite...\n");
  RUN_TEST(test_abi_header_and_tito_record);
  RUN_TEST(test_exact_52_layer_map);
  RUN_TEST(test_cond_lut_indexing_and_size);
  RUN_TEST(test_cdb_refill_policy_and_monte_carlo);
  RUN_TEST(test_shared_prefix_kv_allocator);
  RUN_TEST(test_gdp_carry_forward_and_double_buffered_meta);
  RUN_TEST(test_philox_and_split_v_logsoftmax_exactness);
  RUN_TEST(test_post_temperature_dry_strict_boundary);
  std::printf("ALL %d/%d dory-l4 HOST TESTS PASSED!\n", g_tests_passed, g_tests_run);
  return 0;
}
