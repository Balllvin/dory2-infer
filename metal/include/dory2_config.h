#ifndef DORY2_CONFIG_H
#define DORY2_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Exact architectural constants for nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16
 * Sources (saved under specs/):
 *   - specs/dory2_bf16/config.json
 *   - specs/dory2_bf16/generation_config.json
 *   - specs/dory2_bf16/tokenizer_config.json
 *   - specs/dory2_bf16/model-0000{1,2}-of-00002.safetensors.header.json
 *   - specs/dory2_nvfp4/config.json & quantization_allocation.json
 *   - specs/dory2_gguf/gguf_header_kv.json & gguf_tensors.json
 *   - specs/ref_vllm/ (fladhak/vllm@dory2-rebase-20261103)
 * ========================================================================== */

/* --- Core model geometry --- */
#define DORY2_CFG_VOCAB_SIZE               131072u
#define DORY2_CFG_HIDDEN_SIZE              3072u
#define DORY2_CFG_INTERMEDIATE_SIZE        12288u
#define DORY2_CFG_NUM_LAYERS               52u
#define DORY2_CFG_MAX_POSITION_EMBEDDINGS  262144u
#define DORY2_CFG_TIE_WORD_EMBEDDINGS      0
#define DORY2_CFG_RMS_NORM_EPS             1.0e-5f
#define DORY2_CFG_LOGIT_SOFTCAP            0.0f   /* none */
#define DORY2_CFG_LOGIT_SCALE              1.0f   /* none */

/* --- Elastic recurrence (Input / Recurrent / Output split) --- */
#define DORY2_CFG_N_INPUT_LAYERS           14u    /* [0..13]  */
#define DORY2_CFG_N_RECURRENT_LAYERS       24u    /* [14..37] */
#define DORY2_CFG_N_OUTPUT_LAYERS          14u    /* [38..51] */
#define DORY2_CFG_DEFAULT_LOOPS            4u     /* config.json n_recurrent_loops */
#define DORY2_CFG_LOOP_COND_HIDDEN         256u
#define DORY2_CFG_LOOP_COND_MAX_LOOPS      4u
#define DORY2_CFG_LOOP_ADAPTER_RANK        256u
#define DORY2_CFG_LOOP_INPUT_MIXING        1
#define DORY2_CFG_LOOP_SIN_BASE            100.0f /* freqs=exp(-log(100)*i/half), args=v*freqs*100 */
#define DORY2_CFG_LOOP_EXIT_PRIOR_FIRST    1.0f   /* loop 0 exit_gate = 1.0 + W*c + b */
#define DORY2_CFG_LOOP_EXIT_PRIOR_OTHER    0.0f   /* loop >=1 exit_gate = 0.0 + W*c + b */

/* Precomputed loop table rows for k in [1..K_max]: sum_{k=1..4} (k+1) = 2+3+4+5 = 14 */
#define DORY2_CFG_LOOP_TABLE_ROWS_MAX4     14u

/* Layer counts per block (derived & static-asserted below) */
#define DORY2_CFG_N_LINEAR_TOTAL           23u
#define DORY2_CFG_N_FULL_ATTN_TOTAL        6u
#define DORY2_CFG_N_MLP_TOTAL              23u

#define DORY2_CFG_N_LINEAR_INPUT           6u
#define DORY2_CFG_N_LINEAR_RECURRENT       11u
#define DORY2_CFG_N_LINEAR_OUTPUT          6u

#define DORY2_CFG_N_FULL_ATTN_INPUT        2u     /* layers 5, 12 */
#define DORY2_CFG_N_FULL_ATTN_RECURRENT    3u     /* layers 19, 26, 33 */
#define DORY2_CFG_N_FULL_ATTN_OUTPUT       1u     /* layer 42 */

#define DORY2_CFG_N_MLP_INPUT              6u
#define DORY2_CFG_N_MLP_RECURRENT          10u
#define DORY2_CFG_N_MLP_OUTPUT             7u

#define DORY2_CFG_N_CONDITIONED_LAYERS     38u    /* recurrent (24) + output (14) */

/* --- Full Attention (GQA, NoPE, NO QK-norm, NO bias) --- */
#define DORY2_CFG_NUM_ATTN_HEADS           24u
#define DORY2_CFG_NUM_KV_HEADS             8u
#define DORY2_CFG_HEAD_DIM                 128u
#define DORY2_CFG_ATTN_Q_SIZE              3072u  /* 24 * 128 */
#define DORY2_CFG_ATTN_KV_SIZE             1024u  /* 8 * 128 */
#define DORY2_CFG_ATTN_SCALE               0.08838834764831843f /* 1 / sqrt(128) */
#define DORY2_CFG_ATTN_HAS_ROPE            0      /* NoPE: zero positional embedding */
#define DORY2_CFG_ATTN_HAS_QK_NORM         0
#define DORY2_CFG_ATTN_HAS_BIAS            0

/* --- MLP (Squared ReLU, NO gate_proj, NO bias) --- */
#define DORY2_CFG_MLP_HAS_GATE             0
#define DORY2_CFG_MLP_HAS_BIAS             0
/* y = down_proj(relu(up_proj(x))^2) */

/* --- Gated DeltaProduct (GDP) Linear Attention --- */
#define DORY2_CFG_GDP_NUM_VALUE_HEADS      96u    /* HV */
#define DORY2_CFG_GDP_VALUE_HEAD_DIM       32u    /* V */
#define DORY2_CFG_GDP_NUM_KEY_HEADS        8u     /* H (key/query groups) */
#define DORY2_CFG_GDP_KEY_HEAD_DIM         64u    /* K */
#define DORY2_CFG_GDP_HEADS_PER_GROUP      12u    /* HV / H */
#define DORY2_CFG_GDP_CONV_KERNEL          4u     /* causal conv1d width */
#define DORY2_CFG_GDP_CONV_STATE_LEN       3u     /* conv_kernel - 1 */
#define DORY2_CFG_GDP_NUM_HOUSEHOLDER      3u     /* M sub-steps per token */
#define DORY2_CFG_GDP_VALUE_DIM            3072u  /* HV * V */
#define DORY2_CFG_GDP_KEY_DIM              512u   /* H * K */
#define DORY2_CFG_GDP_CONV_DIM             11264u /* M*HV*V + (M+1)*H*K = 9216 + 2048 */
#define DORY2_CFG_GDP_IN_PROJ_DIM          14720u /* z(3072) + conv(11264) + b(288) + a(96) */
#define DORY2_CFG_GDP_B_DIM                288u   /* M * HV */
#define DORY2_CFG_GDP_A_DIM                96u    /* HV */
#define DORY2_CFG_GDP_GROUP_NORM_SIZE      384u   /* value_dim / num_k_heads = 3072 / 8 */
#define DORY2_CFG_GDP_GROUP_NORM_GROUPS    8u     /* num_k_heads */
#define DORY2_CFG_GDP_GROUP_NORM_EPS       1.0e-5f
#define DORY2_CFG_GDP_L2NORM_EPS           1.0e-6f
#define DORY2_CFG_GDP_SOFTPLUS_THRESHOLD   20.0f
#define DORY2_CFG_GDP_QK_SCALE             0.125f /* 1 / sqrt(K) = 1 / sqrt(64) */
#define DORY2_CFG_GDP_SSM_STATE_ELEMS      196608u /* HV * V * K = 96 * 32 * 64 */
#define DORY2_CFG_GDP_CONV_STATE_ELEMS     33792u  /* conv_dim * (conv_kernel - 1) = 11264 * 3 */
#define DORY2_CFG_GDP_TOTAL_STATE_ELEMS    230400u /* 196608 + 33792 */

/* --- GDP in_proj concatenated section offsets (per token row) ---
 * Layout: [z (3072) | v_0 (3072) | v_1 (3072) | v_2 (3072) |
 *          k_0 (512) | k_1 (512) | k_2 (512) | q (512) |
 *          b_0..b_2 (288, step-major [M][HV]) | a (96)]
 * Note: conv1d applies ONLY to [v_0..v_2 | k_0..k_2 | q] (11264 channels),
 *       followed by SiLU activation. */
#define DORY2_CFG_GDP_OFF_Z                0u
#define DORY2_CFG_GDP_OFF_CONV             3072u
#define DORY2_CFG_GDP_OFF_B                14336u /* 3072 + 11264 */
#define DORY2_CFG_GDP_OFF_A                14624u /* 14336 + 288 */

/* Within conv_out [11264]: */
#define DORY2_CFG_GDP_CONV_OFF_V           0u
#define DORY2_CFG_GDP_CONV_OFF_K           9216u  /* 3 * 3072 */
#define DORY2_CFG_GDP_CONV_OFF_Q           10752u /* 9216 + 3 * 512 */

/* --- Special & control token IDs (tokenizer_config.json + GGUF) --- */
#define DORY2_TOK_UNK                      0
#define DORY2_TOK_BOS                      1   /* <s> (add_bos_token=false) */
#define DORY2_TOK_EOS_ALT                  2   /* </s> (listed in generation_config eos_token_id=[2,11]) */
#define DORY2_TOK_INST_START               3   /* [INST] */
#define DORY2_TOK_INST_END                 4   /* [/INST] */
#define DORY2_TOK_AVAIL_TOOLS_START        5   /* [AVAILABLE_TOOLS] */
#define DORY2_TOK_AVAIL_TOOLS_END          6   /* [/AVAILABLE_TOOLS] */
#define DORY2_TOK_TOOL_RESULTS_START       7   /* [TOOL_RESULTS] */
#define DORY2_TOK_TOOL_RESULTS_END         8   /* [/TOOL_RESULTS] */
#define DORY2_TOK_TOOL_CALLS_LEGACY        9   /* [TOOL_CALLS] */
#define DORY2_TOK_IM_START                 10  /* <|im_start|> */
#define DORY2_TOK_IM_END                   11  /* <|im_end|> (primary EOS + PAD) */
#define DORY2_TOK_THINK_START              12  /* <think> */
#define DORY2_TOK_THINK_END                13  /* </think> */
#define DORY2_TOK_TOOL_CALL_START          14  /* <tool_call> */
#define DORY2_TOK_TOOL_CALL_END            15  /* </tool_call> */
#define DORY2_TOK_TOOL_RESP_START          16  /* <tool_response> */
#define DORY2_TOK_TOOL_RESP_END            17  /* </tool_response> */
#define DORY2_TOK_FIRST_SPECIAL_RESERVED   18  /* <SPECIAL_18>..<SPECIAL_999> */
#define DORY2_TOK_ADDED_COUNT              1000u

/* Recommended upstream sampling defaults (generation_config.json) */
#define DORY2_CFG_DEFAULT_TEMPERATURE      1.0f
#define DORY2_CFG_DEFAULT_TOP_P            0.95f
#define DORY2_CFG_DEFAULT_TOP_K            0u

/* --- Checkpoint census (exact byte counts from safetensors headers) --- */
#define DORY2_CENSUS_TENSOR_COUNT          774u
#define DORY2_CENSUS_PARAM_COUNT           4116202816ULL
#define DORY2_CENSUS_BF16_BYTES            8232405632ULL
#define DORY2_CENSUS_NVFP4_ENTRIES         1382u
#define DORY2_CENSUS_NVFP4_BYTES           3499500992ULL
#define DORY2_CENSUS_GGUF_TENSOR_COUNT     774u
#define DORY2_CENSUS_GGUF_KV_COUNT         49u
#define DORY2_CENSUS_GGUF_MERGES_COUNT     269443u

/* --- Per-head KV byte sizes for head_dim = 128 --- */
#define DORY2_KV_HEAD_BYTES_FP16           256u   /* 128 * 2 */
#define DORY2_KV_HEAD_BYTES_Q8_0           136u   /* 4 blocks * 34 B */
#define DORY2_KV_HEAD_BYTES_Q4_0           72u    /* 4 blocks * 18 B */
#define DORY2_KV_HEAD_BYTES_NVFP4          72u    /* 64 B E2M1 + 8 B E4M3 scales (8 groups x 16) */

/* K+V bytes per single full_attention cache slot per token (8 KV heads * 2) */
#define DORY2_KV_CACHE_TOK_BYTES_FP16      4096u  /* 16 * 256 */
#define DORY2_KV_CACHE_TOK_BYTES_Q8_0      2176u  /* 16 * 136 */
#define DORY2_KV_CACHE_TOK_BYTES_Q4_0      1152u  /* 16 * 72  */
#define DORY2_KV_CACHE_TOK_BYTES_NVFP4     1152u  /* 16 * 72  */

/* Asymmetric per-loop KV defaults: prelude/coda/Loop 1 in Q8_0, Loops 2..4 in rotated Q4_0 + BF16 sinks */
#define DORY2_CFG_ASYM_N_SINK              32u

/* --- Enums --- */
typedef enum dory2_cfg_layer_type {
    DORY2_CFG_LAYER_LINEAR_ATTN = 0, /* 'M': Gated DeltaProduct (GDP) */
    DORY2_CFG_LAYER_FULL_ATTN   = 1, /* '*': GQA NoPE full attention  */
    DORY2_CFG_LAYER_MLP         = 2  /* '-': Squared-ReLU MLP         */
} dory2_cfg_layer_type_t;

typedef enum dory2_cfg_kv_mode {
    DORY2_CFG_KV_MODE_PER_LOOP  = 0,
    DORY2_CFG_KV_MODE_LAST_LOOP = 1,
    DORY2_CFG_KV_MODE_ASYM_LOOP = 2
} dory2_cfg_kv_mode_t;

typedef enum dory2_cfg_kv_quant {
    DORY2_CFG_KV_QUANT_FP16  = 0,
    DORY2_CFG_KV_QUANT_Q8_0  = 1,
    DORY2_CFG_KV_QUANT_Q4_0  = 2,
    DORY2_CFG_KV_QUANT_NVFP4 = 3
} dory2_cfg_kv_quant_t;

/* Exact layer pattern from config.json & GGUF:
 * "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-" */
static const uint8_t DORY2_ARCH_LAYER_TYPES[DORY2_CFG_NUM_LAYERS] = {
    /* Input block [0..13]: 6 linear, 2 full (5, 12), 6 mlp */
    DORY2_CFG_LAYER_LINEAR_ATTN, /*  0 */
    DORY2_CFG_LAYER_MLP,         /*  1 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /*  2 */
    DORY2_CFG_LAYER_MLP,         /*  3 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /*  4 */
    DORY2_CFG_LAYER_FULL_ATTN,   /*  5 */
    DORY2_CFG_LAYER_MLP,         /*  6 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /*  7 */
    DORY2_CFG_LAYER_MLP,         /*  8 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /*  9 */
    DORY2_CFG_LAYER_MLP,         /* 10 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 11 */
    DORY2_CFG_LAYER_FULL_ATTN,   /* 12 */
    DORY2_CFG_LAYER_MLP,         /* 13 */
    /* Recurrent block [14..37]: 11 linear, 3 full (19, 26, 33), 10 mlp */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 14 */
    DORY2_CFG_LAYER_MLP,         /* 15 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 16 */
    DORY2_CFG_LAYER_MLP,         /* 17 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 18 */
    DORY2_CFG_LAYER_FULL_ATTN,   /* 19 */
    DORY2_CFG_LAYER_MLP,         /* 20 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 21 */
    DORY2_CFG_LAYER_MLP,         /* 22 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 23 */
    DORY2_CFG_LAYER_MLP,         /* 24 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 25 */
    DORY2_CFG_LAYER_FULL_ATTN,   /* 26 */
    DORY2_CFG_LAYER_MLP,         /* 27 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 28 */
    DORY2_CFG_LAYER_MLP,         /* 29 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 30 */
    DORY2_CFG_LAYER_MLP,         /* 31 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 32 */
    DORY2_CFG_LAYER_FULL_ATTN,   /* 33 */
    DORY2_CFG_LAYER_MLP,         /* 34 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 35 */
    DORY2_CFG_LAYER_MLP,         /* 36 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 37 */
    /* Output block [38..51]: 6 linear, 1 full (42), 7 mlp */
    DORY2_CFG_LAYER_MLP,         /* 38 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 39 */
    DORY2_CFG_LAYER_MLP,         /* 40 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 41 */
    DORY2_CFG_LAYER_FULL_ATTN,   /* 42 */
    DORY2_CFG_LAYER_MLP,         /* 43 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 44 */
    DORY2_CFG_LAYER_MLP,         /* 45 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 46 */
    DORY2_CFG_LAYER_MLP,         /* 47 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 48 */
    DORY2_CFG_LAYER_MLP,         /* 49 */
    DORY2_CFG_LAYER_LINEAR_ATTN, /* 50 */
    DORY2_CFG_LAYER_MLP          /* 51 */
};

/* --- Pure C11 configuration & helper structs --- */
typedef struct dory2_arch_spec {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t n_input_layers;
    uint32_t n_recurrent_layers;
    uint32_t n_output_layers;
    uint32_t n_recurrent_loops;
    uint32_t num_attn_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t gdp_num_v_heads;
    uint32_t gdp_v_head_dim;
    uint32_t gdp_num_k_heads;
    uint32_t gdp_k_head_dim;
    uint32_t gdp_conv_kernel;
    uint32_t gdp_num_householder;
    uint32_t loop_cond_hidden;
    uint32_t loop_cond_max_loops;
    uint32_t loop_adapter_rank;
    bool     loop_input_mixing;
    bool     tie_word_embeddings;
    float    rms_norm_eps;
    float    gdp_l2norm_eps;
    uint32_t max_position_embeddings;
} dory2_arch_spec_t;

static inline dory2_arch_spec_t dory2_default_arch_spec(void) {
    dory2_arch_spec_t s;
    s.vocab_size              = DORY2_CFG_VOCAB_SIZE;
    s.hidden_size             = DORY2_CFG_HIDDEN_SIZE;
    s.intermediate_size       = DORY2_CFG_INTERMEDIATE_SIZE;
    s.num_layers              = DORY2_CFG_NUM_LAYERS;
    s.n_input_layers          = DORY2_CFG_N_INPUT_LAYERS;
    s.n_recurrent_layers      = DORY2_CFG_N_RECURRENT_LAYERS;
    s.n_output_layers         = DORY2_CFG_N_OUTPUT_LAYERS;
    s.n_recurrent_loops       = DORY2_CFG_DEFAULT_LOOPS;
    s.num_attn_heads          = DORY2_CFG_NUM_ATTN_HEADS;
    s.num_kv_heads            = DORY2_CFG_NUM_KV_HEADS;
    s.head_dim                = DORY2_CFG_HEAD_DIM;
    s.gdp_num_v_heads         = DORY2_CFG_GDP_NUM_VALUE_HEADS;
    s.gdp_v_head_dim          = DORY2_CFG_GDP_VALUE_HEAD_DIM;
    s.gdp_num_k_heads         = DORY2_CFG_GDP_NUM_KEY_HEADS;
    s.gdp_k_head_dim          = DORY2_CFG_GDP_KEY_HEAD_DIM;
    s.gdp_conv_kernel         = DORY2_CFG_GDP_CONV_KERNEL;
    s.gdp_num_householder     = DORY2_CFG_GDP_NUM_HOUSEHOLDER;
    s.loop_cond_hidden        = DORY2_CFG_LOOP_COND_HIDDEN;
    s.loop_cond_max_loops     = DORY2_CFG_LOOP_COND_MAX_LOOPS;
    s.loop_adapter_rank       = DORY2_CFG_LOOP_ADAPTER_RANK;
    s.loop_input_mixing       = (DORY2_CFG_LOOP_INPUT_MIXING != 0);
    s.tie_word_embeddings     = (DORY2_CFG_TIE_WORD_EMBEDDINGS != 0);
    s.rms_norm_eps            = DORY2_CFG_RMS_NORM_EPS;
    s.gdp_l2norm_eps          = DORY2_CFG_GDP_L2NORM_EPS;
    s.max_position_embeddings = DORY2_CFG_MAX_POSITION_EMBEDDINGS;
    return s;
}

/* --- Inline geometry / cache / memory helpers --- */

static inline bool dory2_cfg_is_recurrent_layer(uint32_t layer_idx) {
    return layer_idx >= DORY2_CFG_N_INPUT_LAYERS &&
           layer_idx < (DORY2_CFG_N_INPUT_LAYERS + DORY2_CFG_N_RECURRENT_LAYERS);
}

static inline bool dory2_cfg_is_conditioned_layer(uint32_t layer_idx) {
    return layer_idx >= DORY2_CFG_N_INPUT_LAYERS && layer_idx < DORY2_CFG_NUM_LAYERS;
}

static inline bool dory2_cfg_is_loop_shared_kv(uint32_t layer_idx, dory2_cfg_kv_mode_t mode) {
    return mode == DORY2_CFG_KV_MODE_LAST_LOOP &&
           dory2_cfg_is_recurrent_layer(layer_idx) &&
           DORY2_ARCH_LAYER_TYPES[layer_idx] == DORY2_CFG_LAYER_FULL_ATTN;
}

/* Packed conditioning table row for (num_loops >= 1, step in [0..num_loops]).
 * step == num_loops selects the output block conditioning row. */
static inline uint32_t dory2_cfg_loop_table_row(uint32_t num_loops, uint32_t step) {
    return (num_loops - 1u) * (num_loops + 2u) / 2u + step;
}

static inline uint32_t dory2_cfg_num_full_attn_caches(uint32_t num_loops, dory2_cfg_kv_mode_t mode) {
    uint32_t rec_caches = (mode == DORY2_CFG_KV_MODE_LAST_LOOP)
        ? DORY2_CFG_N_FULL_ATTN_RECURRENT
        : (DORY2_CFG_N_FULL_ATTN_RECURRENT * num_loops);
    return DORY2_CFG_N_FULL_ATTN_INPUT + rec_caches + DORY2_CFG_N_FULL_ATTN_OUTPUT;
}

/* GDP recurrent states & conv windows are ALWAYS per_loop (never shared across loops). */
static inline uint32_t dory2_cfg_num_gdp_caches(uint32_t num_loops) {
    return DORY2_CFG_N_LINEAR_INPUT +
           (DORY2_CFG_N_LINEAR_RECURRENT * num_loops) +
           DORY2_CFG_N_LINEAR_OUTPUT;
}

static inline uint32_t dory2_cfg_kv_bytes_per_cache_tok(dory2_cfg_kv_quant_t q) {
    switch (q) {
        case DORY2_CFG_KV_QUANT_FP16:  return DORY2_KV_CACHE_TOK_BYTES_FP16;
        case DORY2_CFG_KV_QUANT_Q8_0:  return DORY2_KV_CACHE_TOK_BYTES_Q8_0;
        case DORY2_CFG_KV_QUANT_Q4_0:  return DORY2_KV_CACHE_TOK_BYTES_Q4_0;
        case DORY2_CFG_KV_QUANT_NVFP4: return DORY2_KV_CACHE_TOK_BYTES_NVFP4;
    }
    return 0u;
}

static inline uint64_t dory2_cfg_kv_bytes_per_tok(
    uint32_t num_loops, dory2_cfg_kv_mode_t mode, dory2_cfg_kv_quant_t q
) {
    if (mode == DORY2_CFG_KV_MODE_ASYM_LOOP) {
        uint64_t q8_slots = (uint64_t)DORY2_CFG_N_FULL_ATTN_INPUT +
                            (uint64_t)DORY2_CFG_N_FULL_ATTN_OUTPUT +
                            ((num_loops > 0u) ? (uint64_t)DORY2_CFG_N_FULL_ATTN_RECURRENT : 0u);
        uint64_t q4_slots = (num_loops > 1u)
            ? (uint64_t)DORY2_CFG_N_FULL_ATTN_RECURRENT * (uint64_t)(num_loops - 1u)
            : 0u;
        return q8_slots * DORY2_KV_CACHE_TOK_BYTES_Q8_0 +
               q4_slots * DORY2_KV_CACHE_TOK_BYTES_Q4_0;
    }
    return (uint64_t)dory2_cfg_num_full_attn_caches(num_loops, mode) *
           (uint64_t)dory2_cfg_kv_bytes_per_cache_tok(q);
}

static inline uint64_t dory2_cfg_gdp_state_bytes_per_cache(
    uint32_t ssm_elem_bytes, uint32_t conv_elem_bytes
) {
    return (uint64_t)DORY2_CFG_GDP_SSM_STATE_ELEMS * ssm_elem_bytes +
           (uint64_t)DORY2_CFG_GDP_CONV_STATE_ELEMS * conv_elem_bytes;
}

static inline uint64_t dory2_cfg_gdp_state_bytes_per_seq(
    uint32_t num_loops, uint32_t ssm_elem_bytes, uint32_t conv_elem_bytes
) {
    return (uint64_t)dory2_cfg_num_gdp_caches(num_loops) *
           dory2_cfg_gdp_state_bytes_per_cache(ssm_elem_bytes, conv_elem_bytes);
}

static inline uint32_t dory2_cfg_max_ctx_for_budget(
    uint64_t free_bytes,
    uint64_t weight_bytes,
    uint64_t overhead_bytes,
    uint32_t num_loops,
    dory2_cfg_kv_mode_t mode,
    dory2_cfg_kv_quant_t q,
    uint32_t ssm_elem_bytes,
    uint32_t conv_elem_bytes,
    uint32_t draft_loops /* 0 if no separate draft cache set */
) {
    uint64_t gdp_b = dory2_cfg_gdp_state_bytes_per_seq(num_loops, ssm_elem_bytes, conv_elem_bytes);
    uint64_t bpt   = dory2_cfg_kv_bytes_per_tok(num_loops, mode, q);
    if (draft_loops > 0u) {
        gdp_b += dory2_cfg_gdp_state_bytes_per_seq(draft_loops, ssm_elem_bytes, conv_elem_bytes);
        bpt   += dory2_cfg_kv_bytes_per_tok(draft_loops, mode, q);
    }
    uint64_t fixed = weight_bytes + overhead_bytes + gdp_b;
    if (free_bytes <= fixed || bpt == 0u) {
        return 0u;
    }
    uint64_t max_tok = (free_bytes - fixed) / bpt;
    if (max_tok > DORY2_CFG_MAX_POSITION_EMBEDDINGS) {
        max_tok = DORY2_CFG_MAX_POSITION_EMBEDDINGS;
    }
    return (uint32_t)max_tok;
}

/* --- Compile-time structural invariants --- */
_Static_assert(DORY2_CFG_N_INPUT_LAYERS + DORY2_CFG_N_RECURRENT_LAYERS +
               DORY2_CFG_N_OUTPUT_LAYERS == DORY2_CFG_NUM_LAYERS,
               "input+recurrent+output must equal 52");
_Static_assert(DORY2_CFG_N_LINEAR_TOTAL + DORY2_CFG_N_FULL_ATTN_TOTAL +
               DORY2_CFG_N_MLP_TOTAL == DORY2_CFG_NUM_LAYERS,
               "linear+full_attn+mlp must equal 52");
_Static_assert(DORY2_CFG_N_LINEAR_INPUT + DORY2_CFG_N_LINEAR_RECURRENT +
               DORY2_CFG_N_LINEAR_OUTPUT == DORY2_CFG_N_LINEAR_TOTAL,
               "linear layer split mismatch");
_Static_assert(DORY2_CFG_N_FULL_ATTN_INPUT + DORY2_CFG_N_FULL_ATTN_RECURRENT +
               DORY2_CFG_N_FULL_ATTN_OUTPUT == DORY2_CFG_N_FULL_ATTN_TOTAL,
               "full_attn layer split mismatch");
_Static_assert(DORY2_CFG_N_MLP_INPUT + DORY2_CFG_N_MLP_RECURRENT +
               DORY2_CFG_N_MLP_OUTPUT == DORY2_CFG_N_MLP_TOTAL,
               "mlp layer split mismatch");
_Static_assert(DORY2_CFG_GDP_CONV_DIM ==
               DORY2_CFG_GDP_NUM_HOUSEHOLDER * DORY2_CFG_GDP_VALUE_DIM +
               (DORY2_CFG_GDP_NUM_HOUSEHOLDER + 1u) * DORY2_CFG_GDP_KEY_DIM,
               "GDP conv_dim mismatch");
_Static_assert(DORY2_CFG_GDP_IN_PROJ_DIM ==
               DORY2_CFG_GDP_VALUE_DIM + DORY2_CFG_GDP_CONV_DIM +
               DORY2_CFG_GDP_B_DIM + DORY2_CFG_GDP_A_DIM,
               "GDP in_proj_dim mismatch");
_Static_assert(DORY2_CFG_GDP_GROUP_NORM_SIZE ==
               DORY2_CFG_GDP_VALUE_DIM / DORY2_CFG_GDP_NUM_KEY_HEADS,
               "GDP group_norm_size must be value_dim / num_k_heads = 384");
_Static_assert(DORY2_CFG_NUM_ATTN_HEADS * DORY2_CFG_HEAD_DIM == DORY2_CFG_HIDDEN_SIZE,
               "full_attn q_size must equal hidden_size");
_Static_assert(DORY2_CENSUS_PARAM_COUNT * 2ULL == DORY2_CENSUS_BF16_BYTES,
               "BF16 byte total must equal 2 * param_count");

#ifdef __cplusplus
}
#endif

#endif /* DORY2_CONFIG_H */
