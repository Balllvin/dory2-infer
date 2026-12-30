#define _DARWIN_C_SOURCE 1

#include "dory2_metal_backend.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static dory2_server_t *g_srv = NULL;

static void on_sig(int sig) {
    (void)sig;
    if (g_srv) dory2_server_stop(g_srv);
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model <path> [options]\n"
        "  --shaders <dir>          MSL 4.0 shader dir (default: shaders)\n"
        "  --host <addr>            Listen host (default: 127.0.0.1)\n"
        "  --port <port>            Listen port (default: 18220)\n"
        "  --loops <1|2|4|dynamic>  Recurrent loops or dynamic turn-level routing (default: 4)\n"
        "  --router <path.d2rt>     D2RT v1 (EMA) or v3 (CORN Multi-Scale) binary for dynamic loops\n"
        "  --router-tau-12 <f>      Override router K=1->K=2 threshold (default from .d2rt)\n"
        "  --router-tau-24 <f>      Override router K=2->K=4 threshold (default from .d2rt)\n"
        "  --sdl-mode <mode>        Per-token SDL post-</think> mode: off | hybrid_k2 | hybrid_k1 (default: off)\n"
        "  --sdl-probe <path.d2sp>  Optional .d2sp v1 dual-tap SDL trigger probe binary\n"
        "  --sdl-think-close-id <n> Override </think> token ID (default: auto-detect from tokenizer)\n"
        "  --kv-mode <mode>         per_loop | last_loop | asym_loop (default: per_loop)\n"
        "  --kv-quant <q>           fp16 | q8_0 | q4_0 | nvfp4 (default: fp16)\n"
        "  --asym-sink-tokens <n>   BF16 sink tokens for asym_loop (default: 32)\n"
        "  --kv-rot                 Enable FWHT-128 KV rotation\n"
        "  --spec <method>          none | loop_draft | ngram | floodgates | loopmax | solospec | dflash\n"
        "  --draft-loops <k>        Draft loops for loop_draft (default: 1)\n"
        "  --spec-tokens <n>        Spec tokens per round (default: 3)\n"
        "  --drafter <path>         External drafter weights (.d2pk/.gguf)\n"
        "  --lora-adapter [name=]<path> Runtime LoRA adapter, repeatable <= 8 (bare path => 'default')\n"
        "  --lora-scale <f>         Global LoRA scale multiplier (default: 1.0)\n"
        "  --max-ctx <n>            0 = physics-only auto limit (default: 0)\n"
        "  --max-slots <n>          Continuous-batch slot pool 1..1024 (default: 1)\n"
        "  --max-prefill-m <n>      NAX prefill chunk size (default: 512)\n"
        "  --fast-lane-m <n>        P0 fast-lane decode batch cap (default: 16)\n"
        "  --gemv-mode <auto|r2|r4> M=1 GEMV row-per-SG mode (default: auto)\n"
        "  --power-mode <auto|high|low> Thermal/power profile (default: auto)\n"
        "  --mem-budget-gb <gb>     0 = auto from free unified RAM (default: 0)\n"
        "  --ram-budget-mb <mb>     Exact RAM budget cap in MiB (overrides --mem-budget-gb)\n"
        "  --cache-ram-mb <mb>      L2 LZ4 RAM prefix cache budget (default: 0)\n"
        "  --l3-dir <dir>           L3 direct-IO F_NOCACHE SSD KV cache dir\n"
        "  --l3-gb <gb>             L3 SSD cache budget (default: 0)\n"
        "  --swap-trim-ratio <f>    Swap ratio trigger for pressure trim (default: 0.90)\n"
        "  --no-singleflight        Disable cold shared-prefix coalescing\n"
        "  --gdp-bf16               Use BF16 GDP state instead of default FP32\n"
        "  --loopcd                 Enable LoopCD hidden-state contrast (OFF by default)\n"
        "  --loopcd-omega <f>       LoopCD contrast weight (default: 0.0)\n"
        "  --model-id <id>          Reported OpenAI model id\n"
        "  --tool-format <fmt>      auto | dory2_xml | mistral_json | openai_json (default: auto)\n"
        "  --canary                 Enable -999.0f output canary & NaN/Inf checks\n",
        prog);
}

int main(int argc, char **argv) {
    dory2_mac_cfg_t cfg;
    dory2_mac_cfg_default(&cfg);
    strncpy(cfg.shaders_dir, "shaders", sizeof(cfg.shaders_dir) - 1u);

    dory2_server_config_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    strncpy(scfg.host, "127.0.0.1", sizeof(scfg.host) - 1u);
    scfg.port = 18220u;
    scfg.max_connections = 128u;
    scfg.max_body_bytes = 64ULL * 1024ULL * 1024ULL;
    strncpy(scfg.model_id, cfg.model_id, sizeof(scfg.model_id) - 1u);
    scfg.default_thinking = true;
    scfg.max_batch = 32u;
    scfg.batch_window_ms = 40u;

    bool spec_explicit = false;
    bool spec_tokens_explicit = false;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) { usage(argv[0]); return 0; }
        else if (strcmp(a, "--model") == 0 && i + 1 < argc) strncpy(cfg.model_path, argv[++i], sizeof(cfg.model_path) - 1u);
        else if (strcmp(a, "--shaders") == 0 && i + 1 < argc) strncpy(cfg.shaders_dir, argv[++i], sizeof(cfg.shaders_dir) - 1u);
        else if (strcmp(a, "--drafter") == 0 && i + 1 < argc) strncpy(cfg.drafter_path, argv[++i], sizeof(cfg.drafter_path) - 1u);
        else if (strcmp(a, "--lora-adapter") == 0 && i + 1 < argc) {
            const char *spec = argv[++i];
            if (cfg.n_lora_adapters >= DORY2_MAX_LORA_ADAPTERS) {
                fprintf(stderr, "Too many --lora-adapter flags (max %u)\n", DORY2_MAX_LORA_ADAPTERS);
                return 1;
            }
            dory2_lora_spec_t *ls = &cfg.lora_adapters[cfg.n_lora_adapters];
            if (dory2_lora_parse_spec(spec, ls->name, sizeof(ls->name), ls->path, sizeof(ls->path)) != DORY2_OK) {
                fprintf(stderr, "Bad --lora-adapter spec: %s (expected <path> or <name>=<path>)\n", spec);
                return 1;
            }
            for (uint32_t j = 0u; j < cfg.n_lora_adapters; ++j) {
                if (strcmp(cfg.lora_adapters[j].name, ls->name) == 0) {
                    fprintf(stderr, "Duplicate --lora-adapter name: %s\n", ls->name);
                    return 1;
                }
            }
            ls->scale = 0.0f;
            cfg.n_lora_adapters++;
        }
        else if (strcmp(a, "--lora-scale") == 0 && i + 1 < argc) cfg.lora_scale = (float)atof(argv[++i]);
        else if (strcmp(a, "--l3-dir") == 0 && i + 1 < argc) strncpy(cfg.l3_disk_dir, argv[++i], sizeof(cfg.l3_disk_dir) - 1u);
        else if (strcmp(a, "--l3-gb") == 0 && i + 1 < argc) {
            double gb = atof(argv[++i]);
            cfg.l3_disk_bytes = (gb > 0.0) ? (uint64_t)(gb * 1024.0 * 1024.0 * 1024.0) : 0u;
        } else if (strcmp(a, "--cache-ram-mb") == 0 && i + 1 < argc) {
            double mb = atof(argv[++i]);
            cfg.l2_cache_bytes = (mb > 0.0) ? (uint64_t)(mb * 1024.0 * 1024.0) : 0u;
        } else if (strcmp(a, "--model-id") == 0 && i + 1 < argc) {
            strncpy(cfg.model_id, argv[++i], sizeof(cfg.model_id) - 1u);
            strncpy(scfg.model_id, cfg.model_id, sizeof(scfg.model_id) - 1u);
        } else if (strcmp(a, "--tool-format") == 0 && i + 1 < argc) {
            if (!dory2_parse_tool_format(argv[++i], &scfg.tool_format)) {
                fprintf(stderr, "Bad --tool-format: %s\n", argv[i]);
                return 1;
            }
        } else if (strcmp(a, "--host") == 0 && i + 1 < argc) strncpy(scfg.host, argv[++i], sizeof(scfg.host) - 1u);
        else if (strcmp(a, "--port") == 0 && i + 1 < argc) scfg.port = (uint16_t)atoi(argv[++i]);
        else if (strcmp(a, "--loops") == 0 && i + 1 < argc) {
            const char *lv = argv[++i];
            if (strcmp(lv, "dynamic") == 0 || strcmp(lv, "auto") == 0) {
                cfg.dynamic_loops = true;
                cfg.loops = 4u;
            } else {
                cfg.dynamic_loops = false;
                cfg.loops = (uint32_t)atoi(lv);
            }
        } else if (strcmp(a, "--router") == 0 && i + 1 < argc) {
            strncpy(cfg.router_path, argv[++i], sizeof(cfg.router_path) - 1u);
        } else if (strcmp(a, "--router-tau-12") == 0 && i + 1 < argc) {
            cfg.router_tau_12 = (float)atof(argv[++i]);
        } else if (strcmp(a, "--router-tau-24") == 0 && i + 1 < argc) {
            cfg.router_tau_24 = (float)atof(argv[++i]);
        } else if (strcmp(a, "--sdl-mode") == 0 && i + 1 < argc) {
            if (!dory2_sdl_parse_mode(argv[++i], &cfg.sdl_mode)) {
                fprintf(stderr, "Bad --sdl-mode: %s (expected off|hybrid_k2|hybrid_k1)\n", argv[i]);
                return 1;
            }
        } else if (strcmp(a, "--sdl-probe") == 0 && i + 1 < argc) {
            strncpy(cfg.sdl_probe_path, argv[++i], sizeof(cfg.sdl_probe_path) - 1u);
        } else if (strcmp(a, "--sdl-think-close-id") == 0 && i + 1 < argc) {
            cfg.sdl_think_close_id = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(a, "--draft-loops") == 0 && i + 1 < argc) cfg.draft_loops = (uint32_t)atoi(argv[++i]);
        else if (strcmp(a, "--spec-tokens") == 0 && i + 1 < argc) { cfg.num_spec_tokens = (uint32_t)atoi(argv[++i]); spec_tokens_explicit = true; }
        else if (strcmp(a, "--asym-sink-tokens") == 0 && i + 1 < argc) cfg.asym_sink_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(a, "--max-ctx") == 0 && i + 1 < argc) cfg.max_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(a, "--max-slots") == 0 && i + 1 < argc) cfg.max_slots = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(a, "--max-prefill-m") == 0 && i + 1 < argc) cfg.max_prefill_m = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(a, "--fast-lane-m") == 0 && i + 1 < argc) cfg.fast_lane_m = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(a, "--swap-trim-ratio") == 0 && i + 1 < argc) cfg.swap_trim_ratio = (float)atof(argv[++i]);
        else if (strcmp(a, "--gemv-mode") == 0 && i + 1 < argc) {
            const char *gm = argv[++i];
            if (strcmp(gm, "auto") == 0) cfg.gemv_mode = 0u;
            else if (strcmp(gm, "r2") == 0) cfg.gemv_mode = 2u;
            else if (strcmp(gm, "r4") == 0) cfg.gemv_mode = 4u;
            else { fprintf(stderr, "Bad --gemv-mode: %s\n", gm); return 1; }
        } else if (strcmp(a, "--power-mode") == 0 && i + 1 < argc) {
            const char *pm = argv[++i];
            if (strcmp(pm, "auto") == 0) cfg.power_mode = DORY2_POWER_AUTO;
            else if (strcmp(pm, "high") == 0) cfg.power_mode = DORY2_POWER_HIGH;
            else if (strcmp(pm, "low") == 0) cfg.power_mode = DORY2_POWER_LOW;
            else { fprintf(stderr, "Bad --power-mode: %s\n", pm); return 1; }
        } else if (strcmp(a, "--mem-budget-gb") == 0 && i + 1 < argc) {
            double gb = atof(argv[++i]);
            cfg.mem_budget_bytes = (gb > 0.0) ? (uint64_t)(gb * 1024.0 * 1024.0 * 1024.0) : 0u;
        } else if (strcmp(a, "--ram-budget-mb") == 0 && i + 1 < argc) {
            double mb = atof(argv[++i]);
            cfg.mem_budget_bytes = (mb > 0.0) ? (uint64_t)(mb * 1024.0 * 1024.0) : 0u;
        } else if (strcmp(a, "--kv-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "last_loop") == 0) cfg.kv_mode = DORY2_KV_LAST_LOOP;
            else if (strcmp(m, "per_loop") == 0) cfg.kv_mode = DORY2_KV_PER_LOOP;
            else if (strcmp(m, "asym_loop") == 0) cfg.kv_mode = DORY2_KV_ASYM_LOOP;
            else { fprintf(stderr, "Bad --kv-mode: %s\n", m); return 1; }
        } else if (strcmp(a, "--kv-quant") == 0 && i + 1 < argc) {
            const char *q = argv[++i];
            if (strcmp(q, "fp16") == 0) cfg.kv_quant = DORY2_KV_FP16;
            else if (strcmp(q, "q8_0") == 0) cfg.kv_quant = DORY2_KV_Q8_0;
            else if (strcmp(q, "q4_0") == 0) cfg.kv_quant = DORY2_KV_Q4_0;
            else if (strcmp(q, "nvfp4") == 0) cfg.kv_quant = DORY2_KV_NVFP4;
            else { fprintf(stderr, "Bad --kv-quant: %s\n", q); return 1; }
        } else if (strcmp(a, "--kv-rot") == 0) {
            cfg.kv_rot = true;
        } else if (strcmp(a, "--no-singleflight") == 0) {
            cfg.enable_singleflight = false;
        } else if (strcmp(a, "--gdp-bf16") == 0) {
            cfg.gdp_state_bf16 = true;
        } else if (strcmp(a, "--loopcd") == 0) {
            cfg.loopcd_enabled = true;
        } else if (strcmp(a, "--loopcd-omega") == 0 && i + 1 < argc) {
            cfg.loopcd_omega = (float)atof(argv[++i]);
        } else if (strcmp(a, "--canary") == 0) {
            cfg.canary_check = true;
        } else if (strcmp(a, "--spec") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            spec_explicit = true;
            if (strcmp(s, "none") == 0) cfg.spec_method = DORY2_SPEC_NONE;
            else if (strcmp(s, "loop_draft") == 0) cfg.spec_method = DORY2_SPEC_LOOP_DRAFT;
            else if (strcmp(s, "ngram") == 0) cfg.spec_method = DORY2_SPEC_NGRAM;
            else if (strcmp(s, "floodgates") == 0) cfg.spec_method = DORY2_SPEC_FLOODGATES;
            else if (strcmp(s, "loopmax") == 0) cfg.spec_method = DORY2_SPEC_LOOPMAX;
            else if (strcmp(s, "solospec") == 0) cfg.spec_method = DORY2_SPEC_SOLOSPEC;
            else if (strcmp(s, "dflash") == 0) cfg.spec_method = DORY2_SPEC_DFLASH;
            else { fprintf(stderr, "Bad --spec: %s\n", s); return 1; }
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a);
            usage(argv[0]);
            return 1;
        }
    }
    if (!cfg.model_path[0]) { usage(argv[0]); return 1; }
    if (cfg.dynamic_loops && !cfg.router_path[0]) {
        fprintf(stderr, "[dory2_mac] --loops dynamic requires --router <path.d2rt>\n");
        return 1;
    }
    if (cfg.dynamic_loops && !spec_explicit && cfg.max_slots <= 1u) {
        /* Composite Turn-Level Dispatch Policy: lossless loop_draft K=4 (gamma=4) for K=4 turns,
         * direct K=1 / K=2 decode (zero draft overhead) for K=1 / K=2 turns! */
        cfg.spec_method = DORY2_SPEC_LOOP_DRAFT;
        cfg.draft_loops = 1u;
        if (!spec_tokens_explicit) cfg.num_spec_tokens = 4u;
    }

    scfg.max_batch = (cfg.max_slots > 0u) ? cfg.max_slots : 1u;
    scfg.max_connections = (cfg.max_slots * 2u > 1024u) ? (cfg.max_slots * 2u) : 1024u;
    dory2_mac_backend_t *backend = NULL;
    dory2_status_t st = dory2_mac_backend_init(&backend, &cfg);
    if (st != DORY2_OK) {
        fprintf(stderr, "[dory2_mac] init failed: %s\n", dory2_status_str(st));
        return 1;
    }
    dory2_backend_ops_t ops;
    dory2_mac_backend_ops(backend, &ops);
    st = dory2_server_init(&g_srv, &ops, backend, &scfg);
    if (st != DORY2_OK) {
        fprintf(stderr, "[dory2_mac] server init failed: %s\n", dory2_status_str(st));
        dory2_mac_backend_destroy(backend);
        return 1;
    }
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, SIG_IGN);
    st = dory2_server_run(g_srv);
    dory2_server_destroy(g_srv);
    g_srv = NULL;
    dory2_mac_backend_destroy(backend);
    return (st == DORY2_OK) ? 0 : 1;
}
