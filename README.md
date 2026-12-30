# dory2-infer

Standalone inference engines and GPU kernels for Dory 2.0 4B across Apple Silicon (`metal/`), NVIDIA CUDA (`cuda/`), and AMD Radeon Pro VII (`hip_gfx906/`). Every backend links only its native platform runtime (Metal/Accelerate, `libcudart`, or `libamdhip64`), with no MLX, ggml, llama.cpp, cuBLAS, rocBLAS, or PyTorch runtime dependency in the compiled C/C++/GPU engines.

## Model architecture

Dory 2.0 4B is a 52-layer looped hybrid model (`d_model = 3072`, `d_ff = 12288`, `vocab_size = 131072`) combining Gated Delta Product (GDP, `M = 3`, `H_v = 96`, `d_k = 64`, `d_v = 32`), NoPE grouped-query attention (`H_q = 24`, `H_kv = 8`, `head_dim = 128`), and squared-ReLU (`ReLU^2`) feed-forward blocks. Layers split into three contiguous stages:

- Prelude (`L0..12`): runs once per token to produce the frozen representation `h_13`.
- Core (`L13..37`): loops `K in {1, 2, 3, 4}` times with per-loop FiLM conditioning and per-loop or shared KV/GDP state.
- Coda (`L38..51`): runs once after the final Core loop to produce output logits.

Dynamic Looping uses Router v2 (`ContextEMADory2Router`, `< 1 MB` in FP16) over the Prelude hidden states `h_13` to pick a turn-level loop depth `K in {1, 2, 4}` before entering the Core. Long prompts (`>= 32,768` tokens) and compaction turns hard-pin to `K = 4` in O(1) time without running router matrix multiplications.

## Pretrained weights

- BF16 checkpoint: https://huggingface.co/balllvin/dory-2.0-DL-OBLITERATED
- FITQ 2.0 quantized checkpoint (`5.05 bpw`): https://huggingface.co/balllvin/dory-2.0-DL-OBLITERATED-FITQ

## Backends

### `metal/` (Apple Silicon, pure C11 + Metal 4)

The macOS backend compiles as a single C11 binary (`dory2-mac`) with runtime MSL 4.0 shaders and an OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/responses`, `/v1/models`). It supports FITQ 2.0 (`5.05 bpw`) dequantization, BF16/Q8/Q4/NVFP4 KV caches with optional FWHT-128 KV rotation, loop-depth-isolated radix KV prefix caching, single-sweep mixed-depth continuous batching (verified on Apple M5 Pro with `0.000000` max logit diff vs solo decode), Dynamic Looping routers via `D2RT v1` (EMA) and native `D2RT v3` (`version == 3`, CORN Multi-Scale with turn-metadata propagation and `-ffp-contract=off` precision), a pure-C11 `.d2sp` v1 SDL trigger probe loader and evaluator (`2.98 us/tok` on M5 Pro, `1.19e-7` PyTorch-to-C11 parity, hardware ARMv8 Castagnoli CRC32C) with post-`</think>` SDL runtime flags (`--sdl-mode hybrid_k2|hybrid_k1`, `--sdl-probe <.d2sp>`, verified on M5 Pro with `100%` code identity vs `K=4` at `1.57-1.64x` `hybrid_k2` and `2.14-2.25x` `hybrid_k1` answer speedup), lossless `loop_draft` speculative decoding, and concurrent Multi-LoRA hot-loading for up to 8 resident adapters selectable per request (`model:adapter` or `lora_adapter`).

### `cuda/` (NVIDIA SM75 / SM80 / SM89, C++20 + CUDA)

The CUDA backend builds `libdory_l4.so` for Turing (`sm_75`), Ampere (`sm_80`), and Ada (`sm_89`) GPUs without cuBLAS or cuDNN. It provides precision-strict kernels (`--use_fast_math` omitted on recurrence and reduction units) for Router v2, sparse `ReLU^2` down-projection (`Sp-Union`), `M = 3` GDP decode and Householder `TreeWY` verification, NoPE FlashAttention-2 with paged Q8/Q4 KV, FiLM/LoRA conditioning, FITQ 2.0 weight adaptation, CUDA Graph bucketing, and deterministic split-V sampling. Reference Python modules in `cuda/python/` cover:

- `dory2_torch.py`: standalone pure-PyTorch Dory 2.0 4B implementation (elastic `K in {1, 2, 3, 4}`, zero-copy prefix-descending single-sweep mixed-depth decode, dynamic `slice_cache` compaction, chunked long-context MLP, SM75-safe GQA dispatch, `per_loop` / `last_loop` NoPE KV, Order-3 GDP, compact safetensors save/load).
- `dory2_triton_gdp.py`: fused Triton 3.8.0 Order-3 GDP kernels (`M_wy = 16` IEEE FP32 blockwise WY, chunked 3-tap causal conv1d continuity, fused gated group RMSNorm, time-tiled no-grad/backward scan, and batch- & left-pad-invariant fused `triton_gqa_decode`) with exact FP32 PyTorch CPU fallbacks.
- `router_loader.py`: standalone unified router loader supporting both `D2RT v3` / PyTorch CORN Multi-Scale Router v3 (Beta calibration, 2-stratum Mondrian cascade, deterministic post-tool-error `K >= 2` safety floor) and legacy `D2RT v1` / Router v2 EMA checkpoints.
- `serve_dory2_openai.py`: standalone continuous-batching single-sweep mixed-depth OpenAI HTTP/SSE server (`--loops dynamic`, `--router`, `--lora-dir`, startup-merged or runtime LoRA adapters, physics-only VRAM context limits).
- `sdl_engine.py`: Super Dynamic Looping (SDL) mid-generation per-token/chunk dynamic looping engine with `BatchedSDLEngine`, anchor-read-only WY prefix commit, `H13RingBuffer`, upward `1 -> 4` / `2 -> 4` / `1 -> 2` backfill, lossless `K = 2 -> K = 1` and Mode C Deep-Anchor `K = 2` (`(0, 3) -> (0, 1)`) de-escalation, Mode B (`a = 4` + 3-token conv1d flush grace), `dual_track_k1`, 3-level CompCRC `AsymmetricHysteresisController`, and `ThreeLaneCDBScheduler`.
- `train_sdl_probe.py`: offline self-built dual-tap oracle labeler (Viterbi dwell smoothing), `Rank32DualTapTriggerProbe` trainer (`BCE_delta` + annealed load bias), multi-alpha CompCRC sweep, and zero-pickle Castagnoli CRC32C `.d2sp` binary probe export/loader.
- `run_sdl_live_bench.py`: end-to-end self-built SDL benchmark runner (`fixed_k4` / `fixed_k2` / `fixed_k1` / `sdl_hybrid_v1` / `sdl_full_bidir`) with `.d2sp` auto-loading, physics-only VRAM context limits, `think`/`answer` loop telemetry, and UUID needle-in-`K=1`-gap state-continuity checks.
- `dory_l4_bridge.py`, `router_v2_ref.py`, and `eagle3_packloop.py`: ctypes bridge, Router v2 reference, and `PackLoop` / `DirectEAGLE31Drafter` / `M3TreeWYVerifier`.

### `hip_gfx906/` (AMD Radeon Pro VII `gfx906`, 16 GB HBM2)

Official ROCm 6.4+ drops `gfx906` from `rocBLAS` and Tensile. The `hip_gfx906/` backend compiles directly with `hipcc --offload-arch=gfx906` against `libamdhip64` only, implementing zero-point-folded W4A8 GEMV/GEMM (`v_dot4_i32_i8`), transposed `Q4_N32` sparse-token `ReLU^2` down-projection, wavefront64 `M = 3` GDP + `TreeWY`, and Four-Zone NoPE FlashAttention-2 with `SVD-512 Q8_0` latent KV compression sized to stay within the 15.0 GiB ECC HBM2 budget. See [hip_gfx906/README.md](hip_gfx906/README.md) for ROCm container bring-up and hardware limits.

## Verified benchmarks

### Apple M5 Pro throughput (FITQ 2.0 `5.05 bpw` + Dynamic Looping, `tau = (2.450, 2.451)`)

| Concurrency | Aggregate throughput | Notes |
|---|---|---|
| `C = 1` | `20.7 tok/s` | Single stream |
| `C = 8` | `69.2 tok/s` | |
| `C = 16` | `124.3 tok/s` | |
| `C = 24` | `180.4 tok/s` | `8.7 tok/s/stream` |
| `C = 32` | `148.9 tok/s` | |

### Dynamic Looping 3-way shootout (`188` clean traces)

| Slice | Fixed `K = 1` | Dynamic Looping | Fixed `K = 4` |
|---|---|---|---|
| Slice 3 (Coding / Reasoning) | `87.5%` | `93.8%` | `93.8%` |
| Slice 4 (JSON / Tool) | `85.7%` | `100.0%` | `100.0%` |

Router v2 achieved `6/6` (`100%`) recall on prompts that require `K = 4`, with `0/49` regressions against fixed `K = 4` (`LTT 90%` upper bound `4.6% <= 5.0%`).

### CUDA `sm_75` live Router v2 kernel

- Weight footprint: `813.4 KB` (FP16)
- Numerical parity vs FP32 reference: `max_s_err = 5.66e-5`
- Latency: `176.1 us` (`P = 64`), `508.4 us` (`P = 1024`)

### CUDA `sm_89` (NVIDIA L4) Triton GDP + SDL Dynamic Looping

- Aggregate throughput at `B = 32`: `629 / 436 / 260 tok/s` (`1.69x` speedup)
- Batch / shrink parity: `0.000000`
- SDL L0–L4 parity suite: `36/36` on NVIDIA L4 CUDA (`cuda/tests/test_sdl_engine.py`); `35/35` CPU cases passing across `test_dory2_triton_gdp.py` + `test_sdl_engine.py`

## Build and run

### Apple Silicon (`metal/`)

```bash
cd metal
make -j8
make test-cpu && make test-router-parity && make test-server-unit && make check-deps && make asan
```

Run the OpenAI-compatible HTTP/SSE server against a local FITQ 2.0 checkpoint:

```bash
cd metal
./build/dory2-mac \
  --model ./models/dory-2.0-DL-OBLITERATED-FITQ \
  --shaders ./shaders \
  --host 127.0.0.1 \
  --port 18220 \
  --loops 4 \
  --max-ctx 0
```

Or use the launcher script (defaults to `${DORY2_MODEL_DIR:-./models/dory-2.0-DL-OBLITERATED-FITQ}`):

```bash
DORY2_MODEL_DIR=/path/to/dory-2.0-DL-OBLITERATED-FITQ ./metal/scripts/serve-dory2-mac.sh
```

To export a PyTorch Router v2 checkpoint to `.d2rt` for the Metal runtime:

```bash
python3 metal/scripts/export_router_v2_d2rt.py --input router_v2.pt --output router.d2rt --dtype fp16
```

### NVIDIA CUDA (`cuda/`)

```bash
cd cuda
make CUDA_ARCH=auto all          # or CUDA_ARCH=sm_89, sm_80, sm_75, fatbin
./tests/verify_sm89_build.sh     # clean SM89 ptxas zero-spill audit + host tests + ctypes check
pytest -q tests/test_router_loader.py tests/test_mixed_depth_single_sweep.py tests/test_dory2_triton_gdp.py tests/test_sdl_engine.py tests/test_sdl_batched.py tests/test_sdl_live_pipeline.py
```

Run the continuous-batching GPU OpenAI server with unified Router v2/v3:

```bash
python3 cuda/python/serve_dory2_openai.py \
  --model-dir ./models/dory2-4b \
  --router ./router.d2rt \
  --loops dynamic \
  --host 127.0.0.1 \
  --port 8205 \
  --max-batch 8
```

### AMD Radeon Pro VII (`hip_gfx906/`)

```bash
cd hip_gfx906
make test                        # C++20 host numerical parity tests (no ROCm required)
HSA_OVERRIDE_GFX_VERSION=9.0.6 make lib
```

## License

MIT. See [LICENSE](LICENSE).
