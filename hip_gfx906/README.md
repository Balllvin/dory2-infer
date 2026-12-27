# `hip_gfx906/` — Native Zero-`rocBLAS` Radeon Pro VII (`gfx906`) Inference Engine

Standalone HIP/C++20 inference engine for **NVIDIA Dory 2.0 4B** (`H_q=24, H_kv=8, head_dim=128, d=3072, d_ff=12288, 14 Prelude / 24 Core / 14 Coda, 23 GDP / 6 NoPE Attn / 23 ReLU² MLP`) targeting the **AMD Radeon Pro VII (`gfx906` / Vega 20 / GCN 5.1)**.

## Why Zero-`rocBLAS` / Zero-Tensile?

Official AMD ROCm 6.4 / 7.x removed `gfx906` Tensile kernel tables from `rocBLAS`. Every W4A8, SpTS, GDP, and NoPE FlashAttention kernel in `hip_gfx906/` compiles directly with `hipcc --offload-arch=gfx906 -fno-gpu-rdc -D__HIP_PLATFORM_AMD__ -std=c++20 -Rpass-analysis=kernel-resource-usage` and links **only `libamdhip64`** — zero `rocBLAS`, zero Tensile, zero `hipBLAS`, zero `MIOpen`, zero PyTorch/ggml/MLX runtime dependencies.

## Verified Radeon Pro VII (`gfx906`) Hardware Profile

| Property | Radeon Pro VII (`gfx906`) | NVIDIA L4 (`sm_89`) | Architecture Implication |
|---|---|---|---|
| Memory | `16 GB` ECC HBM2 (`15.0 GiB` hard cap) | `24 GB` GDDR6 | Holds weights + GDP states + 45-agent Four-Zone KV (`<= 15.0 GiB`) |
| Memory Bandwidth | **`1,024 GB/s`** (`3.41×` L4) | `300 GB/s` | Memory-bound decode runs `~3.4×` faster |
| Compute Units / Width | `60` CUs, **`wavefront64`** | `58` SMs, warp32 | 1 GDP V-head (`D_k=64`) == 1 `wavefront64` (zero `s_barrier`) |
| On-chip SRAM | `64 KB` LDS/CU (32 banks), `4 MB` L2 | `100 KB` SMEM/SM, `48 MB` L2 | Zero-padding 16 B XOR swizzle `(c ^ (r & 7)) * 16 B`, `K_slab <= 3.60 MiB < 4 MiB` L2 |
| FP32 / Packed FP16 | `13.1 TFLOPS` / **`26.2 TFLOPS`** (`v_dot2_f32_f16`) | `30.3` / `121 TFLOPS` (TC) | Packed FP16 `v_pk_fma_f16` & `__builtin_amdgcn_fdot2` |
| INT8 Dot4 | **`52.4 TOPS`** (`v_dot4_i32_i8`) | `242 TOPS` (TC) | Zero-point-folded W4A8, INT8 `QK^T` prefill, `Q8_0` & `SVD-512` via `__builtin_amdgcn_sdot4` |
| MFMA / Native BF16 / FP8 | **None** | Yes (Tensor Core) | Software RNE BF16 I/O + native FP16 / W4A8 / INT8 kernels |

## Engine Architecture (All 5 Modules)

1. **`src/w4a8_gemm_gfx906.hip` — Zero-Point-Folded `W4A8` (`g=128` `4.25 bpw` & `Q4_0` `g=32` `4.50 bpw`)**:
   - Exploits signed `__builtin_amdgcn_sdot4` directly on unsigned nibbles `[0, 15]` with SGPR `mask_0f = 0x0F0F0F0F` (`w_lo = w_u32 & mask_0f; w_hi = (w_u32 >> 4) & mask_0f`) — **zero `-8` inside the K loop**; exact group epilogue `fmaf(d_w * d_a[m], float(acc_i32[m]) - 8.0f * a_sum_i32[m], out_f32[m])`.
   - Wide-GEMV `*_breit_gfx906` (`M=1..8`): stages quantized activation block for all `M` columns once in LDS, reads planar `uint4` weights once (`__builtin_nontemporal_load` on `B=1`), unpacks once into VGPRs, loops across all `M` columns.
   - Tiled GEMM (`M>=16`): 4 wavefront64s (`256` threads, `2x2` wave grid), packed 4-bit `B` in LDS with **zero-padding 16-byte XOR swizzling `(c ^ (r & 7)) * 16 B`** (never `+16 B` padding):
     - Prefill: `BM=128, BN=128, BK=32` (`13.0 KiB` LDS)
     - Verify: `BM=64, BN=128, BK=64` (`17.0 KiB` LDS -> `3 WGs/CU = 12 waves/CU`)
2. **`src/spts_q4n32_gfx906.hip` (+ `src/relu2_sparse_down_gfx906.hip`) — Transposed `Q4_N32` SpTS & 3-Regime Dispatcher**:
   - Unrotated transposed `[K=12288, N=3072]` `Q4_N32` (`g=32` FP16 scales along `N`, `1,728 B/row`, `21.23 MB/layer`) + optional per-row INT8 (`3,076 B/row`).
   - Exact 3-regime dispatcher (`dory2_gfx906_spts_select_regime`):
     - **Regime A (`B=1..4`)**: `Sp-Union` (fused `up_proj` `ReLU²` `__ballot` + `atomicOr` 384-word `1.5 KiB` LDS mask).
     - **Transition (`M=5..31`, incl. `M=8..16`)**: Dense `W4A8`.
     - **Regime B (`M>=32`)**: K-Slab (`K_slab=2048` Q4_N32 `~3.60 MiB < 4 MiB L2`; `K_slab=1024` INT8) L2-resident register-stationary single-wave64 SpTS: 4-byte packed CSR `(t_local:5b, x_fp16:16b)`, single-wave64 WG (`BN=256 x M_slab=32`), static `y_acc[32][2]` (`64` VGPRs/lane, `~92` VGPRs total -> `8 waves/CU = 480` slots), SGPR-uniform 32-way switch dispatch straight to static `y_acc[t_local]` with FP32 flush per `K_slab`.
3. **`src/gdp_m3_gfx906.hip` — `GDP M=3` Decode + Single-Wave64 `TreeWY (N<=16)` + Bit-Exact Count-Sketch**:
   - Exact 7-instruction `wave64_sum_to_sgpr` using `__builtin_amdgcn_update_dpp(0, ...)` with **`bank_mask=0xf` on `row_shr:2`**, `row_bcast:15` (`row_mask=0xa`), `row_bcast:31` (`row_mask=0x8`), and `__builtin_amdgcn_readlane(x, 63)` with 4–8 interleaved rows (`52–56` VGPRs, `4 waves/SIMD = 16 waves/CU`, `0` spills).
   - **Single-wave64 `M=3 TreeWY (N<=16)`**: 1 single-wave64 WG per V-head (`96 WGs/layer`), zero `s_barrier`, ONLY `T` (`stride-49` FP32 padded = `9.19 KiB` at `N=16`; `stride-37` at `N=12`) + `V` (`6.00 KiB`) in LDS (`15.19 KiB -> 4 WGs/CU = 60.75 KiB <= 64 KB LDS`), `K` (`96 KiB`) L2-resident.
   - Bit-exact `m=256` Count-Sketch epilogue (`dory2_gdp_sketch_mix32_key`) matching `cuda/include/dory_l4_abi.h`.
4. **`src/flash_nope_gfx906.hip` — Four-Zone NoPE `FlashAttention-2` / `FlashDecoding` & Co-located `SVD-512 Q8_0`**:
   - Four-Zone KV (`S=32` BF16 sinks + canonical shared prefix `P` + compressed private Zone 3 `Q4_0_Rot` / `Q8_0` / `SVD-512 Q8_0` non-temporal + `W_ver=64` exact BF16 tail) inside deterministic FP32 online-softmax `(m, l, O)`.
   - XOR-swizzled LDS tiles: `Br=16, Bc=32` (narrow verify `3:1 GQA`, `3 WGs/CU`) and `Br=32, Bc=32` (32K–48K prefill, `v_dot4_i32_i8` INT8 `QK^T` + FP16 `PV`, `2 WGs/CU`).
   - 60-CU wave scheduler (`B=1 -> split_k=15` = `120` WGs `100%`; `B=8 -> 2`; `B=16/32/45 -> 1` with `B=45 -> 360 WGs = 6.0` exact waves) + deterministic fixed-order Stage-2 LSE combine (**zero atomics**).
   - Wavefront64 `Q8_0` half-wave dot product (1 half-wave = 1 KV token, 3 DPP steps + 2 `ds_swizzle_b32` butterflies, zero `__syncthreads()`).
   - Co-located 24-head `SVD-512 Q8_0` latent attention (`4 waves x 6 Q heads/wave`, `Bc=16` double-buffered `29.75 KiB <= 64 KB LDS`, `2 WGs/CU`, `v_dot4_i32_i8` `Q_lat @ c_t^T`, `split_k=15` at `B=1`).
5. **`include/dory_gfx906_abi.h`, `Makefile`, `tests/test_hip_gfx906_host.cpp`**:
   - Frozen 128-byte `Dory2AbiHeader`, 16-byte aligned `TitoTokenRecord`, cross-ABI Count-Sketch hash, exact `15.0 GiB` `H_kv=8` 45-agent VRAM calculator, and host C++20 verification suite (`make test`).

## Pinned Linux ROCm 7.2.3 Container Bring-Up

Official upstream ROCm 7.x wheels dropped `gfx906` support; run inside the pinned **ROCm 7.2.3 (`mixa3607/ML-gfx906` / TheRock nightly)** container on Linux with `/dev/kfd` + `/dev/dri` passthrough:

```bash
# Pinned ROCm 7.2.3 gfx906 toolchain container (Linux host)
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  --ipc=host --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  -e ROCM_PATH=/opt/rocm \
  -v "$PWD":/workspace -w /workspace \
  ghcr.io/mixa3607/ml-gfx906:rocm-7.2.3-therock-nightly \
  bash -lc 'make -C hip_gfx906 info && make -C hip_gfx906 test && make -C hip_gfx906 lib'
```

## Critical 250W Radeon Pro VII Hardware, Thermal & ECC Caveats

- **NEVER flash 300W MI50 UPP power tables onto a 250W Radeon Pro VII:** The Radeon Pro VII uses a blower shroud engineered for a `250 W` PPT envelope (unlike passive server-chassis `300 W` Instinct MI50). Flashing 300W UPP tables triggers junction-temp thermal throttling (`> 105 C`), VRM over-current shutdowns, and risks permanent board damage. Keep stock `250 W` PPT (or undervolt conservatively within `225–250 W`).
- **NEVER set `HSA_OVERRIDE_GFX_VERSION=9.0.8` (or `9.0.a` / `9.0.8+`):** `gfx906` (Vega 20) has **NO MFMA (`v_mfma_*`), NO native BF16, and NO native FP8**. Overriding to `9.0.8+` tricks ROCm into dispatching `gfx908` CDNA1 MFMA kernels that immediately fault with illegal-instruction GPU hangs (`HSA_STATUS_ERROR_EXCEPTION`). Always pin `HSA_OVERRIDE_GFX_VERSION=9.0.6`.
- **ECC HBM2 `15.0 GiB` Hard Cap:** With HBM2 ECC enabled (`ras_enable`), reserve `>= 1.0 GiB` below the `16.0 GiB` physical HBM2 ceiling for KFD page tables, RAS retirement pages, and driver queues. All 45-agent (`360 WGs = 6.0` exact CU waves) Four-Zone KV configurations stay strictly `<= 15.0 GiB`.

## 3-Stage Validation Gates

### Stage 1 — Host C++20 Numerical Parity & Static ISA Gate (runs on any Linux host without ROCm)

```bash
make -C hip_gfx906 test
```

Verifies `-std=c++20 -Wall -Wextra -Werror` across `dory_gfx906_abi.h` and all 5 `.hip` files, W4A8 `g=128` & `Q4_0` zero-point-fold exact parity, exhaustive 32-bank XOR-swizzle 0-conflict proof, `Q4_N32` & `INT8` K-slab SpTS vs dense FP32, 7-instruction DPP `wave64_sum_to_sgpr` & `M=3 TreeWY` `N=16` branching tree `< 1e-5`, Count-Sketch cross-ABI bit-exact hash, Four-Zone NoPE `split_k=15` fixed-order LSE combine `< 1e-6`, co-located 24-head `SVD-512 Q8_0` `< 1e-6`, and `<= 15.0 GiB` 45-agent VRAM budgets.

### Stage 2 — On-GPU `gfx906` Compiler Resource & Kernel Parity Gate

```bash
export HSA_OVERRIDE_GFX_VERSION=9.0.6
make -C hip_gfx906 lib 2>&1 | tee hip_gfx906/build/resource_usage.log
```

Inspect `-Rpass-analysis=kernel-resource-usage` output and assert:
- **0 VGPR spills (`ScratchSize == 0`)** on all 5 kernel units.
- **Occupancy targets**: `gdp_m3_decode` `52–56` VGPRs (`16 waves/CU`), `gdp_m3_treewy` `15.19 KiB` LDS (`4 WGs/CU`), `spts_kslab_wave64` `~92` VGPRs (`8 waves/CU = 480` slots), `w4a8_tiled_gemm` verify `17.0 KiB` LDS (`3 WGs/CU = 12 waves/CU`), `flash_svd512` `29.75 KiB` LDS (`2 WGs/CU`).
- Zero `-lrocblas` / Tensile symbols in `ldd hip_gfx906/build/libdory_gfx906.so`.

### Stage 3 — Sustained 250W Thermal, HBM2 Bandwidth & 45-Agent Soak Gate

- Sustained decode HBM2 throughput `>= 700 GB/s` (out of `1,024 GB/s` peak) on `w4a8_breit_gfx906` (`B=1` non-temporal) and `flash_nope_decode`.
- 45-agent (`B=45`, `360 WGs = 6.0` exact waves) end-to-end soak stays `<= 15.0 GiB` HBM2, junction temp `< 95 C` at `<= 250 W` PPT, zero uncorrectable ECC errors (`rocm-smi --showmemuse --showtemp --showpower --showrasinfo all`), and bit-exact Count-Sketch / TITO parity with `cuda/`.
