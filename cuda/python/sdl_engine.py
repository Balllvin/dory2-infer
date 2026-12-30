#!/usr/bin/env python3
"""Super Dynamic Looping (SDL) Inference Engine for Dory 2.0 4B.

100% clean inference-only implementation (MIT-clean) built directly on top of
`cuda/python/dory2_torch.py` and `cuda/python/dory2_triton_gdp.py`.

Architecture (52 physical layers: 14 Prelude [0..13] / 24 Core [14..37] / 14 Coda [38..51]):
  A. Anchor-Read-Only Chunkwise WY + Rank-3(j+1) Prefix Commit (`AnchorReadOnlyWYCommit`,
     `TreeWYBuffer`): Order-3 Householder Gated DeltaProduct (`n_h=3, M_wy=16, L_sub=48`)
     in strict IEEE FP32 (and optional FP64 for verification), chunk-local `cumsum(log_g)`,
     strict lower-triangular mask applied strictly BEFORE `exp()`, `S_anchor` kept strictly
     READ-ONLY during verification, and exact forward-only rank-`3(j+1)` prefix commit
     (ZERO Sherman-Morrison backward inversion!).
  B. Per-Request `SDLRequestState` & Static Pre-Allocated Ring/Anchor Pools:
     `H13RingBuffer` (`W_max=256`, `6 KiB/tok` FP16/BF16 unconditioned Prelude exits —
     Prelude is NEVER recomputed), 56 per-loop GDP slots + 11 shadow `S_k4^(1)` slots +
     6 Coda anchor snapshots + 3-tap `conv_state` halos + 15 Attention KV slots, plus
     exact 4-Pass Core + Parallel Coda (No LM Head) upward backfill (`1->4`, `2->4`, `1->2`).
  C. Pluggable Downward De-Escalation (`deesc_mode="mode_b" | "dual_track_k1" | "mode_c_k2" | "mode_c_k2_native"`):
     - `mode_c_k2`: Deep-Anchor `K=2` (`(0, 3) -> (0, 1)` transfer — copying `K=4` Pass 0 &
       Pass 3 Core GDP + conv + KV anchors into `K=2` Pass 0 & Pass 1 slots while preserving
       exact Pass-0 & Pass-1 `K=4` anchors for lossless `2->4` re-escalation).
     - `mode_c_k2_native`: Optional native `(0, 1)` `K=2` floor de-escalation.
     - `mode_b`: Deep-Anchor Hybrid `L1[KV_a, S_a]` (default `anchor_slot=3` / `a=4`),
       CoW-seed Core `S_1 <- S_a`, Attention KV read alias to deep slot `a`, mandatory
       3-token `conv1d` flush grace window after `</think>`, and zero-FLOP entropy/margin
       1-token `K=4` fallback guard.
     - `dual_track_k1`: Lightweight 17-slot `K=1` track (`11 Core + 6 Coda`) updated via an
       exact 1-pass `K=1` Chunkwise WY sync over staged `h_13` on `K=4 -> K=1`.
  D. Sub-0.2 ms Hybrid Trigger Stack + Verification Gates:
     `StructuralFSM`, `Rank32DualTapTriggerProbe` (`~205K` params strictly FP32),
     `AsymmetricHysteresisController` + Periodic Deep-KV Maintenance Flush (`W_max=192`,
     `tail_keep=32`), `FourGateSBOKVerifier`, and `JuDiStrictMaskSVB`.
  E. Three-Lane Piggybacked Continuous Depth Batching Scheduler (`ThreeLaneCDBScheduler`):
     Partitions requests across `Q_fast` (`K=1` / `mode_b`), tick-staggered `Q_deep`
     (`K in {2, 4}`, 1 Core stage/tick), and peeled `Q_backfill` sliced in `M_wy=16` quanta
     bounded by hardware `B_bf_cap` and affine tick-slack (`1.00x` Core weight amplification),
     plus optional coalesced `W=16 x C_bf=4` wave mode for A/B benchmarking.
"""

from __future__ import annotations

import contextlib
import copy
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import dory2_torch as d2t
    import dory2_triton_gdp as tgdp
except ImportError:
    from . import dory2_torch as d2t
    from . import dory2_triton_gdp as tgdp

# =============================================================================
# Canonical Dory 2.0 Constants & Strict IEEE FP32 Guard
# =============================================================================

SDL_M_WY: int = 16
SDL_M_HH: int = 3
SDL_L_SUB: int = SDL_M_WY * SDL_M_HH  # 48 sub-steps per inner WY tile
SDL_CONV_KERNEL: int = 4
SDL_CONV_TAPS: int = SDL_CONV_KERNEL - 1  # 3-tap causal conv1d halo
SDL_SOFTPLUS_THRESHOLD: float = 20.0
SDL_L2NORM_EPS: float = 1e-6
SDL_A_LOG_MAX: float = 20.0
SDL_LOG_G_MIN: float = -1e4

# Exact 52-layer Dory 2.0 4B layer map (14 Prelude / 24 Core / 14 Coda):
# 23 GDP (6 / 11 / 6) + 6 NoPE Attention (2 / 3 / 1) + 23 ReLU^2 MLP (6 / 10 / 7).
DORY2_52L_LAYER_TYPES: tuple[str, ...] = (
    # Prelude [0..13]: 6 GDP [0,2,4,7,9,11], 2 NoPE [5,12], 6 MLP
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    # Core [14..37]: 11 GDP [14,16,18,21,23,25,28,30,32,35,37], 3 NoPE [19,26,33], 10 MLP
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp",
    "linear_attention", "mlp", "linear_attention",
    # Coda [38..51]: 6 GDP [39,41,44,46,48,50], 1 NoPE [42], 7 MLP
    "mlp", "linear_attention", "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
    "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
)

HARDWARE_BF_CAPS: dict[str, int] = {
    "m5_pro": 32,
    "l4": 64,
    "a100": 128,
    "h100": 128,
    "h200": 128,
    "b200": 128,
    "gfx906": 16,
    "t4": 32,
    "t2000": 16,
}


@contextlib.contextmanager
def ieee_fp32_guard() -> Iterator[None]:
    """Enforce strict IEEE FP32 matrix math (disables CUDA/cuDNN TF32 inside scope)."""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def build_mini_dory2_52l_config(
    *,
    vocab_size: int = 128,
    hidden_size: int = 32,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 8,
    intermediate_size: int = 64,
    linear_num_value_heads: int = 4,
    linear_value_head_dim: int = 8,
    linear_num_key_heads: int = 2,
    linear_key_head_dim: int = 16,
    loop_conditioning_hidden_size: int = 16,
    loop_adapter_rank: int = 8,
    dtype: str = "float32",
) -> dict[str, Any]:
    """Build a scaled-width 52-layer (14-24-14) Dory 2.0 config with canonical layer map."""
    assert len(DORY2_52L_LAYER_TYPES) == 52
    return {
        "model_type": "dory2",
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "num_hidden_layers": 52,
        "num_attention_heads": int(num_attention_heads),
        "num_key_value_heads": int(num_key_value_heads),
        "head_dim": int(head_dim),
        "intermediate_size": int(intermediate_size),
        "hidden_act": "relu2",
        "linear_num_value_heads": int(linear_num_value_heads),
        "linear_value_head_dim": int(linear_value_head_dim),
        "linear_num_key_heads": int(linear_num_key_heads),
        "linear_key_head_dim": int(linear_key_head_dim),
        "linear_conv_kernel_dim": SDL_CONV_KERNEL,
        "linear_num_householder": SDL_M_HH,
        "dtype": dtype,
        "n_input_layers": 14,
        "n_recurrent_layers": 24,
        "n_output_layers": 14,
        "n_recurrent_loops": 4,
        "loop_conditioning_hidden_size": int(loop_conditioning_hidden_size),
        "loop_conditioning_max_loops": 4,
        "loop_adapter_rank": int(loop_adapter_rank),
        "loop_input_mixing": True,
        "gdp_chunk_tokens": SDL_M_WY,
        "layer_types": list(DORY2_52L_LAYER_TYPES),
    }


def _clone_gdp_slot(slot: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if "ssm" in slot:
        out["ssm"] = slot["ssm"].detach().to(torch.float32).clone()
    if "conv" in slot:
        out["conv"] = slot["conv"].detach().clone()
    return out


def _clone_attn_slot(slot: Mapping[str, torch.Tensor], max_len: int | None = None) -> dict[str, torch.Tensor]:
    if "k" not in slot or "v" not in slot:
        return {}
    if max_len is None:
        return {"k": slot["k"].detach().clone(), "v": slot["v"].detach().clone()}
    if max_len <= 0:
        return {}
    return {
        "k": slot["k"][:, :, :max_len, :].detach().clone(),
        "v": slot["v"][:, :, :max_len, :].detach().clone(),
    }


def _solve_unit_tril_blocked(
    A: torch.Tensor,
    *,
    block_size: int = SDL_M_WY,
) -> torch.Tensor:
    """Exact forward-only blockwise inversion of `(I + A)` with `block_size=16` tiles.

    Supports both `torch.float32` (strict IEEE FP32) and `torch.float64` (reference).
    `A` must be strictly lower-triangular of shape `[..., C, C]`.
    """
    c = A.shape[-1]
    dev = A.device
    dt = A.dtype
    n_blk = (c + block_size - 1) // block_size
    T_blocks: list[list[torch.Tensor | None]] = [[None] * n_blk for _ in range(n_blk)]

    for r in range(n_blk):
        r0 = r * block_size
        r1 = min(c, r0 + block_size)
        sz = r1 - r0
        A_rr = A[..., r0:r1, r0:r1]
        T_rr = -A_rr.clone()
        for i in range(2, sz):
            row_a = -A_rr[..., i, :i]
            upd = row_a + torch.matmul(row_a.unsqueeze(-2), T_rr[..., :i, :i]).squeeze(-2)
            T_rr[..., i, :i] = upd
        T_rr = T_rr + torch.eye(sz, dtype=dt, device=dev)
        T_blocks[r][r] = T_rr

    for r in range(1, n_blk):
        r0 = r * block_size
        r1 = min(c, r0 + block_size)
        T_rr = T_blocks[r][r]
        assert T_rr is not None
        for col in range(r - 1, -1, -1):
            c0 = col * block_size
            c1 = min(c, c0 + block_size)
            acc = torch.zeros((*A.shape[:-2], r1 - r0, c1 - c0), dtype=dt, device=dev)
            for mid in range(col, r):
                m0 = mid * block_size
                m1 = min(c, m0 + block_size)
                T_mc = T_blocks[mid][col]
                assert T_mc is not None
                acc = acc + torch.matmul(A[..., r0:r1, m0:m1], T_mc)
            T_blocks[r][col] = -torch.matmul(T_rr, acc)

    T_full = torch.zeros_like(A)
    for r in range(n_blk):
        r0 = r * block_size
        r1 = min(c, r0 + block_size)
        for col in range(r + 1):
            c0 = col * block_size
            c1 = min(c, c0 + block_size)
            blk = T_blocks[r][col]
            assert blk is not None
            T_full[..., r0:r1, c0:c1] = blk
    return T_full


# =============================================================================
# Section A: Anchor-Read-Only Chunkwise WY + Rank-3(j+1) Prefix Commit
# =============================================================================

@dataclass
class TreeWYBuffer:
    """Compact forward-only TreeWY verification buffer `(Z, K, G, beta)` + read-only `S_anchor`.

    Enables exact forward materialization of `S_{j+1}` and 3-tap `conv_state` at ANY accepted
    prefix offset `j in {-1, 0, ..., seq_len - 1}` in a single forward rank-`3(j+1)` GEMM
    per chunk (zero 2D intermediate snapshots, zero Sherman-Morrison backward inversion).
    """

    S_anchor: torch.Tensor          # [B, HV, V, K] strictly READ-ONLY
    Z: torch.Tensor                 # [B, HV, nc, c_sub, V] forward pseudo-values (Delta)
    K: torch.Tensor                 # [B, HV, nc, c_sub, K] L2-normalized keys
    G: torch.Tensor                 # [B, HV, nc, c_sub] chunk-local cumulative log-decay (<= 0)
    beta: torch.Tensor              # [B, HV, nc, c_sub] Householder step weights in (0, 1)
    conv_in: torch.Tensor | None    # [B, conv_dim, conv_taps + T] raw pre-conv stream
    seq_len: int
    lg: torch.Tensor | None = None  # [B, HV, nc, c_sub] per-substep log-decay (<= 0) for zero-cancellation sums
    chunk_tokens: int = SDL_M_WY
    m_hh: int = SDL_M_HH
    conv_taps: int = SDL_CONV_TAPS
    precision: str = "fp32"

    def memory_bytes(self) -> int:
        """Exact byte footprint of the compact `(Z, K, G, beta)` buffer (excluding read-only anchor)."""
        total = 0
        for t in (self.Z, self.K, self.G, self.beta):
            total += t.numel() * t.element_size()
        if self.conv_in is not None:
            total += self.conv_in.numel() * self.conv_in.element_size()
        return total


class AnchorReadOnlyWYCommit:
    """Exact Order-3 Householder GDP (`n_h=3, M_wy=16, L_sub=48`) Anchor-Read-Only WY solver.

    Invariants enforced unconditionally:
      1. `S_anchor` is NEVER mutated in-place during verification or prefix commit.
      2. Strict IEEE FP32 (`allow_tf32=False`) by default (`precision="fp64"` supported for
         machine-precision L0/L1 audits).
      3. Chunk-local `cumsum(log_g)` reset at every chunk boundary.
      4. Strict lower-triangular mask applied strictly BEFORE `exp()` (zero NaN/Inf overflow).
      5. Prefix commit at any `j in {-1, 0, ..., T-1}` uses strictly forward rank-`3(j+1)`
         GEMM updates — ZERO Sherman-Morrison backward inversion!
    """

    def __init__(
        self,
        *,
        m_wy: int = SDL_M_WY,
        m_hh: int = SDL_M_HH,
        conv_k: int = SDL_CONV_KERNEL,
        precision: str = "fp32",
        use_triton: bool = True,
    ) -> None:
        if precision not in ("fp32", "fp64"):
            raise ValueError(f"AnchorReadOnlyWYCommit precision must be 'fp32' or 'fp64', got {precision!r}")
        self.m_wy = max(1, int(m_wy))
        self.m_hh = int(m_hh)
        self.conv_k = int(conv_k)
        self.conv_taps = self.conv_k - 1
        self.precision = precision
        self.use_triton = bool(use_triton)

    @property
    def work_dtype(self) -> torch.dtype:
        return torch.float64 if self.precision == "fp64" else torch.float32

    @torch.no_grad()
    def apply_causal_conv1d_silu(
        self,
        mixed: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_halo: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply exact 4-tap depthwise causal conv1d + SiLU without mutating `conv_halo`.

        Args:
            mixed: `[B, T, conv_dim]` or `[B, conv_dim, T]` (detected via `conv_weight.shape[0]`).
            conv_weight: `[conv_dim, 1, conv_k]` or `[conv_dim, conv_k]`.
            conv_halo: optional `[B, conv_dim, conv_taps]` pre-chunk 3-tap halo (read-only).

        Returns:
            conv_out: `[B, T, conv_dim]` in `work_dtype`.
            conv_in: `[B, conv_dim, conv_taps + T]` raw pre-conv stream for exact prefix rollback.
        """
        c_dim = conv_weight.shape[0]
        if mixed.dim() != 3:
            raise ValueError(f"Expected 3D mixed tensor, got shape {tuple(mixed.shape)}")
        if mixed.shape[1] == c_dim and mixed.shape[2] != c_dim:
            mixed_ct = mixed
        elif mixed.shape[2] == c_dim:
            mixed_ct = mixed.transpose(1, 2)
        else:
            mixed_ct = mixed.transpose(1, 2)
        mixed_ct = mixed_ct.contiguous()

        c_len = self.conv_taps
        if conv_halo is not None:
            halo_c = conv_halo.to(dtype=mixed_ct.dtype, device=mixed_ct.device)
            conv_in = torch.cat([halo_c, mixed_ct], dim=-1).contiguous()
        else:
            conv_in = F.pad(mixed_ct, (c_len, 0)).contiguous()

        if (
            self.precision == "fp32"
            and self.use_triton
            and tgdp._can_use_triton(mixed_ct)
            and self.conv_k == 4
        ):
            w_2d = conv_weight.squeeze(1) if conv_weight.dim() == 3 else conv_weight
            conv_out, _ = tgdp.triton_causal_conv1d_silu(
                mixed_ct.transpose(1, 2).contiguous(),
                w_2d,
                conv_state=conv_halo,
            )
            return conv_out.to(torch.float32), conv_in

        w_3d = conv_weight.unsqueeze(1) if conv_weight.dim() == 2 else conv_weight
        dt = self.work_dtype
        y = F.conv1d(conv_in.to(dt), w_3d.to(dt), bias=None, groups=c_dim)
        conv_out = F.silu(y).transpose(1, 2).contiguous()
        return conv_out, conv_in

    @torch.no_grad()
    def verify_chunk(
        self,
        *,
        b_raw: torch.Tensor,
        a_raw: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        S_anchor: torch.Tensor,
        hv: int,
        v_dim: int,
        hk: int,
        k_dim: int,
        conv_out: torch.Tensor | None = None,
        mixed: torch.Tensor | None = None,
        conv_weight: torch.Tensor | None = None,
        conv_halo: torch.Tensor | None = None,
        conv_in: torch.Tensor | None = None,
        qk_scale: float | None = None,
    ) -> tuple[torch.Tensor, TreeWYBuffer]:
        """Run exact Anchor-Read-Only chunkwise WY forward pass and populate `TreeWYBuffer`.

        `S_anchor` is kept strictly READ-ONLY. Supports arbitrary sequence lengths (e.g., prime
        `T=73`, `T=131`, or short speculative windows `T=16`).
        """
        if conv_out is None:
            if mixed is None or conv_weight is None:
                raise ValueError("Must pass either `conv_out` or (`mixed`, `conv_weight`).")
            conv_out, conv_in = self.apply_causal_conv1d_silu(mixed, conv_weight, conv_halo=conv_halo)

        b, t, _ = conv_out.shape
        dev = conv_out.device
        dt = self.work_dtype
        ct = self.m_wy
        m_hh = self.m_hh
        c_sub = ct * m_hh
        val_total = hv * v_dim
        key_total = hk * k_dim
        g_per_k = hv // hk
        scale = (k_dim ** -0.5) if qk_scale is None else float(qk_scale)
        nc = (t + ct - 1) // ct

        # Fast path: reuse verified Triton IEEE FP32 WY kernels on CUDA when eligible.
        can_triton = (
            self.precision == "fp32"
            and self.use_triton
            and tgdp._can_use_triton(conv_out)
            and ct <= SDL_M_WY
            and c_sub <= 64
            and m_hh in (1, 2, 3, 4)
            and (c_sub % 16 == 0 or ct == SDL_M_WY)
        )
        if can_triton:
            with ieee_fp32_guard():
                n_blocks = (c_sub + 15) // 16
                bv = tgdp._next_pow2(v_dim, 16)
                bk = tgdp._next_pow2(k_dim, 16)

                conv_c = conv_out.float().contiguous()
                b_c = b_raw.float().contiguous()
                a_c = a_raw.float().contiguous()
                alog_c = A_log.float().contiguous()
                dtb_c = dt_bias.float().contiguous()
                s0_c = S_anchor.float().contiguous()  # read-only

                g_cum = torch.empty((b, hv, nc, ct), dtype=torch.float64, device=dev)
                g_end = torch.empty((b, hv, nc), dtype=torch.float32, device=dev)
                U = torch.empty((b, hv, nc, c_sub, v_dim), dtype=torch.float32, device=dev)
                W = torch.empty((b, hv, nc, c_sub, k_dim), dtype=torch.float32, device=dev)
                K_dec = torch.empty((b, hv, nc, c_sub, k_dim), dtype=torch.float32, device=dev)
                K_norm = torch.empty((b, hv, nc, c_sub, k_dim), dtype=torch.float32, device=dev)

                tgdp._triton_gdp_wy_solve_kernel[(b * hv, nc)](
                    conv_c, b_c, a_c, alog_c, dtb_c,
                    g_cum, g_end, U, W, K_dec, K_norm,
                    t, nc,
                    conv_c.stride(0), conv_c.stride(1),
                    b_c.stride(0), b_c.stride(1),
                    a_c.stride(0), a_c.stride(1),
                    g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
                    g_end.stride(0), g_end.stride(1),
                    U.stride(0), U.stride(1), U.stride(2), U.stride(3),
                    W.stride(0), W.stride(1), W.stride(2), W.stride(3),
                    HV=hv, HK=hk, V_DIM=v_dim, K_DIM=k_dim, M_HH=m_hh,
                    CHUNK_TOKENS=ct, N_BLOCKS=n_blocks, BV=bv, BK=bk,
                )

                S_hist = torch.empty((b, hv, nc, v_dim, k_dim), dtype=torch.float32, device=dev)
                Delta = torch.empty_like(U)
                S_final_unused = torch.empty_like(s0_c)

                tgdp._triton_gdp_inter_chunk_scan_fwd_kernel[(b, hv)](
                    U, W, K_dec, g_end, s0_c, S_hist, Delta, S_final_unused,
                    nc,
                    U.stride(0), U.stride(1), U.stride(2), U.stride(3),
                    W.stride(0), W.stride(1), W.stride(2), W.stride(3),
                    g_end.stride(0), g_end.stride(1),
                    s0_c.stride(0), s0_c.stride(1), s0_c.stride(2),
                    S_hist.stride(0), S_hist.stride(1), S_hist.stride(2), S_hist.stride(3),
                    V_DIM=v_dim, K_DIM=k_dim, C_SUB=c_sub, N_TILES=n_blocks, BV=bv, BK=bk,
                )

                O = torch.empty((b, t, hv, v_dim), dtype=torch.float32, device=dev)
                tgdp._triton_gdp_intra_chunk_out_kernel[(b * hv, nc)](
                    conv_c, K_norm, g_cum, S_hist, Delta, O,
                    t, scale,
                    conv_c.stride(0), conv_c.stride(1),
                    K_norm.stride(0), K_norm.stride(1), K_norm.stride(2), K_norm.stride(3),
                    g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
                    S_hist.stride(0), S_hist.stride(1), S_hist.stride(2), S_hist.stride(3),
                    Delta.stride(0), Delta.stride(1), Delta.stride(2), Delta.stride(3),
                    O.stride(0), O.stride(1), O.stride(2),
                    HV=hv, HK=hk, V_DIM=v_dim, K_DIM=k_dim, M_HH=m_hh,
                    CHUNK_TOKENS=ct, N_TILES=n_blocks, BV=bv, BK=bk,
                )

                # Expand per-token FP64 g_cum -> per-substep G [B, HV, nc, c_sub]
                # Reconstruct exact per-substep lg (<= 0) for cancellation-free prefix commit
                G_sub = g_cum.repeat_interleave(m_hh, dim=-1)
                ax_t = a_c + dtb_c
                sp_t = torch.where(
                    ax_t <= SDL_SOFTPLUS_THRESHOLD,
                    torch.log1p(torch.exp(ax_t.clamp(max=SDL_SOFTPLUS_THRESHOLD))),
                    ax_t,
                )
                lg_tok = (
                    (-torch.exp(alog_c.clamp(max=SDL_A_LOG_MAX))) * sp_t
                ).clamp(min=SDL_LOG_G_MIN).transpose(1, 2)  # [B, HV, T]
                t_pad = nc * ct
                pad = t_pad - t
                if m_hh > 1:
                    lg_full = torch.cat(
                        [lg_tok.unsqueeze(-1), torch.zeros((b, hv, t, m_hh - 1), dtype=torch.float32, device=dev)],
                        dim=-1,
                    )
                else:
                    lg_full = lg_tok.unsqueeze(-1)
                beta_all = torch.sigmoid(b_c.view(b, t, m_hh, hv)).permute(0, 3, 1, 2)
                if pad > 0:
                    beta_all = F.pad(beta_all, (0, 0, 0, pad))
                    lg_full = F.pad(lg_full, (0, 0, 0, pad))
                beta_sub = beta_all.reshape(b, hv, nc, c_sub)
                lg_sub = lg_full.reshape(b, hv, nc, c_sub).to(torch.float64)

                buf = TreeWYBuffer(
                    S_anchor=S_anchor,  # kept strictly READ-ONLY
                    Z=Delta,
                    K=K_norm,
                    G=G_sub,
                    beta=beta_sub,
                    conv_in=conv_in,
                    seq_len=t,
                    lg=lg_sub,
                    chunk_tokens=ct,
                    m_hh=m_hh,
                    conv_taps=self.conv_taps,
                    precision="fp32",
                )
                return O.reshape(b, t, val_total), buf

        # Exact PyTorch IEEE FP32 / FP64 chunkwise WY path (CPU, FP64 audit, or non-16 tiles)
        with ieee_fp32_guard():
            cf = conv_out.to(dt)
            bf = b_raw.to(dt)
            af = a_raw.to(dt)
            v_off_end = m_hh * val_total
            k_off_end = v_off_end + m_hh * key_total

            v_all = cf[:, :, :v_off_end].view(b, t, m_hh, hv, v_dim).permute(0, 3, 1, 2, 4)
            k_all = cf[:, :, v_off_end:k_off_end].view(b, t, m_hh, hk, k_dim)
            k_all = k_all / torch.sqrt((k_all * k_all).sum(dim=-1, keepdim=True) + SDL_L2NORM_EPS)
            k_all = k_all.repeat_interleave(g_per_k, dim=3).permute(0, 3, 1, 2, 4)

            q_all = cf[:, :, k_off_end:].view(b, t, hk, k_dim)
            q_all = q_all / torch.sqrt((q_all * q_all).sum(dim=-1, keepdim=True) + SDL_L2NORM_EPS) * scale
            q_all = q_all.repeat_interleave(g_per_k, dim=2).permute(0, 2, 1, 3)

            beta_all = torch.sigmoid(bf.view(b, t, m_hh, hv)).permute(0, 3, 1, 2)

            ax = af + dt_bias.to(dt)
            sp = torch.where(
                ax <= SDL_SOFTPLUS_THRESHOLD,
                torch.log1p(torch.exp(ax.clamp(max=SDL_SOFTPLUS_THRESHOLD))),
                ax,
            )
            log_g_tok = (
                (-torch.exp(A_log.to(dt).clamp(max=SDL_A_LOG_MAX))) * sp
            ).clamp(min=SDL_LOG_G_MIN).transpose(1, 2)  # [B, HV, T]

            if m_hh > 1:
                log_g = torch.cat(
                    [log_g_tok.unsqueeze(-1), torch.zeros((b, hv, t, m_hh - 1), dtype=dt, device=dev)],
                    dim=-1,
                )
            else:
                log_g = log_g_tok.unsqueeze(-1)

            t_pad = nc * ct
            pad = t_pad - t
            if pad > 0:
                v_all = F.pad(v_all, (0, 0, 0, 0, 0, pad))
                k_all = F.pad(k_all, (0, 0, 0, 0, 0, pad))
                q_all = F.pad(q_all, (0, 0, 0, pad))
                beta_all = F.pad(beta_all, (0, 0, 0, pad))
                log_g = F.pad(log_g, (0, 0, 0, pad))

            V = v_all.reshape(b, hv, nc, c_sub, v_dim)
            K = k_all.reshape(b, hv, nc, c_sub, k_dim)
            Q = q_all.reshape(b, hv, nc, ct, k_dim)
            beta = beta_all.reshape(b, hv, nc, c_sub)
            lg = log_g.reshape(b, hv, nc, c_sub)

            # Chunk-local cumulative log-decay G <= 0 (FP64 accumulation for zero drift)
            lg64 = lg.to(torch.float64)
            G64 = lg64.cumsum(dim=-1)
            G = G64.to(dt)

            zero_s = torch.zeros((), dtype=dt, device=dev)
            strict_lower = torch.tril(torch.ones((c_sub, c_sub), dtype=torch.bool, device=dev), diagonal=-1)
            # Cancellation-free pairwise decay: diff_A[m, r] = sum_{u=r+1}^{m} lg[u] (all terms <= 0,
            # zero subtraction of large cumulative G values!) + strict lower mask strictly BEFORE exp().
            # Build exact [c_sub, c_sub] strictly-lower indicator via cumulative sum of non-positive lg:
            idx_sub = torch.arange(c_sub, device=dev)
            # For each pair (m, r) with m > r, sum lg[u] for r < u <= m using 3D mask? Even faster:
            # token-level sum is only [ct, ct] (16x16)! Use exact addition-only matmul:
            # W_pair[m, r, u] = 1 iff r < u <= m -> contract along u over [c_sub] (c_sub=48)!
            pair_mask = (
                (idx_sub[None, :, None] < idx_sub[None, None, :])
                & (idx_sub[None, None, :] <= idx_sub[:, None, None])
            ).to(torch.float64)  # [c_sub, c_sub, c_sub] (m, r, u)
            diff_A64 = torch.einsum("...u,mru->...mr", lg64, pair_mask)
            diff_A = torch.where(strict_lower, diff_A64.to(dt), zero_s)
            decay_A = torch.where(strict_lower, torch.exp(diff_A), zero_s)
            A = beta.unsqueeze(-1) * decay_A * torch.matmul(K, K.transpose(-1, -2))

            T_inv = _solve_unit_tril_blocked(A, block_size=SDL_M_WY)
            exp_G = torch.exp(G)
            U = torch.matmul(T_inv, beta.unsqueeze(-1) * V)
            W = torch.matmul(T_inv, (beta * exp_G).unsqueeze(-1) * K)

            # Cancellation-free suffix sum to chunk end: suffix_end[r] = sum_{u=r+1}^{c_sub-1} lg[u] <= 0
            G_end64 = G64[..., -1]
            g_end = torch.exp(G_end64.to(dt))
            lg_shift = torch.cat([lg64[..., 1:], torch.zeros_like(lg64[..., :1])], dim=-1)
            suffix_end64 = torch.flip(torch.cumsum(torch.flip(lg_shift, dims=(-1,)), dim=-1), dims=(-1,))
            K_dec = K * torch.exp(suffix_end64.to(dt)).unsqueeze(-1)

            # Forward inter-chunk scan keeping S_anchor strictly READ-ONLY
            S_hist_list: list[torch.Tensor] = []
            Delta_list: list[torch.Tensor] = []
            S_cur = S_anchor.to(dt).clone()
            for idx in range(nc):
                S_hist_list.append(S_cur)
                d_c = U[:, :, idx] - torch.matmul(W[:, :, idx], S_cur.transpose(-1, -2))
                Delta_list.append(d_c)
                S_cur = g_end[:, :, idx].unsqueeze(-1).unsqueeze(-1) * S_cur + torch.matmul(
                    d_c.transpose(-1, -2), K_dec[:, :, idx]
                )
            S_hist = torch.stack(S_hist_list, dim=2)
            Delta = torch.stack(Delta_list, dim=2)

            end_idx = torch.arange(ct, device=dev) * m_hh + (m_hh - 1)
            G_tok64 = G64.index_select(-1, end_idx)
            Q_dec = Q * torch.exp(G_tok64.to(dt)).unsqueeze(-1)
            o_inter = torch.matmul(Q_dec, S_hist.transpose(-1, -2))

            attn_mask = idx_sub.unsqueeze(0) <= end_idx.unsqueeze(1)
            diff_M64 = diff_A64.index_select(-2, end_idx)
            diff_M = torch.where(attn_mask, diff_M64.to(dt), zero_s)
            decay_M = torch.where(attn_mask, torch.exp(diff_M), zero_s)
            M_attn = decay_M * torch.matmul(Q, K.transpose(-1, -2))
            o_intra = torch.matmul(M_attn, Delta)

            o = (o_inter + o_intra).reshape(b, hv, t_pad, v_dim)[:, :, :t, :]
            o = o.permute(0, 2, 1, 3).reshape(b, t, val_total)

            buf = TreeWYBuffer(
                S_anchor=S_anchor,  # strictly READ-ONLY
                Z=Delta,
                K=K,
                G=G64,
                beta=beta,
                conv_in=conv_in,
                seq_len=t,
                lg=lg64,
                chunk_tokens=ct,
                m_hh=m_hh,
                conv_taps=self.conv_taps,
                precision=self.precision,
            )
            return o, buf

    @torch.no_grad()
    def commit_prefix(
        self,
        buf: TreeWYBuffer,
        accept_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize exact `(S_{j+1}, conv_state_{j+1})` at any accepted prefix `j in {-1..T-1}`.

        - `accept_idx == -1`: 0 tokens accepted -> restores exact `S_anchor` and pre-chunk `conv_halo`.
        - `0 <= accept_idx < T`: `j + 1` tokens accepted -> executes forward-only rank-`3(j_local+1)`
          GEMM update(s) from `S_anchor` (ZERO Sherman-Morrison backward inversion!).
        """
        j = int(accept_idx)
        if j < -1 or j >= buf.seq_len:
            raise ValueError(f"accept_idx={j} out of valid range [-1, {buf.seq_len - 1}]")

        dt = torch.float64 if buf.precision == "fp64" else torch.float32
        c_len = buf.conv_taps

        if j == -1:
            conv_state = buf.conv_in[:, :, :c_len].clone() if buf.conv_in is not None else None
            return buf.S_anchor.to(dt).clone(), conv_state

        with ieee_fp32_guard():
            ct = buf.chunk_tokens
            m_hh = buf.m_hh
            c_target = j // ct
            j_local = j % ct
            p_sub = (j_local + 1) * m_hh  # rank 3 * (j_local + 1)

            S = buf.S_anchor.to(dt).clone()

            # Advance any preceding full chunks strictly forward via rank-(ct*m_hh) GEMM
            for c_idx in range(c_target):
                G_c = buf.G[:, :, c_idx, :]
                G_end = G_c[..., -1]
                if buf.lg is not None:
                    lg_c = buf.lg[:, :, c_idx, :]
                    lg_shift = torch.cat([lg_c[..., 1:], torch.zeros_like(lg_c[..., :1])], dim=-1)
                    diff_c = torch.flip(torch.cumsum(torch.flip(lg_shift, dims=(-1,)), dim=-1), dims=(-1,)).to(dt)
                else:
                    diff_c = (G_end.unsqueeze(-1) - G_c).to(dt)
                K_dec = buf.K[:, :, c_idx, :, :].to(dt) * torch.exp(diff_c).unsqueeze(-1)
                S = torch.exp(G_end.to(dt)).unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(
                    buf.Z[:, :, c_idx, :, :].to(dt).transpose(-1, -2), K_dec
                )

            # Final partial chunk: single forward rank-3(j_local+1) GEMM (cancellation-free suffix sum!)
            G_p = buf.G[:, :, c_target, :p_sub]
            G_j = G_p[..., -1]
            if buf.lg is not None:
                lg_p = buf.lg[:, :, c_target, :p_sub]
                lg_shift = torch.cat([lg_p[..., 1:], torch.zeros_like(lg_p[..., :1])], dim=-1)
                diff = torch.flip(torch.cumsum(torch.flip(lg_shift, dims=(-1,)), dim=-1), dims=(-1,)).to(dt)
            else:
                diff = (G_j.unsqueeze(-1) - G_p).to(dt)  # strictly <= 0
            K_dec_p = buf.K[:, :, c_target, :p_sub, :].to(dt) * torch.exp(diff).unsqueeze(-1)
            Z_p = buf.Z[:, :, c_target, :p_sub, :].to(dt)
            S = torch.exp(G_j.to(dt)).unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(
                Z_p.transpose(-1, -2), K_dec_p
            )

            conv_state = (
                buf.conv_in[:, :, j + 1 : j + 1 + c_len].clone()
                if buf.conv_in is not None
                else None
            )
            return S, conv_state

    @torch.no_grad()
    def verify_dory2_gdp_layer(
        self,
        layer: d2t.Dory2GDP,
        x: torch.Tensor,
        state_anchor: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, TreeWYBuffer]:
        """Run a `Dory2GDP` layer in anchor-read-only WY verification mode without mutating `state_anchor`."""
        b = x.shape[0]
        dev = x.device
        z = d2t._decode_linear(layer.z_proj, x)
        v_raw = d2t._decode_linear(layer.v_proj, x)
        k_raw = d2t._decode_linear(layer.k_proj, x)
        q_raw = d2t._decode_linear(layer.q_proj, x)
        b_raw = d2t._decode_linear(layer.b_proj, x).to(self.work_dtype)
        a_raw = d2t._decode_linear(layer.a_proj, x).to(self.work_dtype)
        mixed = torch.cat([v_raw, k_raw, q_raw], dim=-1)

        conv_halo = state_anchor["conv"] if (state_anchor is not None and "conv" in state_anchor) else None
        if state_anchor is not None and "ssm" in state_anchor:
            S_anchor = state_anchor["ssm"].to(self.work_dtype)
        else:
            S_anchor = torch.zeros(
                (b, layer.hv, layer.v_dim, layer.k_dim), dtype=self.work_dtype, device=dev
            )

        o, buf = self.verify_chunk(
            mixed=mixed,
            conv_weight=layer.conv1d.weight,
            conv_halo=conv_halo,
            b_raw=b_raw,
            a_raw=a_raw,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            S_anchor=S_anchor,
            hv=layer.hv,
            v_dim=layer.v_dim,
            hk=layer.hk,
            k_dim=layer.k_dim,
            qk_scale=layer.qk_scale,
        )
        y = layer._finish_output(o.float(), z, x.dtype)
        return y, buf


# =============================================================================
# Section B & C: Pre-Allocated Ring/Anchor Pools, SDLRequestState, Upward Backfill
#                & Pluggable Downward De-Escalation
# =============================================================================

class H13RingBuffer:
    """Static pre-allocated ring buffer for unconditioned Prelude exits `h_13`.

    Default geometry on Dory 2.0 4B (`H=3072, FP16/BF16, W_max=256`):
    `6,144 B/tok (6.00 KiB/tok)`, `1.50 MiB/req` (`24.0 MiB` at `C=16` concurrent requests).
    Prelude is NEVER recomputed during upward backfill or dual-track K=1 re-sync!
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        capacity: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.capacity = int(capacity)
        self.dtype = dtype
        self.device = torch.device(device)
        self._buf = torch.empty((self.capacity, self.hidden_size), dtype=self.dtype, device=self.device)
        self._write_pos: int = 0
        self._count: int = 0
        self.total_pushed: int = 0

    def __len__(self) -> int:
        return self._count

    def bytes_per_token(self) -> int:
        return self.hidden_size * self._buf.element_size()

    def memory_bytes(self) -> int:
        return self._buf.numel() * self._buf.element_size()

    @torch.no_grad()
    def push(self, h13: torch.Tensor) -> None:
        """Append one or more `[B=1, T, H]` / `[T, H]` / `[H]` Prelude exit vectors."""
        x = h13.detach().to(device=self.device, dtype=self.dtype)
        if x.dim() == 3:
            if x.shape[0] != 1:
                raise ValueError(f"H13RingBuffer expects batch=1, got {tuple(x.shape)}")
            x = x.squeeze(0)
        elif x.dim() == 1:
            x = x.unsqueeze(0)
        t = x.shape[0]
        for idx in range(t):
            self._buf[self._write_pos].copy_(x[idx])
            self._write_pos = (self._write_pos + 1) % self.capacity
            if self._count < self.capacity:
                self._count += 1
            self.total_pushed += 1

    @torch.no_grad()
    def get_window(self, n: int | None = None, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return oldest-to-newest buffered `h_13` tokens as `[1, M, H]`."""
        take = self._count if n is None else min(int(n), self._count)
        if take <= 0:
            out_dt = self.dtype if dtype is None else dtype
            return torch.empty((1, 0, self.hidden_size), dtype=out_dt, device=self.device)
        start = (self._write_pos - self._count) % self.capacity
        end = start + take
        if end <= self.capacity:
            out = self._buf[start:end]
        else:
            first = self.capacity - start
            out = torch.cat([self._buf[start:], self._buf[: take - first]], dim=0)
        out = out.unsqueeze(0)
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype)
        return out.contiguous()

    @torch.no_grad()
    def get_slice(self, offset: int, length: int, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return slice `[offset : offset + length]` relative to oldest buffered token as `[1, length, H]`."""
        if offset < 0 or length < 0 or (offset + length) > self._count:
            raise ValueError(f"Slice [{offset}:{offset + length}] out of range for count={self._count}")
        if length == 0:
            out_dt = self.dtype if dtype is None else dtype
            return torch.empty((1, 0, self.hidden_size), dtype=out_dt, device=self.device)
        start = (self._write_pos - self._count + offset) % self.capacity
        end = start + length
        if end <= self.capacity:
            out = self._buf[start:end]
        else:
            first = self.capacity - start
            out = torch.cat([self._buf[start:], self._buf[: length - first]], dim=0)
        out = out.unsqueeze(0)
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype)
        return out.contiguous()

    def consume_oldest(self, n: int) -> None:
        """Drop the oldest `n` tokens from the active unbackfilled window."""
        drop = min(max(0, int(n)), self._count)
        self._count -= drop

    def clear(self) -> None:
        self._count = 0


@dataclass(frozen=True)
class SDLStatePoolSpec:
    """Exact pre-allocated slot accounting for Dory 2.0 SDL state pools."""

    prelude_gdp_slots: int = 6
    core_gdp_layers: int = 11
    coda_gdp_slots: int = 6
    max_loops: int = 4
    prelude_attn_slots: int = 2
    core_attn_layers: int = 3
    coda_attn_slots: int = 1
    h13_ring_capacity: int = 256
    hv: int = 96
    v_dim: int = 32
    k_dim: int = 64
    conv_dim: int = 11264
    conv_taps: int = 3
    hidden_size: int = 3072

    @property
    def per_loop_gdp_slots(self) -> int:
        return self.prelude_gdp_slots + self.core_gdp_layers * self.max_loops + self.coda_gdp_slots  # 56

    @property
    def shadow_pass1_gdp_slots(self) -> int:
        return self.core_gdp_layers  # 11

    @property
    def coda_anchor_gdp_slots(self) -> int:
        return self.coda_gdp_slots  # 6

    @property
    def dual_track_k1_gdp_slots(self) -> int:
        return self.core_gdp_layers + self.coda_gdp_slots  # 17

    @property
    def per_loop_attn_slots(self) -> int:
        return self.prelude_attn_slots + self.core_attn_layers * self.max_loops + self.coda_attn_slots  # 15

    def gdp_slot_bytes(self, *, conv_bytes_per_elem: int = 2) -> int:
        ssm_bytes = self.hv * self.v_dim * self.k_dim * 4  # strict FP32 SSM
        conv_bytes = self.conv_dim * self.conv_taps * conv_bytes_per_elem
        return ssm_bytes + conv_bytes

    def total_static_gdp_bytes(self, *, include_dual_track_k1: bool = False) -> int:
        slots = self.per_loop_gdp_slots + self.shadow_pass1_gdp_slots + self.coda_anchor_gdp_slots
        if include_dual_track_k1:
            slots += self.dual_track_k1_gdp_slots
        return slots * self.gdp_slot_bytes()


VALID_DEESC_MODES = ("mode_b", "dual_track_k1", "mode_c_k2", "mode_c_k2_native")


@dataclass
class SDLRequestState:
    """Per-request SDL execution state, shadow/anchor snapshots, and ring buffers."""

    request_id: str
    active_k: int
    deesc_mode: str
    h13_ring: H13RingBuffer
    k1_sync_ring: H13RingBuffer
    active_cache: dict[str, Any]
    # 11 shadow S_k4^(1) GDP slots + optional Pass-2 anchor when de-escalated via mode_c_k2
    slot_shadow_core_gdp: dict[tuple[int, int], dict[str, torch.Tensor]] = field(default_factory=dict)
    slot_shadow_core_attn: dict[tuple[int, int], dict[str, torch.Tensor]] = field(default_factory=dict)
    # 6 Coda anchor GDP snapshots + 1 Coda Attn anchor snapshot
    coda_anchor_gdp: dict[tuple[int, int], dict[str, torch.Tensor]] = field(default_factory=dict)
    coda_anchor_attn: dict[tuple[int, int], dict[str, torch.Tensor]] = field(default_factory=dict)
    # Lightweight 17-slot K=1 track for deesc_mode="dual_track_k1"
    dual_track_k1_gdp: dict[tuple[int, int], dict[str, torch.Tensor]] = field(default_factory=dict)
    dual_track_k1_attn: dict[tuple[int, int], dict[str, torch.Tensor]] = field(default_factory=dict)
    # Tracking cursors & de-escalation parameters
    seq_len: int = 0
    k4_anchor_pos: int = 0
    k1_track_pos: int = 0
    mode_b_anchor_loop: int = 4  # a in {2, 4} -> 0-indexed anchor_slot = a - 1 (default 3 -> a=4)
    mode_b_active: bool = False
    mode_b_kv_alias_loop: int | None = None
    mode_c_deep_anchor_active: bool = False
    grace_tokens_remaining: int = 0
    pending_deesc_request: bool = False
    pending_deesc_target_k: int | None = None
    mode_b_fallback_entropy: float = 2.5
    mode_b_fallback_margin: float = 0.08
    w_flush_max: int = 192
    w_flush_tail_keep: int = 32
    # Diagnostics & accounting
    prelude_recompute_count: int = 0
    upward_backfill_count: int = 0
    upward_backfill_tokens: int = 0
    backfill_wall_s: float = 0.0
    maintenance_flush_count: int = 0
    deesc_count: int = 0
    k1_resync_count: int = 0
    mode_b_fallback_count: int = 0
    last_h13: torch.Tensor | None = None
    last_h37_pass1: torch.Tensor | None = None
    last_h37_pass3: torch.Tensor | None = None
    last_h37_pass4: torch.Tensor | None = None
    last_cos_3_4: float = 0.0
    last_gdp_innov_norm: float = 0.0
    last_max_forget_flush: float = 0.0

    @property
    def mode_b_anchor_slot(self) -> int:
        """0-indexed deep Core slot for Mode B (default 3 corresponding to `a=4`)."""
        return self.mode_b_anchor_loop - 1

    def unbackfilled_tokens(self) -> int:
        return len(self.h13_ring)


class SDLEngine:
    """Super Dynamic Looping (SDL) inference engine over `Dory2ForCausalLM`."""

    def __init__(
        self,
        model: d2t.Dory2ForCausalLM,
        *,
        m_wy: int = SDL_M_WY,
        ring_capacity: int = 256,
        ring_dtype: torch.dtype | None = None,
        use_triton_wy: bool = True,
    ) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.model_dtype = next(model.parameters()).dtype
        self.ring_dtype = self.model_dtype if ring_dtype is None else ring_dtype
        self.ring_capacity = int(ring_capacity)
        self.m_wy = int(m_wy)
        self.wy_commit = AnchorReadOnlyWYCommit(
            m_wy=self.m_wy,
            m_hh=int(getattr(model.config, "linear_num_householder", SDL_M_HH)),
            conv_k=int(getattr(model.config, "linear_conv_kernel_dim", SDL_CONV_KERNEL)),
            precision="fp32",
            use_triton=use_triton_wy,
        )

        self.prelude_gdp_indices = [
            i for i in range(0, model.n_in) if model.layers[i].ltype == "linear_attention"
        ]
        self.core_gdp_indices = [
            i for i in range(model.n_in, model.n_in + model.n_rec)
            if model.layers[i].ltype == "linear_attention"
        ]
        self.coda_gdp_indices = [
            i for i in range(model.n_in + model.n_rec, len(model.layers))
            if model.layers[i].ltype == "linear_attention"
        ]
        self.prelude_attn_indices = [
            i for i in range(0, model.n_in) if model.layers[i].ltype == "full_attention"
        ]
        self.core_attn_indices = [
            i for i in range(model.n_in, model.n_in + model.n_rec)
            if model.layers[i].ltype == "full_attention"
        ]
        self.coda_attn_indices = [
            i for i in range(model.n_in + model.n_rec, len(model.layers))
            if model.layers[i].ltype == "full_attention"
        ]

    def create_request(
        self,
        request_id: str,
        *,
        initial_k: int = 1,
        deesc_mode: str = "mode_b",
        mode_b_anchor_loop: int = 4,
        anchor_slot: int | None = None,
        mode_b_fallback_entropy: float = 2.5,
        mode_b_fallback_margin: float = 0.08,
        w_flush_max: int = 192,
        w_flush_tail_keep: int = 32,
        ring_capacity: int | None = None,
    ) -> SDLRequestState:
        if initial_k not in (1, 2, 4):
            raise ValueError(f"initial_k must be in (1, 2, 4), got {initial_k}")
        if deesc_mode not in VALID_DEESC_MODES:
            raise ValueError(f"deesc_mode must be one of {VALID_DEESC_MODES}, got {deesc_mode!r}")
        if anchor_slot is not None:
            if anchor_slot not in (1, 3):
                raise ValueError(f"anchor_slot must be 1 (a=2) or 3 (a=4), got {anchor_slot}")
            mode_b_anchor_loop = anchor_slot + 1
        if mode_b_anchor_loop not in (2, 4):
            raise ValueError(f"mode_b_anchor_loop must be 2 or 4, got {mode_b_anchor_loop}")

        h = int(self.model.config.hidden_size)
        cap = self.ring_capacity if ring_capacity is None else int(ring_capacity)
        return SDLRequestState(
            request_id=request_id,
            active_k=int(initial_k),
            deesc_mode=deesc_mode,
            h13_ring=H13RingBuffer(h, capacity=cap, dtype=self.ring_dtype, device=self.device),
            k1_sync_ring=H13RingBuffer(h, capacity=cap, dtype=self.ring_dtype, device=self.device),
            active_cache=self.model.new_cache(),
            mode_b_anchor_loop=int(mode_b_anchor_loop),
            mode_b_fallback_entropy=float(mode_b_fallback_entropy),
            mode_b_fallback_margin=float(mode_b_fallback_margin),
            w_flush_max=int(w_flush_max),
            w_flush_tail_keep=int(w_flush_tail_keep),
        )

    @torch.no_grad()
    def prefill(
        self,
        request_id: str,
        prompt_ids: torch.Tensor | Sequence[int],
        *,
        initial_k: int = 1,
        deesc_mode: str = "mode_b",
        mode_b_anchor_loop: int = 4,
        anchor_slot: int | None = None,
        ring_capacity: int | None = None,
    ) -> tuple[SDLRequestState, torch.Tensor]:
        """Prefill a full prompt in one parallel forward pass, buffering `h_13` whenever `initial_k < 4`."""
        if isinstance(prompt_ids, torch.Tensor):
            inp = prompt_ids.to(device=self.device, dtype=torch.long)
            if inp.dim() == 1:
                inp = inp.unsqueeze(0)
        else:
            inp = torch.tensor([[int(t) for t in prompt_ids]], dtype=torch.long, device=self.device)
        t_prompt = int(inp.shape[1])
        cap = max(self.ring_capacity if ring_capacity is None else int(ring_capacity), t_prompt + 64)
        req = self.create_request(
            request_id=request_id,
            initial_k=initial_k,
            deesc_mode=deesc_mode,
            mode_b_anchor_loop=mode_b_anchor_loop,
            anchor_slot=anchor_slot,
            ring_capacity=cap,
        )
        h_in = self._run_prelude_token(req, inp)
        req.seq_len += t_prompt
        _, logits = self._run_core_and_coda_once(
            h_in,
            k=req.active_k,
            cache=req.active_cache,
            run_lm_head=True,
            req_for_diag=req,
        )
        assert logits is not None
        if req.active_k == 4:
            req.k4_anchor_pos = req.seq_len
        return req, logits[:, -1, :]

    def _snapshot_k4_anchors(self, req: SDLRequestState, *, include_pass2: bool = False) -> None:
        """Snapshot Pass-1 (and optionally Pass-2) Core + Coda states as exact K=4 anchor."""
        loops_to_save = (0, 1) if include_pass2 else (0,)
        req.slot_shadow_core_gdp.clear()
        req.slot_shadow_core_attn.clear()
        for t in loops_to_save:
            for i in self.core_gdp_indices:
                key = (i, t)
                if key in req.active_cache["gdp"]:
                    req.slot_shadow_core_gdp[key] = _clone_gdp_slot(req.active_cache["gdp"][key])
            for i in self.core_attn_indices:
                key = (i, t)
                if key in req.active_cache["attn"]:
                    req.slot_shadow_core_attn[key] = _clone_attn_slot(req.active_cache["attn"][key])

        req.coda_anchor_gdp.clear()
        req.coda_anchor_attn.clear()
        for i in self.coda_gdp_indices:
            key = (i, 0)
            if key in req.active_cache["gdp"]:
                req.coda_anchor_gdp[key] = _clone_gdp_slot(req.active_cache["gdp"][key])
        for i in self.coda_attn_indices:
            key = (i, 0)
            if key in req.active_cache["attn"]:
                req.coda_anchor_attn[key] = _clone_attn_slot(req.active_cache["attn"][key])
        req.k4_anchor_pos = req.seq_len

    def _save_active_k1_to_dual_track(self, req: SDLRequestState) -> None:
        """Copy current live `K=1` (11 Core pass-0 + 6 Coda GDP, 3+1 Attn) into `dual_track_k1`."""
        req.dual_track_k1_gdp.clear()
        req.dual_track_k1_attn.clear()
        for i in self.core_gdp_indices:
            key = (i, 0)
            if key in req.active_cache["gdp"]:
                req.dual_track_k1_gdp[key] = _clone_gdp_slot(req.active_cache["gdp"][key])
        for i in self.coda_gdp_indices:
            key = (i, 0)
            if key in req.active_cache["gdp"]:
                req.dual_track_k1_gdp[key] = _clone_gdp_slot(req.active_cache["gdp"][key])
        for i in self.core_attn_indices:
            key = (i, 0)
            if key in req.active_cache["attn"]:
                req.dual_track_k1_attn[key] = _clone_attn_slot(req.active_cache["attn"][key])
        for i in self.coda_attn_indices:
            key = (i, 0)
            if key in req.active_cache["attn"]:
                req.dual_track_k1_attn[key] = _clone_attn_slot(req.active_cache["attn"][key])
        req.k1_track_pos = req.seq_len

    def _build_staged_backfill_cache(
        self,
        req: SDLRequestState,
        *,
        target_k: int,
    ) -> dict[str, Any]:
        """Construct a staged working cache anchored at `req.k4_anchor_pos` for upward backfill.

        Pass 1 (`t=0`) starts from `slot_shadow_core_gdp[(i, 0)]` (11 shadow `S_k4^(1)` slots)
        and `slot_shadow_core_attn[(i, 0)]` without mutating the live `K=1` `active_cache[(i, 0)]`!
        Passes `t = 1..target_k-1` start from their untouched anchor slots (or saved Pass-2
        anchor when escalating `2 -> 4`). Coda starts from `coda_anchor_gdp` / `coda_anchor_attn`.
        """
        staged: dict[str, Any] = {"attn": {}, "gdp": {}, "kv_valid_mask": None}
        for t in range(target_k):
            for i in self.core_gdp_indices:
                key = (i, t)
                if key in req.slot_shadow_core_gdp:
                    staged["gdp"][key] = _clone_gdp_slot(req.slot_shadow_core_gdp[key])
                elif t > 0 and key in req.active_cache["gdp"] and req.k4_anchor_pos > 0:
                    staged["gdp"][key] = _clone_gdp_slot(req.active_cache["gdp"][key])
                else:
                    staged["gdp"][key] = {}
            for i in self.core_attn_indices:
                key = (i, t)
                if key in req.slot_shadow_core_attn:
                    staged["attn"][key] = _clone_attn_slot(req.slot_shadow_core_attn[key], req.k4_anchor_pos)
                elif t > 0 and key in req.active_cache["attn"] and req.k4_anchor_pos > 0:
                    staged["attn"][key] = _clone_attn_slot(req.active_cache["attn"][key], req.k4_anchor_pos)
                else:
                    staged["attn"][key] = {}

        for i in self.coda_gdp_indices:
            key = (i, 0)
            if key in req.coda_anchor_gdp:
                staged["gdp"][key] = _clone_gdp_slot(req.coda_anchor_gdp[key])
            else:
                staged["gdp"][key] = {}
        for i in self.coda_attn_indices:
            key = (i, 0)
            if key in req.coda_anchor_attn:
                staged["attn"][key] = _clone_attn_slot(req.coda_anchor_attn[key], req.k4_anchor_pos)
            else:
                staged["attn"][key] = {}
        return staged

    def _promote_staged_cache(
        self,
        req: SDLRequestState,
        staged: dict[str, Any],
        *,
        target_k: int,
    ) -> None:
        """Atomically promote staged backfill slots into `req.active_cache`."""
        # If dual_track_k1 is active and we were running K=1, preserve the live K=1 track first!
        if req.deesc_mode == "dual_track_k1" and req.active_k == 1 and not req.mode_b_active:
            self._save_active_k1_to_dual_track(req)

        # Keep Pass-1 shadow & K=4 anchor updated ONLY when promoting to K=4!
        # When promoting 1 -> 2, preserve the K=4 anchors at k4_anchor_pos so a subsequent
        # 2 -> 4 escalation remains 100% algebraically exact against continuous K=4.
        if target_k == 4:
            req.slot_shadow_core_gdp.clear()
            req.slot_shadow_core_attn.clear()
            req.coda_anchor_gdp.clear()
            req.coda_anchor_attn.clear()
        elif target_k == 2 and req.active_k == 1:
            # Preserve untouched K=4 Pass-1 anchor from active_cache[(i, 1)] into shadow before
            # overwriting active_cache[(i, 1)] with the K=2 live state!
            for i in self.core_gdp_indices:
                key = (i, 1)
                if key not in req.slot_shadow_core_gdp and key in req.active_cache["gdp"]:
                    req.slot_shadow_core_gdp[key] = _clone_gdp_slot(req.active_cache["gdp"][key])
            for i in self.core_attn_indices:
                key = (i, 1)
                if key not in req.slot_shadow_core_attn and key in req.active_cache["attn"]:
                    req.slot_shadow_core_attn[key] = _clone_attn_slot(req.active_cache["attn"][key], req.k4_anchor_pos)

        for t in range(target_k):
            for i in self.core_gdp_indices:
                key = (i, t)
                req.active_cache["gdp"][key] = staged["gdp"][key]
                if target_k == 4 and t == 0:
                    req.slot_shadow_core_gdp[key] = _clone_gdp_slot(staged["gdp"][key])
            for i in self.core_attn_indices:
                key = (i, t)
                req.active_cache["attn"][key] = staged["attn"][key]
                if target_k == 4 and t == 0:
                    req.slot_shadow_core_attn[key] = _clone_attn_slot(staged["attn"][key])

        for i in self.coda_gdp_indices:
            key = (i, 0)
            req.active_cache["gdp"][key] = staged["gdp"][key]
            if target_k == 4:
                req.coda_anchor_gdp[key] = _clone_gdp_slot(staged["gdp"][key])
        for i in self.coda_attn_indices:
            key = (i, 0)
            req.active_cache["attn"][key] = staged["attn"][key]
            if target_k == 4:
                req.coda_anchor_attn[key] = _clone_attn_slot(staged["attn"][key])

        req.active_k = target_k
        req.mode_b_active = False
        req.mode_b_kv_alias_loop = None
        req.mode_c_deep_anchor_active = False
        req.pending_deesc_request = False
        req.grace_tokens_remaining = 0
        req.pending_deesc_target_k = None
        if target_k == 4:
            req.k4_anchor_pos = req.seq_len

    @torch.no_grad()
    def _run_prelude_token(
        self,
        req: SDLRequestState,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run unconditioned Prelude `L0..L13` once and push `h_13` into ring buffer(s)."""
        x = self.model.embed_tokens(token_ids)
        h_in = self.model._run_input_block(x, cache=req.active_cache)
        req.last_h13 = h_in[:, -1:, :].detach()
        if req.active_k < 4:
            req.h13_ring.push(h_in)
        if req.deesc_mode == "dual_track_k1" and req.active_k > 1:
            req.k1_sync_ring.push(h_in)
        return h_in

    @torch.no_grad()
    def _run_core_and_coda_once(
        self,
        h_in: torch.Tensor,
        *,
        k: int,
        cache: dict[str, Any],
        run_lm_head: bool = True,
        req_for_diag: SDLRequestState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run `k` Core passes + Coda over `h_in` `[1, T, H]` (optionally computing `lm_head`)."""
        with ieee_fp32_guard():
            state = h_in
            h37_p1: torch.Tensor | None = None
            h37_p3: torch.Tensor | None = None
            h37_p4: torch.Tensor | None = None
            for t in range(k):
                state = self.model._run_recurrent_loop(
                    state, h_in, k, t, kv_mode="per_loop", cache=cache
                )
                if t == 0:
                    h37_p1 = state[:, -1:, :].detach()
                elif t == 2:
                    h37_p3 = state[:, -1:, :].detach()
                elif t == 3:
                    h37_p4 = state[:, -1:, :].detach()

            xo = self.model._run_output_block(state, k, cache=cache)
            hidden = self.model.norm_f(xo)

            if req_for_diag is not None:
                req_for_diag.last_h37_pass1 = h37_p1
                req_for_diag.last_h37_pass3 = h37_p3
                req_for_diag.last_h37_pass4 = h37_p4
                # Vectorized GPU diagnostics: 1 single sync instead of 12 serial .item() stalls!
                c34_t = (
                    F.cosine_similarity(h37_p3.float().reshape(-1), h37_p4.float().reshape(-1), dim=0)
                    if (h37_p3 is not None and h37_p4 is not None)
                    else None
                )
                norm_ts = [
                    cache["gdp"][(i, 0)]["ssm"].float().norm()
                    for i in self.core_gdp_indices
                    if (i, 0) in cache["gdp"] and "ssm" in cache["gdp"][(i, 0)]
                ]
                mean_norm_t = torch.stack(norm_ts).mean() if norm_ts else None
                if c34_t is not None and mean_norm_t is not None:
                    c34_v, norm_v = torch.stack([c34_t, mean_norm_t]).tolist()
                    req_for_diag.last_cos_3_4 = float(c34_v)
                    req_for_diag.last_gdp_innov_norm = float(norm_v)
                elif mean_norm_t is not None:
                    req_for_diag.last_gdp_innov_norm = float(mean_norm_t.item())
                elif c34_t is not None:
                    req_for_diag.last_cos_3_4 = float(c34_t.item())

            logits = d2t._decode_linear(self.model.lm_head, hidden) if run_lm_head else None
            return hidden, logits

    @torch.no_grad()
    def backfill_upward(
        self,
        req: SDLRequestState,
        *,
        target_k: int = 4,
        run_lm_head: bool = False,
    ) -> dict[str, Any]:
        """Exact `K_target`-Pass Core + Parallel Coda (No LM Head) upward backfill (`1->4`, `2->4`, `1->2`).

        Reads buffered unconditioned Prelude exits from `req.h13_ring` (NEVER recomputes Prelude),
        restores exact 3-tap `conv1d` halos + `S_anchor` (`slot_shadow_core_gdp` + `coda_anchor_gdp`),
        runs all `target_k` Core passes under upfront target conditioning (`tau_i = i/K, kappa = K/4`),
        syncs Coda L38-L51 without `lm_head` (unless `run_lm_head=True`), and promotes atomically.
        """
        if target_k not in (2, 4):
            raise ValueError(f"target_k must be 2 or 4, got {target_k}")
        if target_k <= req.active_k:
            return {"backfilled_tokens": 0, "target_k": req.active_k, "logits": None, "prelude_recomputed": False}
        m = len(req.h13_ring)
        if m == 0:
            if target_k == 4 and req.k4_anchor_pos != req.seq_len:
                raise RuntimeError(
                    f"backfill_upward(m=0, target_k=4) anchor mismatch for {req.request_id}: "
                    f"k4_anchor_pos={req.k4_anchor_pos} != seq_len={req.seq_len} (active_k={req.active_k})"
                )
            req.active_k = target_k
            req.mode_b_active = False
            req.mode_b_kv_alias_loop = None
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            return {"backfilled_tokens": 0, "target_k": target_k, "logits": None, "prelude_recomputed": False}

        if req.k4_anchor_pos + m != req.seq_len:
            raise RuntimeError(
                f"H13RingBuffer anchor mismatch for {req.request_id}: "
                f"k4_anchor_pos={req.k4_anchor_pos} + m={m} != seq_len={req.seq_len} "
                f"(active_k={req.active_k}, cap={req.h13_ring.capacity})"
            )
        t_bf0 = time.perf_counter()
        h_buf = req.h13_ring.get_window(m, dtype=self.model_dtype)
        staged = self._build_staged_backfill_cache(req, target_k=target_k)

        # Ensure Core/Coda GDP layers run chunkwise WY with inner tile M_wy=16
        prev_chunked = [
            (ly.mixer.use_chunked, ly.mixer.chunk_tokens)
            for ly in self.model.layers
            if ly.ltype == "linear_attention"
        ]
        self.model.set_gdp_chunked(True, self.m_wy)
        try:
            _, logits = self._run_core_and_coda_once(
                h_buf,
                k=target_k,
                cache=staged,
                run_lm_head=run_lm_head,
                req_for_diag=req,
            )
        finally:
            gdp_idx = 0
            for ly in self.model.layers:
                if ly.ltype == "linear_attention":
                    ly.mixer.use_chunked, ly.mixer.chunk_tokens = prev_chunked[gdp_idx]
                    gdp_idx += 1

        self._promote_staged_cache(req, staged, target_k=target_k)
        if target_k == 4:
            req.h13_ring.clear()
        req.upward_backfill_count += 1
        req.upward_backfill_tokens += m
        req.backfill_wall_s += time.perf_counter() - t_bf0
        return {
            "backfilled_tokens": m,
            "target_k": target_k,
            "logits": logits,
            "prelude_recomputed": False,
        }

    @torch.no_grad()
    def maintenance_flush(
        self,
        req: SDLRequestState,
        *,
        target_k: int = 4,
        tail_keep: int | None = None,
    ) -> int:
        """Periodic Deep-KV Maintenance Flush (`W_max=192`, `tail_keep=32`).

        Advances the K=4 shadow/deep anchor forward by `M_flush = len(h13_ring) - tail_keep`
        tokens while keeping `req` in `K=1` and retaining the newest `tail_keep` tokens in `h13_ring`.
        """
        keep = req.w_flush_tail_keep if tail_keep is None else int(tail_keep)
        m = len(req.h13_ring)
        flush_n = m - keep
        if flush_n <= 0:
            return 0

        t_mf0 = time.perf_counter()
        h_flush = req.h13_ring.get_slice(0, flush_n, dtype=self.model_dtype)
        staged = self._build_staged_backfill_cache(req, target_k=target_k)
        self.model.set_gdp_chunked(True, self.m_wy)
        self._run_core_and_coda_once(h_flush, k=target_k, cache=staged, run_lm_head=False)

        # Advance K=4 anchor slots (Pass-0..active_k-1 shadow, untouched deeper slots, and Coda anchor)
        # WITHOUT disturbing live active_k slots or live Coda!
        req.slot_shadow_core_gdp.clear()
        req.slot_shadow_core_attn.clear()
        for t in range(target_k):
            for i in self.core_gdp_indices:
                key = (i, t)
                if t < req.active_k:
                    req.slot_shadow_core_gdp[key] = staged["gdp"][key]
                else:
                    req.active_cache["gdp"][key] = staged["gdp"][key]
            for i in self.core_attn_indices:
                key = (i, t)
                if t < req.active_k:
                    req.slot_shadow_core_attn[key] = staged["attn"][key]
                else:
                    req.active_cache["attn"][key] = staged["attn"][key]
        req.coda_anchor_gdp = {
            (i, 0): staged["gdp"][(i, 0)] for i in self.coda_gdp_indices
        }
        req.coda_anchor_attn = {
            (i, 0): staged["attn"][(i, 0)] for i in self.coda_attn_indices
        }
        req.k4_anchor_pos += flush_n
        req.h13_ring.consume_oldest(flush_n)
        req.maintenance_flush_count += 1
        req.backfill_wall_s += time.perf_counter() - t_mf0
        return flush_n

    @torch.no_grad()
    def _resync_dual_track_k1(self, req: SDLRequestState) -> int:
        """Execute exact 1-pass `K=1` Chunkwise WY sync over staged `h_13` into the 17-slot K=1 track."""
        m = len(req.k1_sync_ring)
        if m == 0:
            return 0
        h_sync = req.k1_sync_ring.get_window(m, dtype=self.model_dtype)
        k1_cache: dict[str, Any] = {
            "gdp": {k: _clone_gdp_slot(v) for k, v in req.dual_track_k1_gdp.items()},
            "attn": {k: _clone_attn_slot(v) for k, v in req.dual_track_k1_attn.items()},
            "kv_valid_mask": None,
        }
        self.model.set_gdp_chunked(True, self.m_wy)
        self._run_core_and_coda_once(h_sync, k=1, cache=k1_cache, run_lm_head=False)

        req.dual_track_k1_gdp = k1_cache["gdp"]
        req.dual_track_k1_attn = k1_cache["attn"]
        req.k1_track_pos = req.seq_len
        req.k1_sync_ring.clear()
        req.k1_resync_count += 1
        return m

    @torch.no_grad()
    def deescalate(
        self,
        req: SDLRequestState,
        *,
        after_think_close: bool = True,
        force_immediate: bool = False,
        target_k: int | None = None,
    ) -> dict[str, Any]:
        """Downward de-escalation (`K=4 -> K_down` or `K=2 -> K=1`) across all pluggable modes.

        Modes:
          - `mode_c_k2`: Winning Deep-Anchor `K=2` `(0, 3) -> (0, 1)` transfer: copies `K=4`
            Pass 0 and Pass 3 Core GDP + 3-tap conv + Attention KV anchors into `K=2` Pass 0
            and Pass 1 slots while preserving exact Pass-0/Pass-1 `K=4` anchors for lossless
            future `2 -> 4` re-escalation.
          - `mode_c_k2_native`: Optional native `(0, 1)` `K=2` floor de-escalation.
          - `mode_b`: Mode B Deep-Anchor Hybrid (`L1[KV_a, S_a]`, default `anchor_slot=3` /
            `a=4`, CoW-seed Core `S_1 <- S_a`, alias Attention KV reads to deep slot `a`,
            mandatory 3-token `conv1d` flush grace window after `</think>`, NEVER zero-reset
            Coda `conv_state`).
          - `dual_track_k1`: Exact 1-pass `K=1` Chunkwise WY sync over staged `h_13` into the
            17-slot `K=1` track, then switch active Core+Coda to the `K=1` track.

        When `target_k=1` is requested while already in `K=2`, steps down cleanly `K=2 -> K=1`
        via CoW-seeding Pass 0 from Pass 1 while preserving the original `K=4` anchor slots
        and buffered `h13_ring` intact for exact future `1 -> 4` re-escalation.
        """
        if target_k is None and req.pending_deesc_target_k is not None:
            target_k = req.pending_deesc_target_k
        if req.active_k == 1:
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            return {"deescalated": False, "reason": "already_k1", "active_k": 1}
        if target_k is not None and int(target_k) >= req.active_k:
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            return {"deescalated": False, "reason": "already_at_or_below_target", "active_k": req.active_k}

        eff_mode = req.deesc_mode
        if target_k == 2 and req.active_k == 4 and eff_mode not in ("mode_c_k2", "mode_c_k2_native"):
            eff_mode = "mode_c_k2"
        elif target_k == 1 and eff_mode in ("mode_c_k2", "mode_c_k2_native"):
            eff_mode = "mode_b"

        # Stepping K=2 -> K=1: preserve existing K=4 anchors & h13_ring untouched!
        if req.active_k == 2 and (target_k == 1 or eff_mode in ("mode_b", "dual_track_k1")):
            if eff_mode == "mode_b" and after_think_close and not force_immediate:
                if req.grace_tokens_remaining <= 0 and not req.pending_deesc_request:
                    req.grace_tokens_remaining = SDL_CONV_TAPS
                    req.pending_deesc_request = True
                    req.pending_deesc_target_k = 1
                if req.grace_tokens_remaining > 0:
                    return {
                        "deescalated": False,
                        "reason": "conv1d_grace_window",
                        "grace_tokens_remaining": req.grace_tokens_remaining,
                        "active_k": req.active_k,
                    }
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            for i in self.core_gdp_indices:
                src = req.active_cache["gdp"].get((i, 1))
                if src is not None:
                    req.active_cache["gdp"][(i, 0)] = _clone_gdp_slot(src)
            for i in self.core_attn_indices:
                src = req.active_cache["attn"].get((i, 1))
                if src is not None:
                    req.active_cache["attn"][(i, 0)] = _clone_attn_slot(src)
            req.active_k = 1
            req.mode_b_active = True
            req.mode_b_kv_alias_loop = 1
            req.mode_c_deep_anchor_active = False
            req.deesc_count += 1
            return {
                "deescalated": True,
                "mode": "mode_b_from_k2",
                "active_k": 1,
                "anchor_slot": 1,
                "anchor_loop": 2,
            }

        # Hard invariant: ONLY active_k == 4 holds valid K=4 anchors in active_cache[(i, 0..3)]!
        if req.active_k < 4:
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            return {"deescalated": False, "reason": "not_at_k4", "active_k": req.active_k}

        # Mandatory 3-token conv1d flush grace window after `</think>` for Mode B (default on)
        if eff_mode == "mode_b" and after_think_close and not force_immediate:
            if req.grace_tokens_remaining <= 0 and not req.pending_deesc_request:
                req.grace_tokens_remaining = SDL_CONV_TAPS  # 3 flush tokens
                req.pending_deesc_request = True
                req.pending_deesc_target_k = 1 if target_k is None else int(target_k)
            if req.grace_tokens_remaining > 0:
                return {
                    "deescalated": False,
                    "reason": "conv1d_grace_window",
                    "grace_tokens_remaining": req.grace_tokens_remaining,
                    "active_k": req.active_k,
                }

        # Always snapshot exact K=4 anchors BEFORE mutating active Core/Coda under lower K!
        include_p2 = eff_mode in ("mode_c_k2", "mode_c_k2_native")
        self._snapshot_k4_anchors(req, include_pass2=include_p2)
        req.h13_ring.clear()
        req.pending_deesc_request = False
        req.grace_tokens_remaining = 0
        req.pending_deesc_target_k = None

        if eff_mode == "mode_b":
            t_anchor = min(req.mode_b_anchor_slot, req.active_k - 1)
            # CoW-seed Core S_1 <- S_a (11 slots) and alias KV reads to deep slot a (3 slots)
            # Deep slots t=1..3 remain untouched at k4_anchor_pos for exact future re-escalation!
            for i in self.core_gdp_indices:
                src = req.active_cache["gdp"].get((i, t_anchor))
                if src is not None:
                    req.active_cache["gdp"][(i, 0)] = _clone_gdp_slot(src)
            for i in self.core_attn_indices:
                src = req.active_cache["attn"].get((i, t_anchor))
                if src is not None:
                    req.active_cache["attn"][(i, 0)] = _clone_attn_slot(src)
            # Coda 3-tap conv_state is preserved strictly intact (never zero-reset!).
            req.active_k = 1
            req.mode_b_active = True
            req.mode_b_kv_alias_loop = t_anchor
            req.mode_c_deep_anchor_active = False
            req.deesc_count += 1
            return {
                "deescalated": True,
                "mode": "mode_b",
                "active_k": 1,
                "anchor_slot": t_anchor,
                "anchor_loop": t_anchor + 1,
            }

        if eff_mode == "dual_track_k1":
            synced = self._resync_dual_track_k1(req)
            for i in self.core_gdp_indices:
                if (i, 0) in req.dual_track_k1_gdp:
                    req.active_cache["gdp"][(i, 0)] = _clone_gdp_slot(req.dual_track_k1_gdp[(i, 0)])
            for i in self.coda_gdp_indices:
                if (i, 0) in req.dual_track_k1_gdp:
                    req.active_cache["gdp"][(i, 0)] = _clone_gdp_slot(req.dual_track_k1_gdp[(i, 0)])
            for i in self.core_attn_indices:
                if (i, 0) in req.dual_track_k1_attn:
                    req.active_cache["attn"][(i, 0)] = _clone_attn_slot(req.dual_track_k1_attn[(i, 0)])
            for i in self.coda_attn_indices:
                if (i, 0) in req.dual_track_k1_attn:
                    req.active_cache["attn"][(i, 0)] = _clone_attn_slot(req.dual_track_k1_attn[(i, 0)])
            req.active_k = 1
            req.mode_b_active = False
            req.mode_b_kv_alias_loop = None
            req.mode_c_deep_anchor_active = False
            req.deesc_count += 1
            return {
                "deescalated": True,
                "mode": "dual_track_k1",
                "active_k": 1,
                "resynced_tokens": synced,
            }

        if eff_mode == "mode_c_k2":
            # Winning Arm 4b Deep-Anchor K=2 transfer: copy K=4 Pass 0 & Pass 3 into K=2 Pass 0 & Pass 1
            # ((0, 3) -> (0, 1)). Pass 0 is already in place; CoW-copy Pass 3 -> Pass 1 while keeping
            # Pass 3 untouched and original Pass-0/Pass-1 preserved in slot_shadow_core_{gdp,attn}!
            src_p1 = min(3, req.active_k - 1)
            for i in self.core_gdp_indices:
                src = req.active_cache["gdp"].get((i, src_p1))
                if src is not None:
                    req.active_cache["gdp"][(i, 1)] = _clone_gdp_slot(src)
            for i in self.core_attn_indices:
                src = req.active_cache["attn"].get((i, src_p1))
                if src is not None:
                    req.active_cache["attn"][(i, 1)] = _clone_attn_slot(src)
            # Coda 3-tap conv_state is preserved strictly intact (never zero-reset!).
            req.active_k = 2
            req.mode_b_active = False
            req.mode_b_kv_alias_loop = None
            req.mode_c_deep_anchor_active = True
            req.deesc_count += 1
            return {
                "deescalated": True,
                "mode": "mode_c_k2",
                "active_k": 2,
                "source_slots": (0, src_p1),
            }

        # mode_c_k2_native: optional native (0, 1) K=2 floor de-escalation
        req.active_k = 2
        req.mode_b_active = False
        req.mode_b_kv_alias_loop = None
        req.mode_c_deep_anchor_active = False
        req.deesc_count += 1
        return {
            "deescalated": True,
            "mode": "mode_c_k2_native",
            "active_k": 2,
            "source_slots": (0, 1),
        }

    @torch.no_grad()
    def step_token(
        self,
        req: SDLRequestState,
        token_id: int | torch.Tensor,
        *,
        enable_mode_b_fallback: bool = True,
        enable_maintenance_flush: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Process a single token through Prelude + active Core (`active_k`) + Coda + `lm_head`.

        Handles:
          - Unconditioned Prelude execution + `h13_ring` buffering (NEVER recomputed).
          - Mode B 3-token `conv1d` flush grace countdown and auto-completion.
          - Zero-FLOP entropy/margin 1-token `K=4` fallback guard while in Mode B.
          - Periodic Deep-KV Maintenance Flush when `len(h13_ring) >= req.w_flush_max`.
        """
        if isinstance(token_id, int):
            inp = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        else:
            inp = token_id.to(device=self.device, dtype=torch.long).view(1, 1)

        # Run Prelude once (advances Prelude GDP/KV and buffers h_13)
        h_in = self._run_prelude_token(req, inp)
        req.seq_len += 1
        if req.active_k == 4:
            req.k4_anchor_pos = req.seq_len

        _, logits = self._run_core_and_coda_once(
            h_in,
            k=req.active_k,
            cache=req.active_cache,
            run_lm_head=True,
            req_for_diag=req,
        )
        assert logits is not None
        last_logits = logits[:, -1, :]  # [1, V]

        # Compute zero-FLOP FP32 entropy + top1/top2 margin on logits
        probs = F.softmax(last_logits.float(), dim=-1)
        log_probs = torch.log(probs.clamp(min=1e-12))
        entropy = float(-(probs * log_probs).sum(dim=-1).item())
        top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1).values[0]
        margin = float((top2[0] - top2[1]).item()) if top2.numel() >= 2 else 1.0

        diag: dict[str, Any] = {
            "active_k": req.active_k,
            "entropy": entropy,
            "margin": margin,
            "mode_b_fallback_triggered": False,
            "maintenance_flushed": 0,
            "grace_completed_deesc": False,
        }

        # Mode B zero-FLOP entropy/margin 1-token K=4 fallback guard
        if (
            enable_mode_b_fallback
            and req.mode_b_active
            and (entropy > req.mode_b_fallback_entropy or margin < req.mode_b_fallback_margin)
        ):
            bf_res = self.backfill_upward(req, target_k=4, run_lm_head=True)
            assert bf_res["logits"] is not None
            last_logits = bf_res["logits"][:, -1, :]
            req.mode_b_fallback_count += 1
            diag["mode_b_fallback_triggered"] = True
            diag["active_k"] = req.active_k

        # Countdown mandatory 3-token conv1d grace window after </think>
        if req.pending_deesc_request and req.grace_tokens_remaining > 0:
            req.grace_tokens_remaining -= 1
            if req.grace_tokens_remaining == 0:
                self.deescalate(req, after_think_close=False, force_immediate=True, target_k=req.pending_deesc_target_k)
                diag["grace_completed_deesc"] = True
                diag["active_k"] = req.active_k

        # Periodic Deep-KV Maintenance Flush (W_max=192, tail_keep=32) for ANY active_k < 4
        if (
            enable_maintenance_flush
            and req.active_k < 4
            and len(req.h13_ring) >= req.w_flush_max
        ):
            diag["maintenance_flushed"] = self.maintenance_flush(req, target_k=4)

        return last_logits, diag

    @torch.no_grad()
    def verify_and_commit_backfill_judi(
        self,
        req: SDLRequestState,
        draft_tokens: Sequence[int],
        draft_probs: torch.Tensor,
        verifier: "JuDiStrictMaskSVB",
        *,
        target_k: int = 4,
    ) -> dict[str, Any]:
        """Run Anchor-Read-Only WY verification on buffered `h_13`, apply JuDi Strict-Mask SVB,
        and commit the exact accepted prefix `0..a-1` (rolling back to first rejected index `a`).
        """
        m = len(draft_tokens)
        if m == 0 or len(req.h13_ring) < m:
            raise ValueError(f"Expected at least {m} tokens in h13_ring, got {len(req.h13_ring)}")

        t_judi0 = time.perf_counter()
        h_buf = req.h13_ring.get_window(m, dtype=self.model_dtype)
        staged_anchor = self._build_staged_backfill_cache(req, target_k=target_k)

        # Keep per-layer TreeWY buffers for exact prefix rollback across ALL Core + Coda GDP layers
        wy_buffers: dict[tuple[int, int], TreeWYBuffer] = {}
        attn_full: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        anchor_attn_lens: dict[tuple[int, int], int] = {}

        with ieee_fp32_guard():
            state = h_buf
            for t in range(target_k):
                dev, dt = state.device, state.dtype
                c = self.model._cond_vec(target_k, t, dev, dt)
                loop_input = state + h_buf
                if t == 0:
                    xr = loop_input
                else:
                    e_sc = (1.0 + self.model.seam_entry_gamma(c)).to(dt)
                    e_sh = self.model.seam_entry_beta(c).to(dt)
                    i_mix = self.model.seam_input_mix(c).to(dt)
                    xr = e_sc * self.model.seam_entry_norm(loop_input) + e_sh + i_mix * h_buf

                for i in range(self.model.n_in, self.model.n_in + self.model.n_rec):
                    ly = self.model.layers[i]
                    y = ly.norm(xr)
                    gate: torch.Tensor | None = None
                    if ly.loop_conditioning is not None:
                        sc, sh, ag, gate = ly.loop_conditioning.params_for(c)
                        y = y * sc.to(y.dtype) + sh.to(y.dtype)
                        y = y + d2t._decode_linear(
                            ly.loop_conditioning.up_proj,
                            d2t._decode_linear(ly.loop_conditioning.down_proj, y) * ag.to(y.dtype),
                        )
                    if ly.ltype == "linear_attention":
                        anchor_slot = staged_anchor["gdp"][(i, t)]
                        y, twy_buf = self.wy_commit.verify_dory2_gdp_layer(ly.mixer, y, anchor_slot)
                        wy_buffers[(i, t)] = twy_buf
                    elif ly.ltype == "full_attention":
                        ac = staged_anchor["attn"][(i, t)]
                        anchor_attn_lens[(i, t)] = ac["k"].shape[2] if "k" in ac else 0
                        y = ly.mixer(y, kv_cache=ac)
                        attn_full[(i, t)] = ac
                    else:
                        y = ly.mixer(y)
                    if gate is not None:
                        y = y * gate.to(y.dtype)
                    xr = xr + y

                alpha_base = F.softplus(self.model.state_update_base_alpha_raw.float()).to(dt)
                beta = torch.sigmoid(d2t._decode_linear(self.model.state_update_proj, loop_input).float()).to(dt) * alpha_base
                exit_prior = 1.0 if t == 0 else 0.0
                exit_g = (exit_prior + self.model.seam_exit_gate(c)).to(dt)
                state = state + exit_g * beta * (xr - state)

            # Coda verification pass (with lm_head for JuDi SVB probabilities)
            c_out = self.model._cond_vec(target_k, target_k, state.device, state.dtype)
            xo = state
            for i in range(self.model.n_in + self.model.n_rec, len(self.model.layers)):
                ly = self.model.layers[i]
                y = ly.norm(xo)
                gate = None
                if ly.loop_conditioning is not None:
                    sc, sh, ag, gate = ly.loop_conditioning.params_for(c_out)
                    y = y * sc.to(y.dtype) + sh.to(y.dtype)
                    y = y + d2t._decode_linear(
                        ly.loop_conditioning.up_proj,
                        d2t._decode_linear(ly.loop_conditioning.down_proj, y) * ag.to(y.dtype),
                    )
                if ly.ltype == "linear_attention":
                    anchor_slot = staged_anchor["gdp"][(i, 0)]
                    y, twy_buf = self.wy_commit.verify_dory2_gdp_layer(ly.mixer, y, anchor_slot)
                    wy_buffers[(i, 0)] = twy_buf
                elif ly.ltype == "full_attention":
                    ac = staged_anchor["attn"][(i, 0)]
                    anchor_attn_lens[(i, 0)] = ac["k"].shape[2] if "k" in ac else 0
                    y = ly.mixer(y, kv_cache=ac)
                    attn_full[(i, 0)] = ac
                else:
                    y = ly.mixer(y)
                if gate is not None:
                    y = y * gate.to(y.dtype)
                xo = xo + y

            hidden = self.model.norm_f(xo)
            k4_logits = d2t._decode_linear(self.model.lm_head, hidden).squeeze(0)  # [M, V]
            k4_probs = F.softmax(k4_logits.float(), dim=-1)

        decision = verifier.verify(draft_tokens, draft_probs.float(), k4_probs)
        accept_idx = decision.accept_idx  # in {-1, 0, ..., M-1}
        accepted_count = decision.accepted_count  # accept_idx + 1

        # Exact prefix commit across all Core + Coda GDP and Attention slots
        committed: dict[str, Any] = {"gdp": {}, "attn": {}, "kv_valid_mask": None}
        for key, twy_buf in wy_buffers.items():
            s_j, conv_j = self.wy_commit.commit_prefix(twy_buf, accept_idx)
            slot_dict: dict[str, torch.Tensor] = {"ssm": s_j.to(torch.float32)}
            if conv_j is not None:
                slot_dict["conv"] = conv_j.to(self.model_dtype)
            committed["gdp"][key] = slot_dict

        for key, ac in attn_full.items():
            new_len = anchor_attn_lens[key] + accepted_count
            committed["attn"][key] = _clone_attn_slot(ac, new_len)

        old_anchor_pos = req.k4_anchor_pos
        self._promote_staged_cache(req, committed, target_k=target_k)
        req.seq_len = old_anchor_pos + accepted_count
        if target_k == 4:
            req.k4_anchor_pos = req.seq_len
            req.h13_ring.clear()
        req.backfill_wall_s += time.perf_counter() - t_judi0
        return {
            "decision": decision,
            "accepted_count": accepted_count,
            "first_reject_idx": decision.first_reject_idx,
            "k4_logits": k4_logits,
            "wy_buffer_bytes": sum(b.memory_bytes() for b in wy_buffers.values()),
        }


# =============================================================================
# Section D: Sub-0.2 ms Hybrid Trigger Stack + Verification Gates
# =============================================================================

@dataclass
class FSMDecision:
    pin_k4: bool
    deesc_armed: bool
    in_think: bool
    in_tool_call: bool
    json_depth: int
    post_tool_remaining: int
    think_flush_remaining: int
    flags_fp32: tuple[float, float, float]


class StructuralFSM:
    """Zero-allocation `<0.5 us` structural finite-state machine for SDL depth pinning.

    Hard-pins `K=4` on:
      - `<think>` ... `</think>`
      - `<tool_call>` ... `</tool_call>`
      - JSON brace depth `> 0` (`{` / `}`)
      - First `post_tool_pin_tokens` (`16..32`, default `24`) tokens post-tool-output

    Arms downward de-escalation strictly after `</think>` + `3` flush tokens (`conv1d`
    3-tap grace window) AND at closed delimiters (`.`, `\\n`, `;`, `}`, `]`, `)`).
    """

    def __init__(
        self,
        *,
        think_open_ids: Sequence[int] = (),
        think_close_ids: Sequence[int] = (),
        tool_open_ids: Sequence[int] = (),
        tool_close_ids: Sequence[int] = (),
        json_open_ids: Sequence[int] = (),
        json_close_ids: Sequence[int] = (),
        closed_delim_ids: Sequence[int] = (),
        post_tool_pin_tokens: int = 24,
        think_flush_tokens: int = SDL_CONV_TAPS,
        pin_think_body: bool = True,
        pin_json_braces: bool = True,
        pin_json_only_in_tool_call: bool = False,
        disable_pins_after_think: bool = False,
        allow_think_deesc: bool = False,
    ) -> None:
        if not (16 <= post_tool_pin_tokens <= 32):
            raise ValueError(f"post_tool_pin_tokens must be in [16, 32], got {post_tool_pin_tokens}")
        self.think_open_ids = frozenset(int(x) for x in think_open_ids)
        self.think_close_ids = frozenset(int(x) for x in think_close_ids)
        self.tool_open_ids = frozenset(int(x) for x in tool_open_ids)
        self.tool_close_ids = frozenset(int(x) for x in tool_close_ids)
        self.json_open_ids = frozenset(int(x) for x in json_open_ids)
        self.json_close_ids = frozenset(int(x) for x in json_close_ids)
        self.closed_delim_ids = frozenset(int(x) for x in closed_delim_ids)
        self.post_tool_pin_tokens = int(post_tool_pin_tokens)
        self.think_flush_tokens = int(think_flush_tokens)
        self.pin_think_body = bool(pin_think_body)
        self.pin_json_braces = bool(pin_json_braces)
        self.pin_json_only_in_tool_call = bool(pin_json_only_in_tool_call)
        self.disable_pins_after_think = bool(disable_pins_after_think)
        self.allow_think_deesc = bool(allow_think_deesc)
        self.reset()

    def reset(self) -> None:
        self.in_think: bool = False
        self.saw_think_close: bool = False
        self.think_flush_remaining: int = 0
        self.in_tool_call: bool = False
        self.json_depth: int = 0
        self.post_tool_remaining: int = 0

    def reset_for_generation(self, *, in_think: bool = False) -> None:
        """Reset all prompt-side structural state cleanly at the assistant generation boundary.

        Prevents code fences or unmatched `{` in the user prompt from permanently pinning
        generated tokens to `K=4`.
        """
        self.reset()
        self.in_think = bool(in_think)

    def on_tool_output_end(self) -> None:
        """Arm the mandatory `16..32`-token post-tool-output `K=4` pin."""
        self.post_tool_remaining = self.post_tool_pin_tokens

    def step(self, token_id: int) -> FSMDecision:
        tid = int(token_id)
        on_special_boundary = False

        if self.post_tool_remaining > 0:
            self.post_tool_remaining -= 1

        if tid in self.think_open_ids:
            self.in_think = True
            self.saw_think_close = False
            self.think_flush_remaining = 0
            on_special_boundary = True
        elif tid in self.think_close_ids:
            self.in_think = False
            self.saw_think_close = True
            self.think_flush_remaining = self.think_flush_tokens
            on_special_boundary = True
        elif self.think_flush_remaining > 0:
            self.think_flush_remaining -= 1

        if tid in self.tool_open_ids:
            self.in_tool_call = True
            on_special_boundary = True
        elif tid in self.tool_close_ids:
            self.in_tool_call = False
            on_special_boundary = True

        track_json = self.pin_json_braces and (
            (not self.pin_json_only_in_tool_call) or self.in_tool_call
        )
        if track_json:
            if tid in self.json_open_ids:
                self.json_depth += 1
                on_special_boundary = True
            elif tid in self.json_close_ids:
                self.json_depth = max(0, self.json_depth - 1)
                on_special_boundary = True

        post_think_unpinned = (
            self.disable_pins_after_think
            and self.saw_think_close
            and (self.think_flush_remaining == 0)
            and (not self.in_tool_call)
            and (self.post_tool_remaining == 0)
        )
        if post_think_unpinned:
            pin_k4 = False
        else:
            pin_k4 = (
                on_special_boundary
                or (self.pin_think_body and self.in_think)
                or self.in_tool_call
                or (self.pin_json_braces and self.json_depth > 0)
                or (self.post_tool_remaining > 0)
                or (self.think_flush_remaining > 0)
            )

        is_closed_delim = (tid in self.closed_delim_ids) or (tid in self.json_close_ids)
        if self.allow_think_deesc:
            # Bidirectional probe-driven mode: arm cool-down whenever unpinned (both mid-<think>
            # and post-</think> once flush completes) so the dual-tap probe drives transitions!
            deesc_armed = (not pin_k4) and (self.think_flush_remaining == 0)
        else:
            # Strict hybrid mode: arm downward de-escalation strictly AFTER `</think> + flush`
            # at a closed delimiter.
            deesc_armed = (
                (not pin_k4)
                and self.saw_think_close
                and (self.think_flush_remaining == 0)
                and is_closed_delim
            )

        flags = (
            1.0 if pin_k4 else 0.0,
            1.0 if self.in_think else 0.0,
            1.0 if (self.in_tool_call or self.json_depth > 0 or self.post_tool_remaining > 0) else 0.0,
        )
        return FSMDecision(
            pin_k4=pin_k4,
            deesc_armed=deesc_armed,
            in_think=self.in_think,
            in_tool_call=self.in_tool_call,
            json_depth=self.json_depth,
            post_tool_remaining=self.post_tool_remaining,
            think_flush_remaining=self.think_flush_remaining,
            flags_fp32=flags,
        )


class Rank32DualTapTriggerProbe(nn.Module):
    """Strict IEEE FP32 Rank-32 Dual-Tap Causal Trigger Probe (`~205K` params at `H=3072`).

    Reads:
      - `RMSNorm(h_13) -> R^32`
      - `RMSNorm(h_37^(1)) -> R^32`
      - 10 online scalars: `[H_t, V_t, margin, ema_surprisal, loop_drift,
        mean_gdp_innov_norm, max_forget_flush, fsm_flag_0, fsm_flag_1, fsm_flag_2]`
    Feeds `74 -> 32 -> 2` FP32 MLP outputting `(p_gt1, p_eq4)`.
    """

    NUM_SCALARS: int = 10

    def __init__(self, hidden_size: int = 3072, *, rank: int = 32, mlp_hidden: int = 32, eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.eps = float(eps)

        self.norm_h13_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.proj_h13 = nn.Linear(self.hidden_size, self.rank, bias=False, dtype=torch.float32)
        self.norm_h37_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.proj_h37 = nn.Linear(self.hidden_size, self.rank, bias=False, dtype=torch.float32)

        in_dim = 2 * self.rank + self.NUM_SCALARS  # 74
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden, bias=True, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 2, bias=True, dtype=torch.float32),
        )

    def _rmsnorm_fp32(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if hasattr(F, "rms_norm"):
            return F.rms_norm(xf, (self.hidden_size,), weight.float(), self.eps)
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf * rstd * weight.float()

    @staticmethod
    @torch.no_grad()
    def extract_online_scalars(
        logits: torch.Tensor,
        h_13: torch.Tensor,
        h_37_pass1: torch.Tensor,
        *,
        ema_surprisal: torch.Tensor | float = 0.0,
        mean_gdp_innov_norm: torch.Tensor | float = 0.0,
        max_forget_flush: torch.Tensor | float = 0.0,
        fsm_flags: torch.Tensor | Sequence[float] = (0.0, 0.0, 0.0),
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Compute all 10 online trigger scalars strictly in IEEE FP32 (shape `[B, 10]`)."""
        with ieee_fp32_guard():
            lf = logits.float()
            if lf.dim() == 1:
                lf = lf.unsqueeze(0)
            b = lf.shape[0]
            dev = lf.device

            log_p = F.log_softmax(lf, dim=-1)
            p = torch.exp(log_p)
            H_t = -(p * log_p).sum(dim=-1)  # entropy
            V_t = (p * (log_p + H_t.unsqueeze(-1)).pow(2)).sum(dim=-1)  # varentropy

            top2 = torch.topk(p, k=min(2, p.shape[-1]), dim=-1).values
            margin = top2[:, 0] - top2[:, 1] if top2.shape[-1] >= 2 else top2[:, 0]

            h13_f = h_13.float().reshape(b, -1)
            h37_f = h_37_pass1.float().reshape(b, -1)
            loop_drift = (h37_f - h13_f).norm(dim=-1) / (h13_f.norm(dim=-1) + eps)

            def _to_col(val: torch.Tensor | float) -> torch.Tensor:
                if isinstance(val, torch.Tensor):
                    return val.to(device=dev, dtype=torch.float32).reshape(b)
                return torch.full((b,), float(val), dtype=torch.float32, device=dev)

            ema_s = _to_col(ema_surprisal)
            gdp_n = _to_col(mean_gdp_innov_norm)
            f_flush = _to_col(max_forget_flush)

            if isinstance(fsm_flags, torch.Tensor):
                f_t = fsm_flags.to(device=dev, dtype=torch.float32).reshape(b, 3)
            else:
                f_t = torch.tensor(list(fsm_flags), dtype=torch.float32, device=dev).unsqueeze(0).expand(b, 3)

            scalars = torch.stack([H_t, V_t, margin, ema_s, loop_drift, gdp_n, f_flush], dim=-1)
            return torch.cat([scalars, f_t], dim=-1)  # [B, 10]

    @torch.no_grad()
    def forward(
        self,
        h_13: torch.Tensor,
        h_37_pass1: torch.Tensor,
        scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(p_gt1, p_eq4)` in strict IEEE FP32."""
        b = scalars.shape[0]
        r13 = F.linear(
            self._rmsnorm_fp32(h_13.reshape(b, self.hidden_size), self.norm_h13_weight),
            self.proj_h13.weight,
        )
        r37 = F.linear(
            self._rmsnorm_fp32(h_37_pass1.reshape(b, self.hidden_size), self.norm_h37_weight),
            self.proj_h37.weight,
        )
        feat = torch.cat([r13, r37, scalars.float().reshape(b, self.NUM_SCALARS)], dim=-1)
        probs = torch.sigmoid(self.mlp(feat))
        return probs[:, 0], probs[:, 1]

    @torch.no_grad()
    def capture_cuda_graph(
        self,
        *,
        batch_size: int = 1,
        input_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]:
        """Capture a zero-dispatch-overhead CUDA Graph for `<0.1 ms` B=1 online probe inference."""
        dev = self.norm_h13_weight.device
        if dev.type != "cuda":
            raise RuntimeError("capture_cuda_graph requires probe on a CUDA device")
        static_h13 = torch.zeros((batch_size, self.hidden_size), dtype=input_dtype, device=dev)
        static_h37 = torch.zeros((batch_size, self.hidden_size), dtype=input_dtype, device=dev)
        static_sc = torch.zeros((batch_size, self.NUM_SCALARS), dtype=torch.float32, device=dev)
        with ieee_fp32_guard():
            for _ in range(3):
                self.forward(static_h13, static_h37, static_sc)
            torch.cuda.synchronize(dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                p_gt1, p_eq4 = self.forward(static_h13, static_h37, static_sc)
        return g, {
            "h_13": static_h13,
            "h_37_pass1": static_h37,
            "scalars": static_sc,
            "p_gt1": p_gt1,
            "p_eq4": p_eq4,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class HysteresisDecision:
    target_k: int
    action: str  # "hold" | "escalate" | "deescalate" | "fsm_pin"
    need_maintenance_flush: bool
    s_med: float
    s_slow: float
    dwell_tokens: int


class AsymmetricHysteresisController:
    """Asymmetric hysteresis controller + Periodic Deep-KV Maintenance Flush (`W_max=192, tail_keep=32`).

    Escalates rapidly (`s_med >= tau_up` x`esc_confirm` consecutive steps, or immediate 1-step
    bypass on `fsm_decision.pin_k4` / high-confidence spike `p >= tau_fast_up`), cools down
    conservatively (`dwell >= req_dwell`, `s_slow <= tau_down`, `cos(h_37^(3), h_37^(4)) >= 0.96`,
    and `fsm.deesc_armed`), and enforces anti-oscillation dwell (`min_dwell_after_esc`,
    `min_dwell_low`), stepped `4 -> 2 -> 1` cruise (`stepped_cruise`), backfill-budget awareness
    (`max_backfill_frac`), and post-cooldown lock (`+delta_lock`).
    """

    def __init__(
        self,
        *,
        d_min: int = 8,
        tau_up: float = 0.65,
        tau_gt1: float | None = None,
        allow_k2: bool = False,
        esc_confirm: int = 2,
        tau_down: float = 0.25,
        tau_down_gt1: float | None = None,
        cos_converge_min: float = 0.96,
        alpha_med: float = 0.35,
        alpha_slow: float = 0.12,
        ema_alpha: float | None = None,
        tau_fast_up: float | None = None,
        min_dwell_after_esc: int | None = None,
        min_dwell_low: int = 0,
        stepped_cruise: bool = False,
        max_backfill_frac: float = 1.0,
        delta_lock: float = 0.10,
        cooldown_steps: int = 16,
        w_flush_max: int = 192,
        tail_keep: int = 32,
        deesc_floor_k: int = 1,
    ) -> None:
        self.d_min = int(d_min)
        self.tau_up = float(tau_up)
        self.tau_gt1 = None if tau_gt1 is None else float(tau_gt1)
        self.allow_k2 = bool(allow_k2)
        self.esc_confirm = int(esc_confirm)
        self.tau_down = float(tau_down)
        self.tau_down_gt1 = None if tau_down_gt1 is None else float(tau_down_gt1)
        self.cos_converge_min = float(cos_converge_min)
        if ema_alpha is not None:
            ea = max(0.05, min(1.0, float(ema_alpha)))
            self.alpha_med = ea
            self.alpha_slow = min(float(alpha_slow), max(0.05, ea * 0.45))
        else:
            self.alpha_med = float(alpha_med)
            self.alpha_slow = float(alpha_slow)
        self.tau_fast_up = (
            None
            if (tau_fast_up is None or float(tau_fast_up) <= 0.0 or float(tau_fast_up) >= 1.0)
            else float(tau_fast_up)
        )
        self.min_dwell_after_esc = None if min_dwell_after_esc is None else int(min_dwell_after_esc)
        self.min_dwell_low = max(0, int(min_dwell_low))
        self.stepped_cruise = bool(stepped_cruise)
        self.max_backfill_frac = float(max_backfill_frac)
        self.delta_lock = float(delta_lock)
        self.cooldown_steps = int(cooldown_steps)
        self.w_flush_max = int(w_flush_max)
        self.tail_keep = int(tail_keep)
        self.deesc_floor_k = int(deesc_floor_k)
        self.reset()

    def reset(self, initial_k: int = 1) -> None:
        self.current_k: int = int(initial_k)
        self.s_med: float = 0.0
        self.s_slow: float = 0.0
        self.s_med_gt1: float = 0.0
        self.s_slow_gt1: float = 0.0
        self.s_med_eq4: float = 0.0
        self.s_slow_eq4: float = 0.0
        self.dwell_tokens: int = 0
        self.esc_streak: int = 0
        self.esc_k2_streak: int = 0
        self.cooldown_remaining: int = 0
        self.last_transition_was_esc: bool = False
        self.total_tokens_seen: int = 0
        self.total_backfill_tokens: int = 0
        self._initialized: bool = False

    def record_backfill(self, n_tokens: int) -> None:
        """Record actual backfilled tokens for backfill-budget adaptive anti-oscillation dwell."""
        self.total_backfill_tokens += max(0, int(n_tokens))

    def _required_deesc_dwell(self) -> int:
        base = (
            self.min_dwell_after_esc
            if (self.last_transition_was_esc and self.min_dwell_after_esc is not None)
            else self.d_min
        )
        if (
            self.max_backfill_frac < 1.0
            and self.total_tokens_seen >= 64
            and (self.total_backfill_tokens / max(1, self.total_tokens_seen)) > self.max_backfill_frac
        ):
            return min(96, max(base * 2, base + 16))
        return base

    def step(
        self,
        *,
        p_gt1: float,
        p_eq4: float,
        fsm_decision: FSMDecision,
        cos_h37_3_4: float = 1.0,
        unbackfilled_len: int = 0,
    ) -> HysteresisDecision:
        pg1 = float(p_gt1)
        pq4 = float(p_eq4)
        score = max(pg1, pq4)
        if not self._initialized:
            self.s_med = score
            self.s_slow = score
            self.s_med_gt1 = pg1
            self.s_slow_gt1 = pg1
            self.s_med_eq4 = pq4
            self.s_slow_eq4 = pq4
            self._initialized = True
        else:
            self.s_med = self.alpha_med * score + (1.0 - self.alpha_med) * self.s_med
            self.s_slow = self.alpha_slow * score + (1.0 - self.alpha_slow) * self.s_slow
            self.s_med_gt1 = self.alpha_med * pg1 + (1.0 - self.alpha_med) * self.s_med_gt1
            self.s_slow_gt1 = self.alpha_slow * pg1 + (1.0 - self.alpha_slow) * self.s_slow_gt1
            self.s_med_eq4 = self.alpha_med * pq4 + (1.0 - self.alpha_med) * self.s_med_eq4
            self.s_slow_eq4 = self.alpha_slow * pq4 + (1.0 - self.alpha_slow) * self.s_slow_eq4

        self.dwell_tokens += 1
        self.total_tokens_seen += 1
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        action = "hold"
        if fsm_decision.pin_k4:
            if self.current_k < 4:
                self.current_k = 4
                self.dwell_tokens = 0
                self.esc_streak = 0
                self.esc_k2_streak = 0
                self.last_transition_was_esc = True
                action = "fsm_pin"
        elif self.tau_gt1 is None and not self.allow_k2:
            # Classic single-threshold K=1 <-> K=4 hysteresis path
            if self.current_k < 4:
                fast_spike = (self.tau_fast_up is not None) and (score >= self.tau_fast_up - 1e-6)
                eff_tau_up = self.tau_up + (self.delta_lock if self.cooldown_remaining > 0 else 0.0)
                if fast_spike:
                    self.current_k = 4
                    self.dwell_tokens = 0
                    self.esc_streak = 0
                    self.last_transition_was_esc = True
                    action = "escalate"
                elif self.dwell_tokens >= self.min_dwell_low:
                    if self.s_med >= eff_tau_up:
                        self.esc_streak += 1
                    else:
                        self.esc_streak = 0

                    if self.esc_streak >= self.esc_confirm:
                        self.current_k = 4
                        self.dwell_tokens = 0
                        self.esc_streak = 0
                        self.last_transition_was_esc = True
                        action = "escalate"
            else:
                req_dwell = self._required_deesc_dwell()
                if (
                    fsm_decision.deesc_armed
                    and self.dwell_tokens >= req_dwell
                    and self.s_slow <= self.tau_down
                    and cos_h37_3_4 >= self.cos_converge_min
                ):
                    self.current_k = self.deesc_floor_k
                    self.dwell_tokens = 0
                    self.esc_streak = 0
                    self.cooldown_remaining = self.cooldown_steps
                    self.last_transition_was_esc = False
                    action = "deescalate"
        else:
            # CompCRC-consistent 3-level (K=1 / K=2 / K=4) dominance-safe cascade
            t1 = self.tau_up if self.tau_gt1 is None else self.tau_gt1
            t2 = self.tau_up
            lock_add = self.delta_lock if self.cooldown_remaining > 0 else 0.0
            eff_t1 = min(0.99, t1 + lock_add)
            eff_t2 = min(0.99, t2 + lock_add)
            td_gt1 = self.tau_down if self.tau_down_gt1 is None else self.tau_down_gt1

            fast_k4 = (
                (self.tau_fast_up is not None)
                and (pg1 >= max(t1, self.tau_fast_up) - 1e-6)
                and (pq4 >= self.tau_fast_up - 1e-6)
            )
            want_k4 = (self.s_med_gt1 >= eff_t1) and (self.s_med_eq4 >= eff_t2)
            want_k2 = self.allow_k2 and (self.s_med_gt1 >= eff_t1) and (not want_k4)

            if self.current_k < 4:
                if fast_k4:
                    self.current_k = 4
                    self.dwell_tokens = 0
                    self.esc_streak = 0
                    self.esc_k2_streak = 0
                    self.last_transition_was_esc = True
                    action = "escalate"
                else:
                    can_esc_noncat = self.dwell_tokens >= self.min_dwell_low
                    if can_esc_noncat and want_k4:
                        self.esc_streak += 1
                        self.esc_k2_streak = 0
                    elif can_esc_noncat and want_k2 and self.current_k < 2:
                        self.esc_k2_streak += 1
                        self.esc_streak = 0
                    else:
                        self.esc_streak = 0
                        self.esc_k2_streak = 0

                    if self.esc_streak >= self.esc_confirm:
                        self.current_k = 4
                        self.dwell_tokens = 0
                        self.esc_streak = 0
                        self.esc_k2_streak = 0
                        self.last_transition_was_esc = True
                        action = "escalate"
                    elif self.current_k == 1 and self.esc_k2_streak >= self.esc_confirm:
                        self.current_k = 2
                        self.dwell_tokens = 0
                        self.esc_streak = 0
                        self.esc_k2_streak = 0
                        self.last_transition_was_esc = True
                        action = "escalate"
                    elif (
                        self.current_k == 2
                        and self.deesc_floor_k == 1
                        and fsm_decision.deesc_armed
                        and self.dwell_tokens >= self._required_deesc_dwell()
                        and self.s_slow_gt1 <= td_gt1
                    ):
                        self.current_k = 1
                        self.dwell_tokens = 0
                        self.esc_streak = 0
                        self.esc_k2_streak = 0
                        self.cooldown_remaining = self.cooldown_steps
                        self.last_transition_was_esc = False
                        action = "deescalate"
            else:
                # Currently at K=4 -> cool down when probe indicates K=4 is no longer needed
                req_dwell = self._required_deesc_dwell()
                low_k4 = (self.s_slow_eq4 <= self.tau_down) or (self.s_slow_gt1 < t1 and self.s_slow_gt1 <= td_gt1)
                if (
                    fsm_decision.deesc_armed
                    and self.dwell_tokens >= req_dwell
                    and low_k4
                    and cos_h37_3_4 >= self.cos_converge_min
                ):
                    if self.allow_k2 and (self.stepped_cruise or self.s_slow_gt1 > td_gt1 or self.deesc_floor_k >= 2):
                        # Stepped 4 -> 2 -> 1 cruise: always land on Deep-Anchor K=2 first!
                        self.current_k = 2
                    else:
                        self.current_k = self.deesc_floor_k
                    self.dwell_tokens = 0
                    self.esc_streak = 0
                    self.esc_k2_streak = 0
                    self.cooldown_remaining = self.cooldown_steps
                    self.last_transition_was_esc = False
                    action = "deescalate"

        need_flush = (self.current_k < 4) and (unbackfilled_len >= self.w_flush_max)
        return HysteresisDecision(
            target_k=self.current_k,
            action=action,
            need_maintenance_flush=need_flush,
            s_med=self.s_med,
            s_slow=self.s_slow,
            dwell_tokens=self.dwell_tokens,
        )


@dataclass
class SBOKDecision:
    accepted_count: int
    first_reject_idx: int | None
    gate_reasons: list[str]
    final_deficit: float
    consecutive_relaxed: int
    relaxed_accept_indices: list[int]


class FourGateSBOKVerifier:
    """4-Gate Speculative-Bounded-Out-of-Distribution (SBOK) Relaxed Verifier.

    Gates:
      - Gate 0 (Lossless Fast-Pass): `p(x) >= q(x)` (or `u <= p(x)/q(x)` when stochastic)
        or greedy match -> accept, decay ledger `D <- 0.90 * D`, reset `c_rel <- 0`.
      - Gate 1 (Red-Zone & Low-Entropy Shield): reject immediately if token is in static
        Red-Zone set (digits/operators/delimiters/tags) OR normalized entropy `H_norm < 0.25`.
      - Gate 2 (Fork-Aware Margin, Overshoot Ceiling, Stepwise Deficit & Top-64 KL):
        * `p(x) >= kappa * p_max` (`kappa = 0.35` in high-H fork regime, `0.20` otherwise)
        * Overshoot ceiling `q(x) / p(x) <= 1 / 0.35` (`~2.8571`)
        * Stepwise deficit `-log p(x) <= 2.5`
        * Top-64 truncated KL `KL_top64(p || q) <= 1.5`
      - Gate 3 (Discounted Deficit Ledger + Consecutive Relaxed Cap + Lookahead Veto):
        * `0.90 * D - log p(x) <= 3.0`
        * `c_rel <= 4`
        * Lookahead veto: if `>= 2` Gate-2 failures occur in the next `W = 6` positions,
          retroactively veto at current index `i`.
    """

    def __init__(
        self,
        *,
        red_zone_ids: Sequence[int] = (),
        tau_h_norm: float = 0.25,
        fork_h_norm: float = 0.50,
        kappa_fork: float = 0.35,
        kappa_mid: float = 0.20,
        overshoot_ell: float = 0.35,
        max_step_nll: float = 2.5,
        max_top64_kl: float = 1.5,
        ledger_rho: float = 0.90,
        max_deficit: float = 3.0,
        max_consec_relaxed: int = 4,
        lookahead_window: int = 6,
        lookahead_veto_fails: int = 2,
        eps: float = 1e-12,
    ) -> None:
        self.red_zone_ids = frozenset(int(x) for x in red_zone_ids)
        self.tau_h_norm = float(tau_h_norm)
        self.fork_h_norm = float(fork_h_norm)
        self.kappa_fork = float(kappa_fork)
        self.kappa_mid = float(kappa_mid)
        self.overshoot_ell = float(overshoot_ell)
        self.max_overshoot = 1.0 / self.overshoot_ell  # 2.857142...
        self.max_step_nll = float(max_step_nll)
        self.max_top64_kl = float(max_top64_kl)
        self.ledger_rho = float(ledger_rho)
        self.max_deficit = float(max_deficit)
        self.max_consec_relaxed = int(max_consec_relaxed)
        self.lookahead_window = int(lookahead_window)
        self.lookahead_veto_fails = int(lookahead_veto_fails)
        self.eps = float(eps)

    def _gate2_check(
        self,
        tok: int,
        p_row: torch.Tensor,
        q_row: torch.Tensor,
        h_norm: float,
    ) -> tuple[bool, str]:
        p_tok = float(p_row[tok].item())
        q_tok = float(q_row[tok].item())
        p_max = float(p_row.max().item())

        kappa = self.kappa_fork if h_norm >= self.fork_h_norm else self.kappa_mid
        if p_tok < kappa * p_max:
            return False, "gate2_margin"

        overshoot = q_tok / max(p_tok, self.eps)
        if overshoot > self.max_overshoot + 1e-7:
            return False, "gate2_overshoot"

        nll = -math.log(max(p_tok, self.eps))
        if nll > self.max_step_nll:
            return False, "gate2_nll"

        k_top = min(64, p_row.shape[-1])
        top_p, top_idx = torch.topk(p_row, k=k_top)
        top_q = q_row.index_select(0, top_idx)
        top_p_norm = top_p / top_p.sum().clamp(min=self.eps)
        top_q_norm = top_q / top_q.sum().clamp(min=self.eps)
        kl_64 = float((top_p_norm * (torch.log(top_p_norm.clamp(min=self.eps)) - torch.log(top_q_norm.clamp(min=self.eps)))).sum().item())
        if kl_64 > self.max_top64_kl:
            return False, "gate2_top64_kl"

        return True, "gate2_pass"

    @torch.no_grad()
    def verify(
        self,
        draft_tokens: Sequence[int],
        q_probs: torch.Tensor,
        p_probs: torch.Tensor,
        *,
        uniforms: Sequence[float] | None = None,
        initial_deficit: float = 0.0,
        initial_consec_relaxed: int = 0,
    ) -> SBOKDecision:
        """Verify a draft block `[0..gamma-1]` through Gates 0 -> 1 -> 2 -> 3."""
        gamma = len(draft_tokens)
        pf = p_probs.float()
        qf = q_probs.float()
        vocab = pf.shape[-1]
        log_v = math.log(max(2, vocab))

        # Precompute per-step normalized entropy & Gate-2 status for O(gamma) lookahead veto
        h_norms: list[float] = []
        g2_ok: list[bool] = []
        g2_reason: list[str] = []
        for i in range(gamma):
            pr = pf[i]
            h_i = float(-(pr * torch.log(pr.clamp(min=self.eps))).sum().item())
            hn = h_i / log_v
            h_norms.append(hn)
            ok2, rsn2 = self._gate2_check(int(draft_tokens[i]), pr, qf[i], hn)
            g2_ok.append(ok2)
            g2_reason.append(rsn2)

        D = float(initial_deficit)
        c_rel = int(initial_consec_relaxed)
        reasons: list[str] = []
        relaxed_indices: list[int] = []

        for i in range(gamma):
            tok = int(draft_tokens[i])
            pr = pf[i]
            qr = qf[i]
            p_tok = float(pr[tok].item())
            q_tok = float(qr[tok].item())
            v_star = int(torch.argmax(pr).item())

            # Gate 0: Lossless Fast-Pass
            if uniforms is not None:
                lossless_pass = float(uniforms[i]) <= min(1.0, p_tok / max(q_tok, self.eps))
            else:
                lossless_pass = (tok == v_star) or (p_tok >= q_tok - 1e-12)

            if lossless_pass:
                D = self.ledger_rho * D
                c_rel = 0
                reasons.append("gate0_lossless")
                continue

            # Gate 1: Red-Zone & Low-Entropy Exactness Shield
            if tok in self.red_zone_ids:
                reasons.append("gate1_red_zone")
                return SBOKDecision(i, i, reasons, D, c_rel, relaxed_indices)
            if h_norms[i] < self.tau_h_norm:
                reasons.append("gate1_low_entropy")
                return SBOKDecision(i, i, reasons, D, c_rel, relaxed_indices)

            # Gate 2: Fork-aware margin + overshoot + step NLL + Top-64 KL
            if not g2_ok[i]:
                reasons.append(g2_reason[i])
                return SBOKDecision(i, i, reasons, D, c_rel, relaxed_indices)

            # Gate 3: Discounted Deficit Ledger + Consecutive Relaxed Cap + Lookahead Veto
            nll = -math.log(max(p_tok, self.eps))
            D_next = self.ledger_rho * D + nll
            c_rel_next = c_rel + 1
            if D_next > self.max_deficit:
                reasons.append("gate3_deficit")
                return SBOKDecision(i, i, reasons, D, c_rel, relaxed_indices)
            if c_rel_next > self.max_consec_relaxed:
                reasons.append("gate3_consec_cap")
                return SBOKDecision(i, i, reasons, D, c_rel, relaxed_indices)

            # Lookahead veto: >= 2 Gate-2 failures in next W=6 positions
            la_end = min(gamma, i + 1 + self.lookahead_window)
            la_fails = sum(1 for j in range(i + 1, la_end) if not g2_ok[j])
            if la_fails >= self.lookahead_veto_fails:
                reasons.append("gate3_lookahead_veto")
                return SBOKDecision(i, i, reasons, D, c_rel, relaxed_indices)

            D = D_next
            c_rel = c_rel_next
            relaxed_indices.append(i)
            reasons.append("gate3_relaxed_accept")

        return SBOKDecision(gamma, None, reasons, D, c_rel, relaxed_indices)


@dataclass
class JuDiSVBDecision:
    accepted_count: int
    accept_idx: int          # accepted_count - 1 (in {-1, 0, ..., M-1})
    first_reject_idx: int | None
    reject_reason: str | None
    per_token_kl: list[float]


class JuDiStrictMaskSVB:
    """Selective Verify-on-Backfill (JuDi Strict-Mask SVB).

    Verifies drafted `K=1` tokens against `K=4` backfill target probabilities:
      1. Strict exact-match mask whenever `P_4(v*) > p_strict_mask` (`0.90`).
      2. Tight token-level KL gate `KL(P_4 || Q_1) <= tau_kl` (`0.004`).
    Triggers exact `AnchorReadOnlyWYCommit.commit_prefix(buf, a - 1)` rollback to first
    rejected index `a`.
    """

    def __init__(
        self,
        *,
        p_strict_mask: float = 0.90,
        tau_kl: float = 0.004,
        eps: float = 1e-12,
    ) -> None:
        self.p_strict_mask = float(p_strict_mask)
        self.tau_kl = float(tau_kl)
        self.eps = float(eps)

    @torch.no_grad()
    def verify(
        self,
        draft_tokens: Sequence[int],
        q_probs: torch.Tensor,
        p_probs: torch.Tensor,
    ) -> JuDiSVBDecision:
        m = len(draft_tokens)
        pf = p_probs.float()
        qf = q_probs.float()
        kls: list[float] = []

        for i in range(m):
            pr = pf[i]
            qr = qf[i]
            v_star = int(torch.argmax(pr).item())
            p_star = float(pr[v_star].item())
            kl_i = float(
                (pr * (torch.log(pr.clamp(min=self.eps)) - torch.log(qr.clamp(min=self.eps)))).sum().item()
            )
            kls.append(kl_i)

            if p_star > self.p_strict_mask and int(draft_tokens[i]) != v_star:
                return JuDiSVBDecision(
                    accepted_count=i,
                    accept_idx=i - 1,
                    first_reject_idx=i,
                    reject_reason="strict_mask_mismatch",
                    per_token_kl=kls,
                )
            if kl_i > self.tau_kl:
                return JuDiSVBDecision(
                    accepted_count=i,
                    accept_idx=i - 1,
                    first_reject_idx=i,
                    reject_reason="kl_exceeded",
                    per_token_kl=kls,
                )

        return JuDiSVBDecision(
            accepted_count=m,
            accept_idx=m - 1,
            first_reject_idx=None,
            reject_reason=None,
            per_token_kl=kls,
        )


# =============================================================================
# Section E: Three-Lane Piggybacked Continuous Depth Batching Scheduler
# =============================================================================

class RequestLane(str, Enum):
    FAST_K1 = "Q_fast"
    DEEP_STAGGERED = "Q_deep"
    BACKFILLING = "Q_backfill"
    FINISHED = "FINISHED"


@dataclass
class ScheduledRequest:
    """Scheduler-managed wrapper around `SDLRequestState` supporting staggered & peeled execution."""

    req: SDLRequestState
    lane: RequestLane
    next_token_id: int
    max_new_tokens: int
    emitted_tokens: list[int] = field(default_factory=list)
    # Staggered Q_deep state (1 Core stage per tick)
    deep_stage_idx: int = 0
    deep_h_in: torch.Tensor | None = None
    deep_state: torch.Tensor | None = None
    # Peeled Q_backfill state (M_wy=16 quanta, 1 Core pass per tick)
    bf_target_k: int = 4
    bf_cursor: int = 0
    bf_total_tokens: int = 0
    bf_quantum_len: int = 0
    bf_pass_idx: int = 0
    bf_h_slice: torch.Tensor | None = None
    bf_state_buf: torch.Tensor | None = None
    bf_staged_cache: dict[str, Any] | None = None
    bf_wait_ticks: int = 0
    # Optional deterministic schedule hook `(emitted_count, req) -> ("escalate", target_k) | ("deescalate", None) | None`
    policy_hook: Callable[[int, SDLRequestState], tuple[str, int | None] | None] | None = None


@dataclass
class TickTelemetry:
    tick_idx: int
    fast_tokens: int
    deep_tokens: int
    bf_tokens: int
    core_weight_reads: int
    emitted_req_ids: list[str]
    promoted_req_ids: list[str]


@dataclass
class SchedulerSummary:
    mode: str
    hardware_profile: str
    b_bf_cap: int
    total_ticks: int
    total_core_weight_reads: int
    weight_amplification_ratio: float
    max_bf_tokens_in_tick: int
    ticks: list[TickTelemetry]
    emitted_by_req: dict[str, list[int]]


class ThreeLaneCDBScheduler:
    """Three-Lane Piggybacked Continuous Depth Batching (CDB) Scheduler.

    Lanes:
      - `Q_fast`: `K=1` / `mode_b` requests (1 Core pass every tick, emits 1 token/tick).
      - `Q_deep`: tick-staggered `K in {2, 4}` requests (1 Core stage/tick, emits on final stage).
      - `Q_backfill`: peeled upward backfill sliced in `M_wy=16` quanta bounded by hardware
        `B_bf_cap` (`32` M5 Pro / `64` L4 / `128` A100-H100 / `16` gfx906) and affine tick-slack.

    Modes:
      - `piggybacked_3lane`: all 3 lanes share ONE single Core weight fetch per tick (`1.00x`
        Core weight amplification!).
      - `coalesced_wave`: optional `W=16 x C_bf=4` coalesced backfill wave mode for A/B testing.
    """

    def __init__(
        self,
        engine: SDLEngine,
        *,
        hardware_profile: str = "m5_pro",
        b_bf_cap: int | None = None,
        tick_token_budget: int | None = None,
        m_wy: int = SDL_M_WY,
        mode: str = "piggybacked_3lane",
        wave_chunk: int = SDL_M_WY,
        wave_concurrency: int = 4,
        wave_max_wait_ticks: int = 4,
    ) -> None:
        if mode not in ("piggybacked_3lane", "coalesced_wave"):
            raise ValueError(f"mode must be 'piggybacked_3lane' or 'coalesced_wave', got {mode!r}")
        self.engine = engine
        self.hardware_profile = hardware_profile
        self.b_bf_cap = int(b_bf_cap if b_bf_cap is not None else HARDWARE_BF_CAPS[hardware_profile])
        self.m_wy = int(m_wy)
        self.mode = mode
        self.wave_chunk = int(wave_chunk)
        self.wave_concurrency = int(wave_concurrency)
        self.wave_max_wait_ticks = int(wave_max_wait_ticks)
        # Affine tick-slack total budget: defaults to `b_bf_cap + 16` so Q_fast+Q_deep + Q_backfill
        # smoothly share the compute ridge while strictly enforcing `bf_tokens <= b_bf_cap`.
        self.tick_token_budget = int(tick_token_budget if tick_token_budget is not None else (self.b_bf_cap + 16))
        self.requests: list[ScheduledRequest] = []
        self._tick_idx: int = 0

    def add_request(
        self,
        req: SDLRequestState,
        *,
        first_token_id: int,
        max_new_tokens: int,
        policy_hook: Callable[[int, SDLRequestState], tuple[str, int | None] | None] | None = None,
    ) -> ScheduledRequest:
        lane = RequestLane.FAST_K1 if req.active_k == 1 else RequestLane.DEEP_STAGGERED
        sr = ScheduledRequest(
            req=req,
            lane=lane,
            next_token_id=int(first_token_id),
            max_new_tokens=int(max_new_tokens),
            policy_hook=policy_hook,
        )
        self.requests.append(sr)
        return sr

    def enqueue_escalation(self, sr: ScheduledRequest, *, target_k: int = 4) -> None:
        """Transition a `FAST_K1` / `K=2` request into peeled `Q_backfill`."""
        m = len(sr.req.h13_ring)
        if m == 0:
            sr.req.active_k = target_k
            sr.lane = RequestLane.DEEP_STAGGERED
            sr.deep_stage_idx = 0
            return
        sr.lane = RequestLane.BACKFILLING
        sr.bf_target_k = int(target_k)
        sr.bf_cursor = 0
        sr.bf_total_tokens = m
        sr.bf_quantum_len = 0
        sr.bf_pass_idx = 0
        sr.bf_h_slice = None
        sr.bf_state_buf = None
        sr.bf_staged_cache = self.engine._build_staged_backfill_cache(sr.req, target_k=target_k)
        sr.bf_wait_ticks = 0

    def _apply_policy_hook(self, sr: ScheduledRequest) -> None:
        if sr.policy_hook is None or sr.lane == RequestLane.FINISHED:
            return
        cmd = sr.policy_hook(len(sr.emitted_tokens), sr.req)
        if cmd is None:
            return
        action, arg = cmd
        if action == "escalate":
            self.enqueue_escalation(sr, target_k=int(arg or 4))
        elif action == "deescalate":
            res = self.engine.deescalate(sr.req, force_immediate=True)
            if res.get("deescalated"):
                sr.lane = RequestLane.FAST_K1 if sr.req.active_k == 1 else RequestLane.DEEP_STAGGERED
                sr.deep_stage_idx = 0
                sr.deep_h_in = None
                sr.deep_state = None

    @torch.no_grad()
    def _step_backfill_pass(self, sr: ScheduledRequest, quantum_cap: int) -> tuple[int, bool]:
        """Advance one Core pass of a peeled `M_wy=16` backfill quantum.

        Returns `(tokens_processed, promoted_to_deep)`.
        """
        assert sr.bf_staged_cache is not None
        if sr.bf_pass_idx == 0:
            rem = sr.bf_total_tokens - sr.bf_cursor
            q_len = min(self.m_wy, rem, quantum_cap)
            if q_len <= 0:
                return 0, False
            sr.bf_quantum_len = q_len
            sr.bf_h_slice = sr.req.h13_ring.get_slice(
                sr.bf_cursor, q_len, dtype=self.engine.model_dtype
            )
            sr.bf_state_buf = sr.bf_h_slice
        else:
            if sr.bf_quantum_len > quantum_cap:
                return 0, False

        assert sr.bf_h_slice is not None and sr.bf_state_buf is not None
        self.engine.model.set_gdp_chunked(True, self.m_wy)
        with ieee_fp32_guard():
            sr.bf_state_buf = self.engine.model._run_recurrent_loop(
                sr.bf_state_buf,
                sr.bf_h_slice,
                sr.bf_target_k,
                sr.bf_pass_idx,
                kv_mode="per_loop",
                cache=sr.bf_staged_cache,
            )

        tokens_done = sr.bf_quantum_len
        sr.bf_pass_idx += 1

        if sr.bf_pass_idx == sr.bf_target_k:
            # Final Core pass of this quantum -> sync Coda (strictly NO lm_head!)
            with ieee_fp32_guard():
                self.engine.model._run_output_block(
                    sr.bf_state_buf, sr.bf_target_k, cache=sr.bf_staged_cache
                )
            sr.bf_cursor += sr.bf_quantum_len
            sr.bf_pass_idx = 0
            sr.bf_quantum_len = 0
            sr.bf_h_slice = None
            sr.bf_state_buf = None

            if sr.bf_cursor >= sr.bf_total_tokens:
                self.engine._promote_staged_cache(sr.req, sr.bf_staged_cache, target_k=sr.bf_target_k)
                if sr.bf_target_k == 4:
                    sr.req.h13_ring.clear()
                sr.req.upward_backfill_count += 1
                sr.req.upward_backfill_tokens += sr.bf_total_tokens
                sr.bf_staged_cache = None
                sr.lane = RequestLane.DEEP_STAGGERED
                sr.deep_stage_idx = 0
                return tokens_done, True

        return tokens_done, False

    @torch.no_grad()
    def step_tick(self) -> TickTelemetry:
        """Execute ONE scheduler tick across `Q_fast`, `Q_deep`, and `Q_backfill`."""
        self._tick_idx += 1
        q_fast = [sr for sr in self.requests if sr.lane == RequestLane.FAST_K1]
        q_deep = [sr for sr in self.requests if sr.lane == RequestLane.DEEP_STAGGERED]
        q_bf = [sr for sr in self.requests if sr.lane == RequestLane.BACKFILLING]

        emitted: list[str] = []
        promoted: list[str] = []
        fast_toks = 0
        deep_toks = 0
        bf_toks = 0

        # 1. Q_fast lane: 1 Core pass + Coda + lm_head per active K=1 request
        for sr in q_fast:
            logits, _ = self.engine.step_token(
                sr.req,
                sr.next_token_id,
                enable_mode_b_fallback=False,
                enable_maintenance_flush=False,
            )
            nxt = int(torch.argmax(logits, dim=-1).item())
            sr.emitted_tokens.append(nxt)
            sr.next_token_id = nxt
            emitted.append(sr.req.request_id)
            fast_toks += 1
            if len(sr.emitted_tokens) >= sr.max_new_tokens:
                sr.lane = RequestLane.FINISHED
            else:
                self._apply_policy_hook(sr)

        # 2. Q_deep lane: tick-staggered 1 Core stage/tick per active K in {2, 4} request
        for sr in q_deep:
            k = sr.req.active_k
            if sr.deep_stage_idx == 0:
                inp = torch.tensor([[sr.next_token_id]], dtype=torch.long, device=self.engine.device)
                sr.deep_h_in = self.engine._run_prelude_token(sr.req, inp)
                sr.req.seq_len += 1
                sr.deep_state = sr.deep_h_in
            assert sr.deep_h_in is not None and sr.deep_state is not None
            with ieee_fp32_guard():
                sr.deep_state = self.engine.model._run_recurrent_loop(
                    sr.deep_state,
                    sr.deep_h_in,
                    k,
                    sr.deep_stage_idx,
                    kv_mode="per_loop",
                    cache=sr.req.active_cache,
                )
            deep_toks += 1
            sr.deep_stage_idx += 1

            if sr.deep_stage_idx == k:
                with ieee_fp32_guard():
                    xo = self.engine.model._run_output_block(
                        sr.deep_state, k, cache=sr.req.active_cache
                    )
                    hidden = self.engine.model.norm_f(xo)
                    logits = d2t._decode_linear(self.engine.model.lm_head, hidden)[:, -1, :]
                nxt = int(torch.argmax(logits, dim=-1).item())
                sr.emitted_tokens.append(nxt)
                sr.next_token_id = nxt
                sr.deep_stage_idx = 0
                sr.deep_h_in = None
                sr.deep_state = None
                emitted.append(sr.req.request_id)
                if len(sr.emitted_tokens) >= sr.max_new_tokens:
                    sr.lane = RequestLane.FINISHED
                else:
                    self._apply_policy_hook(sr)

        # 3. Q_backfill lane: peeled M_wy=16 quanta bounded by hardware B_bf_cap & affine tick-slack
        if q_bf:
            for sr in q_bf:
                sr.bf_wait_ticks += 1

            if self.mode == "coalesced_wave":
                # Coalesced W=16 x C_bf=4 wave mode: wait for wave_concurrency or max_wait_ticks
                in_flight = any(sr.bf_pass_idx > 0 or sr.bf_cursor > 0 for sr in q_bf)
                oldest_wait = max(sr.bf_wait_ticks for sr in q_bf)
                should_drain = in_flight or (len(q_bf) >= self.wave_concurrency) or (oldest_wait >= self.wave_max_wait_ticks)
                if should_drain:
                    wave_budget = min(self.b_bf_cap, self.wave_chunk * self.wave_concurrency)
                    rem_budget = wave_budget
                    for sr in q_bf[: self.wave_concurrency]:
                        if rem_budget <= 0:
                            break
                        used, did_promote = self._step_backfill_pass(sr, min(self.wave_chunk, rem_budget))
                        bf_toks += used
                        rem_budget -= used
                        if did_promote:
                            promoted.append(sr.req.request_id)
            else:
                # Piggybacked 3-Lane CDB: affine tick-slack budget strictly capped by B_bf_cap
                if (fast_toks + deep_toks) == 0:
                    bf_budget = self.b_bf_cap
                else:
                    slack = max(0, self.tick_token_budget - (fast_toks + deep_toks))
                    bf_budget = min(self.b_bf_cap, slack)

                # Prioritize in-flight pass continuations, then FIFO waiters
                ordered_bf = sorted(q_bf, key=lambda r: (0 if r.bf_pass_idx > 0 else 1, -r.bf_wait_ticks))
                rem_budget = bf_budget
                for sr in ordered_bf:
                    if rem_budget <= 0:
                        break
                    used, did_promote = self._step_backfill_pass(sr, rem_budget)
                    bf_toks += used
                    rem_budget -= used
                    if did_promote:
                        promoted.append(sr.req.request_id)

        # In piggybacked_3lane mode, all 3 lanes ride ONE Core weight fetch per active tick (1.00x amp).
        # In coalesced_wave mode, a separate wave launch counts an extra Core weight read when both
        # decode lanes and a backfill wave execute on the same tick.
        if (fast_toks + deep_toks + bf_toks) == 0:
            core_reads = 0
        elif self.mode == "coalesced_wave" and bf_toks > 0 and (fast_toks + deep_toks) > 0:
            core_reads = 2
        else:
            core_reads = 1

        return TickTelemetry(
            tick_idx=self._tick_idx,
            fast_tokens=fast_toks,
            deep_tokens=deep_toks,
            bf_tokens=bf_toks,
            core_weight_reads=core_reads,
            emitted_req_ids=emitted,
            promoted_req_ids=promoted,
        )

    @torch.no_grad()
    def run_to_completion(self, *, max_ticks: int = 2000) -> SchedulerSummary:
        ticks: list[TickTelemetry] = []
        active_ticks = 0
        total_reads = 0
        max_bf = 0

        for _ in range(max_ticks):
            if all(sr.lane == RequestLane.FINISHED for sr in self.requests):
                break
            tel = self.step_tick()
            ticks.append(tel)
            if (tel.fast_tokens + tel.deep_tokens + tel.bf_tokens) > 0:
                active_ticks += 1
            total_reads += tel.core_weight_reads
            if tel.bf_tokens > max_bf:
                max_bf = tel.bf_tokens

        amp = (total_reads / active_ticks) if active_ticks > 0 else 1.0
        return SchedulerSummary(
            mode=self.mode,
            hardware_profile=self.hardware_profile,
            b_bf_cap=self.b_bf_cap,
            total_ticks=len(ticks),
            total_core_weight_reads=total_reads,
            weight_amplification_ratio=amp,
            max_bf_tokens_in_tick=max_bf,
            ticks=ticks,
            emitted_by_req={sr.req.request_id: list(sr.emitted_tokens) for sr in self.requests},
        )


# =============================================================================
# Section F: Batched SDL Engine (Zero-Copy Prefix-Descending Single-Sweep CDB)
# =============================================================================

@dataclass
class BatchedSDLStream:
    """Per-stream container managed by `BatchedSDLEngine`."""

    req: SDLRequestState
    order_idx: int
    fsm: StructuralFSM | None = None
    hyst: AsymmetricHysteresisController | None = None
    ema_surprisal: float = 0.0
    prev_core_gdp_ssm: dict[int, torch.Tensor] = field(default_factory=dict)


class BatchedSDLEngine:
    """Batched Super Dynamic Looping Engine (`B >= 1`) layered directly on `Dory2ForCausalLM`'s
    Zero-Copy Prefix-Descending Single-Sweep Mixed-Depth Decode + `triton_gqa_decode`.

    Each concurrent stream owns an independent:
      - `active_k in {1, 2, 4}` and `deesc_mode` (`mode_c_k2`, `mode_b`, `dual_track_k1`, `mode_c_k2_native`)
      - `H13RingBuffer` (unconditioned Prelude exits — NEVER recomputed on upward backfill)
      - Shadow `K=4` / Coda anchor snapshots & dormant deep slots (`t >= active_k`)
      - Optional per-stream `StructuralFSM` & `AsymmetricHysteresisController`

    Steady-state decode runs ONE single-sweep forward pass per step across all active streams:
      1. Prelude `L0..L13` ONCE across all `B` streams.
      2. Core `t = 0 .. k_max - 1` on contiguous descending prefix `[:m_t]` (`m_t = #{b : active_k[b] > t}`).
      3. Coda `L38..L51` ONCE across all `B` streams.
      4. `norm_f` + `lm_head` ONCE across all `B` streams.

    The prefix-compacted batched cache stays resident in place across steady-state decode steps
    (zero unstack/restack) and only re-packs when a stream joins, escalates, or de-escalates.
    EOS stream removal compacts in place via `model.slice_cache` (zero restack, immediately
    trimming dead left-pad KV columns and reclaiming VRAM of finished deeper-loop slots).
    """

    def __init__(
        self,
        model: d2t.Dory2ForCausalLM,
        *,
        m_wy: int = SDL_M_WY,
        ring_capacity: int = 256,
        ring_dtype: torch.dtype | None = None,
    ) -> None:
        self.engine = SDLEngine(model, m_wy=m_wy, ring_capacity=ring_capacity, ring_dtype=ring_dtype)
        self.model = model
        self.device = self.engine.device
        self.model_dtype = self.engine.model_dtype

        self._streams: dict[str, BatchedSDLStream] = {}
        self._next_order_idx: int = 0
        self._ordered_req_ids: list[str] = []
        self._batched_cache: dict[str, Any] | None = None
        self._cache_dirty: bool = True

        # Telemetry counters
        self.total_single_sweep_steps: int = 0
        self.total_core_stream_passes: int = 0
        self.total_uniform_k4_passes: int = 0
        self.cache_rebuild_count: int = 0
        self.total_backfill_wall_s: float = 0.0
        self.total_rebuild_wall_s: float = 0.0
        self._prev_core_ssm_batch: dict[int, torch.Tensor] = {}

        # Precompute static max forget-gate flush for Rank32DualTapTriggerProbe scalar #6
        flush_vals: list[float] = []
        for li in self.engine.core_gdp_indices:
            ly_gdp = self.model.layers[li].mixer
            a_log_exp = -torch.exp(ly_gdp.A_log.float().clamp(max=20.0))
            sp = F.softplus(ly_gdp.dt_bias.float())
            g_nom = torch.exp((a_log_exp * sp).clamp(min=-1e4))
            flush_vals.append(float((1.0 - g_nom).max().item()))
        self._max_forget_flush_const: float = max(flush_vals) if flush_vals else 0.0

    @property
    def num_active(self) -> int:
        return len(self._streams)

    @property
    def active_request_ids(self) -> list[str]:
        if not self._cache_dirty and self._ordered_req_ids:
            return list(self._ordered_req_ids)
        return sorted(
            self._streams.keys(),
            key=lambda rid: (-self._streams[rid].req.active_k, self._streams[rid].order_idx),
        )

    @property
    def active_depths(self) -> dict[str, int]:
        return {rid: s.req.active_k for rid, s in self._streams.items()}

    def get_stream(self, request_id: str) -> BatchedSDLStream:
        return self._streams[request_id]

    def get_request(self, request_id: str, *, sync_cache: bool = False) -> SDLRequestState:
        if sync_cache and self._batched_cache is not None and not self._cache_dirty:
            row = self._ordered_req_ids.index(request_id)
            self._sync_stream_from_batched_cache(row, self._streams[request_id].req)
        return self._streams[request_id].req

    def _active_keys_for(self, active_k: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Return `(gdp_keys, attn_keys)` that participate in active decode for depth `active_k`."""
        gdp_keys: list[tuple[int, int]] = [(i, 0) for i in self.engine.prelude_gdp_indices]
        attn_keys: list[tuple[int, int]] = [(i, 0) for i in self.engine.prelude_attn_indices]
        for t in range(int(active_k)):
            for i in self.engine.core_gdp_indices:
                gdp_keys.append((i, t))
            for i in self.engine.core_attn_indices:
                attn_keys.append((i, t))
        gdp_keys.extend((i, 0) for i in self.engine.coda_gdp_indices)
        attn_keys.extend((i, 0) for i in self.engine.coda_attn_indices)
        return gdp_keys, attn_keys

    def _export_active_cache_view(self, req: SDLRequestState) -> dict[str, Any]:
        """Export a `B=1` cache view containing ONLY keys active at `req.active_k`.

        Dormant deep-anchor slots (`t >= req.active_k`) remain safely untouched on `req.active_cache`
        so future exact upward backfill (`1->4`, `2->4`) stays algebraically lossless.
        """
        gdp_keys, attn_keys = self._active_keys_for(req.active_k)
        gdp_view: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        attn_view: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        for k in gdp_keys:
            if k in req.active_cache["gdp"]:
                gdp_view[k] = req.active_cache["gdp"][k]
        for k in attn_keys:
            if k in req.active_cache["attn"]:
                attn_view[k] = req.active_cache["attn"][k]
        return {"gdp": gdp_view, "attn": attn_view, "kv_valid_mask": None}

    def _sync_stream_from_batched_cache(self, row: int, req: SDLRequestState) -> None:
        """Extract row `row` from `self._batched_cache` back into `req.active_cache` (active keys only).

        Strips left-padding (`kv_pad_lens[row]`) from Attention KV caches and leaves any dormant
        `t >= req.active_k` anchor slots in `req.active_cache` completely untouched.
        """
        bc = self._batched_cache
        if bc is None:
            return
        gdp_keys, attn_keys = self._active_keys_for(req.active_k)
        pad_lens: list[int] = bc.get("kv_pad_lens") or []
        pad = int(pad_lens[row]) if row < len(pad_lens) else 0

        for k in gdp_keys:
            slot = bc["gdp"].get(k)
            if slot is None or row >= int(slot["ssm"].shape[0]):
                continue
            if int(slot["ssm"].shape[0]) == 1 and row == 0:
                req.active_cache["gdp"][k] = {"conv": slot["conv"], "ssm": slot["ssm"]}
            else:
                req.active_cache["gdp"][k] = {
                    "conv": slot["conv"][row : row + 1].contiguous(),
                    "ssm": slot["ssm"][row : row + 1].contiguous(),
                }
        for k in attn_keys:
            slot = bc["attn"].get(k)
            if slot is None or row >= int(slot["k"].shape[0]):
                continue
            if int(slot["k"].shape[0]) == 1 and row == 0 and pad == 0:
                req.active_cache["attn"][k] = {"k": slot["k"], "v": slot["v"]}
            else:
                req.active_cache["attn"][k] = {
                    "k": slot["k"][row : row + 1, :, pad:, :].contiguous(),
                    "v": slot["v"][row : row + 1, :, pad:, :].contiguous(),
                }

    def _sync_all_and_release_batched_cache(self) -> None:
        if self._batched_cache is not None:
            t_sync0 = time.perf_counter()
            for row, rid in enumerate(self._ordered_req_ids):
                st = self._streams.get(rid)
                if st is not None:
                    self._sync_stream_from_batched_cache(row, st.req)
            self._batched_cache = None
            self._prev_core_ssm_batch.clear()
            self.total_rebuild_wall_s += time.perf_counter() - t_sync0
        self._cache_dirty = True

    def _ensure_batched_cache(self) -> bool:
        """Ensure `self._batched_cache` is packed in descending `active_k` order.

        Returns `True` if a rebuild occurred, `False` when reused resident in place.
        """
        if not self._cache_dirty and self._batched_cache is not None:
            return False
        if self._batched_cache is not None:
            self._sync_all_and_release_batched_cache()
        if not self._streams:
            self._ordered_req_ids = []
            self._batched_cache = None
            self._prev_core_ssm_batch.clear()
            self._cache_dirty = False
            return False

        t_reb0 = time.perf_counter()
        self._ordered_req_ids = sorted(
            self._streams.keys(),
            key=lambda rid: (-self._streams[rid].req.active_k, self._streams[rid].order_idx),
        )
        ks_sorted = [self._streams[rid].req.active_k for rid in self._ordered_req_ids]
        views = [self._export_active_cache_view(self._streams[rid].req) for rid in self._ordered_req_ids]
        for rid, view in zip(self._ordered_req_ids, views):
            req = self._streams[rid].req
            lens = {k: int(v["k"].shape[2]) for k, v in view["attn"].items()}
            if len(set(lens.values())) > 1:
                raise RuntimeError(
                    f"BatchedSDLEngine attn KV mismatch for {rid}: active_k={req.active_k}, "
                    f"seq_len={req.seq_len}, k4_anchor_pos={req.k4_anchor_pos}, ring={len(req.h13_ring)}, "
                    f"pending_deesc={req.pending_deesc_request}/{req.pending_deesc_target_k}, lens={lens}"
                )
        self._batched_cache = self.model.stack_caches(views, n_loops_per_seq=ks_sorted)
        self._prev_core_ssm_batch = {
            li: self._batched_cache["gdp"][(li, 0)]["ssm"].detach().float().clone()
            for li in self.engine.core_gdp_indices
            if (li, 0) in self._batched_cache["gdp"] and "ssm" in self._batched_cache["gdp"][(li, 0)]
        }
        self._cache_dirty = False
        self.cache_rebuild_count += 1
        self.total_rebuild_wall_s += time.perf_counter() - t_reb0
        return True

    def _capture_prev_ssm(self, req: SDLRequestState) -> dict[int, torch.Tensor]:
        out: dict[int, torch.Tensor] = {}
        for li in self.engine.core_gdp_indices:
            slot = req.active_cache["gdp"].get((li, 0))
            if slot is not None and "ssm" in slot:
                out[li] = slot["ssm"][0].detach().float().clone()
        return out

    @torch.no_grad()
    def prefill_stream(
        self,
        request_id: str,
        prompt_ids: torch.Tensor | Sequence[int],
        *,
        initial_k: int = 1,
        deesc_mode: str = "mode_c_k2",
        mode_b_anchor_slot: int = 3,
        fsm: StructuralFSM | None = None,
        hyst: AsymmetricHysteresisController | None = None,
    ) -> tuple[SDLRequestState, torch.Tensor]:
        """Prefill one stream via `SDLEngine.prefill` and register it into the active batch."""
        if request_id in self._streams:
            raise ValueError(f"Duplicate request_id {request_id!r} in BatchedSDLEngine")
        if self._batched_cache is not None:
            self._sync_all_and_release_batched_cache()

        req, first_logits = self.engine.prefill(
            request_id=request_id,
            prompt_ids=prompt_ids,
            initial_k=initial_k,
            deesc_mode=deesc_mode,
            anchor_slot=mode_b_anchor_slot,
        )
        probs0 = F.softmax(first_logits.float(), dim=-1)
        top_p = float(probs0.max(dim=-1).values.item())
        ema0 = -math.log(max(top_p, 1e-12))

        st = BatchedSDLStream(
            req=req,
            order_idx=self._next_order_idx,
            fsm=fsm,
            hyst=hyst,
            ema_surprisal=ema0,
            prev_core_gdp_ssm=self._capture_prev_ssm(req),
        )
        self._next_order_idx += 1
        self._streams[request_id] = st
        self._cache_dirty = True
        return req, first_logits

    def add_request(
        self,
        req: SDLRequestState,
        *,
        fsm: StructuralFSM | None = None,
        hyst: AsymmetricHysteresisController | None = None,
        ema_surprisal: float = 0.0,
    ) -> BatchedSDLStream:
        """Register an already-prefilled `SDLRequestState` into the active batch."""
        if req.request_id in self._streams:
            raise ValueError(f"Duplicate request_id {req.request_id!r} in BatchedSDLEngine")
        if self._batched_cache is not None:
            self._sync_all_and_release_batched_cache()
        st = BatchedSDLStream(
            req=req,
            order_idx=self._next_order_idx,
            fsm=fsm,
            hyst=hyst,
            ema_surprisal=float(ema_surprisal),
            prev_core_gdp_ssm=self._capture_prev_ssm(req),
        )
        self._next_order_idx += 1
        self._streams[req.request_id] = st
        self._cache_dirty = True
        return st

    def remove_stream(self, request_id: str) -> SDLRequestState:
        """Remove a finished/EOS stream in place via `model.slice_cache` (zero restack!).

        Immediately trims dead leading left-pad KV columns and reclaims deeper-loop VRAM
        when the last stream at `K=4` or `K=2` exits.
        """
        st = self._streams[request_id]
        if self._batched_cache is not None and not self._cache_dirty and request_id in self._ordered_req_ids:
            row = self._ordered_req_ids.index(request_id)
            self._sync_stream_from_batched_cache(row, st.req)
            keep_indices = [i for i in range(len(self._ordered_req_ids)) if i != row]
            self._ordered_req_ids.pop(row)
            del self._streams[request_id]
            if keep_indices:
                self._batched_cache = self.model.slice_cache(self._batched_cache, keep_indices)
                if self._prev_core_ssm_batch:
                    idx_t = torch.tensor(keep_indices, dtype=torch.long, device=self.device)
                    self._prev_core_ssm_batch = {
                        li: t.index_select(0, idx_t) for li, t in self._prev_core_ssm_batch.items()
                    }
            else:
                self._batched_cache = None
                self._prev_core_ssm_batch.clear()
                self._cache_dirty = True
            return st.req

        if self._batched_cache is not None:
            self._sync_all_and_release_batched_cache()
        del self._streams[request_id]
        if request_id in self._ordered_req_ids:
            self._ordered_req_ids.remove(request_id)
        self._cache_dirty = True
        return st.req

    @torch.no_grad()
    def escalate_stream(
        self,
        request_id: str,
        *,
        target_k: int = 4,
        run_lm_head: bool = False,
    ) -> dict[str, Any]:
        """Escalate one stream upward (`1->4`, `2->4`, `1->2`) via exact `M_wy=16` chunked
        Anchor-Read-Only backfill from its `H13RingBuffer` without touching any other stream.
        """
        st = self._streams[request_id]
        if int(target_k) <= st.req.active_k:
            return {"backfilled_tokens": 0, "target_k": st.req.active_k, "logits": None, "prelude_recomputed": False}
        if self._batched_cache is not None:
            self._sync_all_and_release_batched_cache()
        t_bf0 = time.perf_counter()
        res = self.engine.backfill_upward(st.req, target_k=target_k, run_lm_head=run_lm_head)
        self.total_backfill_wall_s += time.perf_counter() - t_bf0
        st.prev_core_gdp_ssm = self._capture_prev_ssm(st.req)
        self._cache_dirty = True
        return res

    @torch.no_grad()
    def deescalate_stream(
        self,
        request_id: str,
        *,
        after_think_close: bool = True,
        force_immediate: bool = False,
        target_k: int | None = None,
    ) -> dict[str, Any]:
        """De-escalate one stream downward (`Mode C Deep-Anchor K=2`, `Mode B a=4 + 3-tok grace`,
        `dual_track_k1`, or `mode_c_k2_native`) without disturbing any other stream.

        Fast-paths no-ops and Mode-B grace-window arming WITHOUT tearing down `_batched_cache`!
        """
        st = self._streams[request_id]
        req = st.req
        eff_target = req.pending_deesc_target_k if (target_k is None and req.pending_deesc_target_k is not None) else target_k
        if req.active_k == 1:
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            return {"deescalated": False, "reason": "already_k1", "active_k": 1}
        if eff_target is not None and int(eff_target) >= req.active_k:
            req.pending_deesc_request = False
            req.grace_tokens_remaining = 0
            req.pending_deesc_target_k = None
            return {"deescalated": False, "reason": "already_at_or_below_target", "active_k": req.active_k}

        eff_mode = req.deesc_mode
        if eff_target == 2 and req.active_k == 4 and eff_mode not in ("mode_c_k2", "mode_c_k2_native"):
            eff_mode = "mode_c_k2"
        elif eff_target == 1 and eff_mode in ("mode_c_k2", "mode_c_k2_native"):
            eff_mode = "mode_b"

        # Fast-path: arming Mode B 3-token conv1d grace does NOT change active_k -> ZERO cache rebuild!
        if eff_mode == "mode_b" and after_think_close and not force_immediate:
            if req.grace_tokens_remaining <= 0 and not req.pending_deesc_request:
                req.grace_tokens_remaining = SDL_CONV_TAPS
                req.pending_deesc_request = True
                req.pending_deesc_target_k = 1 if eff_target is None else int(eff_target)
            if req.grace_tokens_remaining > 0:
                return {
                    "deescalated": False,
                    "reason": "conv1d_grace_window",
                    "grace_tokens_remaining": req.grace_tokens_remaining,
                    "active_k": req.active_k,
                }

        if self._batched_cache is not None:
            self._sync_all_and_release_batched_cache()
        res = self.engine.deescalate(
            req,
            after_think_close=after_think_close,
            force_immediate=force_immediate,
            target_k=eff_target,
        )
        if res.get("deescalated"):
            st.prev_core_gdp_ssm = self._capture_prev_ssm(req)
            self._cache_dirty = True
        return res

    @torch.no_grad()
    def step_batch(
        self,
        token_ids: Mapping[str, int],
        *,
        enable_mode_b_fallback: bool = True,
        enable_maintenance_flush: bool = True,
        collect_diagnostics: bool = True,
    ) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]], dict[str, Any]]:
        """Run ONE Zero-Copy Prefix-Descending Single-Sweep Mixed-Depth decode step across all active streams.

        Returns `(logits_by_req_id, diag_by_req_id, batch_diag)`.
        """
        if not self._streams:
            return {}, {}, {
                "batch_size": 0,
                "ks_sorted": [],
                "m_t_schedule": [],
                "core_stream_passes": 0,
                "uniform_k4_passes": 0,
                "effective_mean_k": 0.0,
                "rebuilt_cache": False,
            }

        rebuilt = self._ensure_batched_cache()
        assert self._batched_cache is not None
        bc = self._batched_cache
        ordered = self._ordered_req_ids
        b_sz = len(ordered)
        ks_sorted = [self._streams[rid].req.active_k for rid in ordered]

        missing = [rid for rid in ordered if rid not in token_ids]
        if missing:
            raise KeyError(f"step_batch missing token_ids for active stream(s): {missing}")

        inp = torch.tensor(
            [[int(token_ids[rid])] for rid in ordered], dtype=torch.long, device=self.device
        )

        kv_valid_mask: torch.Tensor | None = bc.get("kv_valid_mask")
        if kv_valid_mask is not None:
            kv_valid_mask = torch.cat(
                [kv_valid_mask, torch.ones((b_sz, 1), dtype=torch.bool, device=kv_valid_mask.device)],
                dim=1,
            )
            bc["kv_valid_mask"] = kv_valid_mask

        m_t_schedule: list[int] = []
        with ieee_fp32_guard():
            # 1. Prelude ONCE across all B active streams
            x = self.model.embed_tokens(inp)
            h_in = self.model._run_input_block(x, cache=bc, kv_valid_mask=kv_valid_mask)

            # 2. Core t = 0 .. k_max - 1 on contiguous descending prefix [:m_t]
            state = h_in
            k_max = ks_sorted[0]
            h37_p1: torch.Tensor | None = None
            h37_p3: torch.Tensor | None = None
            h37_p4: torch.Tensor | None = None

            for t in range(k_max):
                m_t = 0
                while m_t < b_sz and ks_sorted[m_t] > t:
                    m_t += 1
                if m_t == 0:
                    break
                m_t_schedule.append(m_t)
                ks_t = ks_sorted[:m_t]
                mask_t = kv_valid_mask[:m_t] if kv_valid_mask is not None else None
                k_arg: int | list[int] = ks_t[0] if len(set(ks_t)) == 1 else ks_t
                next_prefix = self.model._run_recurrent_loop(
                    state[:m_t],
                    h_in[:m_t],
                    k_arg,
                    t,
                    kv_mode="per_loop",
                    cache=bc,
                    kv_valid_mask=mask_t,
                )
                if t == 0:
                    h37_p1 = next_prefix[:, -1:, :].detach()
                elif t == 2:
                    h37_p3 = next_prefix[:, -1:, :].detach()
                elif t == 3:
                    h37_p4 = next_prefix[:, -1:, :].detach()

                if m_t == b_sz:
                    state = next_prefix
                else:
                    state = torch.cat([next_prefix, state[m_t:]], dim=0)

            # 3. Coda ONCE across all B active streams
            k_out_arg: int | list[int] = ks_sorted[0] if len(set(ks_sorted)) == 1 else ks_sorted
            xo = self.model._run_output_block(
                state,
                k_out_arg,
                cache=bc,
                kv_valid_mask=kv_valid_mask,
            )
            hidden = self.model.norm_f(xo)

            # 4. LM Head ONCE across all B active streams
            logits_b = d2t._decode_linear(self.model.lm_head, hidden)[:, -1, :]  # [B, V]
            need_diag = bool(collect_diagnostics) or (
                enable_mode_b_fallback and any(self._streams[rid].req.mode_b_active for rid in ordered)
            )
            if need_diag:
                probs_b = F.softmax(logits_b.float(), dim=-1)
                log_probs_b = torch.log(probs_b.clamp(min=1e-12))
                entropies_b = -(probs_b * log_probs_b).sum(dim=-1)
                top2_b = torch.topk(probs_b, k=min(2, probs_b.shape[-1]), dim=-1).values
                margins_b = (top2_b[:, 0] - top2_b[:, 1]) if top2_b.shape[-1] >= 2 else top2_b[:, 0]

                cos34_b = torch.ones((b_sz,), dtype=torch.float32, device=self.device)
                if h37_p3 is not None and h37_p4 is not None:
                    m4 = int(h37_p4.shape[0])
                    cos34_b[:m4] = F.cosine_similarity(
                        h37_p3[:m4, -1, :].float(), h37_p4[:m4, -1, :].float(), dim=-1
                    )

                innov_acc = torch.zeros((b_sz,), dtype=torch.float32, device=self.device)
                for li in self.engine.core_gdp_indices:
                    cur_s = bc["gdp"][(li, 0)]["ssm"].detach().float()
                    prev_s = self._prev_core_ssm_batch.get(li)
                    diff = (cur_s - prev_s) if (prev_s is not None and prev_s.shape == cur_s.shape) else cur_s
                    innov_acc.add_(diff.flatten(1).norm(dim=1))
                    self._prev_core_ssm_batch[li] = cur_s.clone()
                innov_b = innov_acc / max(1, len(self.engine.core_gdp_indices))

                # ONE single GPU->CPU sync for all B streams x 4 scalars (replaces ~112 serial .item() stalls!)
                diag_host: list[list[float]] = torch.stack(
                    [entropies_b, margins_b, cos34_b, innov_b], dim=-1
                ).tolist()
            else:
                diag_host = [[0.0, 1.0, 1.0, 0.0] for _ in range(b_sz)]

        core_passes = sum(m_t_schedule)
        self.total_single_sweep_steps += 1
        self.total_core_stream_passes += core_passes
        self.total_uniform_k4_passes += 4 * b_sz

        logits_by_id: dict[str, torch.Tensor] = {}
        diag_by_id: dict[str, dict[str, Any]] = {}
        pending_mode_b_fb: list[str] = []
        pending_grace_deesc: list[str] = []
        pending_maint_flush: list[str] = []

        for row, rid in enumerate(ordered):
            st = self._streams[rid]
            req = st.req
            h13_row = h_in[row : row + 1, -1:, :].detach()
            req.last_h13 = h13_row
            if req.active_k < 4:
                req.h13_ring.push(h13_row)
            if req.deesc_mode == "dual_track_k1" and req.active_k > 1:
                req.k1_sync_ring.push(h13_row)
            req.seq_len += 1
            if req.active_k == 4:
                req.k4_anchor_pos = req.seq_len

            req.last_h37_pass1 = h37_p1[row : row + 1] if h37_p1 is not None else None
            if h37_p3 is not None and row < int(h37_p3.shape[0]):
                req.last_h37_pass3 = h37_p3[row : row + 1]
            else:
                req.last_h37_pass3 = None
            if h37_p4 is not None and row < int(h37_p4.shape[0]):
                req.last_h37_pass4 = h37_p4[row : row + 1]
            else:
                req.last_h37_pass4 = None

            ent, mrg, c34_val, innov_val = diag_host[row]
            if req.last_h37_pass3 is not None and req.last_h37_pass4 is not None:
                req.last_cos_3_4 = float(c34_val)
            req.last_gdp_innov_norm = float(innov_val)

            logits_by_id[rid] = logits_b[row : row + 1]
            diag_by_id[rid] = {
                "active_k": req.active_k,
                "entropy": float(ent),
                "margin": float(mrg),
                "cos_3_4": req.last_cos_3_4,
                "mode_b_fallback_triggered": False,
                "maintenance_flushed": 0,
                "grace_completed_deesc": False,
            }

            if (
                enable_mode_b_fallback
                and req.mode_b_active
                and (ent > req.mode_b_fallback_entropy or mrg < req.mode_b_fallback_margin)
            ):
                pending_mode_b_fb.append(rid)

            if req.pending_deesc_request and req.grace_tokens_remaining > 0:
                req.grace_tokens_remaining -= 1
                if req.grace_tokens_remaining == 0:
                    pending_grace_deesc.append(rid)

            if (
                enable_maintenance_flush
                and req.active_k < 4
                and len(req.h13_ring) >= req.w_flush_max
            ):
                pending_maint_flush.append(rid)

        # Apply any rare per-stream state transitions cleanly after the batched sweep
        if pending_mode_b_fb or pending_grace_deesc or pending_maint_flush:
            self._sync_all_and_release_batched_cache()
            for rid in pending_mode_b_fb:
                req = self._streams[rid].req
                t_fb0 = time.perf_counter()
                bf_res = self.engine.backfill_upward(req, target_k=4, run_lm_head=True)
                self.total_backfill_wall_s += time.perf_counter() - t_fb0
                assert bf_res["logits"] is not None
                logits_by_id[rid] = bf_res["logits"][:, -1, :]
                req.mode_b_fallback_count += 1
                self._streams[rid].prev_core_gdp_ssm = self._capture_prev_ssm(req)
                diag_by_id[rid]["mode_b_fallback_triggered"] = True
                diag_by_id[rid]["active_k"] = req.active_k
            for rid in pending_grace_deesc:
                req = self._streams[rid].req
                if req.active_k > 1:
                    self.engine.deescalate(req, after_think_close=False, force_immediate=True, target_k=req.pending_deesc_target_k)
                    self._streams[rid].prev_core_gdp_ssm = self._capture_prev_ssm(req)
                    diag_by_id[rid]["grace_completed_deesc"] = True
                    diag_by_id[rid]["active_k"] = req.active_k
            for rid in pending_maint_flush:
                req = self._streams[rid].req
                if req.active_k < 4 and len(req.h13_ring) >= req.w_flush_max:
                    t_mf0 = time.perf_counter()
                    diag_by_id[rid]["maintenance_flushed"] = self.engine.maintenance_flush(req, target_k=4)
                    self.total_backfill_wall_s += time.perf_counter() - t_mf0

        batch_diag = {
            "batch_size": b_sz,
            "ks_sorted": ks_sorted,
            "m_t_schedule": m_t_schedule,
            "core_stream_passes": core_passes,
            "uniform_k4_passes": 4 * b_sz,
            "effective_mean_k": core_passes / max(1, b_sz),
            "rebuilt_cache": rebuilt,
        }
        return logits_by_id, diag_by_id, batch_diag

    @torch.no_grad()
    def step_triggers(
        self,
        emitted_tokens: Mapping[str, int],
        logits_by_id: Mapping[str, torch.Tensor],
        *,
        probe: Rank32DualTapTriggerProbe | None = None,
        ema_alpha: float = 0.20,
        allow_escalate: bool = True,
        allow_deescalate: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Run ONE batched FP32 `Rank32DualTapTriggerProbe` evaluation across all active streams,
        step each stream's `StructuralFSM` + `AsymmetricHysteresisController`, and apply any
        triggered per-stream escalations (`1->4`, `2->4`, `1->2`) or de-escalations (`4->2`, `4->1`, `2->1`).
        """
        rids = self.active_request_ids
        if not rids:
            return {}

        fsm_decisions: dict[str, FSMDecision] = {}
        for rid in rids:
            st = self._streams[rid]
            tok = int(emitted_tokens[rid])
            if st.fsm is not None:
                fsm_decisions[rid] = st.fsm.step(tok)
            else:
                fsm_decisions[rid] = FSMDecision(
                    pin_k4=False,
                    deesc_armed=True,
                    in_think=False,
                    in_tool_call=False,
                    json_depth=0,
                    post_tool_remaining=0,
                    think_flush_remaining=0,
                    flags_fp32=(0.0, 0.0, 0.0),
                )

        # Single batched FP32 probe call across all active streams
        p_gt1_map: dict[str, float] = {rid: 0.0 for rid in rids}
        p_eq4_map: dict[str, float] = {rid: 0.0 for rid in rids}
        if probe is not None:
            p_dev = next(probe.parameters()).device
            logits_stack = torch.cat([logits_by_id[rid] for rid in rids], dim=0).to(p_dev)
            h13_stack = torch.cat([self._streams[rid].req.last_h13 for rid in rids], dim=0).squeeze(1).to(p_dev)
            h37_stack = torch.cat([self._streams[rid].req.last_h37_pass1 for rid in rids], dim=0).squeeze(1).to(p_dev)
            ema_t = torch.tensor([self._streams[rid].ema_surprisal for rid in rids], dtype=torch.float32, device=p_dev)
            innov_t = torch.tensor([self._streams[rid].req.last_gdp_innov_norm for rid in rids], dtype=torch.float32, device=p_dev)
            flags_t = torch.tensor([fsm_decisions[rid].flags_fp32 for rid in rids], dtype=torch.float32, device=p_dev)

            with ieee_fp32_guard():
                sc_b = Rank32DualTapTriggerProbe.extract_online_scalars(
                    logits_stack,
                    h13_stack,
                    h37_stack,
                    ema_surprisal=ema_t,
                    mean_gdp_innov_norm=innov_t,
                    max_forget_flush=self._max_forget_flush_const,
                    fsm_flags=flags_t,
                )
                pg1_b, pq4_b = probe(h13_stack, h37_stack, sc_b)
            for idx, rid in enumerate(rids):
                p_gt1_map[rid] = float(pg1_b[idx].item())
                p_eq4_map[rid] = float(pq4_b[idx].item())

        # Update per-stream EMA surprisal + step hysteresis + execute transitions
        results: dict[str, dict[str, Any]] = {}
        for rid in rids:
            st = self._streams[rid]
            req = st.req
            tok = int(emitted_tokens[rid])
            probs = F.softmax(logits_by_id[rid].float(), dim=-1)
            nll = -math.log(max(float(probs[0, tok].item()), 1e-12))
            st.ema_surprisal = ema_alpha * nll + (1.0 - ema_alpha) * st.ema_surprisal

            old_k = req.active_k
            fdec = fsm_decisions[rid]
            hdec: HysteresisDecision | None = None
            trans_res: dict[str, Any] | None = None

            if st.hyst is not None:
                hdec = st.hyst.step(
                    p_gt1=p_gt1_map[rid],
                    p_eq4=p_eq4_map[rid],
                    fsm_decision=fdec,
                    cos_h37_3_4=req.last_cos_3_4,
                    unbackfilled_len=len(req.h13_ring),
                )
                tgt_k = int(hdec.target_k)
                if tgt_k > old_k and allow_escalate:
                    trans_res = self.escalate_stream(rid, target_k=tgt_k)
                elif tgt_k < old_k and allow_deescalate:
                    # When FSM already completed its flush window (think_flush_remaining == 0),
                    # de-escalate cleanly without double-waiting the grace window.
                    trans_res = self.deescalate_stream(
                        rid,
                        after_think_close=False,
                        force_immediate=True,
                        target_k=tgt_k,
                    )
                if req.active_k < 4 and (len(req.h13_ring) >= req.h13_ring.capacity - 2 or (hdec.need_maintenance_flush and len(req.h13_ring) >= req.w_flush_max)):
                    if self._batched_cache is not None:
                        self._sync_all_and_release_batched_cache()
                    self.engine.maintenance_flush(req, target_k=4)

            results[rid] = {
                "p_gt1": p_gt1_map[rid],
                "p_eq4": p_eq4_map[rid],
                "fsm_pin_k4": fdec.pin_k4,
                "fsm_deesc_armed": fdec.deesc_armed,
                "hyst_action": hdec.action if hdec is not None else "none",
                "old_k": old_k,
                "new_k": req.active_k,
                "transition": trans_res,
            }

        return results


__all__ = [
    "AnchorReadOnlyWYCommit",
    "AsymmetricHysteresisController",
    "BatchedSDLEngine",
    "BatchedSDLStream",
    "DORY2_52L_LAYER_TYPES",
    "FSMDecision",
    "FourGateSBOKVerifier",
    "H13RingBuffer",
    "HARDWARE_BF_CAPS",
    "HysteresisDecision",
    "JuDiSVBDecision",
    "JuDiStrictMaskSVB",
    "Rank32DualTapTriggerProbe",
    "RequestLane",
    "SBOKDecision",
    "SDLEngine",
    "SDLRequestState",
    "SDLStatePoolSpec",
    "SDL_CONV_KERNEL",
    "SDL_CONV_TAPS",
    "SDL_L_SUB",
    "SDL_M_HH",
    "SDL_M_WY",
    "ScheduledRequest",
    "SchedulerSummary",
    "StructuralFSM",
    "ThreeLaneCDBScheduler",
    "TickTelemetry",
    "TreeWYBuffer",
    "VALID_DEESC_MODES",
    "build_mini_dory2_52l_config",
    "ieee_fp32_guard",
]
