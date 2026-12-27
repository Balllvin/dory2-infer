#!/usr/bin/env python3
"""Python ctypes + DLPack bridge and multi-arch (SM75/SM89) builder for standalone `dory-l4` engine."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

DORY2_ABI_MAGIC = 0x444F5232
DORY2_ABI_HEADER_BYTES = 128
DORY2_TITO_RECORD_BYTES = 16


class Dory2AbiHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint16),
        ("header_bytes", ctypes.c_uint16),
        ("contract_sha256", ctypes.c_uint8 * 32),
        ("fwht_basis_sha256", ctypes.c_uint8 * 32),
        ("max_loops", ctypes.c_uint16),
        ("window_W", ctypes.c_uint16),
        ("sinks_S", ctypes.c_uint16),
        ("kv_mode", ctypes.c_uint8),
        ("router_tie_policy", ctypes.c_uint8),
        ("router_thresholds", ctypes.c_float * 3),
        ("prng_algo", ctypes.c_uint8),
        ("gdp_shared_1loop", ctypes.c_uint8),
        ("beta_scale2", ctypes.c_uint8),
        ("gate_post_b", ctypes.c_uint8),
        ("dry_defaults", ctypes.c_float * 3),
        ("dry_penalty_last_n", ctypes.c_uint32),
        ("quant_backend_id", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class TitoTokenRecord(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_int32),
        ("behavior_logprob", ctypes.c_float),
        ("entropy", ctypes.c_float),
        ("exec_depth", ctypes.c_uint8),
        ("exit_reason", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
    ]


class HostStepMeta(ctypes.Structure):
    """Exact mirror of `struct HostStepMeta` in `cuda_l4/include/dory_l4_abi.h`."""

    _fields_ = [
        ("step_id", ctypes.c_uint64),
        ("rng_seed", ctypes.c_uint64),
        ("active_batch", ctypes.c_int32),
        ("bucket_batch", ctypes.c_int32),
        ("seq_tokens", ctypes.c_int32),
        ("loop_idx", ctypes.c_int32),
        ("target_k", ctypes.c_int32),
        ("lut_idx_core", ctypes.c_int32),
        ("lut_idx_coda", ctypes.c_int32),
        ("kv_mode", ctypes.c_int32),
        ("gdp_shared_1loop", ctypes.c_int32),
        ("graph_family", ctypes.c_int32),
        ("split_kv_chunks", ctypes.c_int32),
        ("max_kv_len", ctypes.c_int32),
        ("shared_prefix_len", ctypes.c_int32),
        ("kv_page_stride", ctypes.c_int32),
        ("slot_ids", ctypes.c_void_p),
        ("gdp_rd_loop", ctypes.c_void_p),
        ("gdp_wr_loop", ctypes.c_void_p),
        ("slot_lut_indices", ctypes.c_void_p),
        ("kv_seq_lens", ctypes.c_void_p),
        ("kv_page_table", ctypes.c_void_p),
        ("shared_prefix_pages", ctypes.c_void_p),
        ("active_mask", ctypes.c_void_p),
        ("compact_indices", ctypes.c_void_p),
        ("compact_count", ctypes.c_void_p),
    ]


class SplitVPartial(ctypes.Structure):
    _fields_ = [
        ("max_l", ctypes.c_float),
        ("sum_exp", ctypes.c_float),
        ("sum_l_exp", ctypes.c_float),
        ("best_gumbel", ctypes.c_float),
        ("best_tok", ctypes.c_int32),
        ("pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(Dory2AbiHeader) == DORY2_ABI_HEADER_BYTES, (
    f"Dory2AbiHeader size mismatch: {ctypes.sizeof(Dory2AbiHeader)} != {DORY2_ABI_HEADER_BYTES}"
)
assert ctypes.sizeof(TitoTokenRecord) == DORY2_TITO_RECORD_BYTES, (
    f"TitoTokenRecord size mismatch: {ctypes.sizeof(TitoTokenRecord)} != {DORY2_TITO_RECORD_BYTES}"
)


def detect_cuda_arch(default: str = "sm_89") -> str:
    """Auto-detect target CUDA SM architecture (`sm_75` on T4/T2000, `sm_89` on L4, etc.)."""
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return f"sm_{major}{minor}"
    except Exception:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cap = out.splitlines()[0].strip().replace(".", "")
                if cap.isdigit():
                    return f"sm_{cap}"
        except Exception:
            pass

    return default


def _find_nvcc(nvcc: str | None = None) -> str:
    if nvcc:
        if not Path(nvcc).exists():
            raise FileNotFoundError(f"nvcc not found at {nvcc!r}")
        return nvcc
    candidates = [
        shutil.which("nvcc"),
        str(Path.home() / ".local" / "cuda-13.5" / "bin" / "nvcc"),
        "/usr/local/cuda/bin/nvcc",
        "/opt/cuda/bin/nvcc",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("nvcc not found in PATH or standard CUDA directories")


def build_cuda_lib(
    cuda_dir: str | os.PathLike[str] | None = None,
    *,
    nvcc: str | None = None,
    cuda_arch: str | None = None,
    jobs: int | None = None,
    verbose_ptxas: bool = True,
    clean: bool = False,
) -> Path:
    """Compile `libdory_l4.so` for live GPU architecture (`sm_75` / `sm_80` / `sm_89` / `fatbin`).

    Auto-detects GPU compute capability via `torch.cuda.get_device_capability()` when
    `cuda_arch` is not specified. Strictly omits `--use_fast_math` on GDP, FlashAttention,
    and TITO units to preserve exact recurrence, LSE softmax, and deterministic logprob fidelity.
    """
    root = Path(cuda_dir) if cuda_dir is not None else Path(__file__).resolve().parent.parent
    nvcc_bin = _find_nvcc(nvcc)
    resolved_arch = cuda_arch if cuda_arch else detect_cuda_arch(default="sm_89")

    build_dir = root / "build"
    arch_stamp = build_dir / ".cuda_arch"
    prev_arch = arch_stamp.read_text(encoding="utf-8").strip() if arch_stamp.is_file() else None
    if clean or (prev_arch is not None and prev_arch != resolved_arch):
        subprocess.run(["make", "-C", str(root), "clean"], check=True)

    n_jobs = jobs or max(1, (os.cpu_count() or 4))
    cmd = [
        "make",
        "-C",
        str(root),
        f"-j{n_jobs}",
        f"NVCC={nvcc_bin}",
        f"CUDA_ARCH={resolved_arch}",
        f"PTXAS_V={'1' if verbose_ptxas else '0'}",
        "lib",
    ]
    subprocess.run(cmd, check=True)
    so_path = build_dir / "libdory_l4.so"
    if not so_path.is_file():
        raise RuntimeError(f"Expected shared library missing after build: {so_path}")
    arch_stamp.write_text(resolved_arch + "\n", encoding="utf-8")
    return so_path


class DoryL4Bridge:
    """Thin zero-copy ctypes facade over `libdory_l4.so`."""

    def __init__(self, so_path: str | os.PathLike[str]) -> None:
        self.so_path = Path(so_path)
        self.lib = ctypes.CDLL(str(self.so_path))
        self._bind_signatures()
        abi_sz = self.lib.dory_l4_abi_size()
        tito_sz = self.lib.dory_l4_tito_record_size()
        if abi_sz != DORY2_ABI_HEADER_BYTES or tito_sz != DORY2_TITO_RECORD_BYTES:
            raise RuntimeError(f"ABI mismatch: lib=({abi_sz},{tito_sz}) py=({DORY2_ABI_HEADER_BYTES},{DORY2_TITO_RECORD_BYTES})")
        meta_sz = self.lib.dory_l4_host_step_meta_size()
        if meta_sz != ctypes.sizeof(HostStepMeta):
            raise RuntimeError(f"HostStepMeta ABI mismatch: lib={meta_sz}B py={ctypes.sizeof(HostStepMeta)}B")
        self._handle: ctypes.c_void_p | None = None

    def _bind_signatures(self) -> None:
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_f32 = ctypes.c_float

        self.lib.dory_l4_default_abi.argtypes = [ctypes.POINTER(Dory2AbiHeader)]
        self.lib.dory_l4_default_abi.restype = None

        self.lib.dory_l4_abi_size.argtypes = []
        self.lib.dory_l4_abi_size.restype = c_i32

        self.lib.dory_l4_tito_record_size.argtypes = []
        self.lib.dory_l4_tito_record_size.restype = c_i32

        self.lib.dory_l4_host_step_meta_size.argtypes = []
        self.lib.dory_l4_host_step_meta_size.restype = c_i32

        self.lib.dory_l4_core_lut_index.argtypes = [c_i32, c_i32]
        self.lib.dory_l4_core_lut_index.restype = c_i32

        self.lib.dory_l4_coda_lut_index.argtypes = [c_i32]
        self.lib.dory_l4_coda_lut_index.restype = c_i32

        self.lib.dory_l4_compute_k_acc.argtypes = [c_i32, c_i32, c_i32]
        self.lib.dory_l4_compute_k_acc.restype = c_i32

        self.lib.dory_l4_engine_create.argtypes = [ctypes.POINTER(Dory2AbiHeader), c_i32, c_i32]
        self.lib.dory_l4_engine_create.restype = c_vp

        self.lib.dory_l4_engine_destroy.argtypes = [c_vp]
        self.lib.dory_l4_engine_destroy.restype = None

        self.lib.dory_l4_engine_init_cuda.argtypes = [c_vp, c_i32]
        self.lib.dory_l4_engine_init_cuda.restype = c_i32

        self.lib.dory_l4_plan_linear.argtypes = [
            c_vp,
            c_i32,
            c_i32,
            c_i32,
            ctypes.POINTER(c_i32),
            ctypes.POINTER(c_i32),
            ctypes.POINTER(c_i32),
        ]
        self.lib.dory_l4_plan_linear.restype = c_i32

        self.lib.dory_l4_cuda_memcpy_h2d.argtypes = [c_vp, c_vp, ctypes.c_size_t, c_vp]
        self.lib.dory_l4_cuda_memcpy_h2d.restype = c_i32

        self.lib.dory_l4_launch_gdp_m3_decode_verify.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_gdp_m3_decode_verify.restype = c_i32

        self.lib.dory_l4_launch_gdp_m3_decode_verify_sketch.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_vp,
            c_vp, c_f32, c_f32,
            c_i32, c_i32, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_gdp_m3_decode_verify_sketch.restype = c_i32

        self.lib.dory_l4_gdp_decode_m3_sketch_f32.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_vp,
            c_vp, c_f32, c_f32,
            c_i32, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_gdp_decode_m3_sketch_f32.restype = c_i32

        self.lib.dory_l4_gdp_decode_m3_sketch_bf16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_vp,
            c_vp, c_f32, c_f32,
            c_i32, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_gdp_decode_m3_sketch_bf16.restype = c_i32

        self.lib.dory_l4_gdp_sketch_hash.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(c_i32),
            ctypes.POINTER(c_f32),
        ]
        self.lib.dory_l4_gdp_sketch_hash.restype = None

        self.lib.dory_l4_launch_gdp_m3_chunked_wy_prefill.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_gdp_m3_chunked_wy_prefill.restype = c_i32

        self.lib.dory_l4_launch_build_cond_luts_range.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_build_cond_luts_range.restype = c_i32

        self.lib.dory_l4_launch_rmsnorm_film_lora_down.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_f32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_rmsnorm_film_lora_down.restype = c_i32

        self.lib.dory_l4_launch_lora_up_add_seam_epilogue.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_lora_up_add_seam_epilogue.restype = c_i32

        self.lib.dory_l4_launch_kv_quantize_write_q84.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_kv_quantize_write_q84.restype = c_i32

        self.lib.dory_l4_launch_nope_fa2_q84_decode.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32,
            c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_launch_nope_fa2_q84_decode.restype = c_i32

        self.lib.dory_l4_launch_tito_split_v_sample.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp, c_vp,
        ]
        self.lib.dory_l4_launch_tito_split_v_sample.restype = c_i32

        self.lib.dory_l4_relu2_union_pack_f16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_relu2_union_pack_f16.restype = c_i32

        self.lib.dory_l4_sp_union_down_proj_f16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_sp_union_down_proj_f16.restype = c_i32

        self.lib.dory_l4_relu2_sparse_down_f16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_relu2_sparse_down_f16.restype = c_i32

        self.lib.dory_l4_m3_treewy_verify_f32.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_m3_treewy_verify_f32.restype = c_i32

        self.lib.dory_l4_m3_treewy_reconstruct_state_f32.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_m3_treewy_reconstruct_state_f32.restype = c_i32

        self.lib.dory_l4_router_v2_decide_f16.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_vp, c_vp, c_vp,
            c_i32, c_i32, c_i32, c_i32,
            c_f32, c_f32, c_f32, c_f32, c_i32,
            c_f32, c_f32, c_i32, c_i32, c_vp,
        ]
        self.lib.dory_l4_router_v2_decide_f16.restype = c_i32

    @staticmethod
    def _check_cuda(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{op} failed with cudaError={rc}")

    def default_abi(self) -> Dory2AbiHeader:
        hdr = Dory2AbiHeader()
        self.lib.dory_l4_default_abi(ctypes.byref(hdr))
        return hdr

    def create(
        self,
        abi: Dory2AbiHeader | None = None,
        *,
        max_batch: int = 128,
        total_kv_pages: int = 4096,
        init_cuda_device: int | None = None,
    ) -> None:
        if self._handle is not None:
            self.close()
        hdr = abi if abi is not None else self.default_abi()
        self._handle = ctypes.c_void_p(
            self.lib.dory_l4_engine_create(ctypes.byref(hdr), int(max_batch), int(total_kv_pages))
        )
        if init_cuda_device is not None:
            self._check_cuda(
                self.lib.dory_l4_engine_init_cuda(self._handle, int(init_cuda_device)),
                "dory_l4_engine_init_cuda",
            )

    def plan_linear(self, m_tokens: int, n_out: int, k_in: int) -> dict[str, Any]:
        if self._handle is None:
            raise RuntimeError("Engine not created; call create() first")
        use_fp8 = ctypes.c_int32(0)
        split_k = ctypes.c_int32(1)
        sk_tiles = ctypes.c_int32(0)
        backend_id = self.lib.dory_l4_plan_linear(
            self._handle,
            int(m_tokens),
            int(n_out),
            int(k_in),
            ctypes.byref(use_fp8),
            ctypes.byref(split_k),
            ctypes.byref(sk_tiles),
        )
        return {
            "backend_id": int(backend_id),
            "use_fp8_tc": bool(use_fp8.value),
            "split_k": int(split_k.value),
            "stream_k_tiles": int(sk_tiles.value),
        }

    def upload_host_step_meta(self, d_meta_ptr: int, meta: HostStepMeta, stream: int = 0) -> None:
        rc = self.lib.dory_l4_cuda_memcpy_h2d(
            ctypes.c_void_p(d_meta_ptr),
            ctypes.byref(meta),
            ctypes.sizeof(HostStepMeta),
            ctypes.c_void_p(stream),
        )
        self._check_cuda(rc, "dory_l4_cuda_memcpy_h2d(HostStepMeta)")

    def launch_gdp_m3_decode_verify(
        self,
        d_meta_ptr: int,
        qkv_raw_ptr: int,
        z_raw_ptr: int,
        b_raw_ptr: int,
        a_raw_ptr: int,
        conv_w_ptr: int,
        a_log_ptr: int,
        dt_bias_ptr: int,
        norm_w_ptr: int,
        conv_state_ptr: int,
        ssm_state_ptr: int,
        out_y_ptr: int,
        *,
        bucket_batch: int,
        l_tok: int = 1,
        max_loops: int = 1,
        state_bf16_io: bool = False,
        beta_scale2: bool = False,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_gdp_m3_decode_verify(
            d_meta_ptr, qkv_raw_ptr, z_raw_ptr, b_raw_ptr, a_raw_ptr,
            conv_w_ptr, a_log_ptr, dt_bias_ptr, norm_w_ptr,
            conv_state_ptr, ssm_state_ptr, out_y_ptr,
            int(bucket_batch), int(l_tok), int(max_loops),
            1 if state_bf16_io else 0, 1 if beta_scale2 else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_gdp_m3_decode_verify")

    def launch_gdp_m3_decode_verify_sketch(
        self,
        d_meta_ptr: int,
        qkv_raw_ptr: int,
        z_raw_ptr: int,
        b_raw_ptr: int,
        a_raw_ptr: int,
        conv_w_ptr: int,
        a_log_ptr: int,
        dt_bias_ptr: int,
        norm_w_ptr: int,
        conv_state_ptr: int,
        ssm_state_ptr: int,
        out_y_ptr: int,
        *,
        sketch_out_ptr: int = 0,
        g_lo: float = 0.99,
        g_hi: float = 0.997,
        bucket_batch: int,
        l_tok: int = 1,
        max_loops: int = 1,
        state_bf16_io: bool = False,
        beta_scale2: bool = False,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_gdp_m3_decode_verify_sketch(
            d_meta_ptr, qkv_raw_ptr, z_raw_ptr, b_raw_ptr, a_raw_ptr,
            conv_w_ptr, a_log_ptr, dt_bias_ptr, norm_w_ptr,
            conv_state_ptr, ssm_state_ptr, out_y_ptr,
            sketch_out_ptr, float(g_lo), float(g_hi),
            int(bucket_batch), int(l_tok), int(max_loops),
            1 if state_bf16_io else 0, 1 if beta_scale2 else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_gdp_m3_decode_verify_sketch")

    def gdp_sketch_hash(self, head: int, row: int, col: int) -> tuple[int, float]:
        bucket = ctypes.c_int32(0)
        sign = ctypes.c_float(0.0)
        self.lib.dory_l4_gdp_sketch_hash(
            ctypes.c_uint32(head),
            ctypes.c_uint32(row),
            ctypes.c_uint32(col),
            ctypes.byref(bucket),
            ctypes.byref(sign),
        )
        return int(bucket.value), float(sign.value)

    def launch_gdp_m3_chunked_wy_prefill(
        self,
        v_conv_ptr: int,
        k_conv_ptr: int,
        q_conv_ptr: int,
        beta_in_ptr: int,
        log_g_ptr: int,
        ssm_state_ptr: int,
        out_o_ptr: int,
        *,
        batch: int,
        seq_len: int,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_gdp_m3_chunked_wy_prefill(
            v_conv_ptr, k_conv_ptr, q_conv_ptr, beta_in_ptr, log_g_ptr,
            ssm_state_ptr, out_o_ptr, int(batch), int(seq_len), stream,
        )
        self._check_cuda(rc, "dory_l4_launch_gdp_m3_chunked_wy_prefill")

    def launch_build_cond_luts_range(
        self,
        cond_vecs_ptr: int,
        gamma_w_ptr: int,
        gamma_b_ptr: int,
        beta_w_ptr: int,
        beta_b_ptr: int,
        gate_w_ptr: int,
        gate_b_ptr: int,
        agate_w_ptr: int,
        agate_b_ptr: int,
        film_lut_out_ptr: int,
        gate_lut_out_ptr: int,
        *,
        n_layers: int,
        n_lut: int,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_build_cond_luts_range(
            cond_vecs_ptr, gamma_w_ptr, gamma_b_ptr, beta_w_ptr, beta_b_ptr,
            gate_w_ptr, gate_b_ptr, agate_w_ptr, agate_b_ptr,
            film_lut_out_ptr, gate_lut_out_ptr, int(n_layers), int(n_lut), stream,
        )
        self._check_cuda(rc, "dory_l4_launch_build_cond_luts_range")

    def launch_rmsnorm_film_lora_down(
        self,
        d_meta_ptr: int,
        x_in_ptr: int,
        rms_w_ptr: int,
        film_lut_ptr: int,
        gate_lut_ptr: int,
        down_proj_w_ptr: int,
        y_film_out_ptr: int,
        h_rank_out_ptr: int,
        *,
        m_tokens: int,
        rms_eps: float = 1e-5,
        gate_post_b: bool = False,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_rmsnorm_film_lora_down(
            d_meta_ptr, x_in_ptr, rms_w_ptr, film_lut_ptr, gate_lut_ptr,
            down_proj_w_ptr, y_film_out_ptr, h_rank_out_ptr,
            int(m_tokens), float(rms_eps), 1 if gate_post_b else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_rmsnorm_film_lora_down")

    def launch_lora_up_add_seam_epilogue(
        self,
        d_meta_ptr: int,
        x_res_ptr: int,
        mixer_out_ptr: int,
        h_rank_ptr: int,
        up_proj_w_ptr: int,
        film_lut_ptr: int,
        prev_state_ptr: int,
        beta_state_ptr: int,
        seam_lut_ptr: int,
        out_state_ptr: int,
        *,
        m_tokens: int,
        apply_seam: bool = False,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_lora_up_add_seam_epilogue(
            d_meta_ptr, x_res_ptr, mixer_out_ptr, h_rank_ptr, up_proj_w_ptr,
            film_lut_ptr, prev_state_ptr, beta_state_ptr, seam_lut_ptr, out_state_ptr,
            int(m_tokens), 1 if apply_seam else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_lora_up_add_seam_epilogue")

    def launch_kv_quantize_write_q84(
        self,
        d_meta_ptr: int,
        k_in_ptr: int,
        v_in_ptr: int,
        k_q8_ptr: int,
        k_scale_ptr: int,
        v_q4_ptr: int,
        v_scale_ptr: int,
        *,
        num_pages: int,
        bucket_batch: int,
        l_tok: int = 1,
        commit_to_paged: bool = True,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_kv_quantize_write_q84(
            d_meta_ptr, k_in_ptr, v_in_ptr,
            k_q8_ptr, k_scale_ptr, v_q4_ptr, v_scale_ptr,
            int(num_pages), int(bucket_batch), int(l_tok),
            1 if commit_to_paged else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_kv_quantize_write_q84")

    def launch_nope_fa2_q84_decode(
        self,
        d_meta_ptr: int,
        q_in_ptr: int,
        k_q8_ptr: int,
        k_scale_ptr: int,
        v_q4_ptr: int,
        v_scale_ptr: int,
        *,
        num_pages: int,
        split_o_ptr: int,
        split_m_ptr: int,
        split_l_ptr: int,
        out_o_ptr: int,
        bucket_batch: int,
        max_splits: int = 4,
        has_shared_prefix: bool = False,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_nope_fa2_q84_decode(
            d_meta_ptr, q_in_ptr,
            k_q8_ptr, k_scale_ptr, v_q4_ptr, v_scale_ptr,
            int(num_pages), split_o_ptr, split_m_ptr, split_l_ptr, out_o_ptr,
            int(bucket_batch), int(max_splits), 1 if has_shared_prefix else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_nope_fa2_q84_decode")

    def launch_tito_split_v_sample(
        self,
        d_meta_ptr: int,
        logits_bf16_ptr: int,
        partials_ptr: int,
        ring_slab_ptr: int,
        *,
        ring_write_idx: int,
        bucket_batch: int,
        exec_depths_ptr: int = 0,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_launch_tito_split_v_sample(
            d_meta_ptr, logits_bf16_ptr, partials_ptr, ring_slab_ptr,
            int(ring_write_idx), int(bucket_batch), exec_depths_ptr, stream,
        )
        self._check_cuda(rc, "dory_l4_launch_tito_split_v_sample")

    def relu2_union_pack_f16(
        self,
        z_f16_ptr: int,
        a_packed_f16_ptr: int,
        active_k_ptr: int,
        num_active_ptr: int,
        *,
        batch: int,
        d_ff: int = 12288,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_relu2_union_pack_f16(
            z_f16_ptr, a_packed_f16_ptr, active_k_ptr, num_active_ptr,
            int(batch), int(d_ff), stream,
        )
        self._check_cuda(rc, "dory_l4_relu2_union_pack_f16")

    def sp_union_down_proj_f16(
        self,
        a_packed_f16_ptr: int,
        active_k_ptr: int,
        num_active_ptr: int,
        w_down_f16_ptr: int,
        out_f16_ptr: int,
        *,
        batch: int,
        d_ff: int = 12288,
        d_model: int = 3072,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_sp_union_down_proj_f16(
            a_packed_f16_ptr, active_k_ptr, num_active_ptr, w_down_f16_ptr, out_f16_ptr,
            int(batch), int(d_ff), int(d_model), stream,
        )
        self._check_cuda(rc, "dory_l4_sp_union_down_proj_f16")

    def relu2_sparse_down_f16(
        self,
        z_f16_ptr: int,
        w_down_f16_ptr: int,
        out_f16_ptr: int,
        a_packed_f16_ptr: int,
        active_k_ptr: int,
        num_active_ptr: int,
        *,
        batch: int,
        d_ff: int = 12288,
        d_model: int = 3072,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_relu2_sparse_down_f16(
            z_f16_ptr, w_down_f16_ptr, out_f16_ptr,
            a_packed_f16_ptr, active_k_ptr, num_active_ptr,
            int(batch), int(d_ff), int(d_model), stream,
        )
        self._check_cuda(rc, "dory_l4_relu2_sparse_down_f16")

    def m3_treewy_verify_f32(
        self,
        s0_f32_ptr: int,
        parent_i32_ptr: int,
        q_f32_ptr: int,
        k_f32_ptr: int,
        v_f32_ptr: int,
        beta_f32_ptr: int,
        log_g_f32_ptr: int,
        out_f32_ptr: int,
        v_tilde_f32_ptr: int,
        *,
        batch: int,
        num_nodes: int,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_m3_treewy_verify_f32(
            s0_f32_ptr, parent_i32_ptr, q_f32_ptr, k_f32_ptr, v_f32_ptr,
            beta_f32_ptr, log_g_f32_ptr, out_f32_ptr, v_tilde_f32_ptr,
            int(batch), int(num_nodes), stream,
        )
        self._check_cuda(rc, "dory_l4_m3_treewy_verify_f32")

    def m3_treewy_reconstruct_state_f32(
        self,
        s0_f32_ptr: int,
        v_tilde_f32_ptr: int,
        k_f32_ptr: int,
        log_g_f32_ptr: int,
        parent_i32_ptr: int,
        accepted_nodes_i32_ptr: int,
        s_out_f32_ptr: int,
        *,
        batch: int,
        num_nodes: int,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_m3_treewy_reconstruct_state_f32(
            s0_f32_ptr, v_tilde_f32_ptr, k_f32_ptr, log_g_f32_ptr,
            parent_i32_ptr, accepted_nodes_i32_ptr, s_out_f32_ptr,
            int(batch), int(num_nodes), stream,
        )
        self._check_cuda(rc, "dory_l4_m3_treewy_reconstruct_state_f32")

    def router_v2_decide_f16(
        self,
        h13_f16_ptr: int,
        w_proj_f16_ptr: int,
        proj_b_f32_ptr: int,
        bn_w_f32_ptr: int,
        bn_b_f32_ptr: int,
        gate_w_f16_ptr: int,
        gate_b_f32_ptr: int,
        out_w_f16_ptr: int,
        depth_values_f32_ptr: int,
        workspace_f32_ptr: int,
        out_score_f32_ptr: int,
        out_routed_k_i32_ptr: int,
        *,
        prompt_len: int,
        d_model: int = 3072,
        d_mid: int = 64,
        n_classes: int = 3,
        alpha_ema: float = 0.15,
        rms_eps: float = 1e-5,
        router_tau: float = 1.0,
        tail_weight: float = 0.65,
        tail_window: int = 32,
        tau_12: float = 1.75,
        tau_24: float = 2.65,
        hard_pin_ctx_tokens: int = 32768,
        is_compaction_turn: bool = False,
        stream: int = 0,
    ) -> None:
        rc = self.lib.dory_l4_router_v2_decide_f16(
            h13_f16_ptr, w_proj_f16_ptr, proj_b_f32_ptr, bn_w_f32_ptr, bn_b_f32_ptr,
            gate_w_f16_ptr, gate_b_f32_ptr, out_w_f16_ptr, depth_values_f32_ptr,
            workspace_f32_ptr, out_score_f32_ptr, out_routed_k_i32_ptr,
            int(prompt_len), int(d_model), int(d_mid), int(n_classes),
            float(alpha_ema), float(rms_eps), float(router_tau), float(tail_weight),
            int(tail_window), float(tau_12), float(tau_24),
            int(hard_pin_ctx_tokens), 1 if is_compaction_turn else 0, stream,
        )
        self._check_cuda(rc, "dory_l4_router_v2_decide_f16")

    def close(self) -> None:
        if self._handle is not None:
            self.lib.dory_l4_engine_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "DoryL4Bridge":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def pack_router_v2_weights(router: Any, device: Any = "cuda") -> dict[str, Any]:
    """Algebraically fold a PyTorch `ContextEMADory2Router` into compact L2-resident GPU buffers.

    Folds `RMSNorm.weight` and `[h_norm, h_ema, h_norm - h_ema]` into:
      - `w_proj_f16`: `[2*(R+C), D]` FP16 (`W_cur = (W0+W2)*norm_w`, `W_ema = (W1-W2)*norm_w`)
      - `proj_b_f32`: `[R+C]` FP32 (`[down_b; skip_b]`)
      - `bn_w_f32`, `bn_b_f32`: `[R]` FP32
      - `gate_w_f16`: `[R, R]` FP16, `gate_b_f32`: `[R]` FP32
      - `out_w_f16`: `[C, R]` FP16, `depth_values_f32`: `[C]` FP32
    Total GPU footprint: ~813 KB (3-way), ~801 KB (floor2), ~826 KB (4-way).
    """
    import torch

    D = int(router.hidden_size)
    R = int(router.rank)
    C = int(router.num_classes)
    with torch.no_grad():
        nw = router.norm.weight.detach().float().unsqueeze(0)  # [1, D]
        w_all = torch.cat(
            [router.down_proj.weight.detach().float(), router.skip_proj.weight.detach().float()],
            dim=0,
        )  # [R+C, 3*D]
        w_cur = (w_all[:, :D] + w_all[:, 2 * D :]) * nw
        w_ema = (w_all[:, D : 2 * D] - w_all[:, 2 * D :]) * nw
        w_proj_f16 = torch.cat([w_cur, w_ema], dim=0).to(device=device, dtype=torch.float16).contiguous()
        proj_b_f32 = torch.cat(
            [router.down_proj.bias.detach().float(), router.skip_proj.bias.detach().float()],
            dim=0,
        ).to(device=device, dtype=torch.float32).contiguous()
        bn_w_f32 = router.bottleneck_norm.weight.detach().to(device=device, dtype=torch.float32).contiguous()
        bn_b_f32 = router.bottleneck_norm.bias.detach().to(device=device, dtype=torch.float32).contiguous()
        gate_w_f16 = router.gate_proj.weight.detach().to(device=device, dtype=torch.float16).contiguous()
        gate_b_f32 = router.gate_proj.bias.detach().to(device=device, dtype=torch.float32).contiguous()
        out_w_f16 = router.out_proj.weight.detach().to(device=device, dtype=torch.float16).contiguous()
        depth_values_f32 = router.depth_values.detach().to(device=device, dtype=torch.float32).contiguous()

    tensors = {
        "w_proj_f16": w_proj_f16,
        "proj_b_f32": proj_b_f32,
        "bn_w_f32": bn_w_f32,
        "bn_b_f32": bn_b_f32,
        "gate_w_f16": gate_w_f16,
        "gate_b_f32": gate_b_f32,
        "out_w_f16": out_w_f16,
        "depth_values_f32": depth_values_f32,
    }
    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    tensors["d_model"] = D
    tensors["d_mid"] = R
    tensors["n_classes"] = C
    tensors["alpha_ema"] = float(router.alpha_ema)
    tensors["rms_eps"] = float(getattr(router.norm, "eps", 1e-5))
    tensors["total_bytes"] = int(total_bytes)
    return tensors


if __name__ == "__main__":
    print(
        f"Dory2AbiHeader={ctypes.sizeof(Dory2AbiHeader)}B "
        f"TitoTokenRecord={ctypes.sizeof(TitoTokenRecord)}B "
        f"HostStepMeta={ctypes.sizeof(HostStepMeta)}B "
        f"detected_arch={detect_cuda_arch()}"
    )
