#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_L4_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${CUDA_L4_DIR}"

echo "=== [1/4] Clean SM89 Build + Full ptxas Register/Spill Audit ==="
make clean
LOG_FILE="build/sm89_build.log"
mkdir -p build
make -j4 PTXAS_V=1 lib 2>&1 | tee "${LOG_FILE}"

echo ""
echo "=== [2/4] Verifying Zero Spill & <= 64 Regs/Thr on gdp_m3_decode_verify_kernel ==="
python3 - "${LOG_FILE}" << 'PYEOF'
import re, sys

log = open(sys.argv[1], encoding="utf-8").read()

# Check for compiler warnings
warn_lines = [ln for ln in log.splitlines() if "warning:" in ln.lower()]
if warn_lines:
    print("FAIL: Compiler warnings detected:")
    for ln in warn_lines:
        print(" ", ln)
    sys.exit(1)

# Parse ptxas function properties & register counts
blocks = re.split(r"ptxas info\s*:\s*Compiling entry function ", log)
gdp_found = 0
relu2_pack_found = 0
relu2_down_found = 0
treewy_verify_found = 0
treewy_recon_found = 0
router_v2_found = 0
for blk in blocks[1:]:
    m_fn = re.match(r"'([^']+)' for 'sm_89'", blk)
    if not m_fn:
        continue
    fn = m_fn.group(1)
    m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", blk)
    m_rg = re.search(r"Used (\d+) registers", blk)
    if not (m_sp and m_rg):
        continue
    stack_b, store_b, load_b = map(int, m_sp.groups())
    regs = int(m_rg.group(1))
    print(f"  sm_89 kernel {fn[:64]}: regs={regs}, stack={stack_b}B, spill_st={store_b}B, spill_ld={load_b}B")
    if stack_b != 0 or store_b != 0 or load_b != 0:
        print(f"FAIL: {fn} has local spill: stack={stack_b}, st={store_b}, ld={load_b}")
        sys.exit(1)
    if "gdp_m3_decode_verify" in fn:
        gdp_found += 1
        if regs > 64:
            print(f"FAIL: {fn} used {regs} > 64 registers!")
            sys.exit(1)
    if "relu2_union_mask_pack" in fn:
        relu2_pack_found += 1
    if "sp_union_down_proj" in fn:
        relu2_down_found += 1
    if "m3_treewy_verify_f32" in fn:
        treewy_verify_found += 1
    if "m3_treewy_reconstruct_state_f32" in fn:
        treewy_recon_found += 1
    if "router_v2_" in fn:
        router_v2_found += 1

if gdp_found == 0:
    print("FAIL: No gdp_m3_decode_verify_kernel ptxas entries found!")
    sys.exit(1)
if relu2_pack_found == 0 or relu2_down_found == 0:
    print(f"FAIL: Missing SpUn ReLU2 kernels in ptxas log: pack={relu2_pack_found}, down={relu2_down_found}")
    sys.exit(1)
if treewy_verify_found == 0 or treewy_recon_found == 0:
    print(f"FAIL: Missing M3 TreeWY kernels in ptxas log: verify={treewy_verify_found}, recon={treewy_recon_found}")
    sys.exit(1)
if router_v2_found < 3:
    print(f"FAIL: Missing Router v2 kernels in ptxas log: router_v2={router_v2_found}")
    sys.exit(1)
print(
    f"PASS: Verified {gdp_found} gdp_m3_decode_verify + {relu2_pack_found} relu2_pack + "
    f"{relu2_down_found} sp_union_down + {treewy_verify_found} m3_treewy_verify + "
    f"{treewy_recon_found} m3_treewy_reconstruct + {router_v2_found} router_v2 kernels: 0B spill, 0 warnings!"
)
PYEOF

echo ""
echo "=== [3/4] Building & Running Host Unit Tests (g++ -std=c++20 -O2 -Wall -Wextra -Werror) ==="
make test

echo ""
echo "=== [4/4] Verifying Python ctypes Bridge Against libdory_l4.so ==="
python3 - << 'PYEOF'
import sys
sys.path.insert(0, "python")
from dory_l4_bridge import DoryL4Bridge, Dory2AbiHeader, TitoTokenRecord

with DoryL4Bridge("build/libdory_l4.so") as br:
    abi = br.default_abi()
    assert abi.magic == 0x444F5232, f"Bad magic: {hex(abi.magic)}"
    assert abi.header_bytes == 128
    assert abi.max_loops == 4
    br.create(abi, max_batch=128, total_kv_pages=2048, init_cuda_device=None)
    p_dec = br.plan_linear(64, 3072, 3072)
    p_ver = br.plan_linear(256, 12288, 3072)
    assert p_dec["use_fp8_tc"] is False, f"Decode B=64 should use BF16, got {p_dec}"
    assert p_ver["use_fp8_tc"] is True, f"Verify M=256 should use FP8 E4M3 TC, got {p_ver}"
    print("  [PASS] Python ctypes bridge verified:", p_dec, p_ver)
PYEOF

echo ""
echo "=== ALL SM89 BUILD, PTXAS, HOST TEST & BRIDGE CHECKS PASSED ==="
