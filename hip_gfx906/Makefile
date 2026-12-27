# Standalone Radeon Pro VII (gfx906 / Vega 20) Dory 2.0 4B Inference Engine (`dory-gfx906`)
# ZERO rocBLAS, ZERO Tensile, ZERO hipBLAS, ZERO MIOpen, ZERO PyTorch, ZERO MLX, ZERO ggml.
# Official AMD ROCm 6.4/7.x dropped gfx906 from rocBLAS/Tensile; all W4A8/SpTS/GDP/FlashNoPE
# kernels compile directly via hipcc --offload-arch=gfx906 and link only libamdhip64.

ROCM_PATH ?= /opt/rocm
HIPCC     ?= $(ROCM_PATH)/bin/hipcc
CXX       ?= g++
GPU_ARCH  ?= gfx906

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
TEST_BIN  := $(BUILD_DIR)/test_hip_gfx906_host

ROCM_LIBDIR := $(shell if [ -d "$(ROCM_PATH)/lib64" ]; then echo "$(ROCM_PATH)/lib64"; else echo "$(ROCM_PATH)/lib"; fi)

# Exact precision-strict flags -- NOTE: -ffast-math and -munsafe-fp-atomics are STRICTLY OMITTED
# on GDP M=3 recurrence, TreeWY, Count-Sketch epilogue, FlashNoPE LSE combine, and SpTS/W4A8!
HIP_STRICT_FLAGS := -O3 --offload-arch=$(GPU_ARCH) -fno-gpu-rdc -D__HIP_PLATFORM_AMD__ \
                    -std=c++20 -fno-fast-math \
                    -Rpass-analysis=kernel-resource-usage \
                    -fPIC -Iinclude \
                    -Wall -Wextra -Werror

CXX_HOST_FLAGS   := -std=c++20 -O2 -Wall -Wextra -Werror -fPIC -Iinclude

STRICT_HIP_SRCS := \
	src/w4a8_gemm_gfx906.hip \
	src/spts_q4n32_gfx906.hip \
	src/gdp_m3_gfx906.hip \
	src/flash_nope_gfx906.hip \
	src/relu2_sparse_down_gfx906.hip

STRICT_HIP_OBJS := $(patsubst src/%.hip,$(OBJ_DIR)/%.o,$(STRICT_HIP_SRCS))
LIB_SO          := $(BUILD_DIR)/libdory_gfx906.so

.PHONY: all lib syntax-check test info clean

all: lib

info:
	@echo "ROCM_PATH=$(ROCM_PATH)"
	@echo "HIPCC=$(HIPCC)"
	@echo "ROCM_LIBDIR=$(ROCM_LIBDIR)"
	@echo "GPU_ARCH=$(GPU_ARCH)"
	@echo "HIP_STRICT_FLAGS=$(HIP_STRICT_FLAGS)"
	@echo "Runtime env: HSA_OVERRIDE_GFX_VERSION=9.0.6 (NEVER 9.0.8+)"
	@echo "Linked GPU libs: -lamdhip64 (ZERO rocBLAS / Tensile / hipBLAS)"

$(OBJ_DIR)/%.o: src/%.hip include/dory_gfx906_abi.h
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIP_STRICT_FLAGS) -c $< -o $@

lib: $(LIB_SO)

$(LIB_SO): $(STRICT_HIP_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(HIPCC) -shared -fPIC --offload-arch=$(GPU_ARCH) -fno-gpu-rdc $(STRICT_HIP_OBJS) \
		-L$(ROCM_LIBDIR) -Wl,-rpath,$(ROCM_LIBDIR) -lamdhip64 -lpthread -lm -o $@
	@echo "Built $@ (arch=$(GPU_ARCH), zero-rocBLAS, zero-Tensile)"

syntax-check: include/dory_gfx906_abi.h $(STRICT_HIP_SRCS)
	@printf '#include "dory_gfx906_abi.h"\nint main() { return (int)dory2_gdp_sketch_hash32(0u, 0u, 0u); }\n' | \
		$(CXX) $(CXX_HOST_FLAGS) -x c++ -fsyntax-only -
	@for f in $(STRICT_HIP_SRCS); do \
		$(CXX) $(CXX_HOST_FLAGS) -Wno-unknown-pragmas -Itests/hip_stubs -x c++ -fsyntax-only "$$f" || exit 1; \
	done
	@echo "Host C++20 ABI & 5-kernel syntax check passed (-std=c++20 -Wall -Wextra -Werror)"

$(TEST_BIN): tests/test_hip_gfx906_host.cpp include/dory_gfx906_abi.h
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXX_HOST_FLAGS) tests/test_hip_gfx906_host.cpp -lm -o $@

test: syntax-check $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
