# Standalone Multi-Arch (SM89 L4 + SM75 T4/T2000) Dory 2.0 4B Inference Engine (`dory-l4`)
# ZERO cuBLAS, ZERO cuDNN, ZERO PyTorch, ZERO MLX, ZERO ggml.

CUDA_HOME ?= $(shell if [ -x "$(HOME)/.local/cuda-13.5/bin/nvcc" ]; then echo "$(HOME)/.local/cuda-13.5"; \
                     elif [ -x "/usr/local/cuda/bin/nvcc" ]; then echo "/usr/local/cuda"; \
                     elif [ -x "/opt/cuda/bin/nvcc" ]; then echo "/opt/cuda"; \
                     else dirname $$(dirname $$(which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)); fi)
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
PTXAS_V   ?= 1

# Target CUDA architecture(s):
#   CUDA_ARCH=sm_89          -> NVIDIA L4 (Ada Lovelace, default)
#   CUDA_ARCH=sm_75          -> NVIDIA Tesla T4 / Quadro T2000 (Turing)
#   CUDA_ARCH=fatbin         -> Fatbin containing both sm_75 and sm_89
#   CUDA_ARCH=sm_75,sm_89    -> Comma-separated list of sm_XY targets
#   CUDA_ARCH=auto           -> Auto-detect live GPU via nvidia-smi (fallback: sm_89)
CUDA_ARCH ?= sm_89

comma := ,

ifeq ($(CUDA_ARCH),auto)
  DETECTED_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d " .\r")
  RESOLVED_ARCH := $(if $(DETECTED_ARCH),sm_$(DETECTED_ARCH),sm_89)
else ifeq ($(CUDA_ARCH),fatbin)
  RESOLVED_ARCH := sm_75 sm_89
else
  RESOLVED_ARCH := $(subst $(comma), ,$(subst +, ,$(CUDA_ARCH)))
endif

GENCODE_FLAGS := $(foreach a,$(RESOLVED_ARCH),-gencode=arch=compute_$(subst sm_,,$(a)),code=$(a))

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj

CUDA_LIBDIR := $(shell if [ -d "$(CUDA_HOME)/lib64" ]; then echo "$(CUDA_HOME)/lib64"; else echo "$(CUDA_HOME)/lib"; fi)

PTXAS_FLAG := $(if $(filter 1,$(PTXAS_V)),--ptxas-options=-v,)

# Exact flags — NOTE: --use_fast_math is STRICTLY OMITTED on GDP, FA2, and TITO units!
NVCC_BASE_FLAGS := -std=c++20 -O3 -allow-unsupported-compiler \
                   $(GENCODE_FLAGS) \
                   --expt-relaxed-constexpr \
                   $(PTXAS_FLAG) \
                   -Iinclude \
                   -Xcompiler -fPIC,-Wall,-Wextra,-Werror

CXX_HOST_FLAGS  := -std=c++20 -O2 -Wall -Wextra -Werror -fPIC -Iinclude

# Precision-strict CUDA translation units (NEVER compiled with --use_fast_math)
STRICT_CU_SRCS := \
	src/kernels/gdp_m3_sm89.cu \
	src/kernels/m3_treewy_sm89.cu \
	src/kernels/nope_fa2_q84.cu \
	src/kernels/relu2_sparse_down.cu \
	src/kernels/router_v2_sm89.cu \
	src/bridge/tito_dlpack.cu

# General CUDA translation units
OTHER_CU_SRCS := \
	src/kernels/cond_film_lora.cu \
	src/quant/fitq2_adapter.cu \
	src/graph/bucket_graphs.cu \
	src/dory_l4_engine.cu

HOST_CC_SRCS := \
	src/sched/cdb_refill.cc

STRICT_CU_OBJS := $(patsubst src/%.cu,$(OBJ_DIR)/%.o,$(STRICT_CU_SRCS))
OTHER_CU_OBJS  := $(patsubst src/%.cu,$(OBJ_DIR)/%.o,$(OTHER_CU_SRCS))
HOST_CC_OBJS   := $(patsubst src/%.cc,$(OBJ_DIR)/%.o,$(HOST_CC_SRCS))
ALL_LIB_OBJS   := $(STRICT_CU_OBJS) $(OTHER_CU_OBJS) $(HOST_CC_OBJS)

LIB_SO         := $(BUILD_DIR)/libdory_l4.so
HOST_TEST_BIN  := $(BUILD_DIR)/test_dory_l4_host

.PHONY: all lib test clean info

all: lib test

info:
	@echo "CUDA_HOME=$(CUDA_HOME)"
	@echo "NVCC=$(NVCC)"
	@echo "CUDA_LIBDIR=$(CUDA_LIBDIR)"
	@echo "CUDA_ARCH=$(CUDA_ARCH)"
	@echo "RESOLVED_ARCH=$(RESOLVED_ARCH)"
	@echo "GENCODE_FLAGS=$(GENCODE_FLAGS)"

$(OBJ_DIR)/%.o: src/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_BASE_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_HOST_FLAGS) -c $< -o $@

lib: $(LIB_SO)

$(LIB_SO): $(ALL_LIB_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) -shared -fPIC $(ALL_LIB_OBJS) -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcudart -lpthread -lm -o $@
	@echo "Built $@ (arch=$(RESOLVED_ARCH))"

$(HOST_TEST_BIN): tests/test_dory_l4_host.cc src/sched/cdb_refill.cc include/dory_l4_abi.h include/cdb_refill.h
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXX_HOST_FLAGS) tests/test_dory_l4_host.cc src/sched/cdb_refill.cc -lm -o $@

test: $(HOST_TEST_BIN)
	./$(HOST_TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
