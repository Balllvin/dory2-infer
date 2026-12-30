# Pure-C11 + Metal 4 Makefile for NVIDIA-Nemotron-Labs-Dory2.0-4B (Apple Silicon)
# Zero .m/.mm/.py, zero Homebrew dylibs, zero MLX/ggml/llama.cpp/PyTorch/ONNX.

CC        := clang
AR        := ar
MKDIR_P   := mkdir -p
RM_RF     := rm -rf

INC_DIR   := include
SRC_DIR   := src
SHD_DIR   := shaders
BENCH_DIR := bench
TEST_DIR  := tests
TOOLS_DIR := tools
BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj

MACOS_MIN  ?= 26.5
ARCH_FLAGS := -arch arm64 -mcpu=native -mmacosx-version-min=$(MACOS_MIN)
OPT_FLAGS  ?= -O3 -DNDEBUG
WARN_FLAGS := -Wall -Wextra -Werror
CFLAGS     := -std=c11 $(OPT_FLAGS) $(ARCH_FLAGS) $(WARN_FLAGS) -I$(INC_DIR) -MMD -MP
ASAN_FLAGS := -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined $(ARCH_FLAGS) $(WARN_FLAGS) -I$(INC_DIR)

CPU_LIBS := -framework Accelerate -lpthread -lm

LDFLAGS := $(ARCH_FLAGS) \
           -framework Metal \
           -framework Foundation \
           -framework CoreFoundation \
           -framework IOKit \
           $(CPU_LIBS)

# Pure-C CPU modules (zero Metal dependency; safe for ASan/UBSan and offline tools)
CPU_CORE_SRCS := \
	$(SRC_DIR)/dory2_common.c \
	$(SRC_DIR)/dory2_quant.c \
	$(SRC_DIR)/dory2_model_pack.c \
	$(SRC_DIR)/dory2_kv.c \
	$(SRC_DIR)/dory2_tokenizer.c \
	$(SRC_DIR)/dory2_chat.c \
	$(SRC_DIR)/dory2_metrics.c \
	$(SRC_DIR)/dory2_spec.c \
	$(SRC_DIR)/dory2_safetensors.c \
	$(SRC_DIR)/dory2_fitq.c \
	$(SRC_DIR)/dory2_router.c \
	$(SRC_DIR)/dory2_sdl_probe.c \
	$(wildcard $(SRC_DIR)/dory2_kvrot.c) \
	$(wildcard $(SRC_DIR)/dory2_loopcd.c) \
	$(wildcard $(SRC_DIR)/dory2_lora.c)

# Full runtime modules (includes Metal wrapper, backend, HTTP/SSE server, CLI)
GPU_SRCS  := $(SRC_DIR)/dory2_metal.c $(SRC_DIR)/dory2_metal_backend.c $(SRC_DIR)/dory2_server.c
MAIN_SRC  := $(SRC_DIR)/main.c

CPU_OBJS  := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(CPU_CORE_SRCS))
GPU_OBJS  := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(GPU_SRCS))
MAIN_OBJ  := $(OBJ_DIR)/main.o
DEPS      := $(CPU_OBJS:.o=.d) $(GPU_OBJS:.o=.d) $(MAIN_OBJ:.o=.d)

ENGINE_BIN   := $(BUILD_DIR)/dory2-mac
CPU_LIB      := $(BUILD_DIR)/libdory2_cpu.a
CEILING_SRC  := $(BENCH_DIR)/hw_ceiling_metal.c
CEILING_BIN  := $(BUILD_DIR)/hw_ceiling_metal
BENCH_SRCS   := $(wildcard $(BENCH_DIR)/bench_*.c)
BENCH_BINS   := $(patsubst $(BENCH_DIR)/%.c,$(BUILD_DIR)/%,$(BENCH_SRCS))
TOOL_SRCS    := $(wildcard $(TOOLS_DIR)/*.c)
TOOL_BINS    := $(patsubst $(TOOLS_DIR)/%.c,$(BUILD_DIR)/tools/%,$(TOOL_SRCS))
MSL_SRCS     := $(sort $(wildcard $(SHD_DIR)/*.metal))
METALLIB     := $(BUILD_DIR)/dory2.metallib

.PHONY: all engine dory2-mac cpu-lib tools bench metallib test-cpu test-tokenizer-parity test_tokenizer_parity test-server-unit test_server_unit test-router-parity test_router_parity test-sdl-probe-parity test-lora-parity test-fitq-parity asan check-deps check-lean clean

all: engine cpu-lib tools metallib

$(OBJ_DIR) $(BUILD_DIR)/air $(BUILD_DIR)/tools:
	@$(MKDIR_P) $@

$(OBJ_DIR)/dory2_router.o: $(SRC_DIR)/dory2_router.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -ffp-contract=off -c $< -o $@

$(OBJ_DIR)/dory2_sdl_probe.o: $(SRC_DIR)/dory2_sdl_probe.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -ffp-contract=off -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

cpu-lib: $(CPU_LIB)

$(CPU_LIB): $(CPU_OBJS)
	$(AR) rcs $@ $(CPU_OBJS)
	@echo "Built $@"

engine dory2-mac: $(ENGINE_BIN)

$(ENGINE_BIN): $(MAIN_OBJ) $(GPU_OBJS) $(CPU_OBJS)
	$(CC) $(CFLAGS) $(MAIN_OBJ) $(GPU_OBJS) $(CPU_OBJS) $(LDFLAGS) -o $@
	@echo "Built $@"

tools: $(TOOL_BINS)

$(BUILD_DIR)/tools/%: $(TOOLS_DIR)/%.c $(CPU_LIB) | $(BUILD_DIR)/tools
	$(CC) $(CFLAGS) $< $(CPU_LIB) $(CPU_LIBS) -o $@
	@echo "Built $@"

bench:
	@if [ -f "$(CEILING_SRC)" ]; then \
		$(MAKE) $(CEILING_BIN); \
	else \
		echo "NOTE: $(CEILING_SRC) not present yet (owned by bench-verify)"; \
	fi
	@for b in $(BENCH_BINS); do $(MAKE) "$$b"; done

$(CEILING_BIN): $(CEILING_SRC) $(OBJ_DIR)/dory2_metal.o $(OBJ_DIR)/dory2_common.o $(OBJ_DIR)/dory2_kv.o $(OBJ_DIR)/dory2_quant.o
	$(CC) $(CFLAGS) $(CEILING_SRC) $(OBJ_DIR)/dory2_metal.o $(OBJ_DIR)/dory2_common.o $(OBJ_DIR)/dory2_kv.o $(OBJ_DIR)/dory2_quant.o $(LDFLAGS) -o $@
	@echo "Built $@"

$(BUILD_DIR)/bench_%: $(BENCH_DIR)/bench_%.c $(GPU_OBJS) $(CPU_OBJS)
	$(CC) $(CFLAGS) $< $(GPU_OBJS) $(CPU_OBJS) $(LDFLAGS) -o $@
	@echo "Built $@"

test-cpu: $(CPU_LIB)
	@if [ -f "$(TEST_DIR)/test_metal_cpu.c" ]; then \
		$(CC) $(CFLAGS) $(TEST_DIR)/test_metal_cpu.c $(CPU_LIB) $(CPU_LIBS) -o $(BUILD_DIR)/test_metal_cpu && \
		$(BUILD_DIR)/test_metal_cpu; \
	else \
		echo "NOTE: $(TEST_DIR)/test_metal_cpu.c not present yet; pure-C library built and ready"; \
	fi
	@if [ -f "$(TEST_DIR)/test_sdl_probe_parity.c" ]; then \
		$(CC) $(CFLAGS) -ffp-contract=off $(TEST_DIR)/test_sdl_probe_parity.c $(CPU_LIB) $(CPU_LIBS) -o $(BUILD_DIR)/test_sdl_probe_parity && \
		$(BUILD_DIR)/test_sdl_probe_parity; \
	fi

test-sdl-probe-parity: $(CPU_LIB)
	$(CC) $(CFLAGS) -ffp-contract=off $(TEST_DIR)/test_sdl_probe_parity.c $(CPU_LIB) $(CPU_LIBS) -o $(BUILD_DIR)/test_sdl_probe_parity
	$(BUILD_DIR)/test_sdl_probe_parity

test-tokenizer-parity test_tokenizer_parity: $(CPU_LIB)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_tokenizer_parity.c $(CPU_LIB) $(CPU_LIBS) -o $(BUILD_DIR)/test_tokenizer_parity
	$(BUILD_DIR)/test_tokenizer_parity

test-server-unit test_server_unit: $(CPU_LIB) $(OBJ_DIR)/dory2_server.o
	$(CC) $(CFLAGS) $(TEST_DIR)/test_server_unit.c $(OBJ_DIR)/dory2_server.o $(CPU_LIB) $(CPU_LIBS) -o $(BUILD_DIR)/test_server_unit
	$(BUILD_DIR)/test_server_unit

test-router-parity test_router_parity: $(CPU_LIB)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_router_parity.c $(CPU_LIB) $(CPU_LIBS) -o $(BUILD_DIR)/test_router_parity
	$(BUILD_DIR)/test_router_parity

test-lora-parity: $(CPU_LIB) $(OBJ_DIR)/dory2_metal.o
	$(CC) $(CFLAGS) $(TEST_DIR)/test_lora_metal_parity.c $(OBJ_DIR)/dory2_metal.o $(CPU_LIB) $(LDFLAGS) -o $(BUILD_DIR)/test_lora_metal_parity
	$(BUILD_DIR)/test_lora_metal_parity

test-fitq-parity: $(CPU_LIB) $(GPU_OBJS)
	@if [ -f "$(TEST_DIR)/test_fitq_parity.c" ]; then \
		$(CC) $(CFLAGS) $(TEST_DIR)/test_fitq_parity.c $(GPU_OBJS) $(CPU_LIB) $(LDFLAGS) -o $(BUILD_DIR)/test_fitq_parity && \
		echo "Built $(BUILD_DIR)/test_fitq_parity"; \
	else \
		echo "NOTE: $(TEST_DIR)/test_fitq_parity.c not present"; \
	fi

asan:
	@$(MKDIR_P) $(OBJ_DIR)
	@if [ -f "$(TEST_DIR)/test_metal_cpu.c" ]; then \
		$(CC) $(ASAN_FLAGS) $(TEST_DIR)/test_metal_cpu.c $(CPU_CORE_SRCS) $(CPU_LIBS) -o $(BUILD_DIR)/test_metal_cpu_asan && \
		$(BUILD_DIR)/test_metal_cpu_asan; \
	else \
		echo "ASan syntax+compile check on pure-C modules:"; \
		for f in $(CPU_CORE_SRCS); do \
			$(CC) $(ASAN_FLAGS) -c "$$f" -o $(OBJ_DIR)/dory2_asan_check.o || exit 1; \
		done; \
		rm -f $(OBJ_DIR)/dory2_asan_check.o; \
		echo "PASS: all pure-C modules compile cleanly under ASan/UBSan"; \
	fi
	@if [ -f "$(TEST_DIR)/test_sdl_probe_parity.c" ]; then \
		$(CC) $(ASAN_FLAGS) -ffp-contract=off $(TEST_DIR)/test_sdl_probe_parity.c $(CPU_CORE_SRCS) $(CPU_LIBS) -o $(BUILD_DIR)/test_sdl_probe_parity_asan && \
		$(BUILD_DIR)/test_sdl_probe_parity_asan; \
	fi

# Optional offline .metallib compile (runtime MSL 4.0 compile is used on CLT 26.5)
metallib: | $(BUILD_DIR)/air
	@if xcrun --find metal >/dev/null 2>&1 && xcrun --find metallib >/dev/null 2>&1; then \
		for f in $(MSL_SRCS); do \
			out="$(BUILD_DIR)/air/$$(basename "$${f%.metal}.air")"; \
			xcrun metal -std=metal4.0 -I$(SHD_DIR) -c "$$f" -o "$$out" || exit 1; \
		done; \
		xcrun metallib $(BUILD_DIR)/air/*.air -o $(METALLIB); \
		echo "Built $(METALLIB)"; \
	else \
		echo "NOTE: xcrun metal absent (CLT 26.5) -- runtime MSL 4.0 compile via newLibraryWithSource:options:error:"; \
	fi

check-deps: $(ENGINE_BIN)
	@bad_src="$$(find $(INC_DIR) $(SRC_DIR) $(SHD_DIR) $(TOOLS_DIR) $(BENCH_DIR) $(TEST_DIR) -maxdepth 3 \( -name '*.m' -o -name '*.mm' -o -name '*.py' \) 2>/dev/null || true)"; \
	if [ -n "$$bad_src" ]; then \
		echo "FAIL: forbidden source file(s):"; echo "$$bad_src"; exit 1; \
	fi
	@bad_inc="$$(grep -rnE '^\s*#\s*include\s*[<"](mlx|ggml|llama|Python|torch|onnx)|dlopen\s*\(' $(INC_DIR) $(SRC_DIR) $(SHD_DIR) $(TOOLS_DIR) 2>/dev/null || true)"; \
	if [ -n "$$bad_inc" ]; then \
		echo "FAIL: forbidden include or dlopen:"; echo "$$bad_inc"; exit 1; \
	fi
	@for bin in $(ENGINE_BIN) $(CEILING_BIN) $(BENCH_BINS) $(TOOL_BINS) $(BUILD_DIR)/test_metal_cpu $(BUILD_DIR)/test_sdl_probe_parity $(BUILD_DIR)/test_tokenizer_parity $(BUILD_DIR)/test_server_unit $(BUILD_DIR)/test_router_parity $(BUILD_DIR)/test_lora_metal_parity $(BUILD_DIR)/test_fitq_parity; do \
		if [ -f "$$bin" ]; then \
			echo "otool -L $$bin:"; \
			otool -L "$$bin"; \
			if otool -L "$$bin" | grep -iE 'mlx|ggml|llama|python|homebrew|libtorch|onnx|/opt/|/usr/local/'; then \
				echo "FAIL: forbidden dylib in $$bin"; exit 1; \
			fi; \
		fi; \
	done
	@echo "PASS: check-deps pure C11 + Metal/system frameworks only"

check-lean:
	bash formal/check_lean.sh

clean:
	$(RM_RF) $(BUILD_DIR)

-include $(DEPS)
