BUILD = build

HOST_OS := $(shell uname -s)
ifeq ($(HOST_OS),Darwin)
METAL_FLAGS = -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter -fobjc-arc -DQWEN_METAL -Isrc
METAL_SOURCE = $(BUILD)/qwen_kernels.metal
METAL_HOST = src/metal/runtime.mm src/metal/launch.mm
METAL_LIBS = -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -lz -Wl,-sectcreate,__TEXT,__qwen_kernels,$(METAL_SOURCE)
METAL_DEPS = $(METAL_HOST) $(METAL_SOURCE) src/metal/runtime.h src/common.h src/kernels.h

all: $(BUILD)/qwen_image_native

$(METAL_SOURCE): src/metal/parameters.h src/metal/kernels.metal src/metal/dit_fused.metal | $(BUILD)
	cat $^ > $@

$(BUILD)/qwen_image_native: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h $(METAL_DEPS) | $(BUILD)
	$(CXX) $(METAL_FLAGS) -x objective-c++ src/main.hip $(METAL_HOST) $(METAL_LIBS) -o $@

$(BUILD)/bench_dit_pipeline: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_pipeline.h tools/bench_dit_pipeline_runtime.h $(METAL_DEPS) | $(BUILD)
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_PIPELINE_BENCH -x objective-c++ src/main.hip $(METAL_HOST) $(METAL_LIBS) -o $@

$(BUILD)/bench_dit_stores.metal: $(METAL_SOURCE) tools/bench_dit_int8.metal
	cat $^ > $@

$(BUILD)/bench_dit_stores: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_pipeline.h tools/bench_dit_pipeline_runtime.h $(METAL_DEPS) $(BUILD)/bench_dit_stores.metal
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_PIPELINE_BENCH -DQWEN_METAL_STORE_BENCH -x objective-c++ src/main.hip $(METAL_HOST) $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_stores.metal,$(METAL_LIBS)) -o $@

$(BUILD)/bench_dit_combo.metal: $(METAL_SOURCE) tools/bench_dit_sdpa.metal tools/bench_dit_int8.metal tools/bench_dit_tiles.metal
	cat $^ > $@

$(BUILD)/test_dit_tiles: tools/test_dit_tiles.cpp tools/bench_dit_tiles.metal | $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra $< -o $@

COMBO_DEPS = src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_pipeline.h tools/bench_dit_pipeline_runtime.h tools/bench_dit_combo.h $(METAL_DEPS) $(BUILD)/bench_dit_combo.metal
COMBO_FLAGS = $(METAL_FLAGS) -Itools -DQWEN_METAL_PIPELINE_BENCH -DQWEN_METAL_STORE_BENCH -DQWEN_METAL_COMBO_BENCH
COMBO_LIBS = $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_combo.metal,$(METAL_LIBS))

$(BUILD)/bench_dit_combo: $(COMBO_DEPS)
	$(CXX) $(COMBO_FLAGS) -x objective-c++ src/main.hip $(METAL_HOST) $(COMBO_LIBS) -o $@

$(BUILD)/bench_dit_combo_metallib: $(COMBO_DEPS) $(BUILD)/bench_dit_combo.metallib
	$(CXX) $(COMBO_FLAGS) -DQWEN_PRECOMPILED_METAL -x objective-c++ src/main.hip $(METAL_HOST) $(COMBO_LIBS) -Wl,-sectcreate,__TEXT,__qwen_metallib,$(BUILD)/bench_dit_combo.metallib -o $@

$(BUILD)/bench_dit_stride.metal: $(METAL_SOURCE) tools/bench_dit_stride.metal
	cat $^ > $@

$(BUILD)/bench_dit_stride: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_pipeline.h tools/bench_dit_pipeline_runtime.h tools/bench_dit_stride.h $(METAL_DEPS) $(BUILD)/bench_dit_stride.metal
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_PIPELINE_BENCH -DQWEN_METAL_STRIDE_BENCH -x objective-c++ src/main.hip $(METAL_HOST) $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_stride.metal,$(METAL_LIBS)) -o $@

$(BUILD)/bench_dit_keys.metal: $(METAL_SOURCE) tools/bench_dit_keys.metal
	cat $^ > $@

$(BUILD)/bench_dit_keys: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_pipeline.h tools/bench_dit_pipeline_runtime.h tools/bench_dit_keys.h tools/bench_dit_keys_runtime.h $(METAL_DEPS) $(BUILD)/bench_dit_keys.metal
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_PIPELINE_BENCH -DQWEN_METAL_KEYS_BENCH -x objective-c++ src/main.hip $(METAL_HOST) $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_keys.metal,$(METAL_LIBS)) -o $@

$(BUILD)/bench_te_load: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_te_load.h $(METAL_DEPS) | $(BUILD)
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_TE_BENCH -x objective-c++ src/main.hip $(METAL_HOST) $(METAL_LIBS) -o $@

$(BUILD)/bench_dit_strassen.metal: $(METAL_SOURCE) tools/bench_dit_strassen.metal
	cat $^ > $@

$(BUILD)/bench_dit_strassen: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_strassen.h tools/bench_dit_strassen.mm $(METAL_DEPS) $(BUILD)/bench_dit_strassen.metallib
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_STRASSEN_BENCH -DQWEN_PRECOMPILED_METAL -x objective-c++ src/main.hip $(METAL_HOST) tools/bench_dit_strassen.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_strassen.metal,$(METAL_LIBS)) -Wl,-sectcreate,__TEXT,__qwen_metallib,$(BUILD)/bench_dit_strassen.metallib -o $@

$(BUILD)/bench_dit_zero.metal: $(METAL_SOURCE) tools/bench_dit_zero.metal
	cat $^ > $@

$(BUILD)/bench_dit_zero: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h tools/bench_dit_zero.h tools/bench_dit_zero.mm $(METAL_DEPS) $(BUILD)/bench_dit_zero.metallib
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_ZERO_BENCH -DQWEN_PRECOMPILED_METAL -x objective-c++ src/main.hip $(METAL_HOST) tools/bench_dit_zero.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_zero.metal,$(METAL_LIBS)) -Wl,-sectcreate,__TEXT,__qwen_metallib,$(BUILD)/bench_dit_zero.metallib -o $@

$(BUILD)/qwen_kernels.metallib $(BUILD)/bench_dit_combo.metallib $(BUILD)/bench_dit_strassen.metallib $(BUILD)/bench_dit_zero.metallib: $(BUILD)/%.metallib: $(BUILD)/%.metal
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_TENSOR_INT8=1 -fmodules-cache-path=$(BUILD)/metal-modules $< -o $@

$(BUILD)/qwen_image_native_metallib: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h $(METAL_DEPS) $(BUILD)/qwen_kernels.metallib | $(BUILD)
	$(CXX) $(METAL_FLAGS) -DQWEN_PRECOMPILED_METAL -x objective-c++ src/main.hip $(METAL_HOST) $(METAL_LIBS) -Wl,-sectcreate,__TEXT,__qwen_metallib,$(BUILD)/qwen_kernels.metallib -o $@

$(BUILD)/metal_test_%: tools/test_%.hip $(METAL_DEPS) src/safetensors.h | $(BUILD)
	$(CXX) $(METAL_FLAGS) -x objective-c++ $< $(METAL_HOST) $(METAL_LIBS) -o $@

$(BUILD)/bench_dit_throughput.metal: $(METAL_SOURCE) tools/bench_dit_throughput.metal tools/bench_dit_sdpa.metal tools/bench_dit_int8.metal tools/bench_dit_delta.metal tools/bench_dit_cache.metal tools/bench_dit_skip.metal tools/bench_dit_hadamard.metal tools/bench_dit_temporal.metal tools/bench_dit_query.metal tools/bench_dit_tokens.metal
	cat $^ > $@

$(BUILD)/bench_dit_throughput: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h $(METAL_DEPS) $(BUILD)/bench_dit_throughput.metal tools/bench_dit_throughput.h tools/bench_dit_reuse.h tools/bench_dit_blocks.h tools/bench_dit_mass.h tools/bench_dit_sdpa.h tools/bench_dit_int8.h tools/bench_dit_delta.h tools/bench_dit_delta_replay.h tools/bench_dit_cache.h tools/bench_dit_skip.h tools/bench_dit_hadamard.h tools/bench_dit_overlap.h tools/bench_dit_temporal.h tools/bench_dit_query.h tools/bench_dit_tokens.h
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_THROUGHPUT_BENCH -x objective-c++ src/main.hip $(METAL_HOST) $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_throughput.metal,$(METAL_LIBS)) -o $@

$(BUILD)/metal_test_dit_tokens $(BUILD)/metal_test_dit_query $(BUILD)/metal_test_dit_skip $(BUILD)/metal_test_dit_hadamard: $(BUILD)/metal_test_dit_%: tools/test_dit_%.mm tools/bench_dit_%.h $(METAL_DEPS) $(BUILD)/bench_dit_throughput.metal
	$(CXX) $(METAL_FLAGS) $< src/metal/runtime.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_throughput.metal,$(METAL_LIBS)) -o $@

$(BUILD)/metal_test_dit_overlap: tools/test_dit_overlap.mm tools/bench_dit_overlap.h $(METAL_DEPS) $(BUILD)/bench_dit_throughput.metal
	$(CXX) $(METAL_FLAGS) -DQWEN_METAL_THROUGHPUT_BENCH $< src/metal/runtime.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_throughput.metal,$(METAL_LIBS)) -o $@

$(BUILD)/bench_dit_attention.metal: $(METAL_SOURCE) tools/bench_dit_attention.metal
	(echo '#define QWEN_METAL_ATTENTION_BENCH 1'; cat $^) > $@

$(BUILD)/bench_dit_attention: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h $(METAL_DEPS) $(BUILD)/bench_dit_attention.metal tools/bench_dit_attention.mm
	$(CXX) $(METAL_FLAGS) -DQWEN_METAL_ATTENTION_BENCH -x objective-c++ src/main.hip $(METAL_HOST) tools/bench_dit_attention.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_attention.metal,$(METAL_LIBS)) -o $@

$(BUILD)/bench_dit_mlp.metal: $(METAL_SOURCE) tools/bench_dit_mlp.metal
	cat $^ > $@

$(BUILD)/bench_dit_mlp: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h $(METAL_DEPS) $(BUILD)/bench_dit_mlp.metal tools/bench_dit_mlp.h tools/bench_dit_mlp.mm
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_MLP_BENCH -x objective-c++ src/main.hip $(METAL_HOST) tools/bench_dit_mlp.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_dit_mlp.metal,$(METAL_LIBS)) -o $@

$(BUILD)/bench_ane_block.metal: $(METAL_SOURCE) tools/bench_ane_block.metal
	cat $^ > $@

$(BUILD)/bench_ane_block: src/main.hip $(wildcard src/qwen_*.hip) src/safetensors.h src/png_writer.h $(METAL_DEPS) $(BUILD)/bench_ane_block.metal tools/bench_ane_block.h tools/bench_ane_block.mm
	$(CXX) $(METAL_FLAGS) -Itools -DQWEN_METAL_ANE_BENCH -x objective-c++ src/main.hip $(METAL_HOST) tools/bench_ane_block.mm $(subst $(METAL_SOURCE),$(BUILD)/bench_ane_block.metal,$(METAL_LIBS)) -framework CoreML -framework CoreVideo -framework IOSurface -o $@

$(BUILD)/bench_vae_attention: tools/bench_vae_attention.mm src/qwen_vae.hip src/safetensors.h src/png_writer.h $(METAL_DEPS) | $(BUILD)
	$(CXX) $(METAL_FLAGS) -x objective-c++ $< $(METAL_HOST) $(METAL_LIBS) -o $@

.PHONY: test-metal
test-metal: $(BUILD)/metal_test_i4_kernels $(BUILD)/metal_test_fa_i4 $(BUILD)/metal_test_inference
	$(BUILD)/metal_test_i4_kernels
	$(BUILD)/metal_test_fa_i4
	$(BUILD)/metal_test_inference

else
ROCM_PATH = /opt/rocm-7.14.0
export ROCM_PATH
HIPCC = $(ROCM_PATH)/bin/hipcc
CXXFLAGS = -O3 --offload-arch=gfx1151 --rocm-path=$(ROCM_PATH) -isystem $(ROCM_PATH)/include -std=c++17 -ffast-math -mllvm -amdgpu-early-inline-all=true -Wall -Wno-unused-function -Wno-unused-value
LDFLAGS = --rocm-path=$(ROCM_PATH) -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lz

OBJS = $(BUILD)/kernels_gemm_i8.o $(BUILD)/kernels_gemm_i4.o $(BUILD)/kernels_fa_bf16.o $(BUILD)/kernels_fa_i4.o $(BUILD)/kernels_glue.o $(BUILD)/kernels_vae.o $(BUILD)/main.o

all: $(BUILD)/qwen_image_native

$(BUILD)/%.o: src/%.hip src/common.h src/kernels.h | $(BUILD)
	$(HIPCC) $(CXXFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.hip src/common.h src/kernels.h src/safetensors.h src/png_writer.h src/qwen_te.hip src/qwen_dit.hip src/qwen_vae.hip | $(BUILD)
	$(HIPCC) $(CXXFLAGS) -c $< -o $@

$(BUILD)/qwen_image_native: $(OBJS)
	$(HIPCC) --offload-arch=gfx1151 $(OBJS) $(LDFLAGS) -o $@

endif

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all clean
