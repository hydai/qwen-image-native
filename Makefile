ROCM_PATH = /opt/rocm-7.14.0
export ROCM_PATH
HIPCC = $(ROCM_PATH)/bin/hipcc
CXXFLAGS = -O3 --offload-arch=gfx1151 --rocm-path=$(ROCM_PATH) -isystem $(ROCM_PATH)/include -std=c++17 -ffast-math -mllvm -amdgpu-early-inline-all=true -Wall -Wno-unused-function -Wno-unused-value
LDFLAGS = --rocm-path=$(ROCM_PATH) -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lz

BUILD = build
OBJS = $(BUILD)/kernels_gemm_i8.o $(BUILD)/kernels_gemm_i4.o $(BUILD)/kernels_fa_bf16.o $(BUILD)/kernels_fa_i4.o $(BUILD)/kernels_glue.o $(BUILD)/kernels_vae.o $(BUILD)/main.o

all: $(BUILD)/qwen_image_native

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.hip src/common.h src/kernels.h | $(BUILD)
	$(HIPCC) $(CXXFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.hip src/common.h src/kernels.h src/safetensors.h src/png_writer.h src/qwen_te.hip src/qwen_dit.hip src/qwen_vae.hip | $(BUILD)
	$(HIPCC) $(CXXFLAGS) -c $< -o $@

$(BUILD)/qwen_image_native: $(OBJS)
	$(HIPCC) --offload-arch=gfx1151 $(OBJS) $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD)

.PHONY: all clean
