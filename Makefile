NVCC     ?= /usr/local/cuda-13.0/bin/nvcc
ARCH     ?= sm_75
BUILD    ?= build
INCS     := -I. -Ithird_party/strata/src/glimmer -Ithird_party/strata/include
NVFLAGS  := -O3 -std=c++20 -arch=$(ARCH) --expt-relaxed-constexpr $(INCS)
LDFLAGS  := -lcublas

.PHONY: all clean

all: $(BUILD)/muse_tp2_df

$(BUILD)/muse_tp2_df: muse_tp2_df.cu muse_attn_sm75.cuh glimmer_tiled_sm86.cuh
	@mkdir -p $(BUILD)
	$(NVCC) $(NVFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -rf $(BUILD)
