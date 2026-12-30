# muse-tp2 Maintenance Notes
- Build source lives in `/home/l/Documents/项目/muse-sm75/engine/src/glimmer/muse_tp2_df.cu` (uses `glimmer_gguf.hpp`, `glimmer_kernels.cuh`, `glimmer_tiled_sm86.cuh`).
- Compile: `cd /home/l/Documents/项目/muse-sm75 && INCS=$(grep -m1 "INCLUDES =" build-sm75/build.ninja | sed "s/.*= //") && /usr/local/cuda-13.0/bin/nvcc -O3 -std=c++20 -arch=sm_75 --expt-relaxed-constexpr $INCS -Iengine/src/glimmer -Iengine/include -o build-sm75/muse_tp2_df engine/src/glimmer/muse_tp2_df.cu -lcublas`.
- Do NOT apply target `logit_scale`/`softcap` to draft Top-16 selection; draft GGUF expects raw logits (`1.0f, 0.0f`).
- Do NOT clamp `df_d_kv_len` to `SW_WIN`; `k_gqa_attention_fp16_w` handles ring wraparound via `pos0 - SW_WIN`.
- Note: system-level `vllm-dflash2.service` is stopped but still `enabled` on boot; disable it with sudo if you want `muse-tp2.service` to survive reboot without port `:8000` conflict.
