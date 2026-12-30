# muse-tp2 Maintenance Notes

- Standalone build uses vendored MIT headers in `third_party/strata/` (`make` -> `build/muse_tp2_df`).
- Do **NOT** apply target `logit_scale`/`softcap` to draft Top-16 selection; the draft GGUF expects raw logits (`scale=1.0f, softcap=0.0f`).
- Do **NOT** clamp `df_d_kv_len` to `SW_WIN`; `k_gqa_attention_fp16_w` handles ring wraparound via `pos0 - SW_WIN`.
- Keep `st.release.sys.global.u32` / `ld.acquire.sys.global.u32` in NVLink AllReduce / signal / top-k merge kernels (plain `volatile` + `__threadfence_system()` can spin-deadlock on Turing NVLink).
- Keep lock-scoped `SIGINT` abort + unbuffered stdout pipe drain in `muse_server.py` so disconnected streams never shift frames into subsequent requests.
- Remember to disable any other server bound to `:8000` (e.g., `vllm-dflash2.service`) before enabling `muse-tp2.service` on boot.
