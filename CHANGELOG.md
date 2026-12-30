# Changelog

## 2026-12-30
- Integrated DFlash2 `selector_chain15` with exact TP=2 Top-16 candidate merge (`k_merge_topk16_tp2`) and fixed draft logit scaling (`scale=1.0, softcap=0.0`).
- Added ping-pong double-buffered NVLink FP32 AllReduce to eliminate inter-GPU skew races.
- Fixed sliding-window `df_d_kv_len` beyond 2048 tokens (verified semantic coherence at 2,176-token prompt).
- Expanded context window from 16K to 262,144 tokens (full FP16 KV on 13 global layers, ~10.87/10.67 GiB used per GPU).
- Enabled `STRATA_SM75_WO_MODE=4` (`intra_sk<4,2>`) by default (-0.5ms verify, +7.3% prefill).
- Built `muse_server.py` (`--stdio-server` OpenAI wrapper with SSE, `reasoning_content`, tool calls, prefix KV reuse, sampling, `/metrics`) and deployed via `systemctl --user enable --now muse-tp2.service`.
