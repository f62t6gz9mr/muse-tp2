# Changelog

## 2026-12-30
- Integrated DFlash2 `selector_chain15` with exact TP=2 Top-16 candidate merge (`k_merge_topk16_tp2`) and fixed draft logit scaling (`scale=1.0, softcap=0.0`).
- Added ping-pong double-buffered NVLink FP32 AllReduce to eliminate inter-GPU skew races.
- Fixed sliding-window `df_d_kv_len` beyond 2048 tokens (verified semantic coherence at 2,176-token prompt).
- Expanded context window from 16K to 262,144 tokens (full FP16 KV on 13 global layers, ~10.87/10.67 GiB used per GPU).
- Enabled `STRATA_SM75_WO_MODE=4` (`intra_sk<4,2>`) by default (-0.5ms verify, +7.3% prefill).
- Built `muse_server.py` (`--stdio-server` OpenAI wrapper with SSE, `reasoning_content`, tool calls, prefix KV reuse, sampling, `/metrics`) and deployed via `systemctl --user enable --now muse-tp2.service`.

## 2026-12-30 (v2: SM75 FlashAttention + NVLink release/acquire)
- Added `muse_attn_sm75.cuh`: native Turing `mma.sync.m16n8k8` Split-KV GQA FlashAttention (17 KiB smem, zero duplicate KV loads across GQA 16:1 target & 4:1 draft).
  - Verify latency flat from 57→17,178 tok (`17.51 → 18.81ms` vs `43.66ms` old, `-57%`!).
  - Prefill at 17K tok: `494 → 910 tok/s` (`×1.84`).
  - Decode at 17K tok: `34.56 → 70.98 tok/s` (`×2.05`).
- Replaced `volatile` + `__threadfence_system()` in `k_nvlink_ar_fp32`, `k_nvlink_signal`, and `k_merge_topk16_tp2` with PTX hardware `st.release.sys.global.u32` / `ld.acquire.sys.global.u32` to eliminate Turing NVLink spin-wait deadlock.
