# Changelog

## 2026-12-30

### v6 — Disconnect Pipe-Drain Fix (`186ec01`)
- Fixed cross-session crosstalk in `muse_server.py` caused by closing `EngineClient.generate_stream()` on client disconnect without draining remaining `TOK`/`DONE` lines from `proc.stdout`.
- Switched `proc.stdout` to unbuffered binary reads (`select` + `_readline`).
- Held `self.lock` across `finally:` abort, retrying `SIGINT` every `0.5s` until `DONE`/`ERR` is fully consumed (also covers the `g_abort_req = 0` race after prefill).
- Added `_resync_stale_locked()` (`PING/PONG`) before each new `GEN` and removed unlocked `abort_current()` calls.
- Verified with 3 consecutive hard-disconnect regression tests through `:8001`: abort & drain completes in `0.4–0.5 ms` with zero crosstalk.

### v5 — Pinned DMA Buffer Pool & Prefill Tiling (`e52725c`)
- Added reusable pinned DMA buffer pool (`g_pinned_pool`) in `muse_tp2_df.cu` to avoid repeated `cudaMallocHost`/`cudaFreeHost` (~408 ms overhead per save).
  - 20K session `SAVE` (`735.8 MiB`): `439.4 ms → 29.7 ms` (**26.0 GB/s**, **14.8× faster**).
  - End-to-end 20K swap HTTP latency: `~0.62 s → 0.181 s` (**3.4× faster**).
- Added `STRATA_PP_NTILES` tuning in `glimmer_tiled_sm86.cuh` and enabled `STRATA_PP_NTILES=4`:
  - `2K` prefill: `955.8 → 1,033.0 tok/s` (**+8.1%**).
  - `8K` prefill: `932.5 → 1,018.0 tok/s` (**+9.2%**).
- Added `MUSE_PROFILE_PP=1` stage-by-stage prefill profiler.

### v4 / v3 — Dual GPU Slots & 8-Slot RAM Session Bank (`68ad000`)
- Expanded all 52 target layers + 5 draft layers to linear full FP16 KV across 2 GPU slots (`slot=0`: 262,144 tokens, `slot=1`: 16,384 tokens side slot).
- Added 8-slot parallel PCIe RAM session bank (`MUSE_HOST_SLOTS=8`, `MUSE_HOST_RAM_GB=28`, saving full global layers + tail `MUSE_HOST_SW_SAVE=8192` sliding-window/draft tokens).

### v2 — Native SM75 FlashAttention & NVLink Release/Acquire (`7d4cc74`)
- Added `muse_attn_sm75.cuh`: native Turing `mma.sync.m16n8k8` Split-KV GQA FlashAttention (17 KiB shared memory, zero duplicate KV loads across GQA 16:1 target & 4:1 draft).
  - Microbenchmarks: `5.08×` to `38.31×` speedup (`err = 0.00000`).
  - 17K context E2E: verify `43.66 → 18.81 ms` (**-57%**), prefill `494 → 910 tok/s` (**1.84×**), decode `34.56 → 70.98 tok/s` (**2.05×**).
- Replaced `volatile` + `__threadfence_system()` in `k_nvlink_ar_fp32`, `k_nvlink_signal`, and `k_merge_topk16_tp2` with PTX `st.release.sys.global.u32` / `ld.acquire.sys.global.u32` to eliminate Turing NVLink spin-wait deadlocks.

### v1 — Initial Production Engine (`132a6c4`)
- Integrated DFlash2 `selector_chain15` with exact TP=2 Top-16 candidate merge (`k_merge_topk16_tp2`) and raw draft logits (`scale=1.0, softcap=0.0`).
- Added ping-pong double-buffered NVLink FP32 AllReduce to eliminate inter-GPU skew races.
- Fixed sliding-window `df_d_kv_len` ring wraparound beyond 2,048 tokens.
- Expanded context window from 16K to 262,144 tokens (ring-buffer mode: `10.87 / 10.67 GiB` per GPU).
- Enabled `STRATA_SM75_WO_MODE=4` (`intra_sk<4,2>`) by default (`-0.5 ms` verify, `+7.3%` prefill).
- Built `muse_server.py` (OpenAI-compatible HTTP server with SSE streaming, `reasoning_content`, `<atem:function_calls>` tool parsing, prefix KV reuse, `/tokenize`, `/detokenize`, `/health`, `/metrics`).

## 2026-12-30 (Open-Source Packaging)
- Vendored minimal MIT-licensed Strata headers under `third_party/strata/` with `THIRD_PARTY_NOTICES.md` and added standalone `Makefile`.
- Parameterized `start-muse-tp2.sh` and `muse-tp2.service` (including `STRATA_PP_NTILES=4`).
- Added complete bilingual documentation (`README.md` + `README.zh-CN.md`) with verified benchmarks, VRAM/RAM/disk usage, and configuration tables.
