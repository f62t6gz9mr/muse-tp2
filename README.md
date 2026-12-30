# muse-tp2

**Zero-NCCL True TP=2 + DFlash2 (`selector_chain15`) CUDA inference engine and OpenAI-compatible HTTP server for running `Muse-Glimmer-1.5-30B` (Q4_K_XL, 262K context) on dual RTX 2080 Ti 22G (SM75, NVLink NV2).**

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg">
  <img alt="Arch: SM75" src="https://img.shields.io/badge/CUDA-SM75%20(Turing)-76B900.svg">
  <img alt="Context: 262K" src="https://img.shields.io/badge/context-262%2C144%20tokens-0ab887.svg">
  <img alt="TP=2" src="https://img.shields.io/badge/parallel-Zero--NCCL%20TP%3D2-orange.svg">
</p>

---

## Highlights

- **Zero-NCCL True TP=2** across all 52 target layers, `output.weight`, and all 5 DFlash2 speculative draft layers using ping-pong double-buffered NVLink FP32 AllReduce with PTX `st.release.sys.global.u32` / `ld.acquire.sys.global.u32` synchronization (eliminates Turing NVLink spin-wait deadlocks and inter-GPU skew races).
- **Native SM75 Tensor-Core FlashAttention (`muse_attn_sm75.cuh`)**: `mma.sync.m16n8k8` Split-KV GQA FlashAttention using only **17 KiB** shared memory with zero duplicate KV loads (16:1 target GQA, 4:1 draft GQA). Up to **38.31×** faster attention kernel (`err = 0.00000`).
- **DFlash2 Speculative Decoding (`selector_chain15`)**: exact TP=2 Top-16 candidate merge (`k_merge_topk16_tp2`) with raw draft logits (`scale=1.0, softcap=0.0`), 7-token draft block (`dk=7`), greedy and top-16 sampling.
- **262,144-Token Context + Multi-Session KV Bank**:
  - **Dual GPU Slots**: `slot=0` (`262,144` tokens) + `slot=1` (`16,384` tokens side slot), full linear FP16 KV on all 52 target + 5 draft layers.
  - **8-Slot Parallel PCIe RAM Session Bank**: stores full global layers (13) + tail sliding-window/draft layers (`MUSE_HOST_SW_SAVE=8192`) in host RAM with a reusable pinned DMA buffer pool (**26.0 GB/s `SAVE`**, **23.2 GB/s `LOAD`**).
- **Fast Startup**: **~9.9–10.1 s** warm load (**27.9 s** cold page cache).
- **OpenAI-Compatible Server (`muse_server.py`)**: `tokenizers` + `jinja2` official `chat_template.jinja`, SSE streaming, `reasoning_content`, `<atem:function_calls>` tool-call parsing, prefix KV reuse, `/tokenize`, `/detokenize`, `/health`, `/metrics`, and **lock-scoped `SIGINT` abort + unbuffered stdout drain** on client disconnect (**0.4–0.5 ms**, zero cross-session crosstalk).
- **Standalone Build**: minimal MIT-licensed [Strata](https://github.com/Niko1221/Strata) headers are vendored under `third_party/strata/` — build with a single `make` command.

---

## Architecture

```text
Client (LAN / Local)
  ├─ [optional] LAN alias proxy (:8001 OpenAI / :11434 Ollama)
  └─▶ muse_server.py (127.0.0.1:8000, OpenAI-compatible HTTP + SSE)
        │  unbuffered stdio pipe (--stdio-server)
        │  lock-scoped SIGINT abort + pipe drain on disconnect
        ▼
      build/muse_tp2_df (Zero-NCCL True TP=2 CUDA engine, SM75)
        ├── GPU 0: RTX 2080 Ti 22G ◄── NVLink NV2 (PTX sys release/acquire) ──► GPU 1: RTX 2080 Ti 22G
        │     • Half of 52 target layers + LM head + 5 DFlash2 layers            • Half of 52 target layers + LM head + 5 DFlash2 layers
        │     • selector_chain15 (GPU 0 only)                                    • Full linear FP16 KV: slot=0 (262K) + slot=1 (16K)
        │     • Full linear FP16 KV: slot=0 (262K) + slot=1 (16K)
        └── Host RAM (PCIe 3.0 x16 DMA, reusable pinned buffer pool)
              • 8-slot session KV bank (default cap 28 GiB)
              • Stores full 13 global layers + tail 8,192 SW/draft tokens
```

---

## Tested Hardware & Software Environment

| Component | Specification |
|---|---|
| GPUs | **2× NVIDIA GeForce RTX 2080 Ti 22G** (`22,528 MiB` each, mod 22G, SM75 / Turing) |
| Interconnect | **NVLink NV2** (bidirectional P2P), PCIe 3.0 x16 |
| CPU | 2× Intel Xeon E5-2680 v4 (28 cores / 56 threads, single NUMA node, `performance` governor) |
| Host RAM | 60 GiB DDR4 (64 GB physical) + 8 GiB swap |
| Storage | Great Wall GW3000 512 GB NVMe (PCIe 3.0 x4) |
| OS / Kernel | Ubuntu Linux `7.0.0-44-generic` |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA Toolkit `13.0` (`nvcc V13.0.88`) |
| Compiler / Python | `g++ 15.2.0`, `tokenizers 0.23.2`, `jinja2 3.1.6` |

---

## Models & Disk Footprint

Weights are **not** included in this repository (Apache-2.0 licensed by Meta / converters).

| Role | File / Directory | Disk Size |
|---|---|---:|
| Target model (GGUF) | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | **15 GiB** |
| DFlash2 draft model (GGUF) | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | **1.8 GiB** |
| Tokenizer & `chat_template.jinja` | `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` (from `Muse-Glimmer-1.5-30B-NVFP4`) | **~27 MiB** |
| Total required on disk | (excluding optional full NVFP4 weights) | **~16.8 GiB** |

> Upstream model family: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/collections/meta-models/muse-glimmer-15) (Apache-2.0).

---

## Memory, VRAM, Power & Thermal Footprint

### GPU VRAM Usage (262,144 max context, FP16 KV)

| Mode | GPU 0 Allocated (`ready`) | GPU 1 Allocated (`ready`) | Free Headroom | `nvidia-smi` (live) |
|---|---:|---:|---:|---:|
| **v5 (default)**: Dual slot (`262K + 16K`), full linear FP16 KV on all 52+5 layers | **18.76 GiB** / 21.49 GiB | **18.56 GiB** / 21.49 GiB | `2.73 / 2.93 GiB` | `19,212 / 19,008 MiB` (`22,528 MiB` cap) |
| **v1/v2**: Single slot (`262K`), ring-buffer SW + full global 13 layers (`MUSE_SIDE_SEQ=0` layout) | **10.87 GiB** / 21.49 GiB | **10.67 GiB** / 21.49 GiB | `10.61 / 10.81 GiB` | — |

Exact **per-token FP16 KV breakdown** (v5 dual-slot linear mode):
- **Target** (52 layers × K+V × `1` KV head/GPU × `128` dim × `2 B`): **`26.0 KiB/tok/GPU`**
- **DFlash2 Draft** (5 layers × K+V × `4` KV heads/GPU × `128` dim × `2 B`): **`10.0 KiB/tok/GPU`**
- **Combined GPU KV**: **`36.0 KiB/tok/GPU`** (`72.0 KiB/tok` across 2 GPUs)
  - `slot=0` (`262,144` tok): `6.50 + 2.50` = **`9.00 GiB/GPU`** (`18.00 GiB` total)
  - `slot=1` (`16,384` tok): `0.41 + 0.16` = **`0.56 GiB/GPU`** (`1.12 GiB` total)
  - Total GPU KV (`slot=0 + slot=1`): **`9.56 GiB/GPU`** (`19.12 GiB` total)
- Model weights + DFlash2 + workspace + CUDA context: **`~9.20 GiB`** (GPU 0, includes GPU-0-only `selector_chain15`) / **`~9.00 GiB`** (GPU 1)

### Host RAM Session Bank Sizing (exact formula)

Each evicted session stores **full** KV for the 13 global layers (`13 KiB/tok` total across 2 GPUs) plus the **tail** `sw_save_len` (default `8,192`) tokens for the 39 sliding-window layers + 5 draft layers (`59 KiB/tok` total across 2 GPUs):

```text
host_bytes ≈ len_tokens × 13 KiB + min(len_tokens, MUSE_HOST_SW_SAVE) × 59 KiB
```

| Session Length | `sw_save_len` | Logged / Exact Host RAM Size | Measured `LOAD` Time |
|---:|---:|---:|---:|
| `2,600` tok | `2,600` | `182.8 MiB` | **`8.6 ms`** |
| `7,610` tok | `7,610` | `535.1 MiB` | **`24.4 ms`** |
| `20,783` tok | `8,192` | `735.8 MiB` | **`33.2 ms`** (`23.2 GB/s`) |
| `30,894` tok | `8,192` | `864.2 MiB` | **`39.1 ms`** |
| `53,750` tok | `8,192` | `1,154.4 MiB` | **`52.1 ms`** |
| `139,019` tok | `8,192` | `2,236.9 MiB` | **`100.4 ms`** |
| `161,602` tok | `8,192` | `2,523.6 MiB` | — |
| `187,005` tok | `8,192` | `2,846.1 MiB` | — |
| `262,144` tok | `8,192` | `3,800.0 MiB` (`3.71 GiB`) | — |

- **Idle / Light Live System Memory**: `4.9 GiB / 60 GiB` used (`55 GiB` available, `3.9 MiB` swap).
- **Load Time**: **`9.91–10.10 s`** warm page cache (`27.89 s` cold boot).
- **Active Load Power & Thermals** (`nvidia-smi` during sustained traffic):
  - GPU 0: **`173–177 W` / `240 W`**, **`64–65°C`** (fan `81%`)
  - GPU 1: **`173–176 W` / `240 W`**, **`67°C`** (fan `86%`)

---

## Real Benchmarks & Production Results

All numbers below are real measurements on the tested `2× RTX 2080 Ti 22G` machine (`max_seq=262144`, `dk=7`, `selector=1`, `attn75=1`, `WO_MODE=4`, `STRATA_PP_NTILES=4`).

### 1. CLI Reference Benchmarks (`256 gen`, `temp=0`, exact parity)

| Workload | Decode Speed | `avg_acc` | Tokens/Round | Verify | Draft | Prefill | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `CODE` (`WO_MODE=4`) | **`112.06 tok/s`** | `1.59` | `2.58` | `17.92 ms` | `4.45 ms` | `817.5 tok/s` | **32/32 exact** |
| `PROSE` (`WO_MODE=0`) | **`143.41 tok/s`** | `2.36` | `3.36` | `18.24 ms` | — | — | **32/32 exact** |

### 2. Live Gateway Smoke Tests (`:8001` OpenAI / `:11434` Ollama)

| Scenario | Decode Speed | `avg_acc` | TTFT |
|---|---:|---:|---:|
| Chinese prose streaming | `100.0 tok/s` | — | `0.365 s` |
| English code streaming (prefix reused) | `175.6 tok/s` | `2.94` | `0.056 s` |
| Multi-turn follow-up (prefix reused) | `178.0 tok/s` | `3.00` | `0.088 s` |
| Tool calling (`<atem:function_calls>`) | **`282.1 tok/s`** | `5.91` | — |
| Sampling (`temp=0.6`) | `192.9 tok/s` | `3.23` | — |
| Ollama `/api/chat` shim | `221.1 tok/s` | `3.92` | — |

### 3. Production Traffic Statistics (`315` real requests, `302` with `gen >= 16`)

Aggregated directly from `logs/muse-tp2.log` across real multi-turn coding and agentic sessions:

| Context Bucket | Requests (`n`) | Decode Median (Min – Max) | `avg_acc` Median | Draft (`d`) | Verify (`v`) | Cold Prefill Median (`n`) |
|---|---:|---:|---:|---:|---:|---:|
| `0 – 4K` | `22` | **`214.9 tok/s`** (`100.4 – 243.5`) | `3.70` | `3.50 ms` | `17.98 ms` | `986 tok/s` (`n=6`) |
| `4K – 16K` | `20` | **`166.9 tok/s`** (`99.7 – 303.7`) | `2.75` | `3.50 ms` | `18.28 ms` | `994 tok/s` (`n=12`) |
| `16K – 64K` | `67` | **`198.8 tok/s`** (`109.5 – 340.3`) | `3.72` | `3.51 ms` | `19.37 ms` | `898 tok/s` (`n=22`) |
| `64K – 128K` | `105` | **`154.6 tok/s`** (`80.1 – 319.0`) | `2.85` | `3.51 ms` | `20.69 ms` | `758 tok/s` (`n=55`) |
| `128K – 256K` | `88` | **`153.8 tok/s`** (`88.6 – 296.9`) | `2.96` | `3.51 ms` | `21.74 ms` | `666 tok/s` (`n=20`) |

> Even at **128K–256K context**, median verify latency only rises from **`17.98 ms` → `21.74 ms`** (+3.76 ms!) and median real-world decode stays above **`153 tok/s`**. Peak bursts reach **`340.3 tok/s`** (`avg_acc=7.00` on highly predictable structured/tool output).

### 4. SM75 Split-KV GQA FlashAttention (`muse_attn_sm75.cuh`)

Kernel microbenchmark (`err = 0.00000` on all cases):

| Kernel Case | Old Scalar Attention | New HMMA Split-KV | Speedup |
|---|---:|---:|---:|
| `target_T8_SW_2176` | `165.0 µs` | **`32.5 µs`** | **`5.08×`** |
| `target_T8_GL_8192` | `641.1 µs` | **`59.5 µs`** | **`10.77×`** |
| `target_T8_GL_32768` | `3,085.2 µs` | **`89.0 µs`** | **`34.67×`** |
| `target_T8_GL_65000` | `5,494.2 µs` | **`143.4 µs`** | **`38.31×`** |
| `draft_M16_SW_2192` | `155.9 µs` | **`24.8 µs`** | **`6.29×`** |
| `target_T64_GL_32768` (prefill) | `12,085.3 µs` | **`3,523.5 µs`** | **`3.43×`** |

End-to-end impact at **17K context** (`57 → 17,178` tok):
- Verify latency: `43.66 ms` → **`18.81 ms`** (**`-57%`**, virtually flat from `57` tok `17.51 ms`!)
- Prefill throughput: `494 tok/s` → **`910 tok/s`** (**`1.84×`**)
- Decode throughput: `34.56 tok/s` → **`70.98 tok/s`** (**`2.05×`**)

### 5. Prefill Tuning (`STRATA_PP_NTILES=4`) & Stage Breakdown

Enabling `STRATA_PP_NTILES=4` (verified 32/32 exact parity):
- `2K` prompt: `955.8` → **`1,033.0 tok/s`** (**`+8.1%`**)
- `8K` prompt: `932.5` → **`1,018.0 tok/s`** (**`+9.2%`**)

`T=64` steady-state prefill breakdown (`pos=128`, total **`64.20 ms`**, via `MUSE_PROFILE_PP=1`):

| Stage | Time | Share | Bottleneck Notes |
|---|---:|---:|---|
| `ffn_gu` | `26.23 ms` | `40.9%` | Q4_K per-32 dequant scaling overhead |
| `ffn_dn` | `15.11 ms` | `23.5%` | Same as above |
| `ar1 + ar2` (NVLink AllReduce) | `8.72 ms` | `13.6%` | ~1.7 MiB FP32 per call, near NV2 ~20.5 GB/s unidirectional line rate |
| `qkv` | `6.26 ms` | `9.8%` | — |
| `wo` | `4.32 ms` | `6.7%` | — |
| `attn` (SM75 FlashAttn) | `2.57 ms` | `4.0%` | Already well under 5% |
| `res` | `0.99 ms` | `1.5%` | — |

### 6. RAM Session Bank PCIe DMA (`SAVE` / `LOAD`)

Swapping a 20K session (`735.8 MiB`) across PCIe 3.0 x16:

| Stage | Unpooled Ordinary RAM (`v3`) | Fresh `cudaMallocHost` (`v4`) | Reusable Pinned Pool (`v5`) | Gain |
|---|---:|---:|---:|---:|
| `SAVE 735.8 MiB (20K)` | — (`2,524 MiB`: `2,002.5 ms`, `1.23 GiB/s`) | `439.4 ms` | **`29.7 ms` (`26.0 GB/s`)** | **`14.8×`** |
| `LOAD 735.8 MiB (20K)` | — (`1,964 MiB`: `180.2 ms`, `10.65 GiB/s`) | `33.2 ms` (`23.2 GB/s`) | **`33.2 ms` (`23.2 GB/s`)** | Line rate |
| End-to-end 20K HTTP swap | — | `~0.62 s` | **`0.181 s`** | **`3.4×`** |

### 7. Disconnect Abort & Anti-Crosstalk Regression

Tested with 3 consecutive rounds of *hard TCP disconnect mid-stream → immediate new streaming session B → non-streaming session C* through `:8001`:
- Lock-scoped `SIGINT` + unbuffered pipe drain completes in **`0.4–0.5 ms`** (e.g., `aborted & drained 7 lines in 0.5ms`).
- **0 crosstalk**, **0 stale frames**, 100% exact responses for all subsequent sessions.

---

## Configuration Reference (Environment Variables)

### Engine (`muse_tp2_df`)

| Variable | Default | Recommended | Description |
|---|---:|---:|---|
| `CUDA_VISIBLE_DEVICES` | `0,1` | `0,1` | Two GPUs connected via NVLink / P2P |
| `MUSE_MAX_SEQ` | `262144` | `262144` | `slot=0` max context length (tokens) |
| `MUSE_SIDE_SEQ` | `16384` (stdio) / `0` (CLI) | `16384` | `slot=1` side context length; set `0` to disable second GPU slot |
| `MUSE_HOST_SLOTS` | `8` | `8` | Max evicted sessions kept in host RAM bank (`0` disables) |
| `MUSE_HOST_RAM_GB` | `28` | `28` | Host RAM bank capacity cap (GiB) |
| `MUSE_HOST_SW_SAVE` | `8192` | `8192` | Tail tokens saved for SW + draft layers per evicted session (min `2048`) |
| `MUSE_HOST_MIN_TOKS` | `2048` | `2048` | Minimum session length eligible for RAM bank eviction (min `256`) |
| `MUSE_DRAFT_K` | `7` | `7` | DFlash2 speculative draft tokens per round (`1..15`) |
| `MUSE_USE_SELECTOR` | `1` | `1` | Enable fused DFlash2 `selector_chain15` |
| `MUSE_USE_ATTN75` | `1` | `1` | Enable native SM75 `mma.sync.m16n8k8` Split-KV FlashAttention |
| `STRATA_SM75_WO_MODE` | — | `4` | `wo` kernel mode (`4` = `intra_sk<4,2>`, `-0.5 ms` verify, `+7.3%` prefill) |
| `STRATA_PP_NTILES` | — | `4` | Prefill tiling factor (`4` gives `+8.1%` @ 2K, `+9.2%` @ 8K) |
| `MUSE_PROFILE_PP` | `0` | `0` | Set `1` to log per-stage prefill timing breakdown |

### HTTP Server (`muse_server.py`) & Launch Script (`start-muse-tp2.sh`)

| Variable | Default | Description |
|---|---|---|
| `MUSE_MODEL_NAME` | `muse-glimmer-1.5-30b` | `model` name returned by `/v1/models` |
| `MUSE_DEFAULT_MAX_TOKENS` | `4096` | Fallback `max_tokens` when omitted by client |
| `MUSE_HOST` | `127.0.0.1` | Bind address |
| `MUSE_PORT` | `8000` | Listen port |
| `PYTHON_BIN` | `python3` | Python interpreter with `tokenizers` and `jinja2` installed |
| `MUSE_BIN` | `./build/muse_tp2_df` | Path to compiled engine binary |
| `MODEL_GGUF` | *(required)* | Path to `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` |
| `DRAFT_GGUF` | *(required)* | Path to `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` |
| `TOKENIZER_DIR` | *(required)* | Directory containing `tokenizer.json` and `chat_template.jinja` |

---

## Quick Start

### 1. Prerequisites

- 2× NVIDIA GPUs with **SM75+** (tested on 2× RTX 2080 Ti 22G with NVLink NV2) and CUDA P2P support
- CUDA Toolkit (tested with **CUDA 13.0**) and a C++20 compiler (`g++`)
- Python 3 with `tokenizers` and `jinja2`:
  ```bash
  pip install tokenizers jinja2
  ```
- Downloaded model files (see [Models & Disk Footprint](#models--disk-footprint))

### 2. Build (Standalone, Single Command)

```bash
git clone https://github.com/f62t6gz9mr/muse-tp2.git
cd muse-tp2
make            # outputs build/muse_tp2_df
```

To override `nvcc` path or GPU architecture:
```bash
make NVCC=/usr/local/cuda/bin/nvcc ARCH=sm_75
```

### 3. Run

```bash
export MODEL_GGUF=/path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
export DRAFT_GGUF=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
export TOKENIZER_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4
./start-muse-tp2.sh
```

Wait ~10 seconds until you see:
```text
GPU0 ready: used=18.76 GiB / 21.49 GiB (free=2.73 GiB) max_seq=262144
GPU1 ready: used=18.56 GiB / 21.49 GiB (free=2.93 GiB) max_seq=262144
TP=2 + DFlash2 (selector=1, attn75=1, dk=7, max_seq=262144) loaded in 9.95s
[muse-srv] listening on http://127.0.0.1:8000 model=muse-glimmer-1.5-30b max_seq=262144
```

### 4. Deploy as a `systemd --user` Service (Optional)

1. Edit paths in `muse-tp2.service` (replace `/path/to/...` with your actual paths).
2. Install and start:
   ```bash
   mkdir -p ~/.config/systemd/user logs
   cp muse-tp2.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now muse-tp2.service
   # Optional: keep running after logout
   sudo loginctl enable-linger "$USER"
   ```
3. Operations:
   ```bash
   systemctl --user status muse-tp2.service
   systemctl --user restart muse-tp2.service
   tail -f logs/muse-tp2.log
   ```

> **Port note**: If you previously ran another server (such as `vllm-dflash2.service`) on `:8000`, disable it so it doesn't conflict after reboot.

### 5. HTTP Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat (SSE streaming, `reasoning_content`, `<atem:function_calls>` tools) |
| `GET /v1/models` | List served model |
| `POST /tokenize` / `POST /detokenize` | Exact tokenizer endpoints |
| `GET /health` | Health probe |
| `GET /metrics` | Runtime metrics |

---

## Known Limitations & Engineering Notes

1. **First-time unpooled `SAVE` latency**: `g_pinned_pool` is refilled when a `LOAD` returns a pinned buffer. When consecutive brand-new sessions of increasing size are evicted before any `LOAD` occurs, `cudaMallocHost()` runs fresh (~`1.33–1.65 GiB/s`, e.g., `187K` / `2.85 GiB` takes `1.68 s` the first time). Subsequent swaps reuse the pool and hit **26.0 GB/s**.
2. **Draft logit scaling**: Do **not** apply target `logit_scale`/`softcap` during draft Top-16 selection; the draft GGUF expects raw logits (`1.0f, 0.0f`).
3. **Sliding-window wraparound**: Do **not** clamp `df_d_kv_len` to `SW_WIN`; `k_gqa_attention_fp16_w` handles ring wraparound via `pos0 - SW_WIN`.
4. **Abort race mitigation**: `muse_tp2_df.cu` clears `g_abort_req = 0` at the end of prefill; `muse_server.py` mitigates this by holding `self.lock` and retrying `SIGINT` every `0.5 s` until `DONE`/`ERR` is completely drained.
5. **Text-only engine**: Vision/multimodal encoding is not wired into this CUDA binary.
6. **Future prefill headroom**: Converting `k_nvlink_ar_fp32` to FP16 on the wire (`8.72 ms → ~4.3 ms`, ~`+7%` prefill) and optimizing Q4_K `ffn_gu`/`ffn_dn` kernels (`64.4%` of prefill time) are the two biggest remaining opportunities.

---

## Credits & License

- **Engine & server (`muse-tp2`)**: [MIT License](LICENSE) — `Copyright (c) 2026 f62t6gz9mr and contributors`
- **Vendored headers (`third_party/strata/`) & base `glimmer_tiled_sm86.cuh`**: derived from [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`third_party/strata/LICENSE`](third_party/strata/LICENSE)).
- **Models**: `Muse-Glimmer-1.5-30B` weights and tokenizer are Apache-2.0 licensed by Meta Superintelligence Labs and community quantizers (not distributed in this repo).
