# muse-tp2

**面向双卡 RTX 2080 Ti 22G（SM75、NVLink NV2）的 Zero-NCCL 真 TP=2 + DFlash2（`selector_chain15`）CUDA 推理引擎与 OpenAI 兼容 HTTP 服务，实测满血运行 `Muse-Glimmer-1.5-30B`（Q4_K_XL，262K 上下文）。**

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg">
  <img alt="Arch: SM75" src="https://img.shields.io/badge/CUDA-SM75%20(Turing)-76B900.svg">
  <img alt="Context: 262K" src="https://img.shields.io/badge/context-262%2C144%20tokens-0ab887.svg">
  <img alt="TP=2" src="https://img.shields.io/badge/parallel-Zero--NCCL%20TP%3D2-orange.svg">
</p>

---

## 核心特性

- **Zero-NCCL 真 TP=2**：覆盖全部 52 层 Target、`output.weight` 以及全部 5 层 DFlash2 草稿模型；采用乒乓双缓冲 NVLink FP32 AllReduce，并使用 PTX 硬件级 `st.release.sys.global.u32` / `ld.acquire.sys.global.u32` 同步（彻底消除 Turing NVLink 跨卡自旋死锁与双卡时序偏斜竞态）。
- **原生 SM75 Tensor-Core FlashAttention（`muse_attn_sm75.cuh`）**：基于 `mma.sync.m16n8k8` 的 Split-KV GQA FlashAttention，共享内存仅占 **17 KiB**，零重复 KV 加载（Target 16:1 GQA、Draft 4:1 GQA）。算子微基准最高提速 **`38.31×`**，精度 **`err = 0.00000`**。
- **DFlash2 投机解码（`selector_chain15`）**：精确 TP=2 Top-16 候选合并（`k_merge_topk16_tp2`），draft 侧使用原始 logits（`scale=1.0, softcap=0.0`），7 token 草稿块（`dk=7`），支持 greedy 与 top-16 采样。
- **262,144 上下文 + 多会话 KV 内存池**：
  - **双显存槽位**：`slot=0`（`262,144` token）+ `slot=1`（`16,384` token 侧槽位），全部 52 层 Target + 5 层 Draft 使用线性完整 FP16 KV。
  - **8 槽位并行 PCIe 内存会话库**：在主机内存中保存 13 层全局 KV + 滑动窗口/草稿层尾部 `MUSE_HOST_SW_SAVE=8192` token，配合可复用锁页 DMA 缓冲池（**`SAVE` `26.0 GB/s`**、**`LOAD` `23.2 GB/s`**）。
- **极速启动**：热页缓存 **`9.9–10.1 s`** 就绪（冷启动 **`27.9 s`**）。
- **OpenAI 兼容 HTTP 服务（`muse_server.py`）**：基于 `tokenizers` + `jinja2` 与官方 `chat_template.jinja`，支持 SSE 流式输出、`reasoning_content`、`<atem:function_calls>` 工具调用解析、前缀 KV 复用、`/tokenize`、`/detokenize`、`/health`、`/metrics`，以及**持锁 `SIGINT` 中止 + 无缓冲管道排空**（断连 **`0.4–0.5 ms`** 排空，零跨会话串流）。
- **独立一键编译**：已在 `third_party/strata/` 内置最小化 MIT 许可的 [Strata](https://github.com/Niko1221/Strata) 头文件（约 1 MB），只需一条 `make` 即可编译完成。

---

## 整体架构

```text
客户端（局域网 / 本机）
  ├─ [可选] 局域网别名网关（:8001 OpenAI / :11434 Ollama）
  └─▶ muse_server.py（127.0.0.1:8000，OpenAI 兼容 HTTP + SSE）
        │  无缓冲 stdio 管道（--stdio-server）
        │  断连时持锁发送 SIGINT 并排空残留帧，防串流
        ▼
      build/muse_tp2_df（Zero-NCCL 真 TP=2 CUDA 引擎，SM75）
        ├── GPU 0: RTX 2080 Ti 22G ◄── NVLink NV2（PTX sys release/acquire）──► GPU 1: RTX 2080 Ti 22G
        │     • 52 层 Target + LM head + 5 层 DFlash2 分片                         • 52 层 Target + LM head + 5 层 DFlash2 分片
        │     • selector_chain15（仅 GPU 0）                                      • 完整线性 FP16 KV：slot=0（262K）+ slot=1（16K）
        │     • 完整线性 FP16 KV：slot=0（262K）+ slot=1（16K）
        └── 主机内存（PCIe 3.0 x16 DMA，可复用 Pinned 缓冲池）
              • 8 槽位会话 KV 库（默认上限 28 GiB）
              • 保存完整 13 层全局 KV + 尾部 8,192 SW/Draft token
```

---

## 实测硬件与软件环境

| 组件 | 规格 |
|---|---|
| GPU | **2× NVIDIA GeForce RTX 2080 Ti 22G**（单卡 `22,528 MiB`，魔改 22G，SM75 / Turing） |
| 互联拓扑 | **NVLink NV2**（双向 P2P），PCIe 3.0 x16 |
| CPU | 双路 Intel Xeon E5-2680 v4（28 核 / 56 线程，单 NUMA 节点，`performance` 调度器） |
| 主机内存 | 60 GiB DDR4（物理 64 GB）+ 8 GiB swap |
| 存储 | Great Wall GW3000 512 GB NVMe（PCIe 3.0 x4） |
| 系统 / 内核 | Ubuntu Linux `7.0.0-44-generic` |
| 驱动 / CUDA | NVIDIA `595.99.02` / CUDA Toolkit `13.0`（`nvcc V13.0.88`） |
| 编译器 / Python | `g++ 15.2.0`、`tokenizers 0.23.2`、`jinja2 3.1.6` |

---

## 模型文件与磁盘占用

本仓库**不包含**任何模型权重（遵循 Meta / 社区量化作者的 Apache-2.0 协议）。

| 用途 | 文件 / 目录 | 磁盘占用 |
|---|---|---:|
| 主模型（GGUF） | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | **15 GiB** |
| DFlash2 草稿模型（GGUF） | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | **1.8 GiB** |
| 分词器与 `chat_template.jinja` | `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`（取自 `Muse-Glimmer-1.5-30B-NVFP4`） | **~27 MiB** |
| 磁盘合计 | （不含可选的完整 NVFP4 权重） | **~16.8 GiB** |

> 上游模型系列：[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/collections/meta-models/muse-glimmer-15)（Apache-2.0）。

---

## 显存、内存、功耗与温度占用

### GPU 显存占用（262,144 上下文，FP16 KV）

| 模式 | GPU 0 就绪占用（`ready`） | GPU 1 就绪占用（`ready`） | 剩余余量 | `nvidia-smi` 实测 |
|---|---:|---:|---:|---:|
| **v5（当前默认）**：双槽位（`262K + 16K`），全部 52+5 层线性完整 FP16 KV | **18.76 GiB** / 21.49 GiB | **18.56 GiB** / 21.49 GiB | `2.73 / 2.93 GiB` | `19,212 / 19,008 MiB`（上限 `22,528 MiB`） |
| **v1/v2**：单槽位（`262K`），SW 环形缓冲 + 13 层全局完整 KV | **10.87 GiB** / 21.49 GiB | **10.67 GiB** / 21.49 GiB | `10.61 / 10.81 GiB` | — |

每 token FP16 KV 精确计算（v5 双槽位线性模式）：
- **Target**（52 层 × K+V × `1` KV head/卡 × `128` 维 × `2 B`）：**`26.0 KiB/tok/卡`**
- **DFlash2 Draft**（5 层 × K+V × `4` KV head/卡 × `128` 维 × `2 B`）：**`10.0 KiB/tok/卡`**
- **GPU KV 合计**：**`36.0 KiB/tok/卡`**（双卡合计 `72.0 KiB/tok`）
  - `slot=0`（`262,144` tok）：`6.50 + 2.50` = **`9.00 GiB/卡`**（双卡 `18.00 GiB`）
  - `slot=1`（`16,384` tok）：`0.41 + 0.16` = **`0.56 GiB/卡`**（双卡 `1.12 GiB`）
  - 双槽位 KV 总计：**`9.56 GiB/卡`**（双卡 `19.12 GiB`）
- 权重 + DFlash2 + 工作区 + CUDA 上下文：**`~9.20 GiB`**（GPU 0，含仅 GPU 0 的 `selector_chain15`）/ **`~9.00 GiB`**（GPU 1）

### 主机内存会话库占用（精确公式）

每个换出到主机内存的会话保存：**全部 13 层全局 KV**（双卡合计 `13 KiB/tok`）+ **39 层滑窗 + 5 层草稿层尾部 `sw_save_len`（默认 `8,192`）token**（双卡合计 `59 KiB/tok`）：

```text
host_bytes ≈ len_tokens × 13 KiB + min(len_tokens, MUSE_HOST_SW_SAVE) × 59 KiB
```

| 会话长度 | `sw_save_len` | 实测 / 理论内存占用 | 实测 `LOAD` 耗时 |
|---:|---:|---:|---:|
| `2,600` tok | `2,600` | `182.8 MiB` | **`8.6 ms`** |
| `7,610` tok | `7,610` | `535.1 MiB` | **`24.4 ms`** |
| `20,783` tok | `8,192` | `735.8 MiB` | **`33.2 ms`**（`23.2 GB/s`） |
| `30,894` tok | `8,192` | `864.2 MiB` | **`39.1 ms`** |
| `53,750` tok | `8,192` | `1,154.4 MiB` | **`52.1 ms`** |
| `139,019` tok | `8,192` | `2,236.9 MiB` | **`100.4 ms`** |
| `161,602` tok | `8,192` | `2,523.6 MiB` | — |
| `187,005` tok | `8,192` | `2,846.1 MiB` | — |
| `262,144` tok | `8,192` | `3,800.0 MiB`（`3.71 GiB`） | — |

- **轻载实测系统内存**：`4.9 GiB / 60 GiB`（剩余可用 `55 GiB`，swap `3.9 MiB`）。
- **模型加载时间**：热页缓存 **`9.91–10.10 s`**（冷启动 **`27.89 s`**）。
- **满载功耗与温度**（持续推理时 `nvidia-smi`）：
  - GPU 0：**`173–177 W` / `240 W`**、**`64–65°C`**（风扇 `81%`）
  - GPU 1：**`173–176 W` / `240 W`**、**`67°C`**（风扇 `86%`）

---

## 实测性能与线上流量数据

以下所有数据均来自 `2× RTX 2080 Ti 22G` 实机测量（`max_seq=262144`、`dk=7`、`selector=1`、`attn75=1`、`WO_MODE=4`、`STRATA_PP_NTILES=4`）。

### 1. CLI 基准测试（`256 gen`、`temp=0`、严格一致）

| 场景 | 解码速度 | `avg_acc` | 每轮 Token | Verify | Draft | Prefill | 一致性 |
|---|---:|---:|---:|---:|---:|---:|---|
| `CODE`（`WO_MODE=4`） | **`112.06 tok/s`** | `1.59` | `2.58` | `17.92 ms` | `4.45 ms` | `817.5 tok/s` | **32/32 完全一致** |
| `PROSE`（`WO_MODE=0`） | **`143.41 tok/s`** | `2.36` | `3.36` | `18.24 ms` | — | — | **32/32 完全一致** |

### 2. 网关端到端冒烟测试（`:8001` OpenAI / `:11434` Ollama）

| 场景 | 解码速度 | `avg_acc` | TTFT |
|---|---:|---:|---:|
| 中文散文流式输出 | `100.0 tok/s` | — | `0.365 s` |
| 英文代码流式输出（前缀复用） | `175.6 tok/s` | `2.94` | `0.056 s` |
| 多轮追问（前缀复用） | `178.0 tok/s` | `3.00` | `0.088 s` |
| 工具调用（`<atem:function_calls>`） | **`282.1 tok/s`** | `5.91` | — |
| 温度采样（`temp=0.6`） | `192.9 tok/s` | `3.23` | — |
| Ollama `/api/chat` 兼容层 | `221.1 tok/s` | `3.92` | — |

### 3. 线上真实流量统计（`315` 条请求，其中 `302` 条 `gen >= 16`）

直接统计自线上 `logs/muse-tp2.log`（真实多轮编程与 Agent 会话）：

| 上下文区间 | 请求数（`n`） | 解码中位数（最小 – 最大） | `avg_acc` 中位 | Draft（`d`） | Verify（`v`） | 冷 Prefill 中位（`n`） |
|---|---:|---:|---:|---:|---:|---:|
| `0 – 4K` | `22` | **`214.9 tok/s`**（`100.4 – 243.5`） | `3.70` | `3.50 ms` | `17.98 ms` | `986 tok/s`（`n=6`） |
| `4K – 16K` | `20` | **`166.9 tok/s`**（`99.7 – 303.7`） | `2.75` | `3.50 ms` | `18.28 ms` | `994 tok/s`（`n=12`） |
| `16K – 64K` | `67` | **`198.8 tok/s`**（`109.5 – 340.3`） | `3.72` | `3.51 ms` | `19.37 ms` | `898 tok/s`（`n=22`） |
| `64K – 128K` | `105` | **`154.6 tok/s`**（`80.1 – 319.0`） | `2.85` | `3.51 ms` | `20.69 ms` | `758 tok/s`（`n=55`） |
| `128K – 256K` | `88` | **`153.8 tok/s`**（`88.6 – 296.9`） | `2.96` | `3.51 ms` | `21.74 ms` | `666 tok/s`（`n=20`） |

> 即使在 **128K–256K 超长上下文**下，verify 延迟中位数也仅从 **`17.98 ms` 升至 `21.74 ms`**（仅 +3.76 ms），真实流量解码中位数仍稳定在 **`153 tok/s` 以上**；高可预测结构化/工具调用输出峰值可达 **`340.3 tok/s`**（`avg_acc=7.00`）。

### 4. SM75 Split-KV GQA FlashAttention（`muse_attn_sm75.cuh`）

算子单测微基准（全部场景 **`err = 0.00000`**）：

| 场景 | 旧标量算子 | 新 HMMA Split-KV | 加速比 |
|---|---:|---:|---:|
| `target_T8_SW_2176` | `165.0 µs` | **`32.5 µs`** | **`5.08×`** |
| `target_T8_GL_8192` | `641.1 µs` | **`59.5 µs`** | **`10.77×`** |
| `target_T8_GL_32768` | `3,085.2 µs` | **`89.0 µs`** | **`34.67×`** |
| `target_T8_GL_65000` | `5,494.2 µs` | **`143.4 µs`** | **`38.31×`** |
| `draft_M16_SW_2192` | `155.9 µs` | **`24.8 µs`** | **`6.29×`** |
| `target_T64_GL_32768`（prefill） | `12,085.3 µs` | **`3,523.5 µs`** | **`3.43×`** |

**17K 上下文端到端提升**（`57 → 17,178` tok）：
- Verify 耗时：`43.66 ms` → **`18.81 ms`**（**`-57%`**，几乎与 `57` tok 时的 `17.51 ms` 持平）
- Prefill 吞吐：`494 tok/s` → **`910 tok/s`**（**`1.84×`**）
- Decode 速度：`34.56 tok/s` → **`70.98 tok/s`**（**`2.05×`**）

### 5. Prefill 调优（`STRATA_PP_NTILES=4`）与分项耗时剖析

启用 `STRATA_PP_NTILES=4`（32/32 输出完全一致）：
- `2K` prompt：`955.8` → **`1,033.0 tok/s`**（**`+8.1%`**）
- `8K` prompt：`932.5` → **`1,018.0 tok/s`**（**`+9.2%`**）

`T=64` 稳态 prefill 分项耗时（`pos=128`，总计 **`64.20 ms`**，通过 `MUSE_PROFILE_PP=1` 采集）：

| 阶段 | 耗时 | 占比 | 瓶颈说明 |
|---|---:|---:|---|
| `ffn_gu` | `26.23 ms` | `40.9%` | Q4_K 逐 32 维反量化缩放开销占大头 |
| `ffn_dn` | `15.11 ms` | `23.5%` | 同上 |
| `ar1 + ar2`（NVLink AllReduce） | `8.72 ms` | `13.6%` | 单次 ~1.7 MiB FP32，已接近 NV2 单向 ~20.5 GB/s 线速 |
| `qkv` | `6.26 ms` | `9.8%` | — |
| `wo` | `4.32 ms` | `6.7%` | — |
| `attn`（SM75 FlashAttn） | `2.57 ms` | `4.0%` | 已压至 5% 以下 |
| `res` | `0.99 ms` | `1.5%` | — |

### 6. 内存会话库 PCIe DMA 换入换出（`SAVE` / `LOAD`）

20K 会话（`735.8 MiB`）在显存与主机内存之间往返切换：

| 指标 | 普通内存（`v3`） | 每次重新 `cudaMallocHost`（`v4`） | 可复用 Pinned 缓冲池（`v5`） | 提升 |
|---|---:|---:|---:|---:|
| `SAVE 735.8 MiB (20K)` | —（`2,524 MiB`：`2,002.5 ms`，`1.23 GiB/s`） | `439.4 ms` | **`29.7 ms`（`26.0 GB/s`）** | **`14.8×`** |
| `LOAD 735.8 MiB (20K)` | —（`1,964 MiB`：`180.2 ms`，`10.65 GiB/s`） | `33.2 ms`（`23.2 GB/s`） | **`33.2 ms`（`23.2 GB/s`）** | 已满线速 |
| 整次 20K 切换 HTTP 总耗时 | — | `~0.62 s` | **`0.181 s`** | **`3.4×`** |

### 7. 客户端断连中止与防串流回归测试

通过 `:8001` 网关连续执行 3 轮「**流式生成中途硬断 TCP → 紧接着发流式会话 B → 再发非流式会话 C**」：
- 持锁 `SIGINT` + 无缓冲管道排空仅耗时 **`0.4–0.5 ms`**（如 `aborted & drained 7 lines in 0.5ms`）。
- **零串流、零残留帧**，所有后续会话 100% 精确返回各自结果。

---

## 配置项与环境变量参考

### 引擎（`muse_tp2_df`）

| 环境变量 | 默认值 | 推荐值 | 说明 |
|---|---:|---:|---|
| `CUDA_VISIBLE_DEVICES` | `0,1` | `0,1` | 两张支持 NVLink / P2P 的 GPU |
| `MUSE_MAX_SEQ` | `262144` | `262144` | `slot=0` 最大上下文长度（token） |
| `MUSE_SIDE_SEQ` | `16384`（stdio）/ `0`（CLI） | `16384` | `slot=1` 侧槽位上下文长度；设为 `0` 可关闭第二显存槽位 |
| `MUSE_HOST_SLOTS` | `8` | `8` | 主机内存会话库最大槽位数（`0` 关闭） |
| `MUSE_HOST_RAM_GB` | `28` | `28` | 主机内存会话库容量上限（GiB） |
| `MUSE_HOST_SW_SAVE` | `8192` | `8192` | 换出会话时为滑窗/草稿层保留的尾部 token 数（最小 `2048`） |
| `MUSE_HOST_MIN_TOKS` | `2048` | `2048` | 允许换出至内存库的最小会话长度（最小 `256`） |
| `MUSE_DRAFT_K` | `7` | `7` | DFlash2 每轮投机草稿 token 数（`1..15`） |
| `MUSE_USE_SELECTOR` | `1` | `1` | 启用融合 DFlash2 `selector_chain15` |
| `MUSE_USE_ATTN75` | `1` | `1` | 启用原生 SM75 `mma.sync.m16n8k8` Split-KV FlashAttention |
| `STRATA_SM75_WO_MODE` | — | `4` | `wo` 算子模式（`4` = `intra_sk<4,2>`，verify `-0.5 ms`，prefill `+7.3%`） |
| `STRATA_PP_NTILES` | — | `4` | Prefill tile 切分系数（`4`：`2K +8.1%`、`8K +9.2%`） |
| `MUSE_PROFILE_PP` | `0` | `0` | 设为 `1` 输出 prefill 各阶段分项耗时 |

### HTTP 服务（`muse_server.py`）与启动脚本（`start-muse-tp2.sh`）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `MUSE_MODEL_NAME` | `muse-glimmer-1.5-30b` | `/v1/models` 返回的模型名 |
| `MUSE_DEFAULT_MAX_TOKENS` | `4096` | 客户端未指定时的兜底 `max_tokens` |
| `MUSE_HOST` | `127.0.0.1` | 监听地址 |
| `MUSE_PORT` | `8000` | 监听端口 |
| `PYTHON_BIN` | `python3` | 已安装 `tokenizers` 和 `jinja2` 的 Python 解释器路径 |
| `MUSE_BIN` | `./build/muse_tp2_df` | 编译产物路径 |
| `MODEL_GGUF` | *（必填）* | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` 路径 |
| `DRAFT_GGUF` | *（必填）* | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` 路径 |
| `TOKENIZER_DIR` | *（必填）* | 含 `tokenizer.json` 与 `chat_template.jinja` 的目录 |

---

## 快速开始

### 1. 环境准备

- 2× 支持 **SM75+** 及 CUDA P2P 的 NVIDIA GPU（实测为双 RTX 2080 Ti 22G + NVLink NV2）
- CUDA Toolkit（实测 **CUDA 13.0**）与 C++20 编译器（`g++`）
- Python 3 环境安装 `tokenizers` 与 `jinja2`：
  ```bash
  pip install tokenizers jinja2
  ```
- 下载好对应模型文件（见[模型文件与磁盘占用](#模型文件与磁盘占用)）

### 2. 一键编译

```bash
git clone https://github.com/f62t6gz9mr/muse-tp2.git
cd muse-tp2
make            # 生成 build/muse_tp2_df
```

如需指定 `nvcc` 路径或显卡架构：
```bash
make NVCC=/usr/local/cuda/bin/nvcc ARCH=sm_75
```

### 3. 启动服务

```bash
export MODEL_GGUF=/path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
export DRAFT_GGUF=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
export TOKENIZER_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4
./start-muse-tp2.sh
```

约 10 秒后出现以下日志即代表就绪：
```text
GPU0 ready: used=18.76 GiB / 21.49 GiB (free=2.73 GiB) max_seq=262144
GPU1 ready: used=18.56 GiB / 21.49 GiB (free=2.93 GiB) max_seq=262144
TP=2 + DFlash2 (selector=1, attn75=1, dk=7, max_seq=262144) loaded in 9.95s
[muse-srv] listening on http://127.0.0.1:8000 model=muse-glimmer-1.5-30b max_seq=262144
```

### 4. 部署为 `systemd --user` 常驻服务（可选）

1. 修改 `muse-tp2.service` 中的 `/path/to/...` 为本机实际路径。
2. 安装并启动：
   ```bash
   mkdir -p ~/.config/systemd/user logs
   cp muse-tp2.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now muse-tp2.service
   # 可选：注销后保持常驻运行
   sudo loginctl enable-linger "$USER"
   ```
3. 日常运维：
   ```bash
   systemctl --user status muse-tp2.service
   systemctl --user restart muse-tp2.service
   tail -f logs/muse-tp2.log
   ```

> **端口提示**：如果本机此前有其他占用 `:8000` 端口的服务（如 `vllm-dflash2.service`），请先禁用其开机自启以免重启后端口冲突。

### 5. HTTP 接口列表

| 接口 | 用途 |
|---|---|
| `POST /v1/chat/completions` | OpenAI 兼容对话接口（SSE 流式、`reasoning_content`、`<atem:function_calls>` 工具调用） |
| `GET /v1/models` | 返回当前服务模型名 |
| `POST /tokenize` / `POST /detokenize` | 精确分/反分词接口 |
| `GET /health` | 健康检查 |
| `GET /metrics` | 运行指标 |

---

## 已知限制与工程踩坑笔记

1. **首次 `SAVE` 未进复用池时会走 `cudaMallocHost`**：`g_pinned_pool` 仅在 `LOAD` 归还缓冲后被补充。如果连续把多个更大长度的新会话换出（尚未发生过 `LOAD`），每次首次分配会触发锁页开销（实测 `1.33–1.65 GiB/s`，如 `187K` / `2.85 GiB` 首次 `1.68 s`）；后续来回切换复用缓冲后即可稳定跑满 **`26.0 GB/s`**。
2. **Draft logit 缩放**：不要对草稿 Top-16 选择套用 Target 的 `logit_scale`/`softcap`，草稿 GGUF 期望原始 logits（`1.0f, 0.0f`）。
3. **滑窗回绕**：不要把 `df_d_kv_len` 钳位到 `SW_WIN`，`k_gqa_attention_fp16_w` 通过 `pos0 - SW_WIN` 自行处理环形回绕。
4. **Prefill 结束中止竞态**：`muse_tp2_df.cu` 在 prefill 结束后会将 `g_abort_req` 置 `0`；`muse_server.py` 已通过持锁 + 每 `0.5 s` 重试 `SIGINT` 并完整排空 `DONE`/`ERR` 彻底兜住。
5. **当前为纯文本引擎**：尚未接入视觉 / 多模态编码器。
6. **后续最划算的优化点**：① 把 `k_nvlink_ar_fp32` 改为 **FP16 线上传输**（`8.72 ms → ~4.3 ms`，prefill 可再赚约 `+7%`）；② 优化 Q4_K `ffn_gu`/`ffn_dn` 算子（目前占 prefill 的 `64.4%`）。

---

## 致谢与协议

- **引擎与服务（`muse-tp2`）**：[MIT License](LICENSE) — `Copyright (c) 2026 f62t6gz9mr and contributors`
- **内置最小化头文件（`third_party/strata/`）与 `glimmer_tiled_sm86.cuh` 基础实现**：派生自 [Niko1221/Strata](https://github.com/Niko1221/Strata)（MIT 协议，详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与 [`third_party/strata/LICENSE`](third_party/strata/LICENSE)）。
- **模型权重**：`Muse-Glimmer-1.5-30B` 系列权重与分词器由 Meta Superintelligence Labs 与社区量化作者以 Apache-2.0 协议发布（本仓库不包含权重）。
