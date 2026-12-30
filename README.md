# muse-tp2

Zero-NCCL True TP=2 + TP=2 DFlash2 (`selector_chain15`) CUDA engine and OpenAI-compatible HTTP server for `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` on `2x RTX 2080 Ti 22G` (SM75, NVLink NV2).

## Architecture
- `muse_tp2_df.cu`: Zero-NCCL ping-pong NVLink FP32 AllReduce, true TP=2 across all 52 target layers + `output.weight` + all 5 DFlash2 layers, fused `selector_chain15` (draft raw logits `scale=1.0, softcap=0.0`), sliding-window ring wraparound beyond 2048 tokens, 262,144-token full FP16 KV on 13 global layers (`10.87 / 10.67 GiB` used per GPU), prefix KV cache reuse, greedy & top-16 sampling.
- `muse_server.py`: Fast OpenAI-compatible HTTP server (`127.0.0.1:8000`) using `tokenizers` + `jinja2` with official `chat_template.jinja`, SSE streaming, `reasoning_content`, `<atem:function_calls>` tool parsing, `/tokenize`, `/detokenize`, `/health`, `/metrics`, and client-disconnect `SIGINT` abort.
- `start-muse-tp2.sh` & `muse-tp2.service`: User-level systemd unit (`Linger=yes`) feeding existing LAN gateway `model-alias-proxy.py` (`:8001` OpenAI, `:11434` Ollama).

## Verified Performance (`2x RTX 2080 Ti 22G`, `max_seq=262144`, `dk=7`, `sel=1`, `WO_MODE=4`)
- **CLI benchmarks** (256 gen, temp=0):
  - `CODE`: `112.06 tok/s` (`avg_acc=1.59`, `2.58 tok/r`, `verify=17.92ms`, `draft=4.45ms`, `prefill=817.5 tok/s`, **32/32 exact parity**)
  - `PROSE` (`WO_MODE=0`): `143.41 tok/s` (`avg_acc=2.36`, `3.36 tok/r`, `verify=18.24ms`, **32/32 exact parity**)
- **Live gateway (`:8001` / `:11434`) smoke tests**:
  - Chinese prose stream: `100.0 tok/s` (`TTFT=0.365s`)
  - English code stream (prefix reused): `175.6 tok/s` (`TTFT=0.056s`, `avg_acc=2.94`)
  - Multi-turn follow-up (prefix reused): `178.0 tok/s` (`TTFT=0.088s`, `avg_acc=3.00`)
  - Tool calling (`<atem:function_calls>`): `282.1 tok/s` (`avg_acc=5.91`)
  - `temp=0.6`: `192.9 tok/s` (`avg_acc=3.23`)
  - Ollama `/api/chat`: `221.1 tok/s` (`avg_acc=3.92`)

## Operations
- Status: `systemctl --user status muse-tp2.service`
- Restart: `systemctl --user restart muse-tp2.service`
- Logs: `tail -f /home/l/Documents/项目/muse-sm75/logs/muse-tp2.log`
