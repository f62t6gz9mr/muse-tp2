#!/usr/bin/env bash
set -euo pipefail

DIR="/home/l/Documents/项目/muse-sm75"
PY="/home/l/vllm-2080ti-0.2.x/.venv/bin/python"
BIN="$DIR/build-sm75/muse_tp2_df"
MODEL="/home/l/vllm-kv-cache/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DRAFT="/home/l/vllm-kv-cache/models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
TOK="/home/l/vllm-kv-cache/models/Muse-Glimmer-1.5-30B-NVFP4"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export MUSE_USE_SELECTOR="${MUSE_USE_SELECTOR:-1}"
export STRATA_SM75_WO_MODE="${STRATA_SM75_WO_MODE:-4}"
export MUSE_MAX_SEQ="${MUSE_MAX_SEQ:-262144}"
export MUSE_DRAFT_K="${MUSE_DRAFT_K:-7}"
export MUSE_MODEL_NAME="${MUSE_MODEL_NAME:-muse-glimmer-1.5-30b}"

exec "$PY" "$DIR/muse_server.py" \
  --binary "$BIN" \
  --model-gguf "$MODEL" \
  --draft-gguf "$DRAFT" \
  --tokenizer-dir "$TOK" \
  --host "${MUSE_HOST:-127.0.0.1}" \
  --port "${MUSE_PORT:-8000}" \
  --max-seq "$MUSE_MAX_SEQ" \
  --draft-k "$MUSE_DRAFT_K"
