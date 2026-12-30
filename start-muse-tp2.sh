#!/usr/bin/env bash
set -euo pipefail

# Configurable paths (override via environment variables as needed)
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BIN="${MUSE_BIN:-$REPO_DIR/build/muse_tp2_df}"
MODEL_GGUF="${MODEL_GGUF:-/path/to/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
DRAFT_GGUF="${DRAFT_GGUF:-/path/to/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
TOKENIZER_DIR="${TOKENIZER_DIR:-/path/to/models/Muse-Glimmer-1.5-30B-NVFP4}"

# Recommended tuning for 2x RTX 2080 Ti 22G (NVLink NV2)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export MUSE_USE_SELECTOR="${MUSE_USE_SELECTOR:-1}"
export MUSE_USE_ATTN75="${MUSE_USE_ATTN75:-1}"
export STRATA_SM75_WO_MODE="${STRATA_SM75_WO_MODE:-4}"
export STRATA_PP_NTILES="${STRATA_PP_NTILES:-4}"
export MUSE_MAX_SEQ="${MUSE_MAX_SEQ:-262144}"
export MUSE_SIDE_SEQ="${MUSE_SIDE_SEQ:-16384}"
export MUSE_HOST_SLOTS="${MUSE_HOST_SLOTS:-8}"
export MUSE_HOST_RAM_GB="${MUSE_HOST_RAM_GB:-28}"
export MUSE_DRAFT_K="${MUSE_DRAFT_K:-7}"
export MUSE_MODEL_NAME="${MUSE_MODEL_NAME:-muse-glimmer-1.5-30b}"

exec "$PYTHON_BIN" "$REPO_DIR/muse_server.py" \
  --binary "$BIN" \
  --model-gguf "$MODEL_GGUF" \
  --draft-gguf "$DRAFT_GGUF" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --host "${MUSE_HOST:-127.0.0.1}" \
  --port "${MUSE_PORT:-8000}" \
  --max-seq "$MUSE_MAX_SEQ" \
  --draft-k "$MUSE_DRAFT_K"
