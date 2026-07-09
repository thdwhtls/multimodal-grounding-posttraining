#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --output data/outputs/rerank_predictions.jsonl "$@"