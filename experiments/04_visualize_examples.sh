#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"
NUM=${NUM:-20}
python -m scripts.visualize_predictions \
  --predictions data/outputs/rerank_predictions.jsonl \
  --output_dir data/outputs/vis \
  --num "$NUM"