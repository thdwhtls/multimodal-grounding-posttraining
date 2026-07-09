#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"
python -m scripts.run_grounding_baseline \
  --config configs/default.yaml \
  --output data/outputs/baseline_full_expr_predictions.jsonl