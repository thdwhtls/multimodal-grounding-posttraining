#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"
python -m scripts.evaluate_grounding \
  --predictions data/outputs/baseline_full_expr_predictions.jsonl data/outputs/rerank_predictions.jsonl
python -m scripts.analyze_breakdown \
  --predictions data/outputs/rerank_predictions.jsonl \
  --output data/outputs/rerank_breakdown.json