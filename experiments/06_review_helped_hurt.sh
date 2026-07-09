#!/usr/bin/env bash
set -euo pipefail

source experiments/env_cn.sh

SPLIT_NAME=${SPLIT_NAME:-refcoco_unc_testA}
OUT_ROOT=${OUT_ROOT:-data/outputs/holdout_${SPLIT_NAME}}
NUM_HELPED=${NUM_HELPED:-30}
NUM_HURT=${NUM_HURT:-30}
SEED=${SEED:-42}

python -m scripts.review_helped_hurt \
  --pred_a "${OUT_ROOT}/baseline_full_expr_predictions.jsonl" \
  --pred_b "${OUT_ROOT}/union_adaptive_rerank_predictions.jsonl" \
  --output_dir "${OUT_ROOT}/helped_hurt_review" \
  --num_helped "${NUM_HELPED}" \
  --num_hurt "${NUM_HURT}" \
  --seed "${SEED}" \
  --title "${SPLIT_NAME}: baseline_full_expr vs union_adaptive_rerank"
