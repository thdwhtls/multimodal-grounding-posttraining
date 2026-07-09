#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"

TRAIN_SPLIT=${TRAIN_SPLIT:-refcoco_unc_train}
VAL_SPLIT=${VAL_SPLIT:-refcoco_unc_val}
TRAIN_LIMIT=${TRAIN_LIMIT:-2000}
VAL_LIMIT=${VAL_LIMIT:-500}
RECIPE=${RECIPE:-pairwise}
ROOT=${ROOT:-data/outputs/mlp_reranker_${RECIPE}}
TRAIN_DIR=${TRAIN_DIR:-data/outputs/cache_${TRAIN_SPLIT}_${TRAIN_LIMIT}}
VAL_DIR=${VAL_DIR:-data/outputs/cache_${VAL_SPLIT}_${VAL_LIMIT}}

mkdir -p "$ROOT" "$TRAIN_DIR" "$VAL_DIR"

prepare_cache() {
  local split="$1"
  local limit="$2"
  local out_dir="$3"
  if [[ ! -s "$out_dir/union_adaptive_rerank_predictions.jsonl" ]]; then
    echo "=== Building candidate cache: split=$split limit=$limit ==="
    python -m scripts.prepare_refcoco_subset \
      --config configs/default.yaml \
      --split "$split" \
      --limit "$limit" \
      --output "$out_dir/subset.jsonl"
    python -m scripts.run_clip_rerank \
      --config configs/default.yaml \
      --input "$out_dir/subset.jsonl" \
      --candidate_source union \
      --rerank_mode adaptive \
      --output "$out_dir/union_adaptive_rerank_predictions.jsonl"
  else
    echo "=== Reusing candidate cache: $out_dir/union_adaptive_rerank_predictions.jsonl ==="
  fi
}

prepare_cache "$TRAIN_SPLIT" "$TRAIN_LIMIT" "$TRAIN_DIR"
prepare_cache "$VAL_SPLIT" "$VAL_LIMIT" "$VAL_DIR"

echo "=== Training MLP reranker recipe=$RECIPE ==="
python -m scripts.run_mlp_reranker \
  --recipe "$RECIPE" \
  --train_predictions "$TRAIN_DIR/union_adaptive_rerank_predictions.jsonl" \
  --val_predictions "$VAL_DIR/union_adaptive_rerank_predictions.jsonl" \
  --checkpoint "$ROOT/checkpoint.pt" \
  --val_output "$ROOT/val_predictions.jsonl" \
  --test_output_dir "$ROOT" \
  "$@"

echo ""
echo "=== Compare adaptive cache vs MLP reranker on validation ==="
python -m scripts.evaluate_grounding \
  --predictions "$VAL_DIR/union_adaptive_rerank_predictions.jsonl" "$ROOT/val_predictions.jsonl"
python -m scripts.compare_paired \
  --pred_a "$VAL_DIR/union_adaptive_rerank_predictions.jsonl" \
  --pred_b "$ROOT/val_predictions.jsonl" \
  --label_a "union_adaptive_rerank" \
  --label_b "union_mlp_${RECIPE}" \
  --output "$ROOT/paired_val_adaptive_vs_mlp.json"

python -m scripts.analyze_breakdown \
  --predictions "$ROOT/val_predictions.jsonl" \
  --output "$ROOT/val_breakdown.json"

echo "MLP reranker artifacts written under $ROOT/"
