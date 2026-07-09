#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"

ROOT=${ROOT:-data/outputs/lightweight_reranker_upgrade}
TRAIN_PRED=${TRAIN_PRED:-data/outputs/cache_refcoco_unc_train_2000/union_adaptive_rerank_predictions.jsonl}
VAL_ADAPTIVE=${VAL_ADAPTIVE:-data/outputs/rerank_adaptive_500.jsonl}
TESTA_ADAPTIVE=${TESTA_ADAPTIVE:-data/outputs/holdout_refcoco_unc_testA/union_adaptive_rerank_predictions.jsonl}
TESTB_ADAPTIVE=${TESTB_ADAPTIVE:-data/outputs/holdout_refcoco_unc_testB/union_adaptive_rerank_predictions.jsonl}

mkdir -p "$ROOT"

fail_stage() {
  local stage="$1"
  local message="$2"
  echo ""
  echo "[FAILED] stage=$stage"
  echo "$message"
  echo ""
  echo "Resume after fixing with:"
  echo "  ROOT=$ROOT TRAIN_PRED=$TRAIN_PRED VAL_ADAPTIVE=$VAL_ADAPTIVE TESTA_ADAPTIVE=$TESTA_ADAPTIVE TESTB_ADAPTIVE=$TESTB_ADAPTIVE bash experiments/run_lightweight_reranker_upgrade.sh"
  exit 1
}

require_file() {
  local stage="$1"
  local path="$2"
  local hint="$3"
  if [[ ! -s "$path" ]]; then
    fail_stage "$stage" "Missing required cache: $path

Generate it separately, for example:
$hint"
  fi
}

echo "=== [1/6] Check cached candidate files ==="
require_file "check_train_cache" "$TRAIN_PRED" "python -m scripts.prepare_refcoco_subset --config configs/default.yaml --split refcoco_unc_train --limit 2000 --output data/outputs/cache_refcoco_unc_train_2000/subset.jsonl
python -m scripts.run_clip_rerank --config configs/default.yaml --input data/outputs/cache_refcoco_unc_train_2000/subset.jsonl --candidate_source union --rerank_mode adaptive --output data/outputs/cache_refcoco_unc_train_2000/union_adaptive_rerank_predictions.jsonl"
require_file "check_val_cache" "$VAL_ADAPTIVE" "python -m scripts.run_clip_rerank --config configs/default.yaml --input data/processed/refcoco_subset.jsonl --candidate_source union --rerank_mode adaptive --output $VAL_ADAPTIVE"

if [[ ! -s "$TESTA_ADAPTIVE" ]]; then
  echo "[WARN] testA cache missing: $TESTA_ADAPTIVE"
  echo "       Generate separately with: SPLIT=refcoco_unc_testA LIMIT=500 bash experiments/05_holdout_eval.sh"
fi
if [[ ! -s "$TESTB_ADAPTIVE" ]]; then
  echo "[WARN] testB cache missing: $TESTB_ADAPTIVE"
  echo "       Generate separately with: SPLIT=refcoco_unc_testB LIMIT=500 bash experiments/05_holdout_eval.sh"
fi

run_recipe() {
  local recipe="$1"
  local out="$ROOT/$recipe"
  mkdir -p "$out"
  if [[ -s "$out/checkpoint.pt" && -s "$out/val_predictions.jsonl" ]]; then
    echo "=== Reusing completed recipe=$recipe under $out ==="
    return
  fi
  echo "=== Training recipe=$recipe ==="
  python -m scripts.run_mlp_reranker \
    --recipe "$recipe" \
    --train_predictions "$TRAIN_PRED" \
    --val_predictions "$VAL_ADAPTIVE" \
    --checkpoint "$out/checkpoint.pt" \
    --last_checkpoint "$out/last_checkpoint.pt" \
    --val_output "$out/val_predictions.jsonl" \
    --test_output_dir "$out" \
    --history_output "$out/training_history.json" \
    --manifest_output "$out/train_manifest.json" \
    --resolved_config_output "$out/resolved_config.json" \
    --val_metrics_output "$out/validation_metrics.json" || fail_stage "train_$recipe" "Training failed for recipe=$recipe"
}

echo "=== [2/6] Train B: MLP feature fusion ==="
run_recipe feature_fusion

echo "=== [3/6] Train C: MLP + same-image hard negatives ==="
run_recipe hard_negative

echo "=== [4/6] Train D: MLP + hard negatives + pairwise loss ==="
run_recipe pairwise

echo "=== [5/6] Evaluate testA/testB when caches exist ==="
for recipe in feature_fusion hard_negative pairwise; do
  out="$ROOT/$recipe"
  extra=()
  [[ -s "$TESTA_ADAPTIVE" ]] && extra+=("$TESTA_ADAPTIVE")
  [[ -s "$TESTB_ADAPTIVE" ]] && extra+=("$TESTB_ADAPTIVE")
  if [[ ${#extra[@]} -gt 0 ]]; then
    python -m scripts.run_mlp_reranker \
      --eval_only \
      --recipe "$recipe" \
      --checkpoint "$out/checkpoint.pt" \
      --val_predictions "$VAL_ADAPTIVE" \
      --val_output "$out/val_reload_predictions.jsonl" \
      --test_output_dir "$out" \
      --test_predictions "${extra[@]}" || fail_stage "eval_$recipe" "Evaluation failed for recipe=$recipe"
  fi
done

echo "=== [6/6] Generate comparison report ==="
mlp_val=("$ROOT/feature_fusion/val_predictions.jsonl" "$ROOT/hard_negative/val_predictions.jsonl" "$ROOT/pairwise/val_predictions.jsonl")
mlp_testA=()
mlp_testB=()
for recipe in feature_fusion hard_negative pairwise; do
  [[ -s "$ROOT/$recipe/holdout_refcoco_unc_testA_union_mlp_${recipe}_predictions.jsonl" ]] && mlp_testA+=("$ROOT/$recipe/holdout_refcoco_unc_testA_union_mlp_${recipe}_predictions.jsonl")
  [[ -s "$ROOT/$recipe/holdout_refcoco_unc_testB_union_mlp_${recipe}_predictions.jsonl" ]] && mlp_testB+=("$ROOT/$recipe/holdout_refcoco_unc_testB_union_mlp_${recipe}_predictions.jsonl")
done

cmd=(python -m scripts.compare_reranker_upgrade --adaptive_val "$VAL_ADAPTIVE" --mlp_val "${mlp_val[@]}" --output "$ROOT/comparison.json")
[[ -s "$TESTA_ADAPTIVE" && ${#mlp_testA[@]} -gt 0 ]] && cmd+=(--adaptive_testA "$TESTA_ADAPTIVE" --mlp_testA "${mlp_testA[@]}")
[[ -s "$TESTB_ADAPTIVE" && ${#mlp_testB[@]} -gt 0 ]] && cmd+=(--adaptive_testB "$TESTB_ADAPTIVE" --mlp_testB "${mlp_testB[@]}")
"${cmd[@]}" || fail_stage "comparison" "Comparison generation failed"

echo "Done. Outputs are under $ROOT/"
