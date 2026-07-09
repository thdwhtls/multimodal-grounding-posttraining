#!/usr/bin/env bash
set -euo pipefail

# Runs the three trainable reranker variants against the same cached candidate
# pool. Use TESTA_PRED/TESTB_PRED to additionally evaluate frozen checkpoints
# on held-out caches produced by experiments/05_holdout_eval.sh.

for recipe in feature_fusion hard_negative pairwise; do
  echo ""
  echo "================ recipe=$recipe ================"
  RECIPE="$recipe" ROOT="data/outputs/mlp_reranker_${recipe}" bash experiments/07_train_mlp_reranker.sh "$@"
done

if [[ -n "${TESTA_PRED:-}" || -n "${TESTB_PRED:-}" ]]; then
  for recipe in feature_fusion hard_negative pairwise; do
    root="data/outputs/mlp_reranker_${recipe}"
    extra=()
    [[ -n "${TESTA_PRED:-}" ]] && extra+=("$TESTA_PRED")
    [[ -n "${TESTB_PRED:-}" ]] && extra+=("$TESTB_PRED")
    echo ""
    echo "================ held-out eval recipe=$recipe ================"
    python -m scripts.run_mlp_reranker \
      --eval_only \
      --recipe "$recipe" \
      --checkpoint "$root/checkpoint.pt" \
      --val_predictions "${VAL_PRED:-data/outputs/cache_refcoco_unc_val_500/union_adaptive_rerank_predictions.jsonl}" \
      --val_output "$root/val_reload_predictions.jsonl" \
      --test_output_dir "$root" \
      --test_predictions "${extra[@]}"
  done
fi
