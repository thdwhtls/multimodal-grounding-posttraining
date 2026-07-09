#!/usr/bin/env bash
# Held-out evaluation on a split that was NOT used to design/tune the
# adaptive rerank policy (weights, head-noun rules, spatial word list were
# all developed by looking at refcoco_unc_val results). Running the SAME
# frozen policy on refcoco_unc_testA / testB tells us whether the +10pp gain
# generalizes or whether it's an artifact of tuning on val.
#
# IMPORTANT: do not tune --w_detector/--w_clip/--w_spatial or edit
# src/head_noun.py / src/spatial.py based on results from this split. If you
# do, it stops being held-out and becomes dev data too.
set -euo pipefail
source "$(dirname "$0")/env_cn.sh"

SPLIT=${SPLIT:-refcoco_unc_testA}
LIMIT=${LIMIT:-500}
OUT_DIR=${OUT_DIR:-data/outputs/holdout_${SPLIT}}
mkdir -p "$OUT_DIR"

echo "=== [1/4] Preparing held-out subset: split=$SPLIT limit=$LIMIT ==="
python -m scripts.prepare_refcoco_subset \
  --config configs/default.yaml \
  --split "$SPLIT" \
  --limit "$LIMIT" \
  --output "$OUT_DIR/subset.jsonl"

echo "=== [2/4] Baseline A: GroundingDINO full expression ==="
python -m scripts.run_grounding_baseline \
  --config configs/default.yaml \
  --input "$OUT_DIR/subset.jsonl" \
  --output "$OUT_DIR/baseline_full_expr_predictions.jsonl"

echo "=== [2b/4] Union detector-only (no clip, no spatial; isolates candidate-pool effect) ==="
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input "$OUT_DIR/subset.jsonl" \
  --candidate_source union \
  --rerank_mode detector_only \
  --output "$OUT_DIR/union_detector_only_predictions.jsonl"

echo "=== [3/4] Union adaptive rerank (FROZEN policy, no tuning on this split) ==="
python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input "$OUT_DIR/subset.jsonl" \
  --candidate_source union \
  --rerank_mode adaptive \
  --output "$OUT_DIR/union_adaptive_rerank_predictions.jsonl"

echo "=== [4/4] Evaluation + breakdown + paired significance test ==="
python -m scripts.evaluate_grounding \
  --predictions "$OUT_DIR/baseline_full_expr_predictions.jsonl" "$OUT_DIR/union_detector_only_predictions.jsonl" "$OUT_DIR/union_adaptive_rerank_predictions.jsonl"

python -m scripts.analyze_breakdown \
  --predictions "$OUT_DIR/union_adaptive_rerank_predictions.jsonl" \
  --output "$OUT_DIR/breakdown.json"

echo ""
echo "--- Paired test: baseline vs union_adaptive_rerank ---"
python -m scripts.compare_paired \
  --pred_a "$OUT_DIR/baseline_full_expr_predictions.jsonl" \
  --pred_b "$OUT_DIR/union_adaptive_rerank_predictions.jsonl" \
  --label_a "baseline_full_expr" \
  --label_b "union_adaptive_rerank" \
  --output "$OUT_DIR/paired_baseline_vs_adaptive.json"

echo ""
echo "Held-out results written under $OUT_DIR/"
