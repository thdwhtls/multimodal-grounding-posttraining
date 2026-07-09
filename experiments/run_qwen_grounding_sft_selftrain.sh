#!/usr/bin/env bash
set -u

echo "[1/8] Build SFT data"
python -m scripts.build_grounding_sft_data \
  --train_cache data/outputs/cache_refcoco_unc_train_2000/union_adaptive_rerank_predictions.jsonl \
  --val_cache data/outputs/rerank_adaptive_500.jsonl \
  --testA_cache data/outputs/holdout_refcoco_unc_testA/union_adaptive_rerank_predictions.jsonl \
  --testB_cache data/outputs/holdout_refcoco_unc_testB/union_adaptive_rerank_predictions.jsonl \
  --output_dir data/processed/grounding_sft || echo "Build SFT data failed"

echo "[2/8] SFT smoke"
python -m scripts.train_grounding_sft \
  --config configs/qwen25vl_grounding_sft.yaml \
  --max_train_samples 32 \
  --max_val_samples 16 \
  --output_dir outputs/checkpoints/qwen25vl_grounding_sft_smoke || echo "SFT smoke failed"

echo "[3/8] Full SFT"
python -m scripts.train_grounding_sft \
  --config configs/qwen25vl_grounding_sft.yaml \
  --output_dir outputs/checkpoints/qwen25vl_grounding_sft || echo "Full SFT failed"

echo "[4/8] Rollout"
python -m scripts.generate_grounding_rollouts \
  --dataset data/processed/grounding_sft/train.jsonl \
  --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
  --adapter_path outputs/checkpoints/qwen25vl_grounding_sft \
  --output_jsonl data/processed/grounding_selftrain/raw_rollouts.jsonl \
  --manifest_json data/processed/grounding_selftrain/raw_rollouts_manifest.json || echo "Rollout failed"

echo "[5/8] Build rejection-sampling data"
python -m scripts.build_rejection_sampling_data \
  --train_jsonl data/processed/grounding_sft/train.jsonl \
  --rollouts_jsonl data/processed/grounding_selftrain/raw_rollouts.jsonl \
  --output_dir data/processed/grounding_selftrain || echo "Rejection sampling build failed"

echo "[6/8] Self-training"
python -m scripts.train_grounding_sft \
  --config configs/qwen25vl_grounding_sft.yaml \
  --train_jsonl data/processed/grounding_selftrain/mixed_train.jsonl \
  --output_dir outputs/checkpoints/qwen25vl_grounding_selftrain || echo "Self-training failed"

echo "[7/8] Evaluate Base / SFT / Self-Training"
echo "Run scripts/eval_grounding_vlm.py on val, testA, testB for base, SFT, and selftrain checkpoints."

echo "[8/8] Build comparison"
echo "Run scripts/build_qwen_grounding_comparison.py once the 9 metric JSON files are available."
