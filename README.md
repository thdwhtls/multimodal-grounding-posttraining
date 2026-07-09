# Visual Grounding with Region-Text Alignment and Trainable Candidate Reranking

This project formulates visual grounding as candidate-level vision-language alignment and ranking. It freezes `GroundingDINO` as the proposal generator, reuses cached region candidates, and trains a lightweight fusion head to rank candidates using semantic, spatial, geometric, and expression-level features.

## Headline Results

All reported headline results use fixed `N=500` subsets of `refcoco_unc_val`, `refcoco_unc_testA`, and `refcoco_unc_testB`. The trainable rerankers reuse the same frozen candidate pools as the adaptive rule baseline, so `candidate recall@5` is unchanged and the measured gains come from candidate ordering.

| Method | Val | TestA | TestB |
|---|---:|---:|---:|
| Adaptive rule reranker | 65.4 | 63.6 | 59.8 |
| **Trainable multimodal fusion reranker** | **71.0** | **69.2** | **63.8** |
| Improvement | **+5.6pp** | **+5.6pp** | **+4.0pp** |

Paired improvement is statistically significant on all three splits under McNemar's test.

| Split | Win | Loss | Tie | Net gain | McNemar p-value |
|---|---:|---:|---:|---:|---:|
| Val | 38 | 10 | 452 | +28 | 9.73e-5 |
| TestA | 31 | 3 | 466 | +28 | 3.65e-6 |
| TestB | 29 | 9 | 462 | +20 | 2.05e-3 |

## Results Visualization

![RefCOCO reranking results](assets/readme/results.png)

## Scope and Non-Goals

The implemented system contains:

- frozen proposal generation
- cached region-candidate construction
- candidate-level multimodal feature fusion
- supervised listwise ranking
- IoU-derived hard-negative and pairwise-ranking ablations
- held-out evaluation with paired significance testing

The current implementation does **not** perform image-text pretraining, multimodal instruction tuning, standard DPO/RLHF, or end-to-end visual-backbone fine-tuning.

## Problem Formulation

The main bottleneck in this grounding pipeline is not candidate recall.
With union proposals, the correct box is often already present in the top-K candidate pool; the failure mode is that it is not ranked first.

That makes the core research question:

> Given a frozen proposal generator and a fixed candidate pool, can a lightweight multimodal reranker learn better region-text alignment than a hand-tuned adaptive rule system?

The experiments test whether a lightweight learned fusion head can improve top-1 ranking while keeping the proposal pool fixed.

## Method Overview

```text
Frozen GroundingDINO proposal generator
        ->
Union candidate pool construction
        ->
Candidate-level multimodal feature extraction
        ->
Feature normalization
        ->
Trainable multimodal fusion head
        ->
Candidate ranking distribution
        ->
Held-out evaluation and paired significance testing
```

### Candidate-Level Representation

Each candidate is represented by a fused feature vector combining:

- Region-text semantic score
- Detector confidence
- Spatial relation score
- Box geometry
- Expression semantic attributes
- Query-source indicators

Concretely, the trainable reranker uses:

- Detector score
- Local region-text CLIP similarity
- Spatial score
- Adaptive reranker score
- Normalized box coordinates
- Center, width, height, area, aspect ratio, distance-to-center
- Expression length
- `has_spatial`, `has_color`, `has_size`, `has_relation`
- Query type: full expression vs head-like vs other

The current reported model does not use a cached global image-text feature. A reserved slot remains inactive and is recorded as unavailable in the training manifest.

## Model and Objectives

The trainable reranker is a lightweight feature-level fusion head. The reported best model includes the cached adaptive score among its inputs, so the model learns to reweight and combine the existing signals rather than discarding the rule baseline entirely:

```text
Candidate feature vector
    -> Linear(input_dim, 128)
    -> GELU
    -> Dropout(0.1)
    -> Linear(128, 1)
    -> Candidate ranking scores
```

The training objectives explored in this repo are:

### A. Feature Fusion

Masked listwise cross-entropy over all candidates for the same referring expression.

### B. Same-Image Hard Negatives

Adds a harder training subset by selecting same-image false candidates with:

- high detector confidence
- high local text similarity
- low IoU to the target
- optional label / head-noun consistency cues when available

### C. Pairwise Preference Ranking

Adds an IoU-verifier-derived pairwise hinge loss on top of the listwise objective.
This is preference-style supervision, but it is not standard DPO or RLHF.

## Training Data Construction

Training supervision is built automatically from cached candidates:

- Positive: highest-IoU candidate with `IoU >= 0.5`
- Hard negatives: same expression, same image, `IoU <= 0.3`, positive-negative IoU gap `>= 0.3`
- Up to 3 hard negatives per sample

The resulting training records contain same-image candidates, IoU-derived positives and negatives, and optional verifier-derived preference pairs. Samples without a candidate reaching the positive IoU threshold are excluded from reranker training but remain available for proposal-recall analysis.

## Evaluation Protocol

The reported experiments use fixed `N=500` subsets from RefCOCO with identical candidate pools and evaluation settings across methods:

- `refcoco_unc_val`
- `refcoco_unc_testA`
- `refcoco_unc_testB`

Metrics:

- `Acc@0.5`
- `mean IoU`
- `candidate recall@5`
- paired win / loss / tie
- McNemar significance test

The key experimental constraint is:

> New rerankers must use the same cached candidate pool as the adaptive baseline.

That keeps the comparison honest: if `candidate recall@5` is unchanged, any improvement must come from ranking quality.

## Qualitative Examples

![Held-out grounding examples](assets/readme/examples.png)

Green denotes the ground-truth box, red denotes the adaptive reranker prediction, and blue denotes the trainable feature-fusion prediction. All examples are selected from held-out RefCOCO testA/testB samples.

## Main Findings

### 1. Trainable multimodal feature fusion is the main gain source

The best-performing recipe is the simplest trainable one:

| Method | Val | TestA | TestB |
|---|---:|---:|---:|
| Adaptive rule reranker | 65.4 | 63.6 | 59.8 |
| **MLP feature fusion** | **71.0** | **69.2** | **63.8** |
| MLP + hard negatives | 68.6 | 67.0 | 62.4 |
| MLP + hard negatives + pairwise loss | 69.4 | 68.4 | 62.6 |

### 2. Hard-negative and pairwise objectives help over the rule baseline, but do not beat simple feature fusion

On the current candidate pool, listwise supervision over the full candidate set generalizes better than the tested hard-negative filtering and pairwise hinge objective.

### 3. Improvements come from ranking, not proposal generation

All trainable rerankers reuse the same union candidate pool as the adaptive baseline.
`candidate recall@5` is unchanged across the compared methods.

### 4. Gains are strongest on hard grounding subproblems

Feature fusion improves most on:

- spatial expressions
- same-category multi-object disambiguation
- color / attribute-heavy expressions on val and testA

| Split | Spatial ΔAcc | Color / Attribute ΔAcc | Same-Category Multi-Object ΔAcc |
|---|---:|---:|---:|
| Val | +7.98pp | +9.30pp | +6.28pp |
| TestA | +4.44pp | +3.85pp | +5.91pp |
| TestB | +5.01pp | +0.99pp | +4.60pp |

## Limitations

- The trainable head operates on cached scores and metadata rather than token-level cross-attention over raw visual and text tokens.
- The best model includes the existing adaptive score as an input feature, so it should be interpreted as learned stacking over the baseline signals rather than a complete replacement of the rule system.
- Proposal recall remains an upper bound: samples without a correct candidate in the fixed pool cannot be recovered by reranking.
- The current headline results use `N=500` subsets rather than the complete RefCOCO splits.
- The global image-text feature slot is inactive in the reported experiments.

## Repository Layout

Key components:

- [src/grounding.py](src/grounding.py): frozen GroundingDINO proposal generation
- [src/rerank.py](src/rerank.py): rule-based adaptive reranking
- [src/mlp_reranker.py](src/mlp_reranker.py): trainable multimodal fusion head, hard negatives, listwise and pairwise ranking
- [scripts/run_clip_rerank.py](scripts/run_clip_rerank.py): cached candidate generation and adaptive reranking
- [scripts/run_mlp_reranker.py](scripts/run_mlp_reranker.py): train / eval entrypoint for the trainable reranker
- [scripts/compare_reranker_upgrade.py](scripts/compare_reranker_upgrade.py): comparison and paired reporting
- [experiments/run_lightweight_reranker_upgrade.sh](experiments/run_lightweight_reranker_upgrade.sh): reproducible upgrade pipeline

## Reproducing the Main Result

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you are on a Blackwell GPU, use:

```bash
bash scripts/install_torch_blackwell.sh
```

### 2. Prepare or reuse cached candidates

```bash
python -m scripts.prepare_refcoco_subset \
  --config configs/default.yaml \
  --split refcoco_unc_train \
  --limit 2000 \
  --output data/outputs/cache_refcoco_unc_train_2000/subset.jsonl

python -m scripts.run_clip_rerank \
  --config configs/default.yaml \
  --input data/outputs/cache_refcoco_unc_train_2000/subset.jsonl \
  --candidate_source union \
  --rerank_mode adaptive \
  --output data/outputs/cache_refcoco_unc_train_2000/union_adaptive_rerank_predictions.jsonl
```

### 3. Train the best-performing reranker

```bash
python -m scripts.run_mlp_reranker \
  --recipe feature_fusion \
  --train_predictions data/outputs/cache_refcoco_unc_train_2000/union_adaptive_rerank_predictions.jsonl \
  --val_predictions data/outputs/rerank_adaptive_500.jsonl \
  --checkpoint data/outputs/lightweight_reranker_upgrade/feature_fusion/checkpoint.pt \
  --last_checkpoint data/outputs/lightweight_reranker_upgrade/feature_fusion/last_checkpoint.pt \
  --val_output data/outputs/lightweight_reranker_upgrade/feature_fusion/val_predictions.jsonl
```

### 4. Evaluate on held-out splits

```bash
python -m scripts.run_mlp_reranker \
  --eval_only \
  --recipe feature_fusion \
  --checkpoint data/outputs/lightweight_reranker_upgrade/feature_fusion/checkpoint.pt \
  --val_predictions data/outputs/rerank_adaptive_500.jsonl \
  --val_output data/outputs/lightweight_reranker_upgrade/feature_fusion/val_reload_predictions.jsonl \
  --test_output_dir data/outputs/lightweight_reranker_upgrade/feature_fusion \
  --test_predictions \
    data/outputs/holdout_refcoco_unc_testA/union_adaptive_rerank_predictions.jsonl \
    data/outputs/holdout_refcoco_unc_testB/union_adaptive_rerank_predictions.jsonl
```

### 5. Generate the comparison report

```bash
python -m scripts.compare_reranker_upgrade \
  --adaptive_val data/outputs/rerank_adaptive_500.jsonl \
  --mlp_val data/outputs/lightweight_reranker_upgrade/feature_fusion/val_predictions.jsonl \
  --adaptive_testA data/outputs/holdout_refcoco_unc_testA/union_adaptive_rerank_predictions.jsonl \
  --mlp_testA data/outputs/lightweight_reranker_upgrade/feature_fusion/holdout_refcoco_unc_testA_union_mlp_feature_fusion_predictions.jsonl \
  --adaptive_testB data/outputs/holdout_refcoco_unc_testB/union_adaptive_rerank_predictions.jsonl \
  --mlp_testB data/outputs/lightweight_reranker_upgrade/feature_fusion/holdout_refcoco_unc_testB_union_mlp_feature_fusion_predictions.jsonl \
  --output data/outputs/lightweight_reranker_upgrade/comparison.json
```

The synced local comparison file lives at:

```text
data/outputs/lightweight_reranker_upgrade/comparison.json
```

## Reproducing the Figures

```bash
python -m scripts.build_readme_figures \
  --comparison data/outputs/lightweight_reranker_upgrade/comparison.json \
  --adaptive_testA data/outputs/holdout_refcoco_unc_testA/union_adaptive_rerank_predictions.jsonl \
  --mlp_testA data/outputs/lightweight_reranker_upgrade/feature_fusion/holdout_refcoco_unc_testA_union_mlp_feature_fusion_predictions.jsonl \
  --adaptive_testB data/outputs/holdout_refcoco_unc_testB/union_adaptive_rerank_predictions.jsonl \
  --mlp_testB data/outputs/lightweight_reranker_upgrade/feature_fusion/holdout_refcoco_unc_testB_union_mlp_feature_fusion_predictions.jsonl \
  --output_dir assets/readme
```

## Conclusion

With the proposal generator and candidate pools held fixed, the trainable feature-fusion reranker improves `Acc@0.5` by `+5.6pp`, `+5.6pp`, and `+4.0pp` on the reported Val, TestA, and TestB subsets. The best configuration is the listwise `feature_fusion` recipe; the tested hard-negative and pairwise objectives remain above the adaptive baseline but do not exceed the simpler listwise model. The paired McNemar results indicate that the improvements are supported by consistent sample-level corrections rather than only aggregate-score variation.
