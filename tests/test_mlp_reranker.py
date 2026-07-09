import json
from pathlib import Path

import torch

from scripts.compare_reranker_upgrade import method_report
from src.mlp_reranker import (
    CandidateRankingDataset,
    FeatureNormalizer,
    GLGMLPReranker,
    TrainConfig,
    candidate_feature_matrix,
    collate_rankings,
    load_checkpoint,
    ranking_loss,
    save_checkpoint,
    select_training_candidates,
)


def row_with_candidates(gt=None):
    gt = gt or [0, 0, 10, 10]
    return {
        "id": "1",
        "image_id": "img1",
        "expression": "person on the left",
        "gt_bbox_xyxy": gt,
        "width": 100,
        "height": 100,
        "has_spatial_word": True,
        "has_color_word": False,
        "has_size_word": False,
        "candidates": [
            {"bbox_xyxy": [0, 0, 10, 10], "score": 0.2, "clip_score_norm": 0.1, "final_score": 0.2, "label": "person"},
            {"bbox_xyxy": [50, 50, 70, 70], "score": 0.9, "clip_score_norm": 0.8, "final_score": 0.9, "label": "person"},
            {"bbox_xyxy": [60, 60, 80, 80], "score": 0.8, "clip_score_norm": 0.7, "final_score": 0.8, "label": "person"},
            {"bbox_xyxy": [70, 70, 90, 90], "score": 0.7, "clip_score_norm": 0.6, "final_score": 0.7, "label": "person"},
            {"bbox_xyxy": [3, 3, 13, 13], "score": 0.95, "clip_score_norm": 0.9, "final_score": 0.95, "label": "person"},
        ],
    }


def test_hard_negative_selection_respects_iou_thresholds_and_limit():
    row = row_with_candidates()
    keep, target = select_training_candidates(row, use_hard_negatives=True, hard_negative_k=3)
    assert keep[target] == 0
    assert len(keep) - 1 <= 3
    assert 4 not in keep
    assert set(keep) == {0, 1, 2, 3}


def test_no_positive_sample_is_skipped():
    ds = CandidateRankingDataset([row_with_candidates(gt=[90, 90, 99, 99])])
    assert len(ds) == 0
    assert ds.skipped_candidate_miss == 1


def test_candidate_mask_collation():
    ds = CandidateRankingDataset([row_with_candidates(), row_with_candidates()], use_hard_negatives=True, hard_negative_k=2)
    batch = collate_rankings([ds[0], ds[1]])
    assert batch["mask"].dtype == torch.bool
    assert batch["mask"].shape[0] == 2
    assert batch["mask"].sum(dim=1).tolist() == [3, 3]


def test_listwise_ce_ignores_padding_candidate():
    logits_a = torch.tensor([[0.0, 1.0, 999.0]])
    logits_b = torch.tensor([[0.0, 1.0, -999.0]])
    mask = torch.tensor([[True, True, False]])
    target = torch.tensor([1])
    loss_a, _, _ = ranking_loss(logits_a, mask, target)
    loss_b, _, _ = ranking_loss(logits_b, mask, target)
    assert torch.allclose(loss_a, loss_b)


def test_pairwise_loss_direction():
    mask = torch.tensor([[True, True]])
    target = torch.tensor([0])
    good, _, good_pair = ranking_loss(torch.tensor([[1.0, 0.0]]), mask, target, pairwise_weight=0.5, pairwise_margin=0.2)
    bad, _, bad_pair = ranking_loss(torch.tensor([[0.0, 1.0]]), mask, target, pairwise_weight=0.5, pairwise_margin=0.2)
    assert bad_pair > good_pair
    assert bad > good


def test_feature_normalization_train_eval_consistent():
    features = candidate_feature_matrix(row_with_candidates())
    normalizer = FeatureNormalizer().fit([features])
    assert torch.allclose(normalizer.transform(features), normalizer.transform(features.clone()))


def test_checkpoint_save_and_reload(tmp_path):
    model = GLGMLPReranker(input_dim=candidate_feature_matrix(row_with_candidates()).shape[1], hidden_dim=128)
    normalizer = FeatureNormalizer().fit([candidate_feature_matrix(row_with_candidates())])
    metadata = {
        "config": TrainConfig().__dict__,
        "feature_normalizer": normalizer.state_dict(),
        "feature_names": [],
    }
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, metadata)
    loaded, loaded_meta, loaded_norm = load_checkpoint(path, device="cpu")
    assert isinstance(loaded, GLGMLPReranker)
    assert loaded_meta["config"]["hidden_dim"] == 128
    assert loaded_norm.state_dict()["mean"]


def test_fixed_seed_data_construction_is_deterministic():
    row = row_with_candidates()
    first = select_training_candidates(row, use_hard_negatives=True, hard_negative_k=3)
    second = select_training_candidates(row, use_hard_negatives=True, hard_negative_k=3)
    assert first == second


def test_comparison_reads_baseline_and_new_results():
    adaptive = [{**row_with_candidates(), "iou": 0.0, "correct@0.5": False}]
    method = [{**row_with_candidates(), "iou": 1.0, "correct@0.5": True, "method": "union_mlp_pairwise"}]
    report = method_report(adaptive, method)
    assert report["overall"]["delta_acc_pp_vs_adaptive"] == 100.0
    assert report["paired_vs_adaptive"]["win"] == 1
