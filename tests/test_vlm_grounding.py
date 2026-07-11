from src.vlm_grounding import (
    box_prediction_task,
    candidate_box_by_index,
    candidate_selection_task,
    candidate_verification_tasks,
    check_no_image_leakage,
    dedupe_accepted_rollouts,
    decode_new_tokens,
    evaluate_rollout_acceptance,
    format_box_tag,
    mix_selftrain_data,
    normalize_box_to_1000,
    parse_box_tag,
    parse_candidate_index,
    score_task_prediction,
    select_best_rollout_per_prompt,
)


def make_row():
    return {
        "id": "sample1",
        "split": "train",
        "image_id": 1,
        "image_path": "data/processed/images/580957.jpg",
        "expression": "person on the left",
        "gt_bbox_xyxy": [10, 20, 110, 220],
        "width": 200,
        "height": 400,
        "candidates": [
            {"bbox_xyxy": [10, 20, 110, 220], "score": 0.7, "clip_score": 0.2},
            {"bbox_xyxy": [120, 20, 190, 220], "score": 0.9, "clip_score": 0.8},
            {"bbox_xyxy": [0, 0, 30, 30], "score": 0.8, "clip_score": 0.4},
        ],
    }


def test_box_normalization_and_parse():
    box = normalize_box_to_1000([10, 20, 110, 220], 200, 400)
    assert box == [50, 50, 550, 550]
    text = format_box_tag(box)
    assert parse_box_tag(text) == box
    assert parse_box_tag("<box>1000,0,0,0</box>") is None


def test_candidate_index_mapping():
    row = make_row()
    task = candidate_selection_task(row)
    assert task["answer"] == "1"
    assert parse_candidate_index("1", 3) == 1
    assert candidate_box_by_index(row["candidates"], 2) == [120, 20, 190, 220]


def test_verification_and_box_scoring():
    row = make_row()
    box_task = box_prediction_task(row)
    score = score_task_prediction(box_task, "<box>10,20,110,220</box>")
    assert score["format_valid"] == 1.0
    assert score["acc@0.5"] == 1.0

    verify_tasks = candidate_verification_tasks(row)
    assert len(verify_tasks) == 2
    labels = sorted(v["answer"] for v in verify_tasks)
    assert labels == ["no", "yes"]


def test_rollout_acceptance_and_rejection_reason():
    row = make_row()
    sel = candidate_selection_task(row)
    good = evaluate_rollout_acceptance(sel, "1")
    bad = evaluate_rollout_acceptance(sel, "9")
    assert good["accepted"] is True
    assert bad["reject_reason"] == "invalid_index"

    box_task = box_prediction_task(row)
    good_box = evaluate_rollout_acceptance(box_task, "<box>10,20,110,220</box>")
    bad_box = evaluate_rollout_acceptance(box_task, "<box>1000,0,0,0</box>")
    assert good_box["accepted"] is True
    assert bad_box["reject_reason"] == "invalid_box_format"


def test_highest_iou_rollout_selection_and_dedup():
    rows = [
        {"source_id": "a", "task_type": "box_prediction", "accepted": True, "iou": 0.6, "answer": "x"},
        {"source_id": "a", "task_type": "box_prediction", "accepted": True, "iou": 0.8, "answer": "y"},
        {"source_id": "a", "task_type": "box_prediction", "accepted": False, "iou": 0.1, "reject_reason": "low_iou", "answer": None},
        {"source_id": "b", "task_type": "box_prediction", "accepted": False, "iou": 0.1, "reject_reason": "invalid_box_format", "answer": None},
    ]
    accepted, rejected = select_best_rollout_per_prompt(rows)
    assert len(accepted) == 1
    assert accepted[0]["iou"] == 0.8
    deduped = dedupe_accepted_rollouts(accepted + [{"source_id": "a", "task_type": "box_prediction", "accepted": True, "iou": 0.7, "answer": "y"}])
    assert len(deduped) == 1


def test_selftrain_mix_ratio_and_leakage():
    original = [{"source_id": f"o{i}"} for i in range(10)]
    accepted = [{"source_id": f"a{i}"} for i in range(10)]
    mixed = mix_selftrain_data(original, accepted, max_selftrain_ratio=0.3, seed=42)
    extra = len(mixed) - len(original)
    assert extra <= 4

    train = [{"image_id": 1}, {"image_id": 2}]
    heldout = [{"image_id": 3}, {"image_id": 4}]
    leak = [{"image_id": 2}]
    assert check_no_image_leakage(train, heldout) is True
    assert check_no_image_leakage(train, leak) is False


def test_box_prediction_pixel_coordinates_are_scaled_to_1000():
    record = {
        "task_type": "box_prediction",
        "metadata": {
            "width": 640,
            "height": 400,
            "gt_box_1000": [671, 281, 979, 735],
        },
    }
    score = score_task_prediction(record, "<box>435,113,627,291</box>")
    assert score["format_valid"] == 1.0
    assert score["pred_box_1000"] == [680, 282, 980, 728]
    assert score["mean_iou"] > 0.9
    assert score["acc@0.5"] == 1.0


def test_decode_new_tokens_strips_prompt_tokens():
    class FakeProcessor:
        def batch_decode(self, tokens, skip_special_tokens=True):
            return [" ".join(str(x) for x in row.tolist()) for row in tokens]

    import torch

    generated = torch.tensor([[10, 11, 12, 3], [20, 21, 22, 1]])
    inputs = {"input_ids": torch.tensor([[10, 11], [20, 21]])}
    assert decode_new_tokens(FakeProcessor(), generated, inputs) == ["12 3", "22 1"]
