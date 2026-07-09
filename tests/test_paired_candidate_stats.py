import pytest

from scripts.paired_candidate_stats import align_rows, candidate_rows_by_source_id, exact_mcnemar_p, paired_metric_stats

def row(sid, ca, sb, image_id=1, expr="obj"):
    return {"source_id": sid, "task_type": "candidate_selection", "image_id": image_id, "expression": expr, "candidate_accuracy": ca, "selected_box_acc@0.5": sb, "metadata": {"correct_candidate_index": 1, "gt_box_1000": [0, 0, 10, 10], "candidate_boxes_1000": [[0, 0, 10, 10]]}}

def test_align_and_win_loss_stats():
    sft = {"a": row("a", 0, 1), "b": row("b", 1, 0), "c": row("c", 1, 1)}
    rs = {"a": row("a", 1, 1), "b": row("b", 0, 1), "c": row("c", 1, 1)}
    stats = paired_metric_stats(align_rows(sft, rs), "candidate_accuracy")
    assert stats["n"] == 3
    assert stats["wins"] == 1
    assert stats["losses"] == 1
    assert stats["ties"] == 1
    assert stats["sft"] == pytest.approx(2 / 3)
    assert stats["rs"] == pytest.approx(2 / 3)

def test_exact_mcnemar_p_value():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(3, 0) == pytest.approx(0.25)
    assert exact_mcnemar_p(5, 1) == pytest.approx(0.21875)

def test_missing_source_id_errors():
    with pytest.raises(ValueError, match="source_id mismatch"):
        align_rows({"a": row("a", 1, 1)}, {"b": row("b", 1, 1)})

def test_duplicate_source_id_errors(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"source_id":"a","task_type":"candidate_selection"}\n{"source_id":"a","task_type":"candidate_selection"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate source_id"):
        candidate_rows_by_source_id(path)
