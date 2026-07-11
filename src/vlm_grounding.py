from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .metrics import bbox_iou_xyxy
from .utils import ensure_dir


BOX_TAG_RE = re.compile(r"<box>\s*([0-9]+(?:\s*,\s*[0-9]+){3})\s*</box>", re.IGNORECASE)
INT_RE = re.compile(r"-?\d+")


def decode_new_tokens(processor, generated, inputs) -> list[str]:
    """Decode only tokens produced after the prompt tokens."""
    input_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
    new_tokens = generated[:, input_len:] if input_len else generated
    return [text.strip() for text in processor.batch_decode(new_tokens, skip_special_tokens=True)]


def normalize_box_to_1000(box: Sequence[float] | None, width: float, height: float) -> list[int] | None:
    if box is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    values = [
        max(0, min(1000, int(round(1000.0 * x1 / width)))),
        max(0, min(1000, int(round(1000.0 * y1 / height)))),
        max(0, min(1000, int(round(1000.0 * x2 / width)))),
        max(0, min(1000, int(round(1000.0 * y2 / height)))),
    ]
    return values


def denormalize_box_from_1000(box_1000: Sequence[int] | None, width: float, height: float) -> list[float] | None:
    if box_1000 is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in box_1000]
    return [x1 * width / 1000.0, y1 * height / 1000.0, x2 * width / 1000.0, y2 * height / 1000.0]


def format_box_tag(box_1000: Sequence[int] | None) -> str:
    if box_1000 is None:
        return "<box>0,0,0,0</box>"
    return "<box>{}</box>".format(",".join(str(int(v)) for v in box_1000[:4]))


def parse_box_tag(text: str) -> list[int] | None:
    if not text:
        return None
    match = BOX_TAG_RE.search(text)
    if not match:
        return None
    values = [int(x.strip()) for x in match.group(1).split(",")]
    if len(values) != 4:
        return None
    if any(v < 0 or v > 1000 for v in values):
        return None
    x1, y1, x2, y2 = values
    if x2 < x1 or y2 < y1:
        return None
    return values


def parse_box_tag_values(text: str) -> list[int] | None:
    """Parse four integer coordinates from <box> without assuming scale."""
    if not text:
        return None
    match = BOX_TAG_RE.search(text)
    if not match:
        return None
    values = [int(x.strip()) for x in match.group(1).split(",")]
    if len(values) != 4:
        return None
    x1, y1, x2, y2 = values
    if x2 < x1 or y2 < y1:
        return None
    return values


def pixel_box_to_1000(box: Sequence[float] | None, width: float, height: float) -> list[int] | None:
    """Convert a pixel-space box to clipped 0-1000 coordinates."""
    if box is None or width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    values = [
        int(round(1000.0 * x1 / width)),
        int(round(1000.0 * y1 / height)),
        int(round(1000.0 * x2 / width)),
        int(round(1000.0 * y2 / height)),
    ]
    return [max(0, min(1000, v)) for v in values]


def parse_candidate_index(text: str, candidate_count: int) -> int | None:
    if candidate_count <= 0:
        return None
    if not text:
        return None
    match = INT_RE.search(text)
    if not match:
        return None
    idx = int(match.group(0))
    if 1 <= idx <= candidate_count:
        return idx
    return None


def candidate_ious(row: dict) -> list[float]:
    return [bbox_iou_xyxy(c.get("bbox_xyxy"), row.get("gt_bbox_xyxy")) for c in row.get("candidates") or []]


def best_positive_candidate_index(row: dict, threshold: float = 0.5) -> int | None:
    ious = candidate_ious(row)
    if not ious:
        return None
    best = max(range(len(ious)), key=lambda i: ious[i])
    if ious[best] < threshold:
        return None
    return best + 1


def candidate_box_by_index(candidates: Sequence[dict], index_1based: int | None) -> list[float] | None:
    if index_1based is None:
        return None
    if index_1based < 1 or index_1based > len(candidates):
        return None
    return candidates[index_1based - 1].get("bbox_xyxy")


def choose_verification_candidates(row: dict, pos_threshold: float = 0.5, neg_threshold: float = 0.3) -> tuple[int | None, int | None]:
    cands = row.get("candidates") or []
    ious = candidate_ious(row)
    if not cands:
        return None, None
    pos_idx = None
    if ious:
        best = max(range(len(ious)), key=lambda i: ious[i])
        if ious[best] >= pos_threshold:
            pos_idx = best + 1
    neg_pool = [i for i, iou in enumerate(ious) if iou <= neg_threshold]
    neg_pool.sort(
        key=lambda i: (
            float((cands[i].get("score") or cands[i].get("detector_score_norm") or 0.0)),
            float((cands[i].get("clip_score") or cands[i].get("clip_score_norm") or 0.0)),
        ),
        reverse=True,
    )
    neg_idx = neg_pool[0] + 1 if neg_pool else None
    return pos_idx, neg_idx


def candidate_selection_task(row: dict) -> dict | None:
    pos_idx = best_positive_candidate_index(row)
    if pos_idx is None:
        return None
    width = max(1.0, float(row.get("width", 1.0)))
    height = max(1.0, float(row.get("height", 1.0)))
    candidates = row.get("candidates") or []
    return {
        "source_id": row["id"],
        "task_type": "candidate_selection",
        "split": row.get("split"),
        "image_id": row.get("image_id"),
        "image_path": row.get("image_path"),
        "expression": row.get("expression", ""),
        "prompt": (
            "Select the correct candidate box for the referring expression. "
            "Return only the candidate index.\n"
            f"Expression: {row.get('expression', '')}"
        ),
        "answer": str(pos_idx),
        "metadata": {
            "width": width,
            "height": height,
            "correct_candidate_index": pos_idx,
            "gt_box_1000": normalize_box_to_1000(row.get("gt_bbox_xyxy"), width, height),
            "candidate_boxes_1000": [normalize_box_to_1000(c.get("bbox_xyxy"), width, height) for c in candidates],
            "candidate_ious": candidate_ious(row),
        },
    }


def task_record_to_text(record: dict) -> str:
    return record.get("prompt", "")


def score_task_prediction(record: dict, prediction: str) -> dict:
    task_type = record.get("task_type")
    meta = record.get("metadata", {})
    if task_type == "candidate_selection":
        idx = parse_candidate_index(prediction, len(meta.get("candidate_boxes_1000") or []))
        gt = denormalize_box_from_1000(meta.get("gt_box_1000") or normalize_box_to_1000(record.get("gt_bbox_xyxy"), meta["width"], meta["height"]), meta["width"], meta["height"])
        if idx is None:
            return {
                "task_type": task_type,
                "prediction": prediction,
                "parsed_candidate_index": None,
                "parse_valid": 0.0,
                "candidate_accuracy": 0.0,
                "selected_box_acc@0.5": 0.0,
                "mean_iou": 0.0,
            }
        box = candidate_box_by_index(
            [{"bbox_xyxy": denormalize_box_from_1000(b, meta["width"], meta["height"])} for b in meta.get("candidate_boxes_1000") or [] if b],
            idx,
        )
        iou = bbox_iou_xyxy(box, gt)
        return {
            "task_type": task_type,
            "prediction": prediction,
            "parsed_candidate_index": idx,
            "parse_valid": 1.0,
            "candidate_accuracy": float(idx == meta.get("correct_candidate_index")),
            "selected_box_acc@0.5": float(iou >= 0.5),
            "mean_iou": iou,
        }
    if task_type == "box_prediction":
        raw_box = parse_box_tag_values(prediction)
        box1000 = pixel_box_to_1000(raw_box, meta["width"], meta["height"]) if raw_box else None
        gt1000 = meta.get("gt_box_1000")
        iou = bbox_iou_xyxy(box1000, gt1000)
        return {
            "task_type": task_type,
            "prediction": prediction,
            "format_valid": float(raw_box is not None),
            "pred_box_1000": box1000,
            "acc@0.5": float(iou >= 0.5),
            "mean_iou": iou,
        }
    if task_type == "candidate_verification":
        pred = (prediction or "").strip().lower()
        pred = "yes" if pred.startswith("y") else ("no" if pred.startswith("n") else None)
        gold = record.get("answer")
        tp = float(pred == "yes" and gold == "yes")
        fp = float(pred == "yes" and gold == "no")
        fn = float(pred == "no" and gold == "yes")
        tn = float(pred == "no" and gold == "no")
        return {
            "task_type": task_type,
            "prediction": prediction,
            "parsed_label": pred,
            "accuracy": float(pred == gold) if pred is not None else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    raise ValueError(f"Unknown task_type: {task_type}")


def summarize_task_scores(rows: Sequence[dict]) -> dict:
    out: dict[str, Any] = {}
    by_task: dict[str, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_type"], []).append(row)
    if "candidate_selection" in by_task:
        items = by_task["candidate_selection"]
        out["candidate_selection"] = {
            "n": len(items),
            "parse_valid_rate": sum(r.get("parse_valid", 1.0) for r in items) / len(items),
            "candidate_accuracy": sum(r["candidate_accuracy"] for r in items) / len(items),
            "selected_box_acc@0.5": sum(r["selected_box_acc@0.5"] for r in items) / len(items),
            "mean_iou": sum(r["mean_iou"] for r in items) / len(items),
        }
    if "box_prediction" in by_task:
        items = by_task["box_prediction"]
        out["box_prediction"] = {
            "n": len(items),
            "format_valid_rate": sum(r["format_valid"] for r in items) / len(items),
            "acc@0.5": sum(r["acc@0.5"] for r in items) / len(items),
            "mean_iou": sum(r["mean_iou"] for r in items) / len(items),
        }
    if "candidate_verification" in by_task:
        items = by_task["candidate_verification"]
        tp = sum(r["tp"] for r in items)
        fp = sum(r["fp"] for r in items)
        fn = sum(r["fn"] for r in items)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        out["candidate_verification"] = {
            "n": len(items),
            "accuracy": sum(r["accuracy"] for r in items) / len(items),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return out


def evaluate_rollout_acceptance(record: dict, prediction: str) -> dict:
    task_type = record.get("task_type")
    meta = record.get("metadata", {})
    if task_type == "candidate_selection":
        idx = parse_candidate_index(prediction, len(meta.get("candidate_boxes_1000") or []))
        if idx is None:
            return {"accepted": False, "reject_reason": "invalid_index", "iou": 0.0, "answer": None}
        ious = meta.get("candidate_ious") or []
        iou = float(ious[idx - 1]) if 0 <= idx - 1 < len(ious) else 0.0
        return {
            "accepted": iou >= 0.5,
            "reject_reason": "low_iou" if iou < 0.5 else None,
            "iou": iou,
            "answer": str(idx),
        }
    if task_type == "box_prediction":
        raw_box = parse_box_tag_values(prediction)
        if raw_box is None:
            return {"accepted": False, "reject_reason": "invalid_box_format", "iou": 0.0, "answer": None}
        box1000 = pixel_box_to_1000(raw_box, meta["width"], meta["height"])
        iou = bbox_iou_xyxy(box1000, meta.get("gt_box_1000"))
        return {
            "accepted": iou >= 0.5,
            "reject_reason": "low_iou" if iou < 0.5 else None,
            "iou": iou,
            "answer": format_box_tag(box1000),
        }
    return {"accepted": False, "reject_reason": "unsupported_task_for_rollout", "iou": 0.0, "answer": None}
def box_prediction_task(row: dict) -> dict:
    width = max(1.0, float(row.get("width", 1.0)))
    height = max(1.0, float(row.get("height", 1.0)))
    return {
        "source_id": row["id"],
        "task_type": "box_prediction",
        "split": row.get("split"),
        "image_id": row.get("image_id"),
        "image_path": row.get("image_path"),
        "expression": row.get("expression", ""),
        "prompt": (
            "Predict the target bounding box for the referring expression. "
            "Return coordinates normalized to 0-1000 using the format <box>x1,y1,x2,y2</box>.\n"
            f"Expression: {row.get('expression', '')}"
        ),
        "answer": format_box_tag(normalize_box_to_1000(row.get("gt_bbox_xyxy"), width, height)),
        "metadata": {
            "width": width,
            "height": height,
            "gt_box_1000": normalize_box_to_1000(row.get("gt_bbox_xyxy"), width, height),
        },
    }


def candidate_verification_tasks(row: dict) -> list[dict]:
    width = max(1.0, float(row.get("width", 1.0)))
    height = max(1.0, float(row.get("height", 1.0)))
    pos_idx, neg_idx = choose_verification_candidates(row)
    out = []
    for idx, answer in [(pos_idx, "yes"), (neg_idx, "no")]:
        if idx is None:
            continue
        cand_box = candidate_box_by_index(row.get("candidates") or [], idx)
        out.append(
            {
                "source_id": f"{row['id']}::verify::{idx}",
                "parent_source_id": row["id"],
                "task_type": "candidate_verification",
                "split": row.get("split"),
                "image_id": row.get("image_id"),
                "image_path": row.get("image_path"),
                "expression": row.get("expression", ""),
                "prompt": (
                    "Determine whether the candidate box matches the referring expression. "
                    "Answer with yes or no only.\n"
                    f"Expression: {row.get('expression', '')}\n"
                    f"Candidate box: {format_box_tag(normalize_box_to_1000(cand_box, width, height))}"
                ),
                "answer": answer,
                "metadata": {
                    "width": width,
                    "height": height,
                    "candidate_index": idx,
                    "candidate_box_1000": normalize_box_to_1000(cand_box, width, height),
                    "candidate_iou": bbox_iou_xyxy(cand_box, row.get("gt_bbox_xyxy")),
                },
            }
        )
    return out


def mix_task_pools(selection: list[dict], box: list[dict], verification: list[dict], seed: int = 42) -> list[dict]:
    if not selection or not box or not verification:
        return selection + box + verification
    total = min(int(len(selection) / 0.5), int(len(box) / 0.3), int(len(verification) / 0.2))
    if total <= 0:
        return selection + box + verification
    target_sel = min(len(selection), int(round(total * 0.5)))
    target_box = min(len(box), int(round(total * 0.3)))
    target_ver = min(len(verification), total - target_sel - target_box)
    rng = random.Random(seed)
    selection = rng.sample(selection, target_sel)
    box = rng.sample(box, target_box)
    verification = rng.sample(verification, target_ver)
    mixed = selection + box + verification
    rng.shuffle(mixed)
    return mixed


def split_image_ids(rows: Iterable[dict]) -> set:
    return {r.get("image_id") for r in rows if r.get("image_id") is not None}


def check_no_image_leakage(train_rows: Iterable[dict], heldout_rows: Iterable[dict]) -> bool:
    return len(split_image_ids(train_rows) & split_image_ids(heldout_rows)) == 0


def rejection_reason_counts(rows: Iterable[dict]) -> dict:
    counts = Counter(r.get("reject_reason", "unknown") for r in rows)
    return dict(sorted(counts.items()))


def task_type_counts(rows: Iterable[dict]) -> dict:
    counts = Counter(r.get("task_type", "unknown") for r in rows)
    return dict(sorted(counts.items()))


def select_best_rollout_per_prompt(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["source_id"], []).append(row)
    accepted, rejected = [], []
    for source_id, group in grouped.items():
        valid = [r for r in group if r.get("accepted")]
        if valid:
            best = max(valid, key=lambda r: float(r.get("iou", -1.0)))
            best = dict(best)
            best["selected_for_selftrain"] = True
            accepted.append(best)
            for row in group:
                if row is best:
                    continue
                if row.get("accepted"):
                    item = dict(row)
                    item["reject_reason"] = "deduped_lower_iou"
                    rejected.append(item)
                else:
                    rejected.append(dict(row))
        else:
            rejected.extend(dict(r) for r in group)
    return accepted, rejected


def dedupe_accepted_rollouts(rows: list[dict]) -> list[dict]:
    best_by_key = {}
    for row in rows:
        key = (row.get("source_id"), row.get("task_type"), row.get("answer"))
        current = best_by_key.get(key)
        if current is None or float(row.get("iou", -1.0)) > float(current.get("iou", -1.0)):
            best_by_key[key] = row
    return list(best_by_key.values())


def mix_selftrain_data(original_rows: list[dict], accepted_rows: list[dict], max_selftrain_ratio: float = 0.3, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    accepted_rows = list(accepted_rows)
    max_accepted = min(len(accepted_rows), int(math.floor(len(original_rows) * max_selftrain_ratio / max(1e-8, 1.0 - max_selftrain_ratio))))
    if max_accepted < len(accepted_rows):
        accepted_rows = rng.sample(accepted_rows, max_accepted)
    mixed = list(original_rows) + accepted_rows
    rng.shuffle(mixed)
    return mixed


def safe_json_dump(path: str | Path, payload: dict) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
