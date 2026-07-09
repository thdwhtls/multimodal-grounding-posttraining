from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np


def bbox_iou_xyxy(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else float(inter / union)


def candidate_recall(candidates: List[dict], gt_bbox, threshold: float = 0.5) -> float:
    return float(any(bbox_iou_xyxy(c.get("bbox_xyxy"), gt_bbox) >= threshold for c in candidates or []))


def summarize_predictions(rows: Iterable[dict], iou_threshold: float = 0.5) -> Dict[str, float]:
    rows = list(rows)
    if not rows:
        return {"n": 0, "acc@0.5": 0.0, "mean_iou": 0.0, "candidate_recall@5": 0.0}
    ious = [float(r.get("iou", 0.0)) for r in rows]
    recalls = [float(r.get("candidate_recall@5", 0.0)) for r in rows if "candidate_recall@5" in r]
    return {
        "n": len(rows),
        "acc@0.5": float(np.mean([x >= iou_threshold for x in ious])),
        "mean_iou": float(np.mean(ious)),
        "candidate_recall@5": float(np.mean(recalls)) if recalls else 0.0,
    }


def bucket_expression_length(expression: str) -> str:
    n = len((expression or "").split())
    return "short_<=4" if n <= 4 else ("medium_5_8" if n <= 8 else "long_>=9")


def breakdown(rows: Iterable[dict]) -> Dict[str, Dict[str, float]]:
    groups = defaultdict(list)
    for r in rows:
        groups[f"has_spatial_word={bool(r.get('has_spatial_word'))}"].append(r)
        groups[f"has_color_word={bool(r.get('has_color_word'))}"].append(r)
        groups[f"has_size_word={bool(r.get('has_size_word'))}"].append(r)
        groups[f"expr_len={bucket_expression_length(r.get('expression',''))}"].append(r)
        cnt = int(r.get("multiple_candidates_count", 0) or 0)
        groups[f"candidates={'multi' if cnt > 1 else 'single_or_none'}"].append(r)
    return {k: summarize_predictions(v) for k, v in sorted(groups.items())}