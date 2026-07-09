"""Create visual review packs for paired helped/hurt cases.

Given two prediction JSONL files over the same ids (typically
GroundingDINO full-expression baseline vs union adaptive rerank), this script
samples cases where method B helps or hurts method A and writes:

1. annotated images with GT / baseline / adaptive boxes and candidate boxes;
2. cases.jsonl with expression, boxes, scores, route, candidates and tags;
3. index.md for fast manual inspection on a server or local machine.

The goal is qualitative diagnosis, not another aggregate metric: determine
which patterns adaptive rerank fixes and which patterns it misselects.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from PIL import Image, ImageDraw, ImageFont

from src.metrics import bbox_iou_xyxy
from src.spatial import has_color_word, has_size_word, has_spatial_word
from src.utils import ensure_dir, read_jsonl, write_jsonl


RELATION_WORDS = {
    "holding",
    "wearing",
    "riding",
    "carrying",
    "with",
    "on",
    "under",
    "beside",
    "next",
    "near",
    "behind",
    "front",
    "looking",
    "sitting",
    "standing",
}


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def tokens(expr: str) -> List[str]:
    return re.findall(r"[a-z]+", (expr or "").lower())


def short_box(box: Optional[List[float]]) -> str:
    if not box:
        return "None"
    return "[" + ", ".join(f"{float(x):.1f}" for x in box) + "]"


def route_branch(row_b: Dict[str, Any]) -> str:
    weights = row_b.get("weights") or {}
    if safe_float(weights.get("w_spatial")) >= 0.99:
        return "adaptive:spatial_only"
    if weights:
        return f"adaptive:combined(d={weights.get('w_detector')},clip={weights.get('w_clip')},sp={weights.get('w_spatial')})"
    return str(row_b.get("method", "unknown"))


def candidate_source_breakdown(candidates: Iterable[Dict[str, Any]], candidate_queries: Iterable[str]) -> Dict[str, Any]:
    queries = list(candidate_queries or [])
    counts = Counter()
    for c in candidates or []:
        q = c.get("query") or c.get("label") or "unknown"
        counts[str(q)] += 1
    return {
        "candidate_queries": queries,
        "candidate_count_by_query": dict(counts),
    }


def classify_case(row_a: Dict[str, Any], row_b: Dict[str, Any], case_type: str) -> List[str]:
    """Lightweight, editable tags for manual triage.

    These are intentionally heuristic. The output should guide review rather
    than replace human labels.
    """
    expr = row_b.get("expression") or row_a.get("expression") or ""
    ts = set(tokens(expr))
    tags = []
    if has_spatial_word(expr):
        tags.append("left/right/top/bottom")
    if has_color_word(expr):
        tags.append("color/attribute")
    if has_size_word(expr):
        tags.append("small object" if ts & {"small", "tiny"} else "size/large-object")
    if len(tokens(expr)) >= 9 or (ts & RELATION_WORDS and len(tokens(expr)) >= 6):
        tags.append("long relation expression")
    if ts & RELATION_WORDS:
        tags.append("subject-object confusion")

    candidates = row_b.get("candidates") or []
    cand_recall = row_b.get("candidate_recall@5")
    if cand_recall is False or (candidates and max(bbox_iou_xyxy(c.get("bbox_xyxy"), row_b.get("gt_bbox_xyxy")) for c in candidates) < 0.5):
        tags.append("proposal miss")
    elif case_type == "hurt":
        tags.append("reranker misselection")
    elif case_type == "helped" and len(candidates) > 1:
        tags.append("same-class disambiguation")

    if not tags:
        tags.append("same-class disambiguation" if case_type == "helped" else "reranker misselection")
    return tags


def draw_box(draw: ImageDraw.ImageDraw, box, color, width=4, label: str = "") -> None:
    if not box:
        return
    xy = [float(x) for x in box]
    draw.rectangle(xy, outline=color, width=width)
    if label:
        x1, y1 = xy[0], max(0, xy[1] - 16)
        draw.rectangle([x1, y1, x1 + 8 * len(label) + 6, y1 + 15], fill=color)
        draw.text((x1 + 3, y1 + 2), label, fill=(0, 0, 0))


def wrap_text(text: str, max_chars: int = 120) -> List[str]:
    words = str(text).split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines or [""]


def candidate_table(candidates: List[Dict[str, Any]], gt_box, max_rows: int = 5) -> List[str]:
    lines = []
    for i, c in enumerate((candidates or [])[:max_rows]):
        lines.append(
            f"#{i} src={c.get('query', c.get('label', ''))} "
            f"det={safe_float(c.get('score')):.3f}/{safe_float(c.get('detector_score_norm')):.2f} "
            f"clip={safe_float(c.get('clip_score')):.2f}/{safe_float(c.get('clip_score_norm')):.2f} "
            f"sp={safe_float(c.get('spatial_score')):.2f} final={safe_float(c.get('final_score')):.2f} "
            f"iouGT={bbox_iou_xyxy(c.get('bbox_xyxy'), gt_box):.2f}"
        )
    return lines


def render_case(row_a: Dict[str, Any], row_b: Dict[str, Any], case_type: str, tags: List[str], out_path: Path) -> None:
    image_path = row_b.get("image_path") or row_a.get("image_path")
    img = Image.open(image_path).convert("RGB")
    canvas_h = img.height + 190
    canvas = Image.new("RGB", (img.width, canvas_h), "white")
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Draw candidates first, then key boxes on top.
    for i, c in enumerate((row_b.get("candidates") or [])[:5]):
        draw_box(draw, c.get("bbox_xyxy"), "yellow", 2, f"c{i}")
    draw_box(draw, row_b.get("gt_bbox_xyxy"), "lime", 5, "GT")
    draw_box(draw, row_a.get("pred_bbox_xyxy"), "red", 4, "BASE")
    draw_box(draw, row_b.get("pred_bbox_xyxy"), "cyan", 4, "ADAPT")

    y = img.height + 6
    header = (
        f"{case_type.upper()} | base IoU={safe_float(row_a.get('iou')):.3f} "
        f"adapt IoU={safe_float(row_b.get('iou')):.3f} | {route_branch(row_b)}"
    )
    draw.text((6, y), header, fill=(0, 0, 0)); y += 18
    for line in wrap_text("expr: " + str(row_b.get("expression", "")), max_chars=max(60, img.width // 7))[:2]:
        draw.text((6, y), line, fill=(0, 0, 0)); y += 16
    draw.text((6, y), "tags: " + ", ".join(tags), fill=(0, 0, 0)); y += 16
    draw.text((6, y), "GT=green BASE=red ADAPT=cyan candidates=yellow", fill=(0, 0, 0)); y += 16
    for line in candidate_table(row_b.get("candidates") or [], row_b.get("gt_bbox_xyxy"), max_rows=5)[:5]:
        draw.text((6, y), line[: max(80, img.width // 7)], fill=(0, 0, 0)); y += 15
    canvas.save(out_path)


def build_record(row_a: Dict[str, Any], row_b: Dict[str, Any], case_type: str, tags: List[str], image_file: str) -> Dict[str, Any]:
    candidates = row_b.get("candidates") or []
    best_candidate_iou = max([bbox_iou_xyxy(c.get("bbox_xyxy"), row_b.get("gt_bbox_xyxy")) for c in candidates] or [0.0])
    rec = {
        "id": row_b.get("id"),
        "case_type": case_type,
        "image_file": image_file,
        "image_path": row_b.get("image_path") or row_a.get("image_path"),
        "expression": row_b.get("expression") or row_a.get("expression"),
        "tags": tags,
        "route_branch": route_branch(row_b),
        "gt_bbox_xyxy": row_b.get("gt_bbox_xyxy"),
        "baseline": {
            "method": row_a.get("method"),
            "bbox": row_a.get("pred_bbox_xyxy"),
            "iou": row_a.get("iou"),
            "correct@0.5": row_a.get("correct@0.5"),
        },
        "adaptive": {
            "method": row_b.get("method"),
            "bbox": row_b.get("pred_bbox_xyxy"),
            "iou": row_b.get("iou"),
            "correct@0.5": row_b.get("correct@0.5"),
            "weights": row_b.get("weights"),
            "candidate_recall@5": row_b.get("candidate_recall@5"),
            "best_candidate_iou": best_candidate_iou,
            "extracted_head_noun": row_b.get("extracted_head_noun"),
        },
        **candidate_source_breakdown(candidates, row_b.get("candidate_queries") or []),
        "candidates": candidates,
    }
    return rec


def sample_cases(ids: List[str], n: int, seed: int) -> List[str]:
    ids = sorted(ids)
    rng = random.Random(seed)
    if len(ids) <= n:
        return ids
    return rng.sample(ids, n)


def write_markdown(path: Path, records: List[Dict[str, Any]], title: str) -> None:
    counts = Counter(tag for r in records for tag in r["tags"])
    by_type = Counter(r["case_type"] for r in records)
    lines = [f"# {title}", "", "## Summary", ""]
    lines.append("Case counts: " + ", ".join(f"{k}={v}" for k, v in sorted(by_type.items())))
    lines.append("")
    lines.append("Tag counts: " + ", ".join(f"{k}={v}" for k, v in counts.most_common()))
    lines.append("")
    lines.append("## Cases")
    lines.append("")
    for r in records:
        lines.append(f"### {r['case_type'].upper()} `{r['id']}`")
        lines.append("")
        lines.append(f"![{r['id']}]({Path(r['image_file']).name})")
        lines.append("")
        lines.append(f"- expression: `{r['expression']}`")
        lines.append(f"- tags: {', '.join(r['tags'])}")
        lines.append(f"- route: `{r['route_branch']}`")
        lines.append(f"- baseline IoU: `{safe_float(r['baseline']['iou']):.3f}` box `{short_box(r['baseline']['bbox'])}`")
        lines.append(f"- adaptive IoU: `{safe_float(r['adaptive']['iou']):.3f}` box `{short_box(r['adaptive']['bbox'])}`")
        lines.append(f"- head noun: `{r['adaptive'].get('extracted_head_noun')}`")
        lines.append(f"- candidate queries: `{r.get('candidate_queries')}`")
        lines.append(f"- candidate count by query: `{r.get('candidate_count_by_query')}`")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample and visualize helped/hurt cases for paired baseline vs adaptive predictions.")
    ap.add_argument("--pred_a", required=True, help="Baseline prediction JSONL, e.g. baseline_full_expr_predictions.jsonl")
    ap.add_argument("--pred_b", required=True, help="Adaptive/rerank prediction JSONL, e.g. union_adaptive_rerank_predictions.jsonl")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--num_helped", type=int, default=30)
    ap.add_argument("--num_hurt", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--title", default="Helped/Hurt case review")
    args = ap.parse_args()

    rows_a = {r["id"]: r for r in read_jsonl(args.pred_a)}
    rows_b = {r["id"]: r for r in read_jsonl(args.pred_b)}
    common_ids = sorted(set(rows_a) & set(rows_b))
    if not common_ids:
        raise RuntimeError("No common ids between pred_a and pred_b.")

    helped_ids, hurt_ids = [], []
    for sid in common_ids:
        a_ok = bool(rows_a[sid].get("correct@0.5"))
        b_ok = bool(rows_b[sid].get("correct@0.5"))
        if not a_ok and b_ok:
            helped_ids.append(sid)
        elif a_ok and not b_ok:
            hurt_ids.append(sid)

    selected = [("helped", sid) for sid in sample_cases(helped_ids, args.num_helped, args.seed)]
    selected += [("hurt", sid) for sid in sample_cases(hurt_ids, args.num_hurt, args.seed + 1)]

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    records = []
    for idx, (case_type, sid) in enumerate(selected):
        row_a, row_b = rows_a[sid], rows_b[sid]
        tags = classify_case(row_a, row_b, case_type)
        img_name = f"{idx:03d}_{case_type}_base{safe_float(row_a.get('iou')):.2f}_adapt{safe_float(row_b.get('iou')):.2f}_{sid}.jpg".replace("/", "_")
        render_case(row_a, row_b, case_type, tags, out_dir / img_name)
        records.append(build_record(row_a, row_b, case_type, tags, img_name))

    write_jsonl(out_dir / "cases.jsonl", records)
    summary = {
        "pred_a": args.pred_a,
        "pred_b": args.pred_b,
        "n_common": len(common_ids),
        "helped_total": len(helped_ids),
        "hurt_total": len(hurt_ids),
        "sampled_helped": sum(1 for r in records if r["case_type"] == "helped"),
        "sampled_hurt": sum(1 for r in records if r["case_type"] == "hurt"),
        "tag_counts": dict(Counter(tag for r in records for tag in r["tags"])),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(out_dir / "index.md", records, args.title)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote review pack to {out_dir}")


if __name__ == "__main__":
    main()
