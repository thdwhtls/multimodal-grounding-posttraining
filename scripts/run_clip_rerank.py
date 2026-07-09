import argparse
import json
from itertools import product
from pathlib import Path

from tqdm import tqdm

from src.grounding import GroundingDINODetector
from src.head_noun import build_candidate_queries, extract_head_noun
from src.metrics import bbox_iou_xyxy, candidate_recall, summarize_predictions
from src.rerank import ABLATION_WEIGHTS, CropTextScorer, adaptive_weights, rerank_candidates, rerank_margin

from src.spatial import has_color_word, has_size_word, has_spatial_word
from src.utils import load_config, load_image, read_jsonl, set_seed, write_jsonl


def get_candidates(det, image, expression, source, top_k):
    """Generate detector candidate boxes for one of three proposal sources.

    head_noun: original Method B/C behaviour, query = bare head noun only.
    full_expr: query = full referring expression (same query baseline uses,
               kept here so it can be CLIP/spatial-reranked for comparison).
    union:     merges full expression + head noun + color-head phrase queries
               into one deduped candidate pool (src.grounding.predict_multi),
               giving the reranker a richer set than any single query alone.
    """
    if source == "full_expr":
        return det.predict(image, expression, top_k), [expression]
    if source == "head_noun":
        head = extract_head_noun(expression)
        return det.predict(image, head, top_k), [head]
    if source == "union":
        queries = build_candidate_queries(expression, "union")
        return det.predict_multi(image, queries, top_k), queries
    raise ValueError(f"Unknown candidate_source: {source}")


def method_name_for(candidate_source: str, rerank_mode: str, weights) -> str:
    """Backward-compatible method naming.

    Default source=head_noun, mode=combined, w_spatial=0.0 reproduces the
    original "head_noun_clip_rerank" name exactly; spatial weight > 0 (or an
    explicit ablation preset) is reflected in the suffix so eval/breakdown
    tables can tell methods apart.
    """
    if rerank_mode != "combined":
        return f"{candidate_source}_{rerank_mode}"
    suffix = "clip_spatial_rerank" if weights[2] > 0 else "clip_rerank"
    return f"{candidate_source}_{suffix}"


def run_once(samples, det, scorer, top_k, weights, candidate_source, method_name):
    """weights may be a fixed (w_detector, w_clip, w_spatial) tuple applied to
    every sample, or a callable(expression) -> tuple for per-sample adaptive
    weighting (see rerank_mode='adaptive').
    """
    out = []
    for s in tqdm(samples, desc=f"rerank[{method_name}]"):
        image = load_image(s["image_path"])
        cands, queries = get_candidates(det, image, s["expression"], candidate_source, top_k)
        head = extract_head_noun(s["expression"])
        clip_scores = scorer.score(image, [c["bbox_xyxy"] for c in cands], s["expression"]) if cands else []
        w = weights(s["expression"]) if callable(weights) else weights
        ranked = rerank_candidates(cands, clip_scores, s["expression"], s["width"], s["height"], *w)
        pred = ranked[0]["bbox_xyxy"] if ranked else None
        iou = bbox_iou_xyxy(pred, s["gt_bbox_xyxy"])
        out.append(
            {
                **s,
                "extracted_head_noun": head,
                "candidate_source": candidate_source,
                "candidate_queries": queries,
                "pred_bbox_xyxy": pred,
                "iou": iou,
                "correct@0.5": iou >= 0.5,
                "method": method_name,
                "candidates": ranked,
                "candidate_recall@5": candidate_recall(cands, s["gt_bbox_xyxy"]),
                "multiple_candidates_count": len(cands),
                "has_spatial_word": has_spatial_word(s["expression"]),
                "has_color_word": has_color_word(s["expression"]),
                "has_size_word": has_size_word(s["expression"]),
                "weights": {"w_detector": w[0], "w_clip": w[1], "w_spatial": w[2]},
            }
        )
    return out



def run_gated(samples, det, scorer, top_k, weights, candidate_source, threshold):
    """Gated fallback: only accept the rerank top-1 when it's confidently ahead
    of the runner-up (final_score margin >= threshold); otherwise fall back to
    the detector's own top-1 pick within the same candidate pool (i.e. the
    pre-rerank baseline). This bounds how much rerank can hurt easy cases
    while still letting it fix ambiguous ones.
    """
    out = []
    for s in tqdm(samples, desc=f"gated-rerank source={candidate_source} thr={threshold}"):
        image = load_image(s["image_path"])
        cands, queries = get_candidates(det, image, s["expression"], candidate_source, top_k)
        head = extract_head_noun(s["expression"])
        clip_scores = scorer.score(image, [c["bbox_xyxy"] for c in cands], s["expression"]) if cands else []
        ranked = rerank_candidates(cands, clip_scores, s["expression"], s["width"], s["height"], *weights)
        baseline_pred = cands[0]["bbox_xyxy"] if cands else None
        baseline_iou = bbox_iou_xyxy(baseline_pred, s["gt_bbox_xyxy"])
        rerank_pred = ranked[0]["bbox_xyxy"] if ranked else None
        rerank_iou = bbox_iou_xyxy(rerank_pred, s["gt_bbox_xyxy"])
        margin = rerank_margin(ranked)
        use_rerank = margin >= threshold
        pred = rerank_pred if use_rerank else baseline_pred
        iou = rerank_iou if use_rerank else baseline_iou
        out.append(
            {
                **s,
                "extracted_head_noun": head,
                "candidate_source": candidate_source,
                "candidate_queries": queries,
                "pred_bbox_xyxy": pred,
                "iou": iou,
                "correct@0.5": iou >= 0.5,
                "method": f"{candidate_source}_clip_spatial_gated",
                "candidates": ranked,
                "candidate_recall@5": candidate_recall(cands, s["gt_bbox_xyxy"]),
                "multiple_candidates_count": len(cands),
                "has_spatial_word": has_spatial_word(s["expression"]),
                "has_color_word": has_color_word(s["expression"]),
                "has_size_word": has_size_word(s["expression"]),
                "gate_margin": margin,
                "gate_used_rerank": use_rerank,
                "baseline_top1_iou": baseline_iou,
                "rerank_top1_iou": rerank_iou,
                "weights": {"w_detector": weights[0], "w_clip": weights[1], "w_spatial": weights[2]},
            }
        )
    return out


def summarize_gating(rows):
    used = [r for r in rows if r.get("gate_used_rerank")]
    fallback = [r for r in rows if not r.get("gate_used_rerank")]
    helped = sum(1 for r in used if r["rerank_top1_iou"] >= 0.5 and r["baseline_top1_iou"] < 0.5)
    hurt = sum(1 for r in used if r["rerank_top1_iou"] < 0.5 and r["baseline_top1_iou"] >= 0.5)
    unchanged = len(used) - helped - hurt
    return {
        "n": len(rows),
        "used_rerank": len(used),
        "fallback_to_baseline": len(fallback),
        "helped": helped,
        "hurt": hurt,
        "unchanged_when_used": unchanged,
        "net_gain": helped - hurt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default="data/outputs/rerank_predictions.jsonl")
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--clip_model_name", default=None, help="Override configs/default.yaml models.clip_model_name, e.g. laion/CLIP-ViT-H-14-laion2B-s32B-b79K.")
    ap.add_argument("--clip_backend", default=None, choices=["clip", "siglip"], help="Override configs/default.yaml models.clip_backend.")
    ap.add_argument("--candidate_source", choices=["head_noun", "full_expr", "union"], default="head_noun", help="Proposal query source: bare head noun, full expression, or union of both plus a color-head phrase.")

    ap.add_argument("--rerank_mode", choices=["combined", "detector_only", "clip_only", "spatial_only", "adaptive", "all"], default="combined", help="'adaptive' switches per-sample to spatial_only when the expression has a spatial word, else falls back to the combined weights (see src.rerank.adaptive_weights). 'all' runs every preset (including adaptive) plus combined on the same candidate pool and writes them all to --output for side-by-side comparison.")

    ap.add_argument("--gated", action="store_true", help="Only accept rerank pick when confidently ahead of runner-up; else fall back to detector top-1.")
    ap.add_argument("--gate_margin_threshold", type=float, default=None)
    ap.add_argument("--grid_search", action="store_true")
    ap.add_argument("--w_detector", type=float, default=None)
    ap.add_argument("--w_clip", type=float, default=None)
    ap.add_argument("--w_spatial", type=float, default=None)
    ap.add_argument("--w_detector_list", nargs="*", type=float, default=None)
    ap.add_argument("--w_clip_list", nargs="*", type=float, default=None)
    ap.add_argument("--w_spatial_list", nargs="*", type=float, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    gd, md, rr = cfg["grounding"], cfg["models"], cfg["rerank"]
    samples = read_jsonl(args.input or cfg["paths"]["subset_jsonl"])
    det = GroundingDINODetector(md["grounding_model_name"], md.get("device", "auto"), gd.get("box_threshold", 0.25), gd.get("text_threshold", 0.25))
    clip_model_name = args.clip_model_name or md["clip_model_name"]
    clip_backend = args.clip_backend or md.get("clip_backend", "clip")
    scorer = CropTextScorer(clip_model_name, clip_backend, md.get("device", "auto"))

    top_k = args.top_k or gd.get("top_k", 5)
    combined_weights = (
        args.w_detector if args.w_detector is not None else rr["w_detector"],
        args.w_clip if args.w_clip is not None else rr["w_clip"],
        args.w_spatial if args.w_spatial is not None else rr["w_spatial"],
    )

    if args.grid_search:
        gs = rr.get("grid_search", {})
        grid = product(args.w_detector_list or gs["w_detector_list"], args.w_clip_list or gs["w_clip_list"], args.w_spatial_list or gs["w_spatial_list"])
        best, best_rows = None, None
        for weights in grid:
            name = method_name_for(args.candidate_source, "combined", weights)
            rows = run_once(samples, det, scorer, top_k, tuple(weights), args.candidate_source, name)
            metric = summarize_predictions(rows)["acc@0.5"]
            print(weights, summarize_predictions(rows))
            if best is None or metric > best[0]:
                best = (metric, weights)
                best_rows = rows
        print(f"Best weights={best[1]} acc@0.5={best[0]:.4f}")
        write_jsonl(args.output, best_rows)
    elif args.gated:
        threshold = args.gate_margin_threshold if args.gate_margin_threshold is not None else rr.get("gate_margin_threshold", 0.05)
        rows = run_gated(samples, det, scorer, top_k, combined_weights, args.candidate_source, threshold)
        write_jsonl(args.output, rows)
        summary = summarize_gating(rows)
        print("Gated fallback summary:")
        print(json.dumps(summary, indent=2))
        summary_path = str(Path(args.output).with_name(Path(args.output).stem + "_gated_summary.json"))
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Wrote gating summary to {summary_path}")
    elif args.rerank_mode == "all":
        modes = {
            "detector_only": ABLATION_WEIGHTS["detector_only"],
            "clip_only": ABLATION_WEIGHTS["clip_only"],
            "spatial_only": ABLATION_WEIGHTS["spatial_only"],
            "combined": combined_weights,
            "adaptive": lambda expr: adaptive_weights(expr, combined_weights),
        }
        all_rows = []
        for mode_name, weights in modes.items():
            name = f"{args.candidate_source}_adaptive_rerank" if mode_name == "adaptive" else method_name_for(args.candidate_source, mode_name if mode_name != "combined" else "combined", weights)
            all_rows.extend(run_once(samples, det, scorer, top_k, weights, args.candidate_source, name))
        write_jsonl(args.output, all_rows)
    elif args.rerank_mode == "adaptive":
        weights = lambda expr: adaptive_weights(expr, combined_weights)
        name = f"{args.candidate_source}_adaptive_rerank"
        write_jsonl(args.output, run_once(samples, det, scorer, top_k, weights, args.candidate_source, name))
    else:
        weights = combined_weights if args.rerank_mode == "combined" else ABLATION_WEIGHTS[args.rerank_mode]
        name = method_name_for(args.candidate_source, args.rerank_mode, weights)
        write_jsonl(args.output, run_once(samples, det, scorer, top_k, weights, args.candidate_source, name))

    print(f"Wrote rerank predictions to {args.output}")


if __name__ == "__main__":
    main()
