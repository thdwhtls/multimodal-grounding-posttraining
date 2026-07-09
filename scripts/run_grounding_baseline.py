import argparse

from tqdm import tqdm

from src.grounding import GroundingDINODetector
from src.metrics import bbox_iou_xyxy, candidate_recall
from src.spatial import has_color_word, has_size_word, has_spatial_word
from src.utils import load_config, load_image, read_jsonl, set_seed, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default="data/outputs/baseline_full_expr_predictions.jsonl")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--top_k", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config); set_seed(cfg.get("seed", 42))
    inp = args.input or cfg["paths"]["subset_jsonl"]
    gd = cfg["grounding"]; md = cfg["models"]
    det = GroundingDINODetector(args.model_name or md["grounding_model_name"], md.get("device", "auto"), gd.get("box_threshold", 0.25), gd.get("text_threshold", 0.25))
    rows = []
    for s in tqdm(read_jsonl(inp), desc="baseline-full-expr"):
        image = load_image(s["image_path"])
        cands = det.predict(image, s["expression"], args.top_k or gd.get("top_k", 5))
        pred = cands[0]["bbox_xyxy"] if cands else None
        iou = bbox_iou_xyxy(pred, s["gt_bbox_xyxy"])
        rows.append({**s, "pred_bbox_xyxy": pred, "iou": iou, "correct@0.5": iou >= 0.5, "method": "baseline_full_expr", "candidates": cands, "candidate_recall@5": candidate_recall(cands, s["gt_bbox_xyxy"]), "multiple_candidates_count": len(cands), "has_spatial_word": has_spatial_word(s["expression"]), "has_color_word": has_color_word(s["expression"]), "has_size_word": has_size_word(s["expression"])})
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()