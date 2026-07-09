import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.utils import ensure_dir, read_jsonl


def draw_box(draw, box, color, width=4):
    if not box:
        return
    draw.rectangle([float(x) for x in box], outline=color, width=width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="data/outputs/rerank_predictions.jsonl")
    ap.add_argument("--output_dir", default="data/outputs/vis")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    rows = read_jsonl(args.predictions)
    correct = [r for r in rows if r.get("correct@0.5")]
    wrong = [r for r in rows if not r.get("correct@0.5")]
    chosen = random.sample(correct, min(len(correct), args.num // 2)) + random.sample(wrong, min(len(wrong), args.num - args.num // 2))
    ensure_dir(args.output_dir)
    for i, r in enumerate(chosen):
        img = Image.open(r["image_path"]).convert("RGB")
        draw = ImageDraw.Draw(img)
        draw_box(draw, r.get("gt_bbox_xyxy"), "lime", 4)
        draw_box(draw, r.get("pred_bbox_xyxy"), "red", 4)
        caption = f"GT green | Pred red | IoU={r.get('iou',0):.3f} | {r.get('method','')} | {r.get('expression','')[:80]}"
        draw.rectangle([0, 0, img.width, 24], fill=(0, 0, 0))
        draw.text((4, 4), caption, fill=(255, 255, 255))
        status = "ok" if r.get("correct@0.5") else "err"
        name = f"{i:03d}_{status}_iou{r.get('iou',0):.2f}_{r.get('method','method')}.jpg".replace("/", "_")
        img.save(Path(args.output_dir) / name)
    print(f"Saved {len(chosen)} visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()