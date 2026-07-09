import argparse
import json
import os
import random
import textwrap
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.utils import ensure_dir, read_jsonl


SEED = 42


def load_font(size: int):
    for name in ["DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttf"]:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_comparison(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_results_figure(comparison: dict, output_path: Path):
    splits = ["val", "testA", "testB"]
    labels = ["Val", "TestA", "TestB"]
    adaptive = []
    feature_fusion = []
    deltas = []
    for split in splits:
        split_data = comparison["splits"][split]
        adaptive_value = split_data["methods"]["union_mlp_feature_fusion"]["overall"]["adaptive"]["acc@0.5"] * 100.0
        method_value = split_data["methods"]["union_mlp_feature_fusion"]["overall"]["method"]["acc@0.5"] * 100.0
        adaptive.append(adaptive_value)
        feature_fusion.append(method_value)
        deltas.append(method_value - adaptive_value)

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=180)
    x = range(len(labels))
    width = 0.34
    color_adaptive = "#d95f5f"
    color_mlp = "#2f7ed8"
    bars_a = ax.bar([i - width / 2 for i in x], adaptive, width, label="Adaptive reranker", color=color_adaptive)
    bars_b = ax.bar([i + width / 2 for i in x], feature_fusion, width, label="MLP feature fusion", color=color_mlp)

    ax.set_ylim(0, max(feature_fusion) + 12)
    ax.set_ylabel("Acc@0.5")
    ax.set_xticks(list(x), labels)
    ax.set_title("Held-out RefCOCO Candidate Ranking Results", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    for bar in list(bars_a) + list(bars_b):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.6, f"{height:.1f}", ha="center", va="bottom", fontsize=10)

    for i, delta in enumerate(deltas):
        y = max(adaptive[i], feature_fusion[i]) + 3.6
        ax.annotate(
            f"+{delta:.1f}pp",
            xy=(i, y - 1.0),
            xytext=(i, y),
            ha="center",
            va="bottom",
            fontsize=10,
            color="#0b6b3a",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "lw": 1.0, "color": "#0b6b3a"},
        )

    fig.text(
        0.5,
        0.01,
        "Same frozen candidate pool for both methods; improvements come from candidate ranking, not proposal generation.",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def same_category_multi_object(row: dict) -> bool:
    labels = [str(c.get("label") or "").strip().lower() for c in row.get("candidates") or []]
    labels = [x for x in labels if x]
    return any(labels.count(label) > 1 for label in set(labels))


def load_aligned_pairs(adaptive_path: str, mlp_path: str, split_name: str):
    adaptive_rows = {r["id"]: r for r in read_jsonl(adaptive_path)}
    mlp_rows = {r["id"]: r for r in read_jsonl(mlp_path)}
    pairs = []
    for sid in sorted(set(adaptive_rows) & set(mlp_rows)):
        a = adaptive_rows[sid]
        m = mlp_rows[sid]
        if float(a.get("iou", 0.0)) < 0.5 and float(m.get("iou", 0.0)) >= 0.5:
            pairs.append(
                {
                    "id": sid,
                    "split": split_name,
                    "image_id": a.get("image_id"),
                    "image_path": a.get("image_path"),
                    "expression": a.get("expression", ""),
                    "gt_bbox_xyxy": a.get("gt_bbox_xyxy"),
                    "adaptive_bbox_xyxy": a.get("pred_bbox_xyxy"),
                    "adaptive_iou": float(a.get("iou", 0.0)),
                    "mlp_bbox_xyxy": m.get("pred_bbox_xyxy"),
                    "mlp_iou": float(m.get("iou", 0.0)),
                    "has_spatial_word": bool(a.get("has_spatial_word")),
                    "has_color_word": bool(a.get("has_color_word")),
                    "same_category_multi_object": same_category_multi_object(a),
                }
            )
    return pairs


def choose_examples(pairs: list[dict], k: int = 4):
    def score(item: dict):
        return (
            (3 if item["has_spatial_word"] else 0)
            + (2 if item["same_category_multi_object"] else 0)
            + (1 if item["has_color_word"] else 0)
            + (item["mlp_iou"] - item["adaptive_iou"])
        )

    preferred = sorted(pairs, key=score, reverse=True)
    chosen = []
    used_images = set()
    used_splits = set()

    for split_name in ["testA", "testB"]:
        for item in preferred:
            if item["split"] != split_name or item["image_id"] in used_images:
                continue
            chosen.append(item)
            used_images.add(item["image_id"])
            used_splits.add(split_name)
            break

    for item in preferred:
        if len(chosen) >= k:
            break
        if item["image_id"] in used_images:
            continue
        chosen.append(item)
        used_images.add(item["image_id"])

    return chosen[:k]


@lru_cache(maxsize=2048)
def resolve_image_path(image_path: str | None, image_id: str | int | None):
    candidates = []
    if image_path:
        candidates.append(Path(image_path))
        candidates.append(Path.cwd() / image_path)
    if image_id is not None:
        for root in [Path("data"), Path("data/processed"), Path("data/processed/images")]:
            candidates.append(root / f"{image_id}.jpg")
            candidates.append(root / f"{image_id}.png")

    for path in candidates:
        if path.exists():
            return path

    if image_path:
        stem = Path(image_path).stem
        for root in [Path("data"), Path("data/processed"), Path("data/processed/images")]:
            for ext in ("jpg", "png", "jpeg"):
                match = list(root.rglob(f"{stem}.{ext}"))
                if match:
                    return match[0]

    if image_id is not None:
        stem = str(image_id)
        for root in [Path("data"), Path("data/processed"), Path("data/processed/images")]:
            for ext in ("jpg", "png", "jpeg"):
                match = list(root.rglob(f"{stem}.{ext}"))
                if match:
                    return match[0]
    return None


def draw_box(draw: ImageDraw.ImageDraw, box, color, width=4):
    if not box:
        return
    draw.rectangle([float(v) for v in box], outline=color, width=width)


def render_example_panel(item: dict, panel_size=(760, 620)):
    image_path = resolve_image_path(item.get("image_path"), item.get("image_id"))
    if image_path is None:
        return None
    image = Image.open(image_path).convert("RGB")
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    draw_box(draw, item.get("gt_bbox_xyxy"), "#22c55e", 5)
    draw_box(draw, item.get("adaptive_bbox_xyxy"), "#ef4444", 4)
    draw_box(draw, item.get("mlp_bbox_xyxy"), "#2563eb", 4)

    canvas = Image.new("RGB", panel_size, (247, 248, 250))
    image_area_h = panel_size[1] - 140
    contained = ImageOps.contain(overlay, (panel_size[0] - 20, image_area_h - 20))
    x = (panel_size[0] - contained.width) // 2
    y = 10 + (image_area_h - contained.height) // 2
    canvas.paste(contained, (x, y))

    draw = ImageDraw.Draw(canvas)
    title_font = load_font(24)
    body_font = load_font(18)
    small_font = load_font(16)
    footer_y = image_area_h + 8

    tags = []
    if item.get("has_spatial_word"):
        tags.append("spatial")
    if item.get("same_category_multi_object"):
        tags.append("multi-object")
    if item.get("has_color_word"):
        tags.append("color")
    tag_text = f"{item['split']} | " + (", ".join(tags) if tags else "helped example")
    draw.text((12, footer_y), tag_text, fill=(20, 20, 20), font=title_font)

    expr = textwrap.fill(item.get("expression", ""), width=42)
    draw.text((12, footer_y + 32), expr, fill=(25, 25, 25), font=body_font)
    metric = f"Adaptive IoU: {item['adaptive_iou']:.3f}   MLP IoU: {item['mlp_iou']:.3f}"
    draw.text((12, footer_y + 90), metric, fill=(25, 25, 25), font=body_font)
    legend = "GT = green   Adaptive = red   MLP = blue"
    draw.text((12, footer_y + 115), legend, fill=(70, 70, 70), font=small_font)
    return canvas


def build_examples_figure(examples: list[dict], output_path: Path):
    rendered = [panel for item in examples if (panel := render_example_panel(item)) is not None]
    if not rendered:
        raise RuntimeError("No example panels could be rendered from the provided prediction files.")

    while len(rendered) < 4:
        rendered.append(rendered[-1].copy())

    panel_w, panel_h = rendered[0].size
    gap = 16
    canvas = Image.new("RGB", (panel_w * 2 + gap * 3, panel_h * 2 + gap * 3), (255, 255, 255))
    positions = [
        (gap, gap),
        (panel_w + gap * 2, gap),
        (gap, panel_h + gap * 2),
        (panel_w + gap * 2, panel_h + gap * 2),
    ]
    for panel, pos in zip(rendered[:4], positions):
        canvas.paste(panel, pos)
    canvas.save(output_path, optimize=True, compress_level=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", required=True)
    ap.add_argument("--adaptive_testA", required=True)
    ap.add_argument("--mlp_testA", required=True)
    ap.add_argument("--adaptive_testB", required=True)
    ap.add_argument("--mlp_testB", required=True)
    ap.add_argument("--output_dir", default="assets/readme")
    args = ap.parse_args()

    random.seed(SEED)
    ensure_dir(args.output_dir)
    output_dir = Path(args.output_dir)

    comparison = load_comparison(args.comparison)
    build_results_figure(comparison, output_dir / "results.png")

    pairs = []
    pairs.extend(load_aligned_pairs(args.adaptive_testA, args.mlp_testA, "testA"))
    pairs.extend(load_aligned_pairs(args.adaptive_testB, args.mlp_testB, "testB"))
    examples = choose_examples(pairs, k=4)
    build_examples_figure(examples, output_dir / "examples.png")

    print(f"Wrote {output_dir / 'results.png'}")
    print(f"Wrote {output_dir / 'examples.png'}")


if __name__ == "__main__":
    main()
