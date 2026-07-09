import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.utils import ensure_dir, read_jsonl
from src.vlm_grounding import denormalize_box_from_1000


SPLITS = ["val", "testA", "testB"]
COLOR_GT = "#22c55e"
COLOR_BEFORE = "#ef4444"
COLOR_AFTER = "#2563eb"
COLOR_RS = "#7c3aed"
COLOR_CANDIDATE = "#9ca3af"


def load_font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Helvetica Bold.ttf"] if bold else ["DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def read_by_source(path: Path):
    return {row["source_id"]: row for row in read_jsonl(path)}


def original_image_path(row: dict) -> Path | None:
    candidates = []
    if row.get("image_id") is not None:
        candidates.append(Path("data/processed/images") / f"{row['image_id']}.jpg")
        candidates.append(Path("data/processed/images") / f"{row['image_id']}.png")
    if row.get("image_path"):
        candidates.append(Path(row["image_path"]))
    for path in candidates:
        if path.exists():
            return path
    return None


def box1000_to_pixel(row: dict, box):
    meta = row.get("metadata", {})
    return denormalize_box_from_1000(box, float(meta["width"]), float(meta["height"]))


def visible_box(box, min_side: float = 24.0, min_area: float = 900.0):
    if not box:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return width >= min_side and height >= min_side and width * height >= min_area


def draw_box(draw: ImageDraw.ImageDraw, box, color: str, width: int = 5, label: str | None = None, font=None):
    if not box:
        return
    coords = [float(v) for v in box]
    draw.rectangle(coords, outline=color, width=width)
    if label:
        x1, y1 = int(coords[0]), int(coords[1])
        font = font or load_font(16, bold=True)
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        y = max(0, y1 - th - 8)
        draw.rectangle([x1, y, x1 + tw + 10, y + th + 8], fill=color)
        draw.text((x1 + 5, y + 4), label, fill="white", font=font)


def choose_box_examples(base: dict, sft: dict, rs: dict, k: int):
    items = []
    for sid, b in base.items():
        s = sft.get(sid)
        r = rs.get(sid)
        if not s or not r or b.get("task_type") != "box_prediction":
            continue
        if float(b.get("acc@0.5", 0)) >= 0.5:
            continue
        if float(b.get("mean_iou", 0)) >= 0.3:
            continue
        if max(float(s.get("acc@0.5", 0)), float(r.get("acc@0.5", 0))) < 0.5:
            continue
        if original_image_path(b) is None:
            continue
        improvement = max(float(s.get("mean_iou", 0)), float(r.get("mean_iou", 0))) - float(b.get("mean_iou", 0))
        items.append((improvement, sid, b, s, r))
    items.sort(reverse=True, key=lambda x: x[0])

    chosen = []
    used_images = set()
    for _, sid, b, s, r in items:
        if b.get("image_id") in used_images:
            continue
        chosen.append((sid, b, s, r))
        used_images.add(b.get("image_id"))
        if len(chosen) >= k:
            break
    return chosen


def choose_candidate_examples(sft: dict, rs: dict, k: int):
    items = []
    for sid, s in sft.items():
        r = rs.get(sid)
        if not r or s.get("task_type") != "candidate_selection":
            continue
        if float(s.get("selected_box_acc@0.5", 0)) >= 0.5:
            continue
        if float(r.get("selected_box_acc@0.5", 0)) < 0.5:
            continue
        if original_image_path(s) is None:
            continue
        if not visible_box(selected_candidate_box(s)):
            continue
        improvement = float(r.get("mean_iou", 0)) - float(s.get("mean_iou", 0))
        items.append((improvement, sid, s, r))
    items.sort(reverse=True, key=lambda x: x[0])

    chosen = []
    used_images = set()
    for _, sid, s, r in items:
        if s.get("image_id") in used_images:
            continue
        chosen.append((sid, s, r))
        used_images.add(s.get("image_id"))
        if len(chosen) >= k:
            break
    return chosen


def render_image_area(image: Image.Image, boxes: list[tuple], size=(760, 470)):
    canvas = Image.new("RGB", size, (247, 248, 250))
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    label_font = load_font(15, bold=True)
    for box, color, label, width in boxes:
        draw_box(draw, box, color, width=width, label=label, font=label_font)
    contained = ImageOps.contain(image, (size[0] - 20, size[1] - 20))
    x = (size[0] - contained.width) // 2
    y = (size[1] - contained.height) // 2
    canvas.paste(contained, (x, y))
    return canvas


def render_compare_area(
    image: Image.Image,
    before_boxes: list[tuple],
    after_boxes: list[tuple],
    before_title: str,
    after_title: str,
    size=(760, 470),
    before_note: str | None = None,
    after_note: str | None = None,
):
    gap = 12
    half_w = (size[0] - gap) // 2
    panel_h = size[1]
    before = render_image_area(image.copy(), before_boxes, size=(half_w, panel_h))
    after = render_image_area(image.copy(), after_boxes, size=(half_w, panel_h))
    canvas = Image.new("RGB", size, (247, 248, 250))
    canvas.paste(before, (0, 0))
    canvas.paste(after, (half_w + gap, 0))
    draw = ImageDraw.Draw(canvas)
    font = load_font(18, bold=True)
    for x, title in [(10, before_title), (half_w + gap + 10, after_title)]:
        bbox = draw.textbbox((x, 10), title, font=font)
        draw.rectangle([x - 4, 6, bbox[2] + 8, bbox[3] + 8], fill=(255, 255, 255))
        draw.text((x, 10), title, fill=(15, 15, 15), font=font)
    note_font = load_font(15, bold=True)
    for x, note in [(18, before_note), (half_w + gap + 18, after_note)]:
        if not note:
            continue
        bbox = draw.textbbox((x, panel_h - 42), note, font=note_font)
        draw.rectangle([x - 5, panel_h - 48, bbox[2] + 8, bbox[3] + 8], fill=(255, 255, 255))
        draw.text((x, panel_h - 42), note, fill=(220, 38, 38), font=note_font)
    return canvas


def render_box_panel(item, panel_size=(760, 650)):
    sid, base, sft, rs = item
    path = original_image_path(base)
    image = Image.open(path).convert("RGB")
    gt = box1000_to_pixel(base, base["metadata"]["gt_box_1000"])
    base_box = box1000_to_pixel(base, base.get("pred_box_1000"))
    sft_box = box1000_to_pixel(sft, sft.get("pred_box_1000"))
    rs_box = box1000_to_pixel(rs, rs.get("pred_box_1000"))
    sft_ok = float(sft.get("acc@0.5", 0)) >= 0.5
    after_row = sft if sft_ok else rs
    after_label = "SFT" if sft_ok else "RS-SFT"
    after_color = COLOR_AFTER if sft_ok else COLOR_RS
    after_box = sft_box if sft_ok else rs_box
    image_area = render_compare_area(
        image,
        [
            (gt, COLOR_GT, "GT", 5),
            (base_box, COLOR_BEFORE, f"Base {base.get('mean_iou', 0):.2f}", 4),
        ],
        [
            (gt, COLOR_GT, "GT", 5),
            (after_box, after_color, f"{after_label} {after_row.get('mean_iou', 0):.2f}", 4),
        ],
        "Before: Base",
        f"After: {after_label}",
        before_note=None if visible_box(base_box) else "Base box invalid or off-frame",
    )
    return compose_panel(
        image_area,
        panel_size,
        "Direct box prediction",
        base.get("expression", ""),
        f"Base IoU {base.get('mean_iou', 0):.3f} -> SFT {sft.get('mean_iou', 0):.3f} / RS {rs.get('mean_iou', 0):.3f}",
        "GT=green   Base=red   SFT=blue   RS-SFT=purple",
    )


def selected_candidate_box(row: dict):
    meta = row.get("metadata", {})
    idx = row.get("parsed_candidate_index")
    boxes = meta.get("candidate_boxes_1000") or []
    if idx is None or idx < 1 or idx > len(boxes):
        return None
    return box1000_to_pixel(row, boxes[idx - 1])


def render_candidate_panel(item, panel_size=(760, 650)):
    sid, sft, rs = item
    path = original_image_path(sft)
    image = Image.open(path).convert("RGB")
    meta = sft.get("metadata", {})
    gt = box1000_to_pixel(sft, meta["gt_box_1000"])
    candidate_boxes = [
        (box1000_to_pixel(sft, box), COLOR_CANDIDATE, str(i), 2)
        for i, box in enumerate(meta.get("candidate_boxes_1000") or [], start=1)
        if box
    ]
    sft_box = selected_candidate_box(sft)
    rs_box = selected_candidate_box(rs)
    image_area = render_compare_area(
        image,
        candidate_boxes
        + [
            (gt, COLOR_GT, "GT", 5),
            (sft_box, COLOR_BEFORE, f"SFT #{sft.get('parsed_candidate_index')}", 4),
        ],
        candidate_boxes
        + [
            (gt, COLOR_GT, "GT", 5),
            (rs_box, COLOR_AFTER, f"RS #{rs.get('parsed_candidate_index')}", 4),
        ],
        "Before: SFT",
        "After: RS-SFT",
    )
    return compose_panel(
        image_area,
        panel_size,
        "Candidate selection",
        sft.get("expression", ""),
        f"SFT IoU {sft.get('mean_iou', 0):.3f} -> RS-SFT {rs.get('mean_iou', 0):.3f}",
        "GT=green   all candidates=gray   SFT=red   RS-SFT=blue",
    )


def compose_panel(image_area: Image.Image, panel_size, title: str, expression: str, metric: str, legend: str):
    canvas = Image.new("RGB", panel_size, (255, 255, 255))
    canvas.paste(image_area, (0, 0))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(23, bold=True)
    body_font = load_font(18)
    small_font = load_font(15)
    y = image_area.height + 12
    draw.text((14, y), title, fill=(20, 20, 20), font=title_font)
    y += 32
    wrapped = textwrap.fill(expression, width=55)
    draw.text((14, y), wrapped, fill=(25, 25, 25), font=body_font)
    y += 46
    draw.text((14, y), metric, fill=(25, 25, 25), font=body_font)
    y += 26
    draw.text((14, y), legend, fill=(70, 70, 70), font=small_font)
    return canvas


def build_examples(args):
    examples = []
    for split in SPLITS:
        base = read_by_source(Path(args.base_dir) / split / f"base_{split}_predictions.jsonl")
        sft = read_by_source(Path(args.sft_dir) / split / f"sft_{split}_predictions.jsonl")
        rs = read_by_source(Path(args.rs_dir) / split / f"rs_augmented_sft_{split}_predictions.jsonl")
        examples.extend(("box", item) for item in choose_box_examples(base, sft, rs, k=2))
        examples.extend(("candidate", item) for item in choose_candidate_examples(sft, rs, k=2))
    box_examples = [item for kind, item in examples if kind == "box"][:2]
    candidate_examples = [item for kind, item in examples if kind == "candidate"][:2]
    selected = [("box", item) for item in box_examples] + [("candidate", item) for item in candidate_examples]
    if len(selected) < 4:
        raise RuntimeError(f"Only found {len(selected)} qualitative examples; expected 4.")
    return selected[:4]


def build_figure(examples, output_path: Path):
    panels = []
    for kind, item in examples:
        panels.append(render_box_panel(item) if kind == "box" else render_candidate_panel(item))
    panel_w, panel_h = panels[0].size
    gap = 18
    title_h = 70
    canvas = Image.new("RGB", (panel_w * 2 + gap * 3, panel_h * 2 + gap * 3 + title_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(34, bold=True)
    subtitle_font = load_font(18)
    title = "Qwen2.5-VL Grounding: Qualitative Method Effects"
    subtitle = "Real held-out examples. Frames show direct box correction and RS-SFT candidate-selection correction."
    draw.text(((canvas.width - draw.textlength(title, font=title_font)) / 2, 16), title, fill=(15, 15, 15), font=title_font)
    draw.text(((canvas.width - draw.textlength(subtitle, font=subtitle_font)) / 2, 54), subtitle, fill=(70, 70, 70), font=subtitle_font)
    positions = [
        (gap, title_h + gap),
        (panel_w + gap * 2, title_h + gap),
        (gap, title_h + panel_h + gap * 2),
        (panel_w + gap * 2, title_h + panel_h + gap * 2),
    ]
    for panel, pos in zip(panels, positions):
        canvas.paste(panel, pos)
    canvas.save(output_path, optimize=True, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default="outputs/evals/qwen_grounding/base")
    ap.add_argument("--sft_dir", default="outputs/evals/qwen_grounding/sft")
    ap.add_argument("--rs_dir", default="outputs/evals/qwen_grounding/rs_augmented_sft")
    ap.add_argument("--output_dir", default="assets/readme")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    examples = build_examples(args)
    output_path = output_dir / "qwen_effect_examples.png"
    build_figure(examples, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
