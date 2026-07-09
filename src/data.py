from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import urlopen

from PIL import Image

from .utils import clip_bbox_xyxy, ensure_dir, xywh_to_xyxy


def first_existing(row: Dict[str, Any], candidates):
    for key in candidates:
        if key in row and row[key] is not None:
            return row[key]
    return None


def summarize_row(row: Dict[str, Any], max_value_len: int = 160) -> Dict[str, Any]:
    summary = {}
    for k, v in row.items():
        text = repr(v)
        if len(text) > max_value_len:
            text = text[:max_value_len] + "..."
        summary[k] = {"type": type(v).__name__, "value": text}
    return summary


def extract_expression(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for k in ("raw", "sent", "sentence", "caption", "text", "query", "expression", "refexp"):
            if k in value:
                return str(value[k])
        if "sentences" in value:
            return extract_expression(value["sentences"])
        if "sent_ids" in value:
            return extract_expression(value["sent_ids"])
    if isinstance(value, list) and value:
        return extract_expression(value[0])
    return ""


def extract_bbox(value, bbox_format: str = "xywh"):
    if isinstance(value, dict):
        for k in ("bbox", "box", "gt_bbox", "ann_bbox", "ref_bbox", "refBox", "ref_box", "target_bbox", "region"):
            if k in value:
                value = value[k]
                break
    if isinstance(value, list) and value and isinstance(value[0], (list, tuple)):
        value = value[0]
    if not value or len(value) < 4:
        return None
    box = [float(v) for v in value[:4]]
    if bbox_format.lower() == "xyxy":
        return box
    if bbox_format.lower() == "auto":
        x, y, a, b = box
        return box if a > x and b > y else xywh_to_xyxy(box)
    return xywh_to_xyxy(box)


def save_image(image, path: str | Path) -> tuple[int, int]:
    ensure_dir(Path(path).parent)
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            from io import BytesIO

            image = Image.open(BytesIO(image["bytes"]))
        elif image.get("path"):
            image = image["path"]
    if isinstance(image, (str, Path)):
        image_str = str(image)
        if image_str.startswith(("http://", "https://")):
            with urlopen(image_str, timeout=30) as resp:
                image = Image.open(resp).convert("RGB")
                image.save(path)
                return image.size
        src = Path(image_str)
        if not src.exists():
            raise ValueError(f"Dataset image path does not exist: {src}")
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.save(path)
            return im.size
    if not isinstance(image, Image.Image):
        raise ValueError(f"Dataset image column is not PIL/path/url/dict. Got {type(image).__name__}.")
    image = image.convert("RGB")
    image.save(path)
    return image.size


def normalize_sample(row: Dict[str, Any], idx: int, split: str, images_dir: str, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    image = first_existing(row, cfg.get("image_column_candidates", ["image"]))
    expr = extract_expression(first_existing(row, cfg.get("expression_column_candidates", [])))
    bbox = extract_bbox(first_existing(row, cfg.get("bbox_column_candidates", [])), cfg.get("bbox_format", "xywh"))
    if image is None or not expr or bbox is None:
        return None
    sid = str(row.get("id") or row.get("ref_id") or row.get("ann_id") or idx)
    image_path = str(Path(images_dir) / f"{sid}.jpg")
    width, height = save_image(image, image_path)
    return {"id": sid, "image_path": image_path, "expression": expr, "gt_bbox_xyxy": clip_bbox_xyxy(bbox, width, height), "split": split, "width": width, "height": height}


def _extract_ref_expressions(ref: Dict[str, Any]) -> List[str]:
    expressions: List[str] = []
    for key in ("sentences", "sent_list", "sents", "expressions"):
        value = ref.get(key)
        if isinstance(value, list):
            for item in value:
                expr = extract_expression(item)
                if expr:
                    expressions.append(expr)
        elif value:
            expr = extract_expression(value)
            if expr:
                expressions.append(expr)
    for key in ("raw", "sent", "sentence", "caption", "text", "query", "expression", "refexp"):
        if ref.get(key):
            expr = extract_expression(ref[key])
            if expr:
                expressions.append(expr)
    # Keep order while deduplicating.
    seen = set()
    unique = []
    for expr in expressions:
        if expr not in seen:
            seen.add(expr)
            unique.append(expr)
    return unique


def normalize_ref_list_samples(row: Dict[str, Any], idx: int, split: str, images_dir: str, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand datasets shaped as image + ref_list[] into one sample per expression.

    jxu124/refcoco-benchmark stores each image once and puts referring-expression
    annotations under row['ref_list'][i]. Each ref has:
      ref['ann_info']['bbox']            -> gt bbox (xywh)
      ref['ref_info']['sentences'][j]    -> {'raw':..., 'sent':..., 'sent_id':...}
      ref['ref_info']['ref_id'] / ['ann_id']
    """
    refs = row.get("ref_list")
    if not isinstance(refs, list) or not refs:
        item = normalize_sample(row, idx, split, images_dir, cfg)
        return [item] if item else []

    image = first_existing(row, cfg.get("image_column_candidates", ["image"]))
    if image is None:
        return []
    image_info = row.get("image_info") or {}
    image_id = image_info.get("id") or image_info.get("image_id") or row.get("image_id") or idx
    image_path = str(Path(images_dir) / f"{image_id}.jpg")
    width, height = save_image(image, image_path)

    samples: List[Dict[str, Any]] = []
    for ref_idx, ref in enumerate(refs):
        if not isinstance(ref, dict):
            continue
        ann_info = ref.get("ann_info") or ref.get("annotation") or {}
        ref_info = ref.get("ref_info") or {}
        bbox_value = ann_info.get("bbox") or ref.get("bbox") or ref.get("box") or ref.get("gt_bbox")
        bbox = extract_bbox(bbox_value, cfg.get("bbox_format", "xywh"))
        if bbox is None:
            continue
        expressions = _extract_ref_expressions(ref_info) or _extract_ref_expressions(ref)
        if not expressions:
            continue
        ann_id = ann_info.get("id") or ref_info.get("ann_id") or ref_info.get("ref_id") or ref.get("ann_id") or ref_idx
        for sent_idx, expr in enumerate(expressions):
            sid = f"{image_id}_{ann_id}_{sent_idx}"
            samples.append(
                {
                    "id": sid,
                    "image_path": image_path,
                    "expression": expr,
                    "gt_bbox_xyxy": clip_bbox_xyxy(bbox, width, height),
                    "split": split,
                    "width": width,
                    "height": height,
                    "image_id": image_id,
                    "ann_id": ann_id,
                }
            )
    return samples