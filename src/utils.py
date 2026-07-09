import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
import yaml
from PIL import Image


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def xywh_to_xyxy(box):
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def clip_bbox_xyxy(box, width: int, height: int):
    if box is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted([max(0.0, min(x1, width - 1)), max(0.0, min(x2, width - 1))])
    y1, y2 = sorted([max(0.0, min(y1, height - 1)), max(0.0, min(y2, height - 1))])
    return [x1, y1, x2, y2]


def normalize_scores(values: List[float]) -> List[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    rng = float(arr.max() - arr.min())
    if rng < 1e-8:
        return [1.0 for _ in values]
    return ((arr - arr.min()) / rng).tolist()