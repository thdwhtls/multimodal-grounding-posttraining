import re

SPATIAL_WORDS = {"left", "right", "top", "bottom", "upper", "lower", "front", "behind"}
SIZE_WORDS = {"small", "large", "big", "tiny", "huge"}
COLOR_WORDS = {"red", "blue", "green", "yellow", "black", "white", "brown", "orange", "pink", "purple", "gray", "grey"}


def _tokens(expr: str):
    return set(re.findall(r"[a-z]+", (expr or "").lower()))


def has_spatial_word(expr: str) -> bool:
    return bool(_tokens(expr) & SPATIAL_WORDS)


def has_size_word(expr: str) -> bool:
    return bool(_tokens(expr) & SIZE_WORDS)


def has_color_word(expr: str) -> bool:
    return bool(_tokens(expr) & COLOR_WORDS)


def spatial_score(box, width: int, height: int, expression: str) -> float:
    if not box or width <= 0 or height <= 0:
        return 0.0
    words = _tokens(expression)
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = ((x1 + x2) / 2) / width, ((y1 + y2) / 2) / height
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1.0, width * height)
    scores = []
    if "left" in words:
        scores.append(1 - cx)
    if "right" in words:
        scores.append(cx)
    if "top" in words or "upper" in words:
        scores.append(1 - cy)
    if "bottom" in words or "lower" in words:
        scores.append(cy)
    if "small" in words or "tiny" in words:
        scores.append(1 - min(1.0, area * 4))
    if "large" in words or "big" in words or "huge" in words:
        scores.append(min(1.0, area * 4))
    if "front" in words or "behind" in words:
        scores.append(0.5)
    return float(max(0.0, min(1.0, sum(scores) / len(scores)))) if scores else 0.0