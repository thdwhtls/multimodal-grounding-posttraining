import re

COCO_TERMS = [
    "person", "man", "woman", "boy", "girl", "child", "people", "dog", "cat", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "car", "truck", "bus", "train", "motorcycle", "bicycle",
    "chair", "couch", "sofa", "bed", "table", "dining table", "bench", "bottle", "cup", "glass", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "pizza", "cake", "book", "laptop",
    "phone", "cell phone", "tv", "remote", "keyboard", "mouse", "backpack", "umbrella", "handbag", "tie",
    "suitcase", "frisbee", "skis", "snowboard", "ball", "sports ball", "kite", "baseball bat", "bat",
    "glove", "skateboard", "surfboard", "tennis racket", "racket", "fork", "knife", "spoon", "toilet", "sink",
]
STOPWORDS = {"the", "a", "an", "this", "that", "these", "those", "on", "in", "at", "with", "wearing", "holding", "left", "right", "top", "bottom", "front", "behind", "near", "of", "to", "from", "and"}


def normalize_expression(expr: str) -> str:
    expr = (expr or "").lower().strip()
    expr = re.sub(r"[^a-z0-9\s-]", " ", expr)
    return re.sub(r"\s+", " ", expr)


def extract_head_noun(expression: str) -> str:
    text = normalize_expression(expression)
    padded = f" {text} "
    for term in sorted(COCO_TERMS, key=len, reverse=True):
        if f" {term} " in padded:
            return term
    tokens = [t for t in text.split() if t not in STOPWORDS]
    noun_like = [t for t in tokens if not t.endswith("ing") and len(t) > 2]
    return noun_like[0] if noun_like else (text or expression)


def extract_color_head_phrase(expression: str) -> str:
    """"<color> <head_noun>" query, but only when that exact bigram appears in
    the expression (e.g. "the man in the red shirt" -> head="man", and "red"
    never precedes "man" in the text, so this returns the plain head noun
    instead of fabricating a nonsensical "red man" query). This keeps the
    extra candidate-generation query from misleading the detector when the
    color word actually modifies some other noun in the expression.
    """
    from .spatial import COLOR_WORDS  # local import avoids a module-level cycle

    text = normalize_expression(expression)
    tokens = text.split()
    head = extract_head_noun(expression)
    for i, tok in enumerate(tokens):
        if tok in COLOR_WORDS and i + 1 < len(tokens) and tokens[i + 1] == head:
            return f"{tok} {head}"
    return head



def build_candidate_queries(expression: str, source: str) -> list:
    """Return the ordered, deduplicated list of detector text queries for a
    given candidate_source: 'head_noun' | 'full_expr' | 'union'."""
    head = extract_head_noun(expression)
    color_head = extract_color_head_phrase(expression)
    if source == "head_noun":
        return [head]
    if source == "full_expr":
        return [expression]
    if source == "union":
        queries, seen = [], set()
        for q in (expression, head, color_head):
            if q and q not in seen:
                seen.add(q)
                queries.append(q)
        return queries
    raise ValueError(f"Unknown candidate_source: {source}")

