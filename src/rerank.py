from typing import List

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor

from .spatial import has_spatial_word, spatial_score
from .utils import clip_bbox_xyxy, get_device, normalize_scores

# Ablation presets for --rerank_mode: isolate each score component to see how
# much of the rerank result comes from detector confidence alone vs CLIP alone
# vs spatial alone, vs the full weighted combination.
ABLATION_WEIGHTS = {
    "detector_only": (1.0, 0.0, 0.0),
    "clip_only": (0.0, 1.0, 0.0),
    "spatial_only": (0.0, 0.0, 1.0),
}


def adaptive_weights(expression: str, base_weights=(0.4, 0.5, 0.1), spatial_weights=(0.0, 0.0, 1.0)):
    """Pick a per-sample weight tuple instead of one fixed global tuple.

    Rationale (README round-2 findings, N=100, union candidate source):
    crop-text CLIP similarity only sees an isolated crop and has no access
    to the rest of the scene, so it cannot judge relative position ("left"
    vs "right" of what?) -- union_clip_rerank scored 61% acc@0.5, no better
    than baseline. spatial_score, computed directly from box geometry
    against image width/height, resolves this directly:
    union_spatial_only scored 71% acc@0.5 (+10 over baseline), and that
    gain was confirmed to come entirely from the 48 has_spatial_word
    samples (non-spatial samples get spatial_score=0 for every candidate,
    a tie that falls back to detector-score order, i.e. a no-op).

    When the expression has no spatial word, spatial_score is 0 for every
    candidate (no signal), so we fall back to the detector+clip combination.
    This function has not yet been re-validated end-to-end as "adaptive";
    re-run --rerank_mode adaptive vs combined/spatial_only via
    analyze_breakdown.py before treating it as the new default.
    """
    return spatial_weights if has_spatial_word(expression) else base_weights





class CropTextScorer:
    def __init__(self, model_name: str, backend: str = "clip", device: str = "auto"):
        self.device = get_device(device)
        self.backend = backend.lower()
        try:
            if self.backend == "clip":
                self.processor = CLIPProcessor.from_pretrained(model_name)
                self.model = CLIPModel.from_pretrained(model_name).to(self.device)
            else:
                self.processor = AutoProcessor.from_pretrained(model_name)
                self.model = AutoModel.from_pretrained(model_name).to(self.device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load crop-text model '{model_name}' with backend={backend}. "
                "For CLIP try openai/clip-vit-base-patch32; for SigLIP set backend=siglip and a SigLIP HF name. "
                f"Original error: {exc}"
            ) from exc

    def crop(self, image: Image.Image, box) -> Image.Image:
        box = clip_bbox_xyxy(box, image.width, image.height)
        if box is None:
            return image
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        if x2 <= x1 or y2 <= y1:
            return image
        return image.crop((x1, y1, x2, y2)).convert("RGB")

    @torch.no_grad()
    def score(self, image: Image.Image, boxes: List[list], text: str) -> List[float]:
        if not boxes:
            return []
        crops = [self.crop(image, b) for b in boxes]
        inputs = self.processor(text=[text] * len(crops), images=crops, padding=True, return_tensors="pt").to(self.device)
        if self.backend == "clip":
            out = self.model(**inputs)
            return out.logits_per_image[:, 0].detach().float().cpu().tolist()
        out = self.model(**inputs)
        image_embeds = getattr(out, "image_embeds", None)
        text_embeds = getattr(out, "text_embeds", None)
        if image_embeds is None or text_embeds is None:
            raise RuntimeError("Selected AutoModel did not return image_embeds/text_embeds; use a CLIP/SigLIP-compatible model.")
        sim = F.cosine_similarity(image_embeds, text_embeds, dim=-1)
        return sim.detach().float().cpu().tolist()


def rerank_candidates(candidates: List[dict], clip_scores: List[float], expression: str, width: int, height: int, w_detector=0.4, w_clip=0.5, w_spatial=0.1) -> List[dict]:
    if not candidates:
        return []
    det_norm = normalize_scores([float(c.get("score", 0.0)) for c in candidates])
    clip_norm = normalize_scores(clip_scores)
    out = []
    for i, cand in enumerate(candidates):
        sp = spatial_score(cand.get("bbox_xyxy"), width, height, expression)
        final = w_detector * det_norm[i] + w_clip * clip_norm[i] + w_spatial * sp
        item = dict(cand)
        item.update({"detector_score_norm": det_norm[i], "clip_score": float(clip_scores[i]), "clip_score_norm": clip_norm[i], "spatial_score": sp, "final_score": float(final)})
        out.append(item)
    out.sort(key=lambda x: x["final_score"], reverse=True)
    return out


def rerank_margin(ranked: List[dict]) -> float:
    """Confidence proxy for gated fallback: gap between top1 and top2 final_score.

    A single candidate (nothing to compare against) is treated as fully
    confident (margin = top1 score itself), since there is no ambiguity to gate.
    """
    if not ranked:
        return 0.0
    if len(ranked) == 1:
        return float(ranked[0].get("final_score", 0.0))
    return float(ranked[0].get("final_score", 0.0) - ranked[1].get("final_score", 0.0))
