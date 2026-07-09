from typing import List
import inspect

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from .metrics import bbox_iou_xyxy
from .utils import clip_bbox_xyxy, get_device



class GroundingDINODetector:
    def __init__(self, model_name: str, device: str = "auto", box_threshold: float = 0.25, text_threshold: float = 0.25):
        self.device = get_device(device)
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        try:
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(self.device)
            self.model.eval()
            self._postprocess_params = set(
                inspect.signature(self.processor.post_process_grounded_object_detection).parameters.keys()
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load GroundingDINO model '{model_name}'. Try transformers>=4.44, a valid HF model "
                "such as IDEA-Research/grounding-dino-tiny, or use the official GroundingDINO repo. "
                f"Original error: {exc}"
            ) from exc

    def _post_process_grounded_object_detection(self, outputs, input_ids, target_sizes):
        kwargs = {"input_ids": input_ids, "target_sizes": target_sizes}
        if "box_threshold" in self._postprocess_params:
            kwargs["box_threshold"] = self.box_threshold
        else:
            kwargs["threshold"] = self.box_threshold
        if "text_threshold" in self._postprocess_params:
            kwargs["text_threshold"] = self.text_threshold
        return self.processor.post_process_grounded_object_detection(outputs, **kwargs)

    @torch.no_grad()
    def predict(self, image: Image.Image, text: str, top_k: int = 5) -> List[dict]:
        if not text:
            return []
        prompt = text.strip()
        if not prompt.endswith("."):
            prompt += "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=self.device)
        results = self._post_process_grounded_object_detection(outputs, inputs.input_ids, target_sizes)[0]
        boxes = results.get("boxes", [])
        scores = results.get("scores", [])
        labels = results.get("labels", [""] * len(boxes))
        preds = []
        for box, score, label in zip(boxes, scores, labels):
            bbox = clip_bbox_xyxy(box.detach().cpu().tolist(), image.width, image.height)
            preds.append({"bbox_xyxy": bbox, "score": float(score.detach().cpu()), "label": str(label)})
        preds.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return preds[:top_k]

    def predict_multi(self, image: Image.Image, queries: List[str], top_k: int = 5, dedupe_iou: float = 0.9) -> List[dict]:
        """Run predict() once per query and merge results into one candidate pool.

        Duplicate boxes across queries (IoU >= dedupe_iou) are collapsed, keeping
        the highest-scoring occurrence and recording which query produced it.
        Used by the 'union' proposal source (full expression + head noun +
        color-head phrase) so the CLIP/spatial reranker sees a richer, less
        redundant candidate set than any single query alone provides.
        """
        merged: List[dict] = []
        for q in queries:
            for cand in self.predict(image, q, top_k):
                cand = dict(cand)
                cand["query"] = q
                dup_idx = None
                for i, existing in enumerate(merged):
                    if bbox_iou_xyxy(cand["bbox_xyxy"], existing["bbox_xyxy"]) >= dedupe_iou:
                        dup_idx = i
                        break
                if dup_idx is None:
                    merged.append(cand)
                elif cand.get("score", 0.0) > merged[dup_idx].get("score", 0.0):
                    merged[dup_idx] = cand
        merged.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return merged[:top_k]
