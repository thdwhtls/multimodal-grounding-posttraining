from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .metrics import bbox_iou_xyxy, candidate_recall
from .spatial import has_color_word, has_size_word, has_spatial_word, spatial_score
from .utils import ensure_dir, normalize_scores


FEATURE_NAMES = [
    "detector_score_norm",
    "clip_score_norm",
    "global_image_text_score",
    "spatial_score",
    "adaptive_score",
    "candidate_rank_norm",
    "x1_norm",
    "y1_norm",
    "x2_norm",
    "y2_norm",
    "cx_norm",
    "cy_norm",
    "w_norm",
    "h_norm",
    "area_norm",
    "aspect_clipped",
    "dist_center_norm",
    "has_spatial_word",
    "has_color_word",
    "has_size_word",
    "has_relation_word",
    "expr_len_norm",
    "query_is_full_expr",
    "query_is_head_like",
    "query_is_other",
]

RELATION_WORDS = {
    "with",
    "wearing",
    "holding",
    "riding",
    "on",
    "under",
    "above",
    "below",
    "next",
    "near",
    "beside",
    "behind",
    "front",
    "between",
}


def _f(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _row_flags(row: Dict[str, Any]) -> tuple[float, float, float]:
    expr = row.get("expression", "")
    return (
        float(bool(row.get("has_spatial_word", has_spatial_word(expr)))),
        float(bool(row.get("has_color_word", has_color_word(expr)))),
        float(bool(row.get("has_size_word", has_size_word(expr)))),
    )


def has_relation_word(expr: str) -> bool:
    return bool(set(re.findall(r"[a-z]+", (expr or "").lower())) & RELATION_WORDS)


def _query_features(row: Dict[str, Any], cand: Dict[str, Any]) -> tuple[float, float, float]:
    query = str(cand.get("query") or "").strip().lower()
    expr = str(row.get("expression") or "").strip().lower()
    if not query:
        return 0.0, 0.0, 1.0
    if expr and query == expr:
        return 1.0, 0.0, 0.0
    if len(query.split()) <= 2:
        return 0.0, 1.0, 0.0
    return 0.0, 0.0, 1.0


def candidate_iou(row: Dict[str, Any], cand: Dict[str, Any]) -> float:
    return bbox_iou_xyxy(cand.get("bbox_xyxy"), row.get("gt_bbox_xyxy"))


class FeatureNormalizer:
    def __init__(self, mean: Sequence[float] | None = None, std: Sequence[float] | None = None):
        self.mean = torch.tensor(mean, dtype=torch.float32) if mean is not None else None
        self.std = torch.tensor(std, dtype=torch.float32) if std is not None else None

    def fit(self, matrices: Sequence[torch.Tensor]) -> "FeatureNormalizer":
        if not matrices:
            self.mean = torch.zeros(len(FEATURE_NAMES), dtype=torch.float32)
            self.std = torch.ones(len(FEATURE_NAMES), dtype=torch.float32)
            return self
        stacked = torch.cat([m for m in matrices if m.numel() > 0], dim=0)
        self.mean = stacked.mean(dim=0)
        self.std = stacked.std(dim=0, unbiased=False).clamp_min(1e-6)
        return self

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            return features
        mean = self.mean.to(features.device)
        std = self.std.to(features.device)
        return (features - mean) / std

    def state_dict(self) -> Dict[str, List[float]]:
        if self.mean is None or self.std is None:
            return {"mean": [], "std": []}
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any] | None) -> "FeatureNormalizer":
        if not state or not state.get("mean") or not state.get("std"):
            return cls()
        return cls(state["mean"], state["std"])


def candidate_feature_matrix(row: Dict[str, Any], candidate_indices: Sequence[int] | None = None) -> torch.Tensor:
    candidates = list(row.get("candidates") or [])
    if candidate_indices is None:
        candidate_indices = list(range(len(candidates)))
    if not candidate_indices:
        return torch.empty(0, len(FEATURE_NAMES), dtype=torch.float32)

    width = max(1.0, _f(row.get("width"), 1.0))
    height = max(1.0, _f(row.get("height"), 1.0))
    det_norms = normalize_scores([_f(c.get("score")) for c in candidates])
    expr = str(row.get("expression") or "")
    expr_len_norm = min(1.0, len(expr.split()) / 12.0)
    has_sp, has_color, has_size = _row_flags(row)
    has_relation = float(has_relation_word(expr))

    vectors: List[List[float]] = []
    denom = max(1, len(candidates) - 1)
    for idx in candidate_indices:
        cand = candidates[idx]
        box = cand.get("bbox_xyxy") or [0.0, 0.0, 0.0, 0.0]
        x1, y1, x2, y2 = [_f(v) for v in box[:4]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0
        area = (bw * bh) / max(1.0, width * height)
        aspect = bw / max(1.0, bh)
        dist_center = math.sqrt(((cx / width) - 0.5) ** 2 + ((cy / height) - 0.5) ** 2) / math.sqrt(0.5)

        sp = cand.get("spatial_score")
        if sp is None:
            sp = spatial_score(cand.get("bbox_xyxy"), int(width), int(height), expr)
        q_full, q_head, q_other = _query_features(row, cand)

        vectors.append(
            [
                _f(cand.get("detector_score_norm"), det_norms[idx] if idx < len(det_norms) else 0.0),
                _f(cand.get("clip_score_norm")),
                _f(cand.get("global_image_text_score"), _f(row.get("global_image_text_score"))),
                _f(sp),
                _f(cand.get("final_score"), _f(cand.get("adaptive_score"))),
                idx / denom,
                max(0.0, min(1.0, x1 / width)),
                max(0.0, min(1.0, y1 / height)),
                max(0.0, min(1.0, x2 / width)),
                max(0.0, min(1.0, y2 / height)),
                max(0.0, min(1.0, cx / width)),
                max(0.0, min(1.0, cy / height)),
                max(0.0, min(1.0, bw / width)),
                max(0.0, min(1.0, bh / height)),
                max(0.0, min(1.0, area)),
                max(0.0, min(1.0, aspect / 5.0)),
                max(0.0, min(1.0, dist_center)),
                has_sp,
                has_color,
                has_size,
                has_relation,
                expr_len_norm,
                q_full,
                q_head,
                q_other,
            ]
        )
    return torch.tensor(vectors, dtype=torch.float32)


def select_training_candidates(
    row: Dict[str, Any],
    iou_threshold: float = 0.5,
    use_hard_negatives: bool = False,
    hard_negative_k: int = 3,
    negative_iou_max: float = 0.3,
    positive_negative_gap: float = 0.3,
    include_candidate_misses: bool = False,
) -> tuple[List[int], int] | None:
    candidates = list(row.get("candidates") or [])
    if not candidates:
        return None
    ious = [candidate_iou(row, c) for c in candidates]
    pos_idx = max(range(len(candidates)), key=lambda i: ious[i])
    if ious[pos_idx] < iou_threshold and not include_candidate_misses:
        return None

    if not use_hard_negatives:
        keep = list(range(len(candidates)))
        return keep, keep.index(pos_idx)

    pos = candidates[pos_idx]
    pos_label = str(pos.get("label") or "").strip().lower()
    head = str(row.get("extracted_head_noun") or "").strip().lower()
    negatives = [
        i
        for i, iou in enumerate(ious)
        if i != pos_idx and iou <= negative_iou_max and (ious[pos_idx] - iou) >= positive_negative_gap
    ]
    negatives.sort(
        key=lambda i: (
            _f(candidates[i].get("detector_score_norm"), _f(candidates[i].get("score"))),
            _f(candidates[i].get("clip_score_norm"), _f(candidates[i].get("clip_score"))),
            float(bool(pos_label and str(candidates[i].get("label") or "").strip().lower() == pos_label)),
            float(bool(head and head in str(candidates[i].get("query") or "").lower())),
            -ious[i],
        ),
        reverse=True,
    )
    keep = [pos_idx] + negatives[: max(0, hard_negative_k)]
    keep.sort()
    return keep, keep.index(pos_idx)


class CandidateRankingDataset(Dataset):
    def __init__(
        self,
        rows: Iterable[Dict[str, Any]],
        iou_threshold: float = 0.5,
        use_hard_negatives: bool = False,
        hard_negative_k: int = 3,
        negative_iou_max: float = 0.3,
        positive_negative_gap: float = 0.3,
        include_candidate_misses: bool = False,
        normalizer: FeatureNormalizer | None = None,
    ):
        self.examples = []
        skipped_empty = 0
        skipped_miss = 0
        hard_negative_counts = []
        pos_ious = []
        neg_ious = []
        for row in rows:
            selected = select_training_candidates(
                row,
                iou_threshold=iou_threshold,
                use_hard_negatives=use_hard_negatives,
                hard_negative_k=hard_negative_k,
                negative_iou_max=negative_iou_max,
                positive_negative_gap=positive_negative_gap,
                include_candidate_misses=include_candidate_misses,
            )
            if selected is None:
                if row.get("candidates"):
                    skipped_miss += 1
                else:
                    skipped_empty += 1
                continue
            candidate_indices, target = selected
            features = candidate_feature_matrix(row, candidate_indices)
            if features.numel() == 0:
                skipped_empty += 1
                continue
            if normalizer is not None:
                features = normalizer.transform(features)
            ious = [candidate_iou(row, (row.get("candidates") or [])[i]) for i in candidate_indices]
            pos_ious.append(float(ious[target]))
            neg_ious.extend(float(v) for j, v in enumerate(ious) if j != target)
            hard_negative_counts.append(max(0, len(candidate_indices) - 1))
            self.examples.append({"features": features, "target": target})
        self.skipped_empty = skipped_empty
        self.skipped_candidate_miss = skipped_miss
        self.hard_negative_counts = hard_negative_counts
        self.positive_ious = pos_ious
        self.negative_ious = neg_ious

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.examples[idx]


def collate_rankings(batch: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    max_len = max(item["features"].shape[0] for item in batch)
    feat_dim = batch[0]["features"].shape[1]
    features = torch.zeros(len(batch), max_len, feat_dim, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    targets = torch.zeros(len(batch), dtype=torch.long)
    for i, item in enumerate(batch):
        n = item["features"].shape[0]
        features[i, :n] = item["features"]
        mask[i, :n] = True
        targets[i] = int(item["target"])
    return {"features": features, "mask": mask, "targets": targets}


class GLGMLPReranker(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 128
    dropout: float = 0.1
    patience: int = 3
    iou_threshold: float = 0.5
    use_hard_negatives: bool = False
    hard_negative_k: int = 3
    negative_iou_max: float = 0.3
    positive_negative_gap: float = 0.3
    include_candidate_misses: bool = False
    pairwise_weight: float = 0.5
    pairwise_margin: float = 0.2
    num_workers: int = 0


def ranking_loss(
    logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    pairwise_weight: float = 0.0,
    pairwise_margin: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    masked_logits = logits.masked_fill(~mask, -1e9)
    listwise = F.cross_entropy(masked_logits, targets)
    pairwise = logits.new_tensor(0.0)
    if pairwise_weight <= 0:
        return listwise, listwise.detach(), pairwise.detach()

    pair_losses = []
    for i in range(logits.shape[0]):
        valid = mask[i]
        target = targets[i]
        neg_mask = valid.clone()
        neg_mask[target] = False
        if not torch.any(neg_mask):
            continue
        pos = logits[i, target]
        neg = logits[i, neg_mask]
        pair_losses.append(torch.clamp(pairwise_margin - pos + neg, min=0.0).mean())
    if pair_losses:
        pairwise = torch.stack(pair_losses).mean()
    total = listwise + pairwise_weight * pairwise
    return total, listwise.detach(), pairwise.detach()


@torch.no_grad()
def validation_accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    total = 0
    correct = 0
    for batch in loader:
        features = batch["features"].to(device)
        mask = batch["mask"].to(device)
        targets = batch["targets"].to(device)
        logits = model(features).masked_fill(~mask, -1e9)
        pred = logits.argmax(dim=1)
        total += int(targets.numel())
        correct += int((pred == targets).sum().item())
    return correct / total if total else 0.0


def _summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}
    t = torch.tensor(values, dtype=torch.float32)
    return {
        "count": len(values),
        "min": float(t.min()),
        "mean": float(t.mean()),
        "max": float(t.max()),
    }


def _count_distribution(values: Sequence[int]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        key = str(int(v))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def feature_availability(rows: Sequence[Dict[str, Any]]) -> Dict[str, bool]:
    candidates = [c for row in rows for c in (row.get("candidates") or [])]
    return {
        "detector_score": any("score" in c or "detector_score_norm" in c for c in candidates),
        "local_crop_text_score": any("clip_score" in c or "clip_score_norm" in c for c in candidates),
        "global_image_text_score": any(
            "global_image_text_score" in row or any("global_image_text_score" in c for c in (row.get("candidates") or []))
            for row in rows
        ),
        "spatial_score": any("spatial_score" in c for c in candidates),
        "candidate_box": any("bbox_xyxy" in c for c in candidates),
        "gt_box": any("gt_bbox_xyxy" in row for row in rows),
        "expression": any("expression" in row for row in rows),
        "image_id": any("image_id" in row for row in rows),
    }


def build_manifest(
    rows: Sequence[Dict[str, Any]],
    dataset: CandidateRankingDataset,
    config: TrainConfig,
    split_name: str,
    input_path: str | None = None,
    input_sha256: str | None = None,
) -> Dict[str, Any]:
    return {
        "split": split_name,
        "input_path": input_path,
        "input_sha256": input_sha256,
        "seed": config.seed,
        "total_samples": len(rows),
        "trainable_samples": len(dataset),
        "empty_candidate_samples": dataset.skipped_empty,
        "no_positive_candidate_samples": dataset.skipped_candidate_miss,
        "hard_negative_count_distribution": _count_distribution(dataset.hard_negative_counts),
        "positive_iou": _summary(dataset.positive_ious),
        "negative_iou": _summary(dataset.negative_ious),
        "feature_names": FEATURE_NAMES,
        "feature_availability": feature_availability(rows),
        "config": config.__dict__,
    }


def train_mlp_reranker(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    config: TrainConfig,
    device: str = "cpu",
) -> tuple[GLGMLPReranker, GLGMLPReranker, Dict[str, Any], FeatureNormalizer]:
    torch.manual_seed(config.seed)
    selected_train = CandidateRankingDataset(
        train_rows,
        iou_threshold=config.iou_threshold,
        use_hard_negatives=config.use_hard_negatives,
        hard_negative_k=config.hard_negative_k,
        negative_iou_max=config.negative_iou_max,
        positive_negative_gap=config.positive_negative_gap,
        include_candidate_misses=config.include_candidate_misses,
    )
    normalizer = FeatureNormalizer().fit([ex["features"] for ex in selected_train.examples])
    train_ds = CandidateRankingDataset(
        train_rows,
        iou_threshold=config.iou_threshold,
        use_hard_negatives=config.use_hard_negatives,
        hard_negative_k=config.hard_negative_k,
        negative_iou_max=config.negative_iou_max,
        positive_negative_gap=config.positive_negative_gap,
        include_candidate_misses=config.include_candidate_misses,
        normalizer=normalizer,
    )
    val_ds = CandidateRankingDataset(
        val_rows,
        iou_threshold=config.iou_threshold,
        use_hard_negatives=False,
        include_candidate_misses=False,
        normalizer=normalizer,
    )
    if not train_ds:
        raise RuntimeError("No trainable rows found. Generate candidate prediction JSONL with candidate_recall@5 > 0 first.")
    if not val_ds:
        raise RuntimeError("No validation rows with a positive candidate were found.")

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_rankings,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_rankings)

    model = GLGMLPReranker(len(FEATURE_NAMES), config.hidden_dim, config.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_state = None
    last_state = None
    best_val = -1.0
    stale = 0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        listwise_losses = []
        pairwise_losses = []
        train_total = 0
        train_correct = 0
        for batch in train_loader:
            features = batch["features"].to(device)
            mask = batch["mask"].to(device)
            targets = batch["targets"].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(features)
            loss, listwise, pairwise = ranking_loss(logits, mask, targets, config.pairwise_weight, config.pairwise_margin)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            listwise_losses.append(float(listwise.cpu()))
            pairwise_losses.append(float(pairwise.cpu()))
            pred = logits.masked_fill(~mask, -1e9).argmax(dim=1)
            train_total += int(targets.numel())
            train_correct += int((pred == targets).sum().item())

        val_candidate_top1 = validation_accuracy(model, val_loader, device)
        val_ranked = rank_rows_with_model(model, val_rows, device=device, normalizer=normalizer)
        val_metrics = {
            "acc@0.5": float(sum(1 for r in val_ranked if r.get("correct@0.5")) / max(1, len(val_ranked))),
            "mean_iou": float(sum(float(r.get("iou", 0.0)) for r in val_ranked) / max(1, len(val_ranked))),
            "candidate_recall@5": float(
                sum(float(r.get("candidate_recall@5", 0.0)) for r in val_ranked) / max(1, len(val_ranked))
            ),
        }
        avg_loss = float(sum(losses) / max(1, len(losses)))
        history.append(
            {
                "epoch": epoch,
                "train_total_loss": avg_loss,
                "train_listwise_loss": float(sum(listwise_losses) / max(1, len(listwise_losses))),
                "train_pairwise_loss": float(sum(pairwise_losses) / max(1, len(pairwise_losses))),
                "train_candidate_top1": train_correct / max(1, train_total),
                "val_candidate_top1": val_candidate_top1,
                "val_acc@0.5": val_metrics["acc@0.5"],
                "val_mean_iou": val_metrics["mean_iou"],
                "val_candidate_recall@5": val_metrics["candidate_recall@5"],
            }
        )
        if val_metrics["acc@0.5"] > best_val:
            best_val = val_metrics["acc@0.5"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stale >= config.patience:
            break

    last_model = GLGMLPReranker(len(FEATURE_NAMES), config.hidden_dim, config.dropout).to(device)
    if last_state is not None:
        last_model.load_state_dict(last_state)
    if best_state is not None:
        model.load_state_dict(best_state)
    metadata = {
        "feature_names": FEATURE_NAMES,
        "feature_normalizer": normalizer.state_dict(),
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "train_skipped_empty": train_ds.skipped_empty,
        "train_skipped_candidate_miss": train_ds.skipped_candidate_miss,
        "best_val_acc@0.5": best_val,
        "history": history,
        "config": config.__dict__,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "upstream_trainable_parameters": 0,
        "upstream_frozen_parameters": "not_loaded_by_trainable_reranker",
        "train_manifest": build_manifest(train_rows, train_ds, config, "train"),
        "val_manifest": build_manifest(val_rows, val_ds, config, "val"),
    }
    return model, last_model, metadata, normalizer


def save_checkpoint(path: str | Path, model: GLGMLPReranker, metadata: Dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    payload = {
        "model_state": model.state_dict(),
        "input_dim": len(FEATURE_NAMES),
        "hidden_dim": metadata["config"]["hidden_dim"],
        "dropout": metadata["config"]["dropout"],
        "feature_normalizer": metadata.get("feature_normalizer", {}),
        "metadata": metadata,
    }
    torch.save(payload, path)
    meta_path = Path(path).with_suffix(Path(path).suffix + ".json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[GLGMLPReranker, Dict[str, Any], FeatureNormalizer]:
    payload = torch.load(path, map_location=device)
    model = GLGMLPReranker(payload["input_dim"], payload["hidden_dim"], payload.get("dropout", 0.0)).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    metadata = payload.get("metadata", {})
    normalizer = FeatureNormalizer.from_state_dict(payload.get("feature_normalizer") or metadata.get("feature_normalizer"))
    return model, metadata, normalizer


@torch.no_grad()
def rank_rows_with_model(
    model: nn.Module,
    rows: Iterable[Dict[str, Any]],
    device: str = "cpu",
    method_name: str = "union_mlp_reranker",
    normalizer: FeatureNormalizer | None = None,
) -> List[Dict[str, Any]]:
    model.eval()
    out = []
    for row in rows:
        candidates = list(row.get("candidates") or [])
        item = dict(row)
        if not candidates:
            item.update({"pred_bbox_xyxy": None, "iou": 0.0, "correct@0.5": False, "method": method_name})
            out.append(item)
            continue

        features = candidate_feature_matrix(row)
        if normalizer is not None:
            features = normalizer.transform(features)
        features = features.unsqueeze(0).to(device)
        scores = model(features).squeeze(0).detach().cpu().tolist()
        ranked = []
        for cand, score in zip(candidates, scores):
            c = dict(cand)
            c["candidate_iou"] = candidate_iou(row, cand)
            c["mlp_score"] = float(score)
            ranked.append(c)
        ranked.sort(key=lambda c: c["mlp_score"], reverse=True)
        pred = ranked[0].get("bbox_xyxy") if ranked else None
        iou = bbox_iou_xyxy(pred, row.get("gt_bbox_xyxy"))
        item.update(
            {
                "pred_bbox_xyxy": pred,
                "iou": iou,
                "correct@0.5": iou >= 0.5,
                "method": method_name,
                "candidates": ranked,
                "candidate_recall@5": candidate_recall(ranked, row.get("gt_bbox_xyxy")),
                "mlp_feature_names": FEATURE_NAMES,
            }
        )
        out.append(item)
    return out
