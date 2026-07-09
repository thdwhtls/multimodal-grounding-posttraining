import argparse
import hashlib
import json
from pathlib import Path

from src.metrics import summarize_predictions
from src.mlp_reranker import (
    TrainConfig,
    load_checkpoint,
    rank_rows_with_model,
    save_checkpoint,
    train_mlp_reranker,
)
from src.utils import get_device, read_jsonl, set_seed, write_jsonl


def print_summary(label, rows):
    summary = summarize_predictions(rows)
    print(
        f"{label}: n={summary['n']} "
        f"acc@0.5={100*summary['acc@0.5']:.2f} "
        f"mean_iou={100*summary['mean_iou']:.2f} "
        f"candidate_recall@5={100*summary['candidate_recall@5']:.2f}"
    )
    return summary


def recipe_defaults(args):
    if args.recipe == "feature_fusion":
        args.use_hard_negatives = False
        if args.pairwise_weight is None:
            args.pairwise_weight = 0.0
    elif args.recipe == "hard_negative":
        args.use_hard_negatives = True
        if args.pairwise_weight is None:
            args.pairwise_weight = 0.0
    elif args.recipe == "pairwise":
        args.use_hard_negatives = True
        if args.pairwise_weight is None:
            args.pairwise_weight = 0.5
    else:
        if args.pairwise_weight is None:
            args.pairwise_weight = 0.0
    return args


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Train or apply the lightweight Global-Local-Geometry MLP reranker "
            "from cached candidate prediction JSONL files."
        )
    )
    ap.add_argument("--train_predictions", default=None, help="Candidate cache for training, usually union_adaptive_rerank_predictions.jsonl on train split.")
    ap.add_argument("--val_predictions", required=True, help="Candidate cache for validation/evaluation.")
    ap.add_argument("--test_predictions", nargs="*", default=[], help="Optional held-out candidate caches to evaluate after reload.")
    ap.add_argument("--checkpoint", default="data/outputs/mlp_reranker/checkpoint.pt")
    ap.add_argument("--last_checkpoint", default=None)
    ap.add_argument("--val_output", default="data/outputs/mlp_reranker/val_predictions.jsonl")
    ap.add_argument("--test_output_dir", default="data/outputs/mlp_reranker")
    ap.add_argument("--history_output", default=None)
    ap.add_argument("--manifest_output", default=None)
    ap.add_argument("--resolved_config_output", default=None)
    ap.add_argument("--val_metrics_output", default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--method_name", default=None)
    ap.add_argument("--device", default="auto")

    ap.add_argument("--recipe", choices=["feature_fusion", "hard_negative", "pairwise", "custom"], default="pairwise")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--iou_threshold", type=float, default=0.5)
    ap.add_argument("--use_hard_negatives", action="store_true")
    ap.add_argument("--hard_negative_k", type=int, default=3)
    ap.add_argument("--negative_iou_max", type=float, default=0.3)
    ap.add_argument("--positive_negative_gap", type=float, default=0.3)
    ap.add_argument("--include_candidate_misses", action="store_true", help="Also train on rows where no candidate reaches IoU threshold; off by default.")
    ap.add_argument("--pairwise_weight", type=float, default=None)
    ap.add_argument("--pairwise_margin", type=float, default=0.2)
    args = recipe_defaults(ap.parse_args())

    set_seed(args.seed)
    device = get_device(args.device)
    method_name = args.method_name or f"union_mlp_{args.recipe}"

    if not args.eval_only:
        if not args.train_predictions:
            raise SystemExit("--train_predictions is required unless --eval_only is set.")
        train_rows = read_jsonl(args.train_predictions)
        val_rows = read_jsonl(args.val_predictions)
        if not train_rows:
            raise SystemExit(f"No rows loaded from --train_predictions {args.train_predictions}")
        if not val_rows:
            raise SystemExit(f"No rows loaded from --val_predictions {args.val_predictions}")

        cfg = TrainConfig(
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            patience=args.patience,
            iou_threshold=args.iou_threshold,
            use_hard_negatives=args.use_hard_negatives,
            hard_negative_k=args.hard_negative_k,
            negative_iou_max=args.negative_iou_max,
            positive_negative_gap=args.positive_negative_gap,
            include_candidate_misses=args.include_candidate_misses,
            pairwise_weight=args.pairwise_weight,
            pairwise_margin=args.pairwise_margin,
        )
        model, last_model, metadata, normalizer = train_mlp_reranker(train_rows, val_rows, cfg, device=device)
        metadata.update(
            {
                "recipe": args.recipe,
                "train_predictions": args.train_predictions,
                "train_predictions_sha256": sha256_file(args.train_predictions),
                "val_predictions": args.val_predictions,
                "val_predictions_sha256": sha256_file(args.val_predictions),
                "method_name": method_name,
            }
        )
        metadata["train_manifest"]["input_path"] = args.train_predictions
        metadata["train_manifest"]["input_sha256"] = metadata["train_predictions_sha256"]
        metadata["val_manifest"]["input_path"] = args.val_predictions
        metadata["val_manifest"]["input_sha256"] = metadata["val_predictions_sha256"]
        save_checkpoint(args.checkpoint, model, metadata)
        print(f"Saved checkpoint to {args.checkpoint}")
        last_checkpoint = args.last_checkpoint or str(Path(args.checkpoint).with_name("last_checkpoint.pt"))
        save_checkpoint(last_checkpoint, last_model, metadata)
        print(f"Saved last checkpoint to {last_checkpoint}")
        print(f"Best validation Acc@0.5: {metadata['best_val_acc@0.5']:.4f}")

        history_path = args.history_output or str(Path(args.checkpoint).with_suffix(".history.json"))
        write_json(history_path, metadata["history"])
        print(f"Wrote training history to {history_path}")
        manifest_path = args.manifest_output or str(Path(args.checkpoint).with_suffix(".manifest.json"))
        write_json(manifest_path, {"train": metadata["train_manifest"], "val": metadata["val_manifest"]})
        print(f"Wrote train manifest to {manifest_path}")
        resolved_path = args.resolved_config_output or str(Path(args.checkpoint).with_suffix(".resolved_config.json"))
        write_json(resolved_path, metadata["config"])
        print(f"Wrote resolved config to {resolved_path}")

    model, metadata, normalizer = load_checkpoint(args.checkpoint, device=device)
    if metadata.get("method_name") and args.method_name is None:
        method_name = metadata["method_name"]

    val_rows = read_jsonl(args.val_predictions)
    val_ranked = rank_rows_with_model(model, val_rows, device=device, method_name=method_name, normalizer=normalizer)
    write_jsonl(args.val_output, val_ranked)
    print(f"Wrote validation predictions to {args.val_output}")
    val_summary = print_summary("validation", val_ranked)
    val_metrics_output = args.val_metrics_output or str(Path(args.val_output).with_suffix(".metrics.json"))
    write_json(val_metrics_output, val_summary)
    print(f"Wrote validation metrics to {val_metrics_output}")

    output_dir = Path(args.test_output_dir)
    for pred_path in args.test_predictions:
        rows = read_jsonl(pred_path)
        if not rows:
            print(f"[WARN] no rows loaded from {pred_path}; skipping")
            continue
        split_name = Path(pred_path).parent.name or Path(pred_path).stem
        output_path = output_dir / f"{split_name}_{method_name}_predictions.jsonl"
        ranked = rank_rows_with_model(model, rows, device=device, method_name=method_name, normalizer=normalizer)
        write_jsonl(output_path, ranked)
        print(f"Wrote test predictions to {output_path}")
        print_summary(split_name, ranked)


if __name__ == "__main__":
    main()
