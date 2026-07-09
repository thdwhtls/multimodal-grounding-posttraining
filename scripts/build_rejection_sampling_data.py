import argparse
import json
from pathlib import Path

from src.utils import ensure_dir, read_jsonl, write_jsonl
from src.vlm_grounding import (
    dedupe_accepted_rollouts,
    mix_selftrain_data,
    rejection_reason_counts,
    safe_json_dump,
    select_best_rollout_per_prompt,
    task_type_counts,
)


def convert_accepted_to_sft_rows(accepted_rows: list[dict], original_train_rows: list[dict]) -> list[dict]:
    original_map = {r["source_id"]: r for r in original_train_rows}
    out = []
    for row in accepted_rows:
        base = original_map.get(row["source_id"])
        if base is None:
            continue
        item = dict(base)
        item["answer"] = row["answer"]
        item["selftrain_source"] = {
            "prediction": row.get("prediction"),
            "iou": row.get("iou"),
            "task_type": row.get("task_type"),
        }
        out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--rollouts_jsonl", required=True)
    ap.add_argument("--output_dir", default="data/processed/grounding_selftrain")
    ap.add_argument("--max_selftrain_ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model_name_or_path", default=None)
    ap.add_argument("--adapter_path", default=None)
    args = ap.parse_args()

    train_rows = read_jsonl(args.train_jsonl)
    rollouts = read_jsonl(args.rollouts_jsonl)
    accepted, rejected = select_best_rollout_per_prompt(rollouts)
    accepted = dedupe_accepted_rollouts(accepted)
    accepted_sft = convert_accepted_to_sft_rows(accepted, train_rows)
    mixed_train = mix_selftrain_data(train_rows, accepted_sft, max_selftrain_ratio=args.max_selftrain_ratio, seed=args.seed)

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    write_jsonl(out_dir / "accepted.jsonl", accepted)
    write_jsonl(out_dir / "rejected.jsonl", rejected)
    write_jsonl(out_dir / "mixed_train.jsonl", mixed_train)

    ious = [float(r.get("iou", 0.0)) for r in accepted]
    valid_format = sum(1 for r in rollouts if r.get("reject_reason") not in {"invalid_box_format", "invalid_index"})
    manifest = {
        "seed": args.seed,
        "rollout_total": len(rollouts),
        "format_valid_rate": valid_format / max(1, len(rollouts)),
        "accepted_count": len(accepted),
        "acceptance_rate": len(accepted) / max(1, len(rollouts)),
        "accepted_iou": {
            "count": len(ious),
            "mean": sum(ious) / max(1, len(ious)),
            "max": max(ious) if ious else 0.0,
        },
        "rejection_reason_distribution": rejection_reason_counts(rejected),
        "task_type_distribution": task_type_counts(rollouts),
        "mixed_train_count": len(mixed_train),
        "model_name_or_path": args.model_name_or_path,
        "adapter_path": args.adapter_path,
    }
    safe_json_dump(out_dir / "rollout_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
