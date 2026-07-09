import argparse
import csv
import json
from pathlib import Path

from src.vlm_grounding import safe_json_dump


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_variant(split_metrics: dict, variant_name: str):
    row = {"variant": variant_name}
    for task, metrics in split_metrics.items():
        for key, value in metrics.items():
            if key == "n":
                continue
            row[f"{task}.{key}"] = value
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_val", required=True)
    ap.add_argument("--sft_val", required=True)
    ap.add_argument("--selftrain_val", required=True)
    ap.add_argument("--base_testA", required=True)
    ap.add_argument("--sft_testA", required=True)
    ap.add_argument("--selftrain_testA", required=True)
    ap.add_argument("--base_testB", required=True)
    ap.add_argument("--sft_testB", required=True)
    ap.add_argument("--selftrain_testB", required=True)
    ap.add_argument("--output_dir", default="outputs/comparisons/qwen_grounding_sft_selftrain")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = {
        "val": {
            "base": load_json(args.base_val),
            "sft": load_json(args.sft_val),
            "selftrain": load_json(args.selftrain_val),
        },
        "testA": {
            "base": load_json(args.base_testA),
            "sft": load_json(args.sft_testA),
            "selftrain": load_json(args.selftrain_testA),
        },
        "testB": {
            "base": load_json(args.base_testB),
            "sft": load_json(args.sft_testB),
            "selftrain": load_json(args.selftrain_testB),
        },
    }
    safe_json_dump(output_dir / "comparison.json", comparison)

    csv_rows = []
    for split, split_data in comparison.items():
        for variant_name, metrics in split_data.items():
            row = {"split": split, **flatten_variant(metrics, variant_name)}
            csv_rows.append(row)
    fieldnames = sorted({k for row in csv_rows for k in row.keys()})
    with open(output_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    lines = ["# Qwen Grounding SFT vs Self-Training", ""]
    for split, split_data in comparison.items():
        lines.append(f"## {split}")
        lines.append("")
        lines.append("| Variant | Candidate Acc | Box Acc@0.5 | Box mean IoU | Format-valid | Verification F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for variant_name, metrics in split_data.items():
            cs = metrics.get("candidate_selection", {})
            bp = metrics.get("box_prediction", {})
            vf = metrics.get("candidate_verification", {})
            lines.append(
                f"| {variant_name} | {100*cs.get('candidate_accuracy', 0):.2f} | {100*bp.get('acc@0.5', 0):.2f} | {100*bp.get('mean_iou', 0):.2f} | {100*bp.get('format_valid_rate', 0):.2f} | {100*vf.get('f1', 0):.2f} |"
            )
        lines.append("")
    with open(output_dir / "comparison.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
