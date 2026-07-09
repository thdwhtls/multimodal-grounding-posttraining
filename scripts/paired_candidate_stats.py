import argparse
import json
import math
from pathlib import Path
from typing import Any

from src.utils import ensure_dir, read_jsonl

SPLITS = ["val", "testA", "testB"]
METRICS = ["candidate_accuracy", "selected_box_acc@0.5"]


def find_prediction_file(root: Path, model: str, split: str) -> Path:
    directory = root / model / split
    files = sorted(directory.glob("*predictions.jsonl"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected exactly one prediction JSONL under {directory}, found {len(files)}: {files}")
    return files[0]


def candidate_rows_by_source_id(path: Path) -> dict[str, dict[str, Any]]:
    rows = [r for r in read_jsonl(path) if r.get("task_type") == "candidate_selection"]
    out: dict[str, dict[str, Any]] = {}
    dupes: list[str] = []
    for row in rows:
        sid = row.get("source_id")
        if not sid:
            raise ValueError(f"Missing source_id in {path}")
        if sid in out:
            dupes.append(sid)
        out[sid] = row
    if dupes:
        raise ValueError(f"Duplicate source_id in {path}: {sorted(set(dupes))[:10]}")
    return out


def _metadata_key(row: dict[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata") or {}
    return {
        "correct_candidate_index": meta.get("correct_candidate_index"),
        "gt_box_1000": meta.get("gt_box_1000"),
        "candidate_boxes_1000": meta.get("candidate_boxes_1000"),
    }


def align_rows(sft: dict[str, dict[str, Any]], rs: dict[str, dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    sft_ids = set(sft)
    rs_ids = set(rs)
    missing_rs = sorted(sft_ids - rs_ids)
    missing_sft = sorted(rs_ids - sft_ids)
    if missing_rs or missing_sft:
        raise ValueError(f"source_id mismatch: missing in RS={missing_rs[:10]}, missing in SFT={missing_sft[:10]}")
    pairs = []
    for sid in sorted(sft_ids):
        left = sft[sid]
        right = rs[sid]
        for key in ["image_id", "expression"]:
            if left.get(key) != right.get(key):
                raise ValueError(f"Mismatched {key} for source_id={sid}: {left.get(key)!r} vs {right.get(key)!r}")
        if _metadata_key(left) != _metadata_key(right):
            raise ValueError(f"Mismatched GT/candidate metadata for source_id={sid}")
        pairs.append((left, right))
    return pairs


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * cdf)


def paired_metric_stats(pairs: list[tuple[dict[str, Any], dict[str, Any]]], metric: str) -> dict[str, Any]:
    wins = losses = ties = 0
    sft_sum = rs_sum = 0
    for sft_row, rs_row in pairs:
        sft_ok = float(sft_row.get(metric, 0.0)) >= 0.5
        rs_ok = float(rs_row.get(metric, 0.0)) >= 0.5
        sft_sum += int(sft_ok)
        rs_sum += int(rs_ok)
        if (not sft_ok) and rs_ok:
            wins += 1
        elif sft_ok and (not rs_ok):
            losses += 1
        else:
            ties += 1
    n = len(pairs)
    sft_acc = sft_sum / n if n else 0.0
    rs_acc = rs_sum / n if n else 0.0
    return {
        "n": n,
        "sft": sft_acc,
        "rs": rs_acc,
        "delta_pp": (rs_acc - sft_acc) * 100.0,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "mcnemar_p": exact_mcnemar_p(wins, losses),
    }


def compute_all(root: Path) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    paths: dict[str, dict[str, str]] = {}
    results: list[dict[str, Any]] = []
    for split in SPLITS:
        sft_path = find_prediction_file(root, "sft", split)
        rs_path = find_prediction_file(root, "rs_augmented_sft", split)
        paths[split] = {"sft": str(sft_path), "rs_augmented_sft": str(rs_path)}
        pairs = align_rows(candidate_rows_by_source_id(sft_path), candidate_rows_by_source_id(rs_path))
        for metric in METRICS:
            results.append({"split": split, "metric": metric, **paired_metric_stats(pairs, metric)})
    return paths, results


def markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Split | Metric | N | SFT | RS | Delta | Wins | Losses | Ties | McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['split']} | {row['metric']} | {row['n']} | {row['sft']:.4f} | {row['rs']:.4f} | "
            f"{row['delta_pp']:+.2f} pp | {row['wins']} | {row['losses']} | {row['ties']} | {row['mcnemar_p']:.6g} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/evals/qwen_grounding")
    parser.add_argument("--output_dir", default="outputs/comparisons/qwen_grounding_sft_selftrain")
    args = parser.parse_args()
    prediction_files, results = compute_all(Path(args.root))
    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    payload = {"prediction_files": prediction_files, "results": results}
    (out_dir / "paired_candidate_stats.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = markdown_table(results)
    (out_dir / "paired_candidate_stats.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
