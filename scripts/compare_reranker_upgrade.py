import argparse
import json
from pathlib import Path

from scripts.compare_paired import mcnemar
from src.metrics import summarize_predictions
from src.utils import read_jsonl


def same_category_multi_object(row):
    labels = [str(c.get("label") or "").strip().lower() for c in row.get("candidates") or []]
    labels = [x for x in labels if x]
    return any(labels.count(label) > 1 for label in set(labels))


def paired(a_rows, b_rows):
    a = {r["id"]: r for r in a_rows}
    b = {r["id"]: r for r in b_rows}
    common = sorted(set(a) & set(b))
    helped = hurt = tie = 0
    for sid in common:
        ac = bool(a[sid].get("correct@0.5"))
        bc = bool(b[sid].get("correct@0.5"))
        if ac == bc:
            tie += 1
        elif bc:
            helped += 1
        else:
            hurt += 1
    chi2, p = mcnemar(helped, hurt)
    return {
        "n_paired": len(common),
        "win": helped,
        "loss": hurt,
        "tie": tie,
        "net_gain": helped - hurt,
        "mcnemar_chi2": chi2,
        "mcnemar_p_value": p,
    }


def subset_rows(rows, subset):
    if subset == "overall":
        return rows
    if subset == "spatial":
        return [r for r in rows if r.get("has_spatial_word")]
    if subset == "color_attribute":
        return [r for r in rows if r.get("has_color_word")]
    if subset == "same_category_multi_object":
        selected = [r for r in rows if same_category_multi_object(r)]
        return selected if selected else None
    raise ValueError(subset)


def method_report(adaptive_rows, method_rows):
    report = {}
    base_all = summarize_predictions(adaptive_rows)
    method_all = summarize_predictions(method_rows)
    for subset in ["overall", "spatial", "color_attribute", "same_category_multi_object"]:
        base_subset = subset_rows(adaptive_rows, subset)
        method_subset = subset_rows(method_rows, subset)
        if base_subset is None or method_subset is None:
            report[subset] = {"available": False, "reason": "required labels/duplicate categories unavailable"}
            continue
        base = summarize_predictions(base_subset)
        current = summarize_predictions(method_subset)
        report[subset] = {
            "available": True,
            "adaptive": base,
            "method": current,
            "delta_acc_pp_vs_adaptive": 100 * (current["acc@0.5"] - base["acc@0.5"]),
            "delta_mean_iou_pp_vs_adaptive": 100 * (current["mean_iou"] - base["mean_iou"]),
        }
    report["paired_vs_adaptive"] = paired(adaptive_rows, method_rows)
    report["relative_delta_vs_adaptive"] = {
        "acc_pp": 100 * (method_all["acc@0.5"] - base_all["acc@0.5"]),
        "mean_iou_pp": 100 * (method_all["mean_iou"] - base_all["mean_iou"]),
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Build comparison report for adaptive baseline vs lightweight MLP reranker variants.")
    ap.add_argument("--adaptive_val", required=True)
    ap.add_argument("--mlp_val", nargs="+", required=True)
    ap.add_argument("--adaptive_testA", default=None)
    ap.add_argument("--mlp_testA", nargs="*", default=[])
    ap.add_argument("--adaptive_testB", default=None)
    ap.add_argument("--mlp_testB", nargs="*", default=[])
    ap.add_argument("--output", default="data/outputs/lightweight_reranker_upgrade/comparison.json")
    args = ap.parse_args()

    report = {"splits": {}}
    split_specs = [
        ("val", args.adaptive_val, args.mlp_val),
        ("testA", args.adaptive_testA, args.mlp_testA),
        ("testB", args.adaptive_testB, args.mlp_testB),
    ]
    for split, adaptive_path, method_paths in split_specs:
        if not adaptive_path:
            report["splits"][split] = {"available": False, "reason": "adaptive predictions not provided"}
            continue
        adaptive_rows = read_jsonl(adaptive_path)
        if not adaptive_rows:
            report["splits"][split] = {"available": False, "reason": f"no rows in {adaptive_path}"}
            continue
        split_report = {"adaptive_path": adaptive_path, "methods": {}}
        for path in method_paths:
            rows = read_jsonl(path)
            if not rows:
                split_report["methods"][path] = {"available": False, "reason": "empty or missing predictions"}
                continue
            method_name = rows[0].get("method", Path(path).stem)
            split_report["methods"][method_name] = {"path": path, **method_report(adaptive_rows, rows)}
        report["splits"][split] = split_report

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Wrote comparison report to {args.output}")


if __name__ == "__main__":
    main()
