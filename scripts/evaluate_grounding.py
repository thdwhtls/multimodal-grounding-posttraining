import argparse
from collections import defaultdict

from src.metrics import summarize_predictions
from src.utils import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", default=["data/outputs/baseline_full_expr_predictions.jsonl", "data/outputs/rerank_predictions.jsonl"])
    args = ap.parse_args()
    groups = defaultdict(list)
    for path in args.predictions:
        for row in read_jsonl(path):
            groups[row.get("method", path)].append(row)
    print(f"{'Method':35s} {'Acc@0.5':>10s} {'mean IoU':>10s} {'candidate recall@5':>20s} {'N':>6s}")
    for method, rows in groups.items():
        s = summarize_predictions(rows)
        # candidate_recall@5 is computed for every method (including the full-
        # expression baseline) as long as predictions carry the field; only
        # show "/" when a row genuinely lacks it (e.g. older prediction files).
        has_recall = any("candidate_recall@5" in r for r in rows)
        recall = f"{100*s['candidate_recall@5']:.2f}" if has_recall else "/"
        print(f"{method:35s} {100*s['acc@0.5']:10.2f} {100*s['mean_iou']:10.2f} {recall:>20s} {s['n']:6d}")



if __name__ == "__main__":
    main()