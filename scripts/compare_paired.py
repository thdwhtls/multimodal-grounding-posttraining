"""Paired significance test between two prediction files (e.g. baseline vs
rerank) evaluated on the *same* sample ids. This is what should be reported
alongside plain accuracy numbers whenever a method change is claimed to be an
improvement, because it accounts for the fact that both methods are scored on
the same items rather than independent samples.

McNemar's test (with continuity correction) is used because we only care
about the 2x2 table of "A correct/B correct" per paired item:

                B correct   B wrong
    A correct     n11         n10  (= hurt: A right, B wrong)
    A wrong       n01         n00  (= helped: A wrong, B right)

Only the discordant pairs (n10, n01) carry information about whether B is
systematically better or worse than A; n11/n00 (both right or both wrong)
don't move the needle. We report:

  helped_count = n01 (A wrong -> B right)
  hurt_count   = n10 (A right -> B wrong)
  net_gain     = helped_count - hurt_count
  mcnemar chi2 (continuity-corrected) and p-value

No scipy dependency: for df=1, the chi-square survival function has a closed
form P(chi2(1) > x) = erfc(sqrt(x/2)), derived from chi2(1) being the square
of a standard normal.
"""

import argparse
import json
import math

from src.utils import read_jsonl



def mcnemar(helped: int, hurt: int):
    """Continuity-corrected McNemar chi2 and closed-form p-value (df=1)."""
    n = helped + hurt
    if n == 0:
        return 0.0, 1.0
    chi2 = ((abs(helped - hurt) - 1) ** 2) / n
    p = math.erfc(math.sqrt(chi2 / 2))
    return chi2, p


def main():
    ap = argparse.ArgumentParser(description="Paired comparison (McNemar test) between two prediction files matched by id.")
    ap.add_argument("--pred_a", required=True, help="e.g. baseline_full_expr_predictions.jsonl")
    ap.add_argument("--pred_b", required=True, help="e.g. rerank_predictions.jsonl")
    ap.add_argument("--label_a", default=None)
    ap.add_argument("--label_b", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    rows_a = {r["id"]: r for r in read_jsonl(args.pred_a)}
    rows_b = {r["id"]: r for r in read_jsonl(args.pred_b)}
    common_ids = sorted(set(rows_a) & set(rows_b))
    if not common_ids:
        raise RuntimeError(
            f"No common sample ids between {args.pred_a} ({len(rows_a)} rows) and {args.pred_b} ({len(rows_b)} rows). "
            "Paired tests require both files to be predictions over the same subset/ids."
        )
    missing_a = set(rows_b) - set(rows_a)
    missing_b = set(rows_a) - set(rows_b)
    if missing_a or missing_b:
        print(f"[WARN] {len(missing_a)} ids only in pred_b, {len(missing_b)} ids only in pred_a; comparing on {len(common_ids)} common ids only.")

    helped, hurt, both_right, both_wrong = 0, 0, 0, 0
    helped_ids, hurt_ids = [], []
    for i in common_ids:
        a_correct = bool(rows_a[i].get("correct@0.5"))
        b_correct = bool(rows_b[i].get("correct@0.5"))
        if a_correct and b_correct:
            both_right += 1
        elif not a_correct and not b_correct:
            both_wrong += 1
        elif not a_correct and b_correct:
            helped += 1
            helped_ids.append(i)
        else:
            hurt += 1
            hurt_ids.append(i)

    chi2, p_value = mcnemar(helped, hurt)
    label_a = args.label_a or args.pred_a
    label_b = args.label_b or args.pred_b
    n = len(common_ids)
    acc_a = (both_right + hurt) / n
    acc_b = (both_right + helped) / n

    result = {
        "pred_a": args.pred_a,
        "pred_b": args.pred_b,
        "label_a": label_a,
        "label_b": label_b,
        "n_paired": n,
        "acc@0.5_a": acc_a,
        "acc@0.5_b": acc_b,
        "delta_pp": (acc_b - acc_a) * 100,
        "both_right": both_right,
        "both_wrong": both_wrong,
        "helped_count": helped,
        "hurt_count": hurt,
        "net_gain": helped - hurt,
        "mcnemar_chi2": chi2,
        "mcnemar_p_value": p_value,
        "significant_at_0.05": p_value < 0.05,
        "helped_ids_sample": helped_ids[:20],
        "hurt_ids_sample": hurt_ids[:20],
    }

    print(f"Paired comparison: {label_a}  vs  {label_b}  (n={n})")
    print(f"  acc@0.5: {100*acc_a:.2f} -> {100*acc_b:.2f}  (delta = {result['delta_pp']:+.2f} pp)")
    print(f"  helped_count (A wrong -> B right) = {helped}")
    print(f"  hurt_count   (A right -> B wrong) = {hurt}")
    print(f"  net_gain = {result['net_gain']}")
    print(f"  McNemar chi2 = {chi2:.4f}, p-value = {p_value:.4f} ({'significant' if p_value < 0.05 else 'NOT significant'} at alpha=0.05)")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Wrote paired comparison to {args.output}")


if __name__ == "__main__":
    main()
