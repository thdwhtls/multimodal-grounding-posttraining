import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import ensure_dir


SPLITS = ["val", "testA", "testB"]
SPLIT_LABELS = ["Val", "TestA", "TestB"]
VARIANT_LABELS = {
    "base": "Base",
    "sft": "SFT",
    "selftrain": "RS-SFT",
}
COLORS = {
    "base": "#8a8f98",
    "sft": "#2f7ed8",
    "selftrain": "#0f9f6e",
}


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def metric_values(comparison: dict, task: str, metric: str, variant: str):
    return [comparison[split][variant][task][metric] * 100.0 for split in SPLITS]


def annotate_bars(ax, bars, fmt="{:.1f}", y_offset=0.7, fontsize=8):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + y_offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def build_qwen_results_figure(comparison: dict, paired_stats: dict, output_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), dpi=170)
    x = list(range(len(SPLITS)))
    width = 0.24

    panels = [
        ("candidate_selection", "selected_box_acc@0.5", "Candidate Selection\nSelected-box Acc@0.5", ["sft", "selftrain"]),
        ("box_prediction", "acc@0.5", "Direct Box Prediction\nAcc@0.5", ["base", "sft", "selftrain"]),
        ("candidate_verification", "f1", "Candidate Verification\nF1", ["base", "sft", "selftrain"]),
    ]

    for ax, (task, metric, title, variants) in zip(axes, panels):
        offsets = [0.0] if len(variants) == 1 else [width * (i - (len(variants) - 1) / 2) for i in range(len(variants))]
        for variant, offset in zip(variants, offsets):
            values = metric_values(comparison, task, metric, variant)
            bars = ax.bar(
                [i + offset for i in x],
                values,
                width,
                label=VARIANT_LABELS[variant],
                color=COLORS[variant],
            )
            annotate_bars(ax, bars)

        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xticks(x, SPLIT_LABELS)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle="--", alpha=0.22)
        ax.tick_params(axis="both", labelsize=9)

    rs_deltas = {
        (row["split"], row["metric"]): row
        for row in paired_stats.get("results", [])
    }
    ax = axes[0]
    sft_vals = metric_values(comparison, "candidate_selection", "selected_box_acc@0.5", "sft")
    rs_vals = metric_values(comparison, "candidate_selection", "selected_box_acc@0.5", "selftrain")
    for i, split in enumerate(SPLITS):
        row = rs_deltas.get((split, "selected_box_acc@0.5"), {})
        delta = row.get("delta_pp", rs_vals[i] - sft_vals[i])
        p_value = row.get("mcnemar_p")
        label = f"+{delta:.1f}pp"
        if p_value is not None and p_value < 0.01:
            label += "\np<0.01"
        y = max(sft_vals[i], rs_vals[i]) + 6.0
        ax.text(i, y, label, ha="center", va="bottom", fontsize=9, color="#0b6b3a", fontweight="bold")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Qwen2.5-VL Grounding: Multitask SFT and Rejection-Sampling Augmentation", y=1.11, fontsize=15)
    fig.text(
        0.5,
        0.02,
        "Metrics are computed on task-specific held-out RefCOCO subsets. RS-SFT uses IoU-verifier accepted pseudo-labels.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def build_rollout_figure(rollout_manifest: dict, sft_manifest: dict, output_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=170)

    total = int(rollout_manifest["rollout_total"])
    format_valid = int(round(total * float(rollout_manifest["format_valid_rate"])))
    accepted = int(rollout_manifest["accepted_count"])
    mixed = int(rollout_manifest["mixed_train_count"])
    original = int(sft_manifest["train_rows"])

    funnel_labels = ["Generated\nrollouts", "Format-valid\noutputs", "Accepted\npseudo-labels", "Mixed SFT\ntraining rows"]
    funnel_values = [total, format_valid, accepted, mixed]
    funnel_colors = ["#5b677a", "#3b82f6", "#0f9f6e", "#f59e0b"]
    bars = axes[0].bar(funnel_labels, funnel_values, color=funnel_colors, width=0.62)
    axes[0].set_title("Verifier-Guided Filtering", fontsize=12, pad=10)
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", linestyle="--", alpha=0.22)
    for bar, value in zip(bars, funnel_values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value + max(funnel_values) * 0.025,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].text(
        2,
        accepted + max(funnel_values) * 0.16,
        f"acceptance={100*rollout_manifest['acceptance_rate']:.2f}%\nmean IoU={rollout_manifest['accepted_iou']['mean']:.4f}",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#0b6b3a",
        fontweight="bold",
    )

    rejection = rollout_manifest["rejection_reason_distribution"]
    reason_order = ["low_iou", "deduped_lower_iou", "invalid_index", "invalid_box_format"]
    reason_labels = ["Low IoU", "Deduped\nlower-IoU", "Invalid\nindex", "Invalid\nbox format"]
    reason_values = [int(rejection.get(reason, 0)) for reason in reason_order]
    wedges, _, autotexts = axes[1].pie(
        reason_values,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 2 else "",
        startangle=90,
        colors=["#d95f5f", "#7c8db5", "#f59e0b", "#b7791f"],
        textprops={"fontsize": 9},
    )
    for text in autotexts:
        text.set_color("white")
        text.set_fontweight("bold")
        text.set_fontsize(8)
    axes[1].set_title("Rejected Rollout Reasons", fontsize=12, pad=10)
    legend_labels = [f"{label.replace(chr(10), ' ')}: {value:,}" for label, value in zip(reason_labels, reason_values)]
    axes[1].legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(0.96, 0.5), frameon=False, fontsize=9)

    fig.suptitle("Qwen Self-Training Data Recipe", y=1.04, fontsize=15)
    fig.text(
        0.5,
        0.02,
        f"Original SFT rows: {original:,}; accepted pseudo-labels are mixed with original supervision to form {mixed:,} rows.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", default="outputs/comparisons/qwen_grounding_sft_selftrain/comparison.json")
    ap.add_argument("--paired_stats", default="outputs/comparisons/qwen_grounding_sft_selftrain/paired_candidate_stats.json")
    ap.add_argument("--rollout_manifest", default="data/processed/grounding_selftrain/rollout_manifest.json")
    ap.add_argument("--sft_manifest", default="outputs/checkpoints/qwen25vl_grounding_sft/train_manifest.json")
    ap.add_argument("--output_dir", default="assets/readme")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    comparison = load_json(args.comparison)
    paired_stats = load_json(args.paired_stats)
    rollout_manifest = load_json(args.rollout_manifest)
    sft_manifest = load_json(args.sft_manifest)

    build_qwen_results_figure(comparison, paired_stats, output_dir / "qwen_results.png")
    build_rollout_figure(rollout_manifest, sft_manifest, output_dir / "qwen_rollout_filtering.png")
    print(f"Wrote {output_dir / 'qwen_results.png'}")
    print(f"Wrote {output_dir / 'qwen_rollout_filtering.png'}")


if __name__ == "__main__":
    main()
