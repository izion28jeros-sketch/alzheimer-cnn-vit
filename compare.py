"""
Build the comparison table (Table 4.8) and bar chart (Figure 4.8) from the
real evaluation results, plus the dataset split table (Table 4.4).

Usage:
  python compare.py                      # proposed CNN-ViT vs existing Inception V3
  python compare.py --baseline cnn       # proposed CNN-ViT vs baseline CNN

Writes to results/:
  comparison_<baseline>.csv / .md        Table 4.8
  comparison_<baseline>.png              Figure 4.8
  dataset_split.md                       Table 4.4
"""

import argparse
import csv
import json
import os

from config import CLASS_LABELS, CLASS_NAMES, MODEL_TYPES, RESULTS_DIR, metrics_path

ROWS = [
    ("Accuracy", "accuracy", True),
    ("Precision (macro)", "precision_macro", True),
    ("Recall / Sensitivity (macro)", "recall_macro", True),
    ("F1-Score (macro)", "f1_macro", True),
    ("Specificity (macro)", "specificity_macro", True),
    ("AUC (macro, one-vs-rest)", "auc_macro", False),
]


def load(model_type):
    path = metrics_path(model_type)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found - run: python evaluate.py --model {model_type}")
    with open(path) as fh:
        return json.load(fh)


def fmt(value, pct):
    return f"{value * 100:.2f}%" if pct else f"{value:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="existing", choices=["existing", "cnn_vit_scratch"])
    args = ap.parse_args()

    base, prop = load(args.baseline), load("cnn_vit")
    base_name, prop_name = MODEL_TYPES[args.baseline], MODEL_TYPES["cnn_vit"]

    table = []
    for label, key, pct in ROWS:
        diff = prop[key] - base[key]
        diff_txt = f"{diff * 100:+.2f} pp" if pct else f"{diff:+.4f}"
        table.append([label, fmt(base[key], pct), fmt(prop[key], pct), diff_txt])

    stem = os.path.join(RESULTS_DIR, f"comparison_{args.baseline}")
    header = ["Performance metric", base_name, prop_name, "Difference"]
    with open(stem + ".csv", "w", newline="") as fh:
        csv.writer(fh).writerows([header] + table)
    with open(stem + ".md", "w") as fh:
        fh.write("| S/N | " + " | ".join(header) + " |\n|---|---|---|---|---|\n")
        for i, row in enumerate(table, 1):
            fh.write(f"| {i} | " + " | ".join(row) + " |\n")
        fh.write(f"\nTest set: {prop['num_test_samples']} images (same split for both models). "
                 "pp = percentage points.\n")

    # ---- Figure 4.8 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity", "AUC (x100)"]
    keys = [k for _, k, _ in ROWS]
    b = [base[k] * 100 for k in keys]
    p = [prop[k] * 100 for k in keys]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars_b = ax.bar(x - w / 2, b, w, label=base_name, color="#4C78A8")
    bars_p = ax.bar(x + w / 2, p, w, label=prop_name, color="#54A24B")
    for bars in (bars_b, bars_p):
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Score (%)")
    ax.set_title("Performance comparison on the held-out test set")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)
    fig.savefig(os.path.join(RESULTS_DIR, "figures", f"comparison_{args.baseline}.png"), dpi=150)
    plt.close(fig)

    # ---- Table 4.4 ----
    split = prop.get("training", {}).get("split_summary")
    if split:
        with open(os.path.join(RESULTS_DIR, "dataset_split.md"), "w") as fh:
            fh.write("| Class | Training | Validation | Testing | Total |\n|---|---|---|---|---|\n")
            for c in CLASS_NAMES + ["total"]:
                tr, va, te = split["train"][c], split["val"][c], split["test"][c]
                name = CLASS_LABELS.get(c, "Total")
                fh.write(f"| {name} | {tr} | {va} | {te} | {tr + va + te} |\n")

    print(open(stem + ".md").read())
    print(f"Saved {stem}.csv, {stem}.md and results/figures/comparison_{args.baseline}.png")


if __name__ == "__main__":
    main()
