"""
Evaluate a trained model on the held-out 30% test set.

Usage:
  python evaluate.py --model cnn_vit
  python evaluate.py --model existing

Writes to results/:
  metrics_<model>.json           all metrics, per-class table, confusion matrix
  confusion_matrix_<model>.png
  roc_curves_<model>.png
"""

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np

from config import CLASS_LABELS, CLASS_NAMES, MODEL_TYPES, MODELS_DIR, RESULTS_DIR, metrics_path, model_path
from data.preprocessing import load_arrays, load_split
from metrics_utils import compute_metrics, roc_points


def plot_confusion(cm, model_type, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [CLASS_LABELS[c] for c in CLASS_NAMES]
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Confusion matrix - {MODEL_TYPES[model_type]}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc(y_true, y_prob, per_class, model_type, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for k, curve in enumerate(roc_points(y_true, y_prob, len(CLASS_NAMES))):
        if curve is None:
            continue
        name = CLASS_NAMES[k]
        ax.plot(curve[0], curve[1], label=f"{CLASS_LABELS[name]} (AUC = {per_class[name]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves (one-vs-rest) - {MODEL_TYPES[model_type]}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn_vit", choices=list(MODEL_TYPES))
    args = ap.parse_args()

    from model import input_preprocessor, load_trained_model

    split = load_split()
    pre = None if args.model != "existing" else input_preprocessor("existing")
    x_test, y_test = load_arrays(split["test"], pre)
    model = load_trained_model(model_path(args.model))
    y_prob = np.concatenate([
        model.predict(x_test[i:i + 64].astype("float32") / 255.0, verbose=0)
        for i in range(0, len(x_test), 64)
    ])

    metrics = compute_metrics(y_test, y_prob, CLASS_NAMES)
    metrics["model_type"] = args.model
    metrics["model_name"] = MODEL_TYPES[args.model]
    metrics["evaluated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta_file = os.path.join(MODELS_DIR, f"{args.model}_meta.json")
    if os.path.exists(meta_file):
        with open(meta_file) as fh:
            metrics["training"] = json.load(fh)

    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)
    with open(metrics_path(args.model), "w") as fh:
        json.dump(metrics, fh, indent=2)
    plot_confusion(metrics["confusion_matrix"], args.model,
                   os.path.join(RESULTS_DIR, "figures", f"confusion_matrix_{args.model}.png"))
    plot_roc(y_test, y_prob, metrics["per_class"], args.model,
             os.path.join(RESULTS_DIR, "figures", f"roc_curves_{args.model}.png"))

    print(f"\n=== {MODEL_TYPES[args.model]} - test set ({metrics['num_test_samples']} images) ===")
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "specificity_macro"):
        print(f"{key:<20} {metrics[key] * 100:6.2f}%")
    print(f"{'auc_macro':<20} {metrics['auc_macro']:.4f}")
    print("\nPer class:")
    for name, m in metrics["per_class"].items():
        print(f"  {CLASS_LABELS[name]:<20} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} Spec={m['specificity']:.3f} n={m['support']}")
    print(f"\nSaved {metrics_path(args.model)}")


if __name__ == "__main__":
    main()
