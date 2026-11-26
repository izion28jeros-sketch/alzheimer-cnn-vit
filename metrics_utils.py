"""
Evaluation metrics (no TensorFlow needed - pure NumPy / scikit-learn).

Multi-class definitions used in the dissertation:
  - Precision, recall (sensitivity) and F1 are macro-averaged: computed per
    class, then averaged with equal weight, so the small Moderate Demented
    class counts as much as the large Non-Demented class.
  - Specificity per class = TN / (TN + FP), treating that class as positive
    and all others as negative (one-vs-rest); reported as the macro average.
  - AUC = macro-averaged one-vs-rest area under the ROC curve.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)


def compute_metrics(y_true, y_prob, class_names):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    total = cm.sum()
    specificity, auc = [], []
    for k in labels:
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = total - tp - fp - fn
        specificity.append(tn / (tn + fp) if (tn + fp) else 0.0)
        y_bin = (y_true == k).astype(int)
        auc.append(roc_auc_score(y_bin, y_prob[:, k]) if 0 < y_bin.sum() < len(y_bin) else float("nan"))

    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "specificity": float(specificity[i]),
            "auc": float(auc[i]),
            "support": int(cm[i, :].sum()),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "specificity_macro": float(np.mean(specificity)),
        "auc_macro": float(np.nanmean(auc)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "num_test_samples": int(len(y_true)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def roc_points(y_true, y_prob, num_classes):
    y_true = np.asarray(y_true)
    curves = []
    for k in range(num_classes):
        y_bin = (y_true == k).astype(int)
        if 0 < y_bin.sum() < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, np.asarray(y_prob)[:, k])
            curves.append((fpr, tpr))
        else:
            curves.append(None)
    return curves
