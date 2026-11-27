"""Multiclass classification metrics computed with NumPy (no scikit-learn)."""
import numpy as np


def confusion(y_true, y_pred, classes):
    """Confusion matrix [C, C]: rows = true label, columns = prediction."""
    m = np.zeros((classes, classes), dtype=int)
    np.add.at(m, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return m


def report(y_true, y_pred, classes):
    """Accuracy, per-class precision/recall/F1 and macro-F1. A zero denominator gives a score of 0."""
    cm = confusion(y_true, y_pred, classes)
    tp = np.diag(cm).astype(float)
    pred_n, true_n = cm.sum(axis=0), cm.sum(axis=1)
    precision = np.divide(tp, pred_n, out=np.zeros(classes), where=pred_n > 0)
    recall = np.divide(tp, true_n, out=np.zeros(classes), where=true_n > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(classes), where=denom > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "precision": precision.tolist(), "recall": recall.tolist(),
            "f1": f1.tolist(), "macro_f1": float(f1.mean()), "confusion": cm.tolist()}
