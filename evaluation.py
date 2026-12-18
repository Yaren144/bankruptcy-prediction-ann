"""Shared evaluation: every model (LR, RF, MLP-1, MLP-2) is scored with the same functions."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix, precision_recall_curve)


def choose_threshold(y_val, p_val):
    """Decision threshold = value that maximizes F1 on the VALIDATION set (test is never used)."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def evaluate(y, p, thr):
    """Threshold-free metrics (PR-AUC, ROC-AUC) + metrics at the chosen threshold."""
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "PR_AUC": average_precision_score(y, p),
        "ROC_AUC": roc_auc_score(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "TP": int(tp), "FP_false_alarms": int(fp), "FN_missed": int(fn), "TN": int(tn),
        "threshold": thr,
    }
