"""Threshold sweep (FPR-constrained), binary metrics, tables and timing."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def pick_threshold(y_val: np.ndarray, p_val: np.ndarray, max_fpr: float = 0.01):
    """Among thresholds with validation FPR <= max_fpr, take the highest F1 (fallback: max F1)."""
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    thr = np.r_[thr, 1.0]
    fpr = np.array([((p_val >= t) & (y_val == 0)).sum() / max((y_val == 0).sum(), 1) for t in thr])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    sweep = pd.DataFrame({"threshold": thr, "precision": prec, "recall": rec, "fpr": fpr, "f1": f1})
    ok = sweep[sweep["fpr"] <= max_fpr]
    best = ok.loc[ok["f1"].idxmax()] if len(ok) else sweep.loc[sweep["f1"].idxmax()]
    return float(best["threshold"]), sweep


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "PR-AUC": float(average_precision_score(y, p)),
        "ROC-AUC": float(roc_auc_score(y, p)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "Macro F1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "Weighted F1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "FPR": float(fp / max(fp + tn, 1)),
    }


def mean_std_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std over seeds, per model, for every numeric column."""
    metric_cols = [c for c in runs.columns if c not in ("model", "seed")]
    out = {}
    for model, g in runs.groupby("model"):
        out[model] = {
            c: f"{g[c].mean():.4f} ± {g[c].std(ddof=1):.4f}" if len(g) > 1 else f"{g[c].mean():.4f}"
            for c in metric_cols
        }
    return pd.DataFrame(out).T


def per_attack_recall(labels, p, thr) -> pd.Series:
    pred = (p >= thr).astype(int)
    return pd.Series(pred, index=labels.index).groupby(labels).mean()


def inference_ms_per_1000(pred_fn, X) -> float:
    t0 = time.perf_counter()
    pred_fn(X)
    return (time.perf_counter() - t0) * 1000.0 / max(len(X), 1) * 1000.0
