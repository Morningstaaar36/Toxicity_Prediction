"""Shared metrics and prediction loading for the baseline scorer."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

def compute_metrics(y_true, y_pred, y_prob, score_raw=None):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    # Threshold-free metrics prefer the raw, un-squashed score when it is usable:
    # Platt scaling and sigmoid saturation can reorder ties in `prob`, and AUROC /
    # AUPRC only care about the ranking. Falls back to `prob` otherwise.
    ranker = y_prob
    if score_raw is not None:
        s = np.asarray(score_raw, dtype=float)
        if s.shape == y_prob.shape and np.all(np.isfinite(s)):
            ranker = s

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, ranker)),
        "auprc": float(average_precision_score(y_true, ranker)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

def read_preds_csv(path, smiles_col="smiles_standarized", prob_col="label",
                   score_col=None, pred_col=None):
    """Read one baseline's own prediction file into (smiles, prob, score_raw, pred)."""
    df = pd.read_csv(path)
    smiles = df[smiles_col].astype(str).tolist()
    prob = df[prob_col].to_numpy(dtype=float)
    score = df[score_col].to_numpy(dtype=float) if score_col and score_col in df.columns else None
    pred = df[pred_col].to_numpy(dtype=int) if pred_col and pred_col in df.columns else None
    return smiles, prob, score, pred
