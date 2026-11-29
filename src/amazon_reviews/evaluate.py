"""Stratified K-fold cross-validation and classification reports shared by both classifiers."""
import time
from collections.abc import Callable

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

TARGET_NAMES = ["negative", "positive"]


def binary_metrics(y_true: np.ndarray, p_positive: np.ndarray) -> dict:
    """Accuracy, precision, recall, F1 (positive class and macro) and ROC AUC."""
    y_pred = (p_positive >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p_positive)),
    }


def report(y_true: np.ndarray, p_positive: np.ndarray) -> dict:
    """sklearn classification report (dict + text), confusion matrix and binary metrics."""
    y_pred = (p_positive >= 0.5).astype(int)
    return {
        "metrics": binary_metrics(y_true, p_positive),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=TARGET_NAMES, output_dict=True,
            zero_division=0, digits=4),
        "classification_report_text": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=TARGET_NAMES, zero_division=0,
            digits=4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def cross_validate(fit_predict: Callable[[list[str], np.ndarray, list[str]], np.ndarray],
                   texts: list[str], labels: np.ndarray, k: int = 5, seed: int = 42,
                   log: Callable[[str], None] = print) -> dict:
    """Stratified K-fold CV. `fit_predict(train_texts, train_labels, val_texts)` must fit a fresh
    model and return P(positive) for val_texts. Returns per-fold metrics and their mean/sd."""
    texts = np.asarray(texts, dtype=object)
    labels = np.asarray(labels)
    folds = []
    for i, (tr, va) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed)
                                 .split(texts, labels)):
        start = time.perf_counter()
        p = fit_predict(list(texts[tr]), labels[tr], list(texts[va]))
        m = binary_metrics(labels[va], p)
        m["seconds"] = time.perf_counter() - start
        m["n_train"], m["n_val"] = int(len(tr)), int(len(va))
        folds.append(m)
        log(f"  fold {i + 1}/{k}: acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
            f"({m['seconds']:.0f}s)")
    keys = [key for key in folds[0] if key not in {"n_train", "n_val"}]
    summary = {key: {"mean": float(np.mean([f[key] for f in folds])),
                     "sd": float(np.std([f[key] for f in folds], ddof=1))} for key in keys}
    return {"k": k, "seed": seed, "folds": folds, "summary": summary}
