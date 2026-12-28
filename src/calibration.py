"""Calibration + abstention: the parts that make a classifier safe to
look at. A model that says "90% abnormal" should be right ~90% of those
times (calibration), and below a confidence floor it should say
"I don't know -- human review" instead of guessing (abstention).

Implemented from scratch on numpy: ECE, temperature scaling (fit by
grid search on validation NLL), coverage/accuracy trade-off curve.
"""
from __future__ import annotations
import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins=10) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    ece = 0.0
    for lo in np.linspace(0, 1, n_bins, endpoint=False):
        mask = (conf > lo) & (conf <= lo + 1 / n_bins)
        if mask.sum():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Single-parameter post-hoc calibration; cannot change accuracy,
    only honesty of the probabilities. Fit on VALIDATION, never test."""
    best_t, best_nll = 1.0, np.inf
    for t in np.concatenate([[0.5, 0.75], np.arange(1.0, 5.01, 0.25)]):
        probs = softmax(logits / t)
        nll = -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean()
        if nll < best_nll:
            best_t, best_nll = float(t), float(nll)
    return best_t


def abstention_curve(probs: np.ndarray, labels: np.ndarray,
                     thresholds=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """For each confidence floor: coverage (fraction answered) and
    accuracy on the answered subset. The clinical question is never
    just accuracy -- it is accuracy at a coverage you can staff."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    rows = []
    for t in thresholds:
        mask = conf >= t
        rows.append({
            "threshold": t,
            "coverage": round(float(mask.mean()), 4),
            "accuracy_on_answered": round(float(correct[mask].mean()), 4)
            if mask.sum() else None,
            "referred_to_human": int((~mask).sum()),
        })
    return rows


def slice_metrics(probs: np.ndarray, labels: np.ndarray,
                  groups: np.ndarray) -> dict:
    """Accuracy per subgroup (e.g. acquisition contrast band). A single
    headline number hides the slice where the model fails."""
    pred = probs.argmax(axis=1)
    return {str(g): {"n": int((groups == g).sum()),
                     "accuracy": round(float((pred[groups == g]
                                               == labels[groups == g]).mean()), 4)}
            for g in sorted(set(groups.tolist()))}
