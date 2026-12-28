"""Ablations on synthetic data: what each safety piece actually buys.

Same fast numpy logistic model as leakage_demo (no torch needed):
  1. split strategy   leaky image split vs patient split
  2. calibration      ECE before vs after temperature scaling (fit on val)
  3. abstention       coverage / accuracy at confidence floors
  4. near-duplicates  dHash audit hits across the patient split

Every number is synthetic-pipeline behaviour, never diagnostic accuracy.
Run: python -m scripts.ablations
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scripts.leakage_demo import features
from src.calibration import (abstention_curve, expected_calibration_error,
                             fit_temperature, softmax)
from src.data import (audit_near_duplicates, leaky_image_split,
                      make_synthetic, patient_split)


def fit_logits(train, *others, epochs=300, lr=0.5):
    """Logistic regression returning 2-class logits for each other split."""
    x, y = features(train), np.array([s.label for s in train], dtype=float)
    mu, sd = x.mean(0), x.std(0) + 1e-8
    xs = (x - mu) / sd
    w = np.zeros(x.shape[1])
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-xs @ w))
        w -= lr * (xs.T @ (p - y) / len(y) + 1e-4 * w)
    out = []
    for split in others:
        score = ((features(split) - mu) / sd) @ w
        out.append(np.stack([-score / 2, score / 2], axis=1))
    return out


def acc(logits, split):
    return float((logits.argmax(1) == [s.label for s in split]).mean())


def main():
    samples = make_synthetic()
    train, val, test = patient_split(samples)
    train_l, test_l = leaky_image_split(samples)
    (test_logits_l,) = fit_logits(train_l, test_l)
    val_logits, test_logits = fit_logits(train, val, test)
    test_labels = np.array([s.label for s in test])
    val_labels = np.array([s.label for s in val])

    print("== split strategy (synthetic) ==")
    print(f"leaky image split acc : {acc(test_logits_l, test_l):.3f}")
    print(f"patient split acc     : {acc(test_logits, test):.3f}")

    temp = fit_temperature(val_logits, val_labels)
    raw, cal = softmax(test_logits), softmax(test_logits / temp)
    print("\n== calibration (temperature fit on validation only) ==")
    print(f"temperature           : {temp}")
    print(f"ECE before            : {expected_calibration_error(raw, test_labels):.4f}")
    print(f"ECE after             : {expected_calibration_error(cal, test_labels):.4f}")
    print(f"accuracy unchanged    : {acc(test_logits, test):.3f} (by construction)")

    print("\n== abstention (calibrated probs) ==")
    for row in abstention_curve(cal, test_labels):
        print(f"floor {row['threshold']:.2f}  coverage {row['coverage']:.3f}  "
              f"acc_on_answered {row['accuracy_on_answered']}  "
              f"referred {row['referred_to_human']}")

    dupes = audit_near_duplicates(train, test)
    print(f"\nnear-duplicate audit train vs test: {len(dupes)} cross-patient hits")


if __name__ == "__main__":
    main()
