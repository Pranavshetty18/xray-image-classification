"""Measure the leakage lie: same model, same data, two splits.

  leaky image split   -- same patient in train+test (the tutorial default)
  patient split       -- honest, patient-disjoint

Uses a fast numpy logistic regression on downsampled pixels so it runs
in seconds without torch. The gap between the two accuracies is pure
memorisation of patient anatomy, and it is why every number in this
repo comes from a patient split. Synthetic data only.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.data import leaky_image_split, make_synthetic, patient_split


def features(samples):
    # 16x16 downsample: enough to memorise anatomy, cheap to train.
    x = np.stack([s.image.reshape(16, 4, 16, 4).mean(axis=(1, 3)).ravel()
                  for s in samples]).astype(np.float64)
    return np.hstack([x, np.ones((len(x), 1))])


def fit_predict(train, test, epochs=300, lr=0.5):
    x, y = features(train), np.array([s.label for s in train], dtype=float)
    xt, yt = features(test), np.array([s.label for s in test])
    mu, sd = x.mean(0), x.std(0) + 1e-8
    x, xt = (x - mu) / sd, (xt - mu) / sd
    w = np.zeros(x.shape[1])
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-x @ w))
        w -= lr * (x.T @ (p - y) / len(y) + 1e-4 * w)
    pred = (1 / (1 + np.exp(-xt @ w)) > 0.5).astype(int)
    return float((pred == yt).mean())


def main():
    samples = make_synthetic()
    train_l, test_l = leaky_image_split(samples)
    train_p, _, test_p = patient_split(samples)
    leaky = fit_predict(train_l, test_l)
    honest = fit_predict(train_p, test_p)
    print(f"leaky image split accuracy : {leaky:.3f}  (patient memorisation)")
    print(f"honest patient split       : {honest:.3f}  (generalisation)")
    print(f"leakage inflation          : +{leaky - honest:.3f}")


if __name__ == "__main__":
    main()
