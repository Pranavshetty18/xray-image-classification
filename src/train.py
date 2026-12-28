"""Training + honest evaluation loop.

Order of operations is the whole point:
  patient split -> train -> fit temperature on VALIDATION -> evaluate
  ONCE on test -> report accuracy, ECE before/after calibration,
  abstention curve, and per-slice accuracy. Touching test earlier, or
  fitting calibration on test, invalidates the numbers.
"""
from __future__ import annotations
import numpy as np

from .calibration import (abstention_curve, expected_calibration_error,
                          fit_temperature, slice_metrics, softmax)
from .data import fingerprint, patient_split
from .model import build_model, count_parameters


def _tensors(samples):
    import torch
    x = torch.tensor(np.stack([s.image for s in samples]))[:, None]
    y = torch.tensor([s.label for s in samples])
    return x, y


def _logits(model, samples, batch=64):
    import torch
    model.eval()
    x, _ = _tensors(samples)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append(model(x[i:i + batch]).numpy())
    return np.concatenate(outs)


def train_and_evaluate(samples, epochs=12, lr=1e-3, seed=0,
                       pretrained=False, augment=True, log=print):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    np.random.seed(seed)

    train, val, test = patient_split(samples, seed=seed)
    log(f"patients: train/val/test images = {len(train)}/{len(val)}/{len(test)} "
        f"(patient-disjoint, asserted)  dataset fingerprint={fingerprint(samples)}")

    model = build_model(pretrained=pretrained)
    log(f"model parameters: {count_parameters(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    x_train, y_train = _tensors(train)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_train))
        total = 0.0
        for i in range(0, len(x_train), 32):
            idx = perm[i:i + 32]
            xb, yb = x_train[idx], y_train[idx]
            if augment:
                # Horizontal flip + small brightness jitter: acquisition
                # variation a real scanner produces; label-preserving here.
                flip = torch.rand(len(xb)) < 0.5
                xb = torch.where(flip[:, None, None, None],
                                 torch.flip(xb, dims=[3]), xb)
                xb = (xb * (0.9 + 0.2 * torch.rand(len(xb), 1, 1, 1))).clamp(0, 1)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        val_logits = _logits(model, val)
        val_acc = (val_logits.argmax(1) == np.array([s.label for s in val])).mean()
        log(f"epoch {epoch + 1:2d}  train loss {total / len(x_train):.4f}  "
            f"val accuracy {val_acc:.3f}")

    # Calibrate on validation ONLY, then touch test exactly once.
    val_labels = np.array([s.label for s in val])
    temperature = fit_temperature(_logits(model, val), val_labels)
    test_labels = np.array([s.label for s in test])
    test_logits = _logits(model, test)
    raw_probs = softmax(test_logits)
    cal_probs = softmax(test_logits / temperature)

    # Acquisition slice: image contrast band (std) as a scanner-shift proxy.
    contrast = np.array([s.image.std() for s in test])
    bands = np.where(contrast < np.median(contrast), "low_contrast", "high_contrast")

    report = {
        "test_accuracy": round(float((cal_probs.argmax(1) == test_labels).mean()), 4),
        "temperature_fitted_on_val": temperature,
        "ece_before_calibration": round(expected_calibration_error(raw_probs, test_labels), 4),
        "ece_after_calibration": round(expected_calibration_error(cal_probs, test_labels), 4),
        "abstention": abstention_curve(cal_probs, test_labels),
        "slices_by_contrast": slice_metrics(cal_probs, test_labels, bands),
        "test_images": len(test),
        "test_patients": len({s.patient_id for s in test}),
    }
    return model, report
