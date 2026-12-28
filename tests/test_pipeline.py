import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.calibration import (abstention_curve, expected_calibration_error,
                             fit_temperature, softmax)
from src.data import (Sample, audit_near_duplicates, dhash, make_synthetic,
                      patient_split)


def test_patient_split_is_disjoint_and_complete():
    samples = make_synthetic(n_patients=40, images_per_patient=3)
    train, val, test = patient_split(samples)
    p = [{s.patient_id for s in part} for part in (train, val, test)]
    assert not (p[0] & p[1] or p[0] & p[2] or p[1] & p[2])
    assert len(train) + len(val) + len(test) == len(samples)


def test_dhash_catches_resaved_duplicate():
    samples = make_synthetic(n_patients=4, images_per_patient=1)
    original = samples[0]
    resaved = Sample(image=np.clip(original.image * 1.05 + 0.02, 0, 1),
                     label=original.label, patient_id="someone_else")
    assert bin(dhash(original.image) ^ dhash(resaved.image)).count("1") <= 6
    hits = audit_near_duplicates([original], [resaved])
    assert len(hits) == 1


def test_ece_zero_for_perfect_confident():
    probs = np.array([[0.99, 0.01], [0.01, 0.99]])
    assert expected_calibration_error(probs, np.array([0, 1])) < 0.02


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 400)
    logits = np.zeros((400, 2))
    logits[np.arange(400), labels] = 6.0          # very confident...
    flip = rng.random(400) < 0.25                  # ...but 25% wrong
    logits[flip] = logits[flip][:, ::-1]
    t = fit_temperature(logits, labels)
    assert t > 1.0
    assert (expected_calibration_error(softmax(logits / t), labels)
            < expected_calibration_error(softmax(logits), labels))


def test_abstention_trades_coverage_for_accuracy():
    probs = np.array([[0.99, 0.01], [0.55, 0.45], [0.52, 0.48], [0.01, 0.99]])
    labels = np.array([0, 1, 0, 1])
    rows = abstention_curve(probs, labels, thresholds=(0.5, 0.9))
    assert rows[0]["coverage"] == 1.0
    assert rows[1]["coverage"] == 0.5
    assert rows[1]["accuracy_on_answered"] == 1.0
    assert rows[1]["referred_to_human"] == 2


def test_cnn_forward_shape():
    torch = pytest.importorskip("torch")
    from src.model import build_model, count_parameters
    model = build_model()
    out = model(torch.zeros(2, 1, 64, 64))
    assert out.shape == (2, 2)
    assert 50_000 < count_parameters(model) < 1_000_000
