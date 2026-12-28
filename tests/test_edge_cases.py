import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.calibration import abstention_curve, fit_temperature, softmax
from src.config import RunConfig
from src.data import Sample, audit_near_duplicates, make_synthetic, patient_split


def test_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        RunConfig(val_frac=0.9)
    with pytest.raises(ValueError):
        RunConfig(abstain_threshold=0.2)
    with pytest.raises(ValueError):
        RunConfig(epochs=0)
    assert RunConfig().epochs == 12


def test_patient_split_deterministic_same_seed():
    samples = make_synthetic(n_patients=30, images_per_patient=2)
    a = patient_split(samples, seed=5)
    b = patient_split(samples, seed=5)
    assert [[s.patient_id for s in part] for part in a] == \
           [[s.patient_id for s in part] for part in b]


def test_patient_split_single_class_still_disjoint():
    samples = make_synthetic(n_patients=20, images_per_patient=2, prevalence=1.0)
    train, val, test = patient_split(samples)
    ids = [{s.patient_id for s in p} for p in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert all(len(p) > 0 for p in (train, val, test))


def test_abstain_everything_at_floor_one():
    probs = np.array([[0.99, 0.01], [0.01, 0.99]])
    rows = abstention_curve(probs, np.array([0, 1]), thresholds=(1.0,))
    assert rows[0]["coverage"] == 0.0
    assert rows[0]["accuracy_on_answered"] is None
    assert rows[0]["referred_to_human"] == 2


def test_temperature_preserves_argmax():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(200, 2)) * 4
    labels = (logits[:, 1] > logits[:, 0]).astype(int)
    t = fit_temperature(logits, labels)
    assert (softmax(logits / t).argmax(1) == logits.argmax(1)).all()


def test_audit_ignores_same_patient():
    img = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    a = Sample(image=img, label=0, patient_id="p1")
    b = Sample(image=img.copy(), label=0, patient_id="p1")
    assert audit_near_duplicates([a], [b]) == []
