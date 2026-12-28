"""Data layer built around the failure mode that ruins medical-ML demos:
LEAKAGE. A random image-level split puts near-identical images of the
same patient in train and test, and the model memorises the patient,
not the pathology -- reporting 99% that collapses on a new hospital.

Three defences, all enforced in code, not just promised in the README:
1. Patient-level splitting: a patient id can appear in exactly one split,
   asserted on every split.
2. Near-duplicate audit: perceptual-hash (dHash) Hamming distance across
   splits flags leaked duplicates even if patient ids were lost.
3. Synthetic generator with patient identity baked in (each patient has
   a fixed "anatomy" pattern), so leakage is demonstrable: a leaky split
   scores visibly higher than an honest patient split. That gap is the
   lesson, and scripts/leakage_demo.py measures it.

Real data: point load_folder_dataset at a folder-per-class dataset whose
filenames start with a patient id, e.g. patient042_img3.png. No patient
data is bundled with this repo, ever.
"""
from __future__ import annotations
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sample:
    image: np.ndarray          # float32 HxW in [0, 1]
    label: int                 # 0 = normal, 1 = abnormal (synthetic semantics)
    patient_id: str
    source: str = "synthetic"


# ---------------------------------------------------------------- synthetic
def _patient_anatomy(rng: np.random.Generator, size: int) -> np.ndarray:
    """Fixed per-patient background: rib-like arcs + noise texture.
    This is what a leaky split lets the model memorise."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = rng.uniform(0.35, 0.65) * size, rng.uniform(0.35, 0.65) * size
    ribs = np.sin((yy + 0.35 * np.abs(xx - cx)) / rng.uniform(4.5, 7.0)) * 0.10
    lungs = -0.25 * np.exp(-(((xx - cx) / (0.34 * size)) ** 2
                             + ((yy - cy) / (0.40 * size)) ** 2))
    texture = rng.normal(0, 0.05, (size, size)).astype(np.float32)
    return (0.55 + ribs + lungs + texture).astype(np.float32)


def make_synthetic(n_patients=120, images_per_patient=4, size=64, seed=3,
                   prevalence=0.5) -> list[Sample]:
    """Synthetic chest-X-ray-like images. Abnormal = a bright opacity blob
    inside the lung field. NOT medical data; a pipeline testbed only."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    samples = []
    for p in range(n_patients):
        label = int(rng.random() < prevalence)
        anatomy = _patient_anatomy(rng, size)
        for k in range(images_per_patient):
            img = anatomy + rng.normal(0, 0.03, (size, size)).astype(np.float32)
            img = img * rng.uniform(0.92, 1.08) + rng.uniform(-0.03, 0.03)
            # Abnormal: opacity blob of varying subtlety. Normal scans get
            # a fainter artefact sometimes, so "any bright blob" is not a
            # perfect shortcut -- the model must learn degree, not presence.
            if label or rng.random() < 0.35:
                bx, by = rng.uniform(0.3, 0.7) * size, rng.uniform(0.3, 0.7) * size
                r = rng.uniform(0.07, 0.13) * size
                amp = rng.uniform(0.20, 0.42) if label else rng.uniform(0.06, 0.16)
                img = img + amp * np.exp(-(((xx - bx) / r) ** 2 + ((yy - by) / r) ** 2))
            samples.append(Sample(image=np.clip(img, 0, 1).astype(np.float32),
                                  label=label, patient_id=f"patient{p:03d}"))
    return samples


# ------------------------------------------------------------------- splits
def patient_split(samples, val_frac=0.2, test_frac=0.2, seed=0):
    """Split by patient, stratified by patient label. Asserts no overlap."""
    rng = random.Random(seed)
    patients: dict[str, int] = {}
    for s in samples:
        patients.setdefault(s.patient_id, s.label)
    by_label: dict[int, list[str]] = {}
    for pid, label in patients.items():
        by_label.setdefault(label, []).append(pid)
    splits = {"train": set(), "val": set(), "test": set()}
    for label, pids in by_label.items():
        rng.shuffle(pids)
        n_test = max(1, round(len(pids) * test_frac))
        n_val = max(1, round(len(pids) * val_frac))
        splits["test"].update(pids[:n_test])
        splits["val"].update(pids[n_test:n_test + n_val])
        splits["train"].update(pids[n_test + n_val:])
    assert not (splits["train"] & splits["val"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["val"] & splits["test"]), "patient leakage across splits"
    return tuple([s for s in samples if s.patient_id in splits[k]]
                 for k in ("train", "val", "test"))


def leaky_image_split(samples, test_frac=0.2, seed=0):
    """The WRONG split, kept only so the leakage demo can measure its lie."""
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_test = round(len(samples) * test_frac)
    test = [samples[i] for i in idx[:n_test]]
    train = [samples[i] for i in idx[n_test:]]
    return train, test


# ------------------------------------------------------- near-duplicate audit
def dhash(image: np.ndarray, hash_size=8) -> int:
    """Difference hash: robust to brightness/contrast, catches re-saves."""
    small = np.asarray(
        # block-average downsample to (hash_size, hash_size+1)
        image[: image.shape[0] // hash_size * hash_size,
              : image.shape[1] // (hash_size + 1) * (hash_size + 1)]
        .reshape(hash_size, image.shape[0] // hash_size,
                 hash_size + 1, image.shape[1] // (hash_size + 1))
        .mean(axis=(1, 3)))
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def audit_near_duplicates(a: list[Sample], b: list[Sample],
                          max_hamming=4) -> list[tuple[str, str, int]]:
    """Cross-split near-duplicates: (patient_a, patient_b, hamming)."""
    hashes_b = [(s.patient_id, dhash(s.image)) for s in b]
    hits = []
    for s in a:
        ha = dhash(s.image)
        for pid_b, hb in hashes_b:
            dist = bin(ha ^ hb).count("1")
            if dist <= max_hamming and pid_b != s.patient_id:
                hits.append((s.patient_id, pid_b, dist))
    return hits


# ---------------------------------------------------------------- real data
def load_folder_dataset(root: str | Path, size=128) -> list[Sample]:
    """Folder-per-class images; filename must start with patient id:
    <root>/normal/patient042_img1.png . Uses Pillow only."""
    from PIL import Image
    root = Path(root)
    samples = []
    for label, cls in enumerate(sorted(p.name for p in root.iterdir() if p.is_dir())):
        for path in sorted((root / cls).glob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            patient_id = path.stem.split("_")[0]
            img = Image.open(path).convert("L").resize((size, size))
            samples.append(Sample(image=np.asarray(img, dtype=np.float32) / 255.0,
                                  label=label, patient_id=patient_id,
                                  source=str(path)))
    if not samples:
        raise ValueError(f"no images under {root} (expected folder-per-class)")
    return samples


def fingerprint(samples: list[Sample]) -> str:
    """Dataset fingerprint for run logs: which exact data produced a number."""
    h = hashlib.sha256()
    for s in sorted(samples, key=lambda s: (s.patient_id, s.label)):
        h.update(s.patient_id.encode())
        h.update(np.round(s.image[::8, ::8], 3).tobytes())
    return h.hexdigest()[:16]
