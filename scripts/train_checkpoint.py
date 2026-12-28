"""Train and save a synthetic-data checkpoint for scripts/predict.py.

    # Fast default: numpy logistic regression, seconds, no torch.
    python -m scripts.train_checkpoint \
        --out checkpoints/synthetic_logistic.npz \
        --demo-image-out examples/demo_synthetic_abnormal.png

    # Torch SmallCNN checkpoint (needs requirements-train.txt):
    python -m scripts.train_checkpoint --model torch --epochs 12 \
        --out checkpoints/synthetic_cnn.pt

    python -m scripts.predict examples/demo_synthetic_abnormal.png \
        --checkpoint checkpoints/synthetic_logistic.npz --threshold 0.90

The checkpoint is trained ONLY on the synthetic generator in
src/data.py (synthetic "abnormal" = a bright blob), with a
patient-disjoint split and temperature fitted on validation.
It is a pipeline demonstrator, NOT a diagnostic model.
Stdout is a single JSON training report; logs go to stderr.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.predict import (DISCLAIMER, save_numpy_checkpoint,
                             save_torch_checkpoint,
                             train_synthetic_checkpoint)


def save_demo_image(path: str | Path, seed: int = 1003,
                    label: int = 1) -> Path:
    """Write one held-out synthetic image (different seed = new patients)
    so there is always a real file to run predict.py on."""
    from PIL import Image

    from src.data import make_synthetic

    samples = make_synthetic(n_patients=20, images_per_patient=1, seed=seed)
    sample = next(s for s in samples if s.label == label)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((sample.image * 255).astype(np.uint8)).save(path)
    return path


def train_torch(out: Path, epochs: int, seed: int) -> dict:
    """Train the SmallCNN via src/train.py and save a .pt checkpoint."""
    from src.data import make_synthetic
    from src.train import train_and_evaluate

    samples = make_synthetic(seed=seed)
    model, report = train_and_evaluate(
        samples, epochs=epochs, seed=seed,
        log=lambda *a: print(*a, file=sys.stderr))
    save_torch_checkpoint(
        model, out,
        temperature=report["temperature_fitted_on_val"],
        trained_on=(f"synthetic generator (src/data.py), torch SmallCNN, "
                    f"{epochs} epochs, seed={seed}"))
    return {"model_type": "torch_small_cnn", **report,
            "disclaimer": DISCLAIMER}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.train_checkpoint",
        description="Train a synthetic-data checkpoint for predict.py. "
                    "Not diagnostic.")
    parser.add_argument("--out", default="checkpoints/synthetic_logistic.npz",
                        help="checkpoint path (.npz for numpy, .pt for torch)")
    parser.add_argument("--model", choices=("numpy", "torch"), default="numpy",
                        help="numpy logistic (fast, default) or torch SmallCNN")
    parser.add_argument("--epochs", type=int, default=12,
                        help="torch epochs (default 12; ignored for numpy)")
    parser.add_argument("--train-iterations", type=int, default=400,
                        help="numpy logistic iterations (default 400)")
    parser.add_argument("--n-patients", type=int, default=80,
                        help="synthetic patients for the numpy model")
    parser.add_argument("--images-per-patient", type=int, default=3,
                        help="synthetic images per patient (numpy model)")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--demo-image-out",
                        help="also write one held-out synthetic abnormal "
                             "image to this path, ready for predict.py")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    try:
        if args.model == "numpy":
            if out.suffix != ".npz":
                raise ValueError("--model numpy needs an --out ending in .npz")
            checkpoint, report = train_synthetic_checkpoint(
                n_patients=args.n_patients,
                images_per_patient=args.images_per_patient,
                iterations=args.train_iterations, seed=args.seed)
            save_numpy_checkpoint(checkpoint, out)
            report = {"model_type": "numpy_logistic", **report}
        else:
            if out.suffix not in (".pt", ".pth"):
                raise ValueError("--model torch needs an --out ending in .pt")
            report = train_torch(out, epochs=args.epochs, seed=args.seed)
        report["checkpoint"] = str(out)
        if args.demo_image_out:
            demo = save_demo_image(args.demo_image_out, seed=args.seed + 1000)
            report["demo_image"] = str(demo)
            report["demo_image_true_label_synthetic"] = "abnormal"
        print(json.dumps(report, indent=2))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
