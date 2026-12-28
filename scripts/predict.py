"""Demo inference: one image in -> prediction + confidence, or abstain.

    # Train a checkpoint on synthetic data first (fast, numpy only):
    python -m scripts.train_checkpoint \
        --out checkpoints/synthetic_logistic.npz \
        --demo-image-out examples/demo_synthetic_abnormal.png
    python -m scripts.predict examples/demo_synthetic_abnormal.png \
        --checkpoint checkpoints/synthetic_logistic.npz --threshold 0.90 \
        --json-out prediction.json --annotated-out annotated.png

    # Or one-shot: train on synthetic data in memory, then predict:
    python -m scripts.predict path/to/image.png --train-synthetic \
        --save-checkpoint checkpoints/synthetic_logistic.npz

Stdout is always a single JSON object (training logs go to stderr), so
the output can be piped straight into ``jq`` or another program.

Two checkpoint kinds are supported:

- ``.npz``  numpy logistic regression on downsampled pixels. This is
  the default synthetic demo: trains in seconds, needs only
  numpy + pillow, no torch.
- ``.pt`` / ``.pth``  the torch SmallCNN from ``src/model.py``
  (see ``scripts/train_checkpoint.py --model torch``).

HONESTY: every checkpoint this script can create is trained on the
synthetic generator in ``src/data.py`` (synthetic "abnormal" = a bright
blob). Predictions on a real X-ray are meaningless. This is a pipeline
demonstrator, NOT a diagnostic tool, and the JSON/annotated output
says so on every run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLASS_NAMES = ["normal", "abnormal"]
DISCLAIMER = ("Synthetic-data demo only: the checkpoint was trained on "
              "generated blob images, not real X-rays. Not diagnostic; "
              "do not use for any medical decision.")
DEFAULT_THRESHOLD = 0.90
IMAGE_SIZE = 64          # preprocessing target, matches src/data.py
FEATURE_SIZE = 16        # numpy model sees 16x16 block-averaged pixels


# ------------------------------------------------------------------ images
def preprocess_image(path: str | Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Load any common image format -> float32 HxW grayscale in [0, 1].

    Handles RGB/RGBA/palette/16-bit inputs and EXIF orientation, so a
    phone photo or a screenshot works as demo input (its prediction is
    still meaningless -- see DISCLAIMER -- but it will not crash).
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "PA") or (
                    img.mode == "P" and "transparency" in img.info):
                # Composite transparency onto white instead of letting
                # convert("L") silently drop the alpha channel.
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, rgba)
            gray = img.convert("L").resize((size, size), Image.BILINEAR)
            array = np.asarray(gray, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"could not read image {path}: {exc}") from exc
    return np.clip(array, 0.0, 1.0).astype(np.float32)


def extract_features(image: np.ndarray,
                     feature_size: int = FEATURE_SIZE) -> np.ndarray:
    """Block-average a square grayscale image to feature_size^2 pixels.

    Downsampling is the numpy model's whole 'architecture': 256 features
    is enough to find a synthetic blob and small enough to train in
    seconds without memorising per-patient anatomy pixel-for-pixel.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError(f"expected square 2-D image, got shape {image.shape}")
    side = image.shape[0]
    if side % feature_size:
        raise ValueError(f"image size {side} not divisible by {feature_size}")
    block = side // feature_size
    pooled = image.reshape(feature_size, block, feature_size, block)
    return pooled.mean(axis=(1, 3)).ravel().astype(np.float32)


# ---------------------------------------------------------------- decision
def validate_threshold(threshold: float) -> float:
    threshold = float(threshold)
    if not 0.5 <= threshold <= 1.0:
        raise ValueError(
            f"threshold must be in [0.5, 1.0] for a binary classifier "
            f"(confidence is always >= 0.5), got {threshold}")
    return threshold


def decide(probabilities, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Argmax label + confidence, abstaining below the threshold floor."""
    threshold = validate_threshold(threshold)
    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    if probs.shape != (len(CLASS_NAMES),) or not np.all(np.isfinite(probs)):
        raise ValueError(f"expected {len(CLASS_NAMES)} finite probabilities, "
                         f"got {probabilities!r}")
    total = probs.sum()
    if total <= 0:
        raise ValueError("probabilities must sum to a positive value")
    probs = probs / total
    index = int(probs.argmax())
    confidence = float(probs[index])
    abstain = confidence < threshold
    return {
        "prediction": "abstain" if abstain else CLASS_NAMES[index],
        "predicted_label": CLASS_NAMES[index],
        "abstain": bool(abstain),
        "confidence": round(confidence, 6),
        "probabilities": {name: round(float(p), 6)
                          for name, p in zip(CLASS_NAMES, probs)},
        "threshold": threshold,
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


# -------------------------------------------------------------- checkpoints
def save_numpy_checkpoint(checkpoint: dict, path: str | Path) -> Path:
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"numpy checkpoint path must end in .npz: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        weights=np.asarray(checkpoint["weights"], dtype=np.float64),
        bias=np.asarray(checkpoint["bias"], dtype=np.float64),
        feature_mean=np.asarray(checkpoint["feature_mean"], dtype=np.float64),
        feature_std=np.asarray(checkpoint["feature_std"], dtype=np.float64),
        temperature=np.float64(checkpoint.get("temperature", 1.0)),
        image_size=np.int64(checkpoint.get("image_size", IMAGE_SIZE)),
        feature_size=np.int64(checkpoint.get("feature_size", FEATURE_SIZE)),
        class_names=np.array(checkpoint.get("class_names", CLASS_NAMES)),
        trained_on=np.array(checkpoint.get("trained_on", "synthetic")),
    )
    return path


def save_torch_checkpoint(model, path: str | Path, temperature: float = 1.0,
                          trained_on: str = "synthetic") -> Path:
    import torch

    path = Path(path)
    if path.suffix not in (".pt", ".pth"):
        raise ValueError(f"torch checkpoint path must end in .pt/.pth: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "model_type": "torch_small_cnn",
        "state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "temperature": float(temperature),
        "trained_on": trained_on,
        "disclaimer": DISCLAIMER,
    }, path)
    return path


def load_checkpoint(path: str | Path) -> dict:
    """Load a .npz (numpy) or .pt/.pth (torch) checkpoint into a dict."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            checkpoint = {key: data[key] for key in data.files}
        checkpoint["model_type"] = "numpy_logistic"
        checkpoint["temperature"] = float(checkpoint.get("temperature", 1.0))
        checkpoint["image_size"] = int(checkpoint.get("image_size", IMAGE_SIZE))
        checkpoint["feature_size"] = int(
            checkpoint.get("feature_size", FEATURE_SIZE))
        checkpoint["class_names"] = [str(c) for c in
                                     checkpoint.get("class_names", CLASS_NAMES)]
        checkpoint["trained_on"] = str(checkpoint.get("trained_on", "synthetic"))
        return checkpoint
    if path.suffix in (".pt", ".pth"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "this is a torch checkpoint but torch is not installed; "
                "pip install -r requirements-train.txt, or train the "
                "numpy checkpoint instead (scripts.train_checkpoint)") from exc
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # very old torch without weights_only
            payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError(
                f"{path} is not a checkpoint saved by train_checkpoint.py "
                "(expected a dict with a 'state_dict' entry)")
        payload.setdefault("model_type", "torch_small_cnn")
        payload.setdefault("class_names", CLASS_NAMES)
        payload.setdefault("image_size", IMAGE_SIZE)
        payload.setdefault("temperature", 1.0)
        payload.setdefault("trained_on", "synthetic")
        return payload
    raise ValueError(f"unsupported checkpoint type {path.suffix!r}; "
                     "expected .npz, .pt or .pth")


def predict_probabilities(image: np.ndarray, checkpoint: dict) -> np.ndarray:
    """Calibrated class probabilities for one preprocessed image."""
    temperature = float(checkpoint.get("temperature", 1.0))
    if temperature <= 0:
        raise ValueError(f"checkpoint temperature must be > 0, got {temperature}")
    model_type = checkpoint.get("model_type", "numpy_logistic")
    if model_type == "numpy_logistic":
        features = extract_features(
            image, int(checkpoint.get("feature_size", FEATURE_SIZE)))
        mean = np.asarray(checkpoint["feature_mean"], dtype=np.float64)
        std = np.asarray(checkpoint["feature_std"], dtype=np.float64)
        weights = np.asarray(checkpoint["weights"], dtype=np.float64)
        bias = np.asarray(checkpoint["bias"], dtype=np.float64)
        if weights.shape != (features.size, len(CLASS_NAMES)):
            raise ValueError(
                f"checkpoint weights shape {weights.shape} does not match "
                f"{features.size} features x {len(CLASS_NAMES)} classes")
        standardized = (features - mean) / np.where(std == 0, 1.0, std)
        logits = standardized @ weights + bias
        return _softmax(logits / temperature)
    if model_type == "torch_small_cnn":
        import torch

        from src.model import build_model

        model = build_model(n_classes=len(CLASS_NAMES))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        tensor = torch.tensor(np.asarray(image, dtype=np.float32))[None, None]
        with torch.no_grad():
            logits = model(tensor).numpy().ravel()
        return _softmax(logits / temperature)
    raise ValueError(f"unknown checkpoint model_type: {model_type!r}")


def predict_image(image_path: str | Path, checkpoint: dict,
                  threshold: float = DEFAULT_THRESHOLD,
                  checkpoint_source: str | None = None) -> dict:
    """Full JSON-serializable result for one image file."""
    image = preprocess_image(image_path,
                             size=int(checkpoint.get("image_size", IMAGE_SIZE)))
    probabilities = predict_probabilities(image, checkpoint)
    result = {
        "image": str(image_path),
        **decide(probabilities, threshold),
        "model_type": checkpoint.get("model_type", "numpy_logistic"),
        "checkpoint": checkpoint_source,
        "trained_on": checkpoint.get("trained_on", "synthetic"),
        "disclaimer": DISCLAIMER,
    }
    return result


# ------------------------------------------------------- synthetic training
def _train_logistic(features: np.ndarray, labels: np.ndarray,
                    iterations: int = 400, lr: float = 0.05,
                    l2: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch Adam logistic regression, from scratch on numpy."""
    n, n_features = features.shape
    weights = np.zeros((n_features, len(CLASS_NAMES)))
    bias = np.zeros(len(CLASS_NAMES))
    m_w = np.zeros_like(weights); v_w = np.zeros_like(weights)
    m_b = np.zeros_like(bias); v_b = np.zeros_like(bias)
    one_hot = np.eye(len(CLASS_NAMES))[labels]
    for step in range(1, iterations + 1):
        logits = features @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = (probs - one_hot) / n
        grad_w = features.T @ grad + l2 * weights
        grad_b = grad.sum(axis=0)
        for param, grad_p, m, v in ((weights, grad_w, m_w, v_w),
                                    (bias, grad_b, m_b, v_b)):
            m[:] = 0.9 * m + 0.1 * grad_p
            v[:] = 0.999 * v + 0.001 * grad_p ** 2
            m_hat = m / (1 - 0.9 ** step)
            v_hat = v / (1 - 0.999 ** step)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return weights, bias


def train_synthetic_checkpoint(n_patients: int = 80,
                               images_per_patient: int = 3,
                               iterations: int = 400, seed: int = 3,
                               log=lambda *a: print(*a, file=sys.stderr),
                               ) -> tuple[dict, dict]:
    """Train the numpy demo model on synthetic data, patient-disjoint.

    Split discipline matches the rest of the repo: train on train,
    fit the calibration temperature on validation, touch test once
    for the reported (synthetic-only) accuracy.
    Returns (checkpoint_dict, report_dict).
    """
    from src.calibration import fit_temperature
    from src.data import make_synthetic, patient_split

    samples = make_synthetic(n_patients=n_patients,
                             images_per_patient=images_per_patient,
                             size=IMAGE_SIZE, seed=seed)
    train, val, test = patient_split(samples, seed=seed)
    log(f"synthetic patients split train/val/test images = "
        f"{len(train)}/{len(val)}/{len(test)} (patient-disjoint, asserted)")

    def matrix(part):
        x = np.stack([extract_features(s.image) for s in part]).astype(np.float64)
        y = np.array([s.label for s in part])
        return x, y

    x_train, y_train = matrix(train)
    x_val, y_val = matrix(val)
    x_test, y_test = matrix(test)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    weights, bias = _train_logistic((x_train - mean) / std, y_train,
                                    iterations=iterations)

    def logits(x):
        return ((x - mean) / std) @ weights + bias

    temperature = fit_temperature(logits(x_val), y_val)
    checkpoint = {
        "model_type": "numpy_logistic",
        "weights": weights, "bias": bias,
        "feature_mean": mean, "feature_std": std,
        "temperature": float(temperature),
        "image_size": IMAGE_SIZE, "feature_size": FEATURE_SIZE,
        "class_names": CLASS_NAMES,
        "trained_on": (f"synthetic generator (src/data.py), "
                       f"{n_patients} synthetic patients, seed={seed}"),
    }
    report = {
        "trained_on": checkpoint["trained_on"],
        "train_images": len(train), "val_images": len(val),
        "test_images": len(test),
        "val_accuracy_synthetic": round(
            float((logits(x_val).argmax(1) == y_val).mean()), 4),
        "test_accuracy_synthetic": round(
            float((logits(x_test).argmax(1) == y_test).mean()), 4),
        "temperature_fitted_on_val": float(temperature),
        "disclaimer": DISCLAIMER,
    }
    log(f"synthetic val accuracy {report['val_accuracy_synthetic']:.3f}, "
        f"test accuracy {report['test_accuracy_synthetic']:.3f} "
        f"(synthetic blobs only -- not diagnostic accuracy)")
    return checkpoint, report


# ------------------------------------------------------------ annotated out
def annotate_image(image_path: str | Path, output_path: str | Path,
                   result: dict) -> Path:
    """Save a copy of the image with a prediction banner on top."""
    from PIL import Image, ImageDraw, ImageOps

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
    # Upscale small inputs so the banner text stays legible.
    if img.width < 512:
        scale = 512 / img.width
        img = img.resize((512, max(1, round(img.height * scale))),
                         Image.BILINEAR)
    if result["abstain"]:
        lines = ["ABSTAIN - refer to human",
                 f"Best guess {result['predicted_label']}, confidence "
                 f"{result['confidence']:.1%} < threshold "
                 f"{result['threshold']:.0%}",
                 "Synthetic demo - not diagnostic"]
        banner = (146, 64, 14)       # amber/brown
    else:
        lines = [f"Prediction: {result['prediction']}  "
                 f"confidence {result['confidence']:.1%}",
                 f"Threshold {result['threshold']:.0%}  |  "
                 "Synthetic demo - not diagnostic"]
        banner = (21, 101, 52) if result["prediction"] == "normal" \
            else (153, 27, 27)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=18)
    except (ImportError, TypeError):  # older Pillow: bitmap default font
        font = None
    line_height = 26 if font is not None else 22
    banner_height = line_height * len(lines) + 14
    canvas = Image.new("RGB", (img.width, img.height + banner_height), banner)
    canvas.paste(img, (0, banner_height))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        draw.text((10, 8 + line_height * i), line,
                  fill=(255, 255, 255), font=font)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path


# ---------------------------------------------------------------------- CLI
def _threshold_arg(value: str) -> float:
    try:
        return validate_threshold(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.predict",
        description="Predict normal/abnormal (or abstain) for one image. "
                    "Synthetic-data demo only -- not diagnostic.")
    parser.add_argument("image", help="image file (png/jpg/... any size)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint",
                        help="checkpoint to load (.npz numpy, .pt torch)")
    source.add_argument("--train-synthetic", action="store_true",
                        help="train quickly on synthetic data in memory, "
                             "then predict (numpy model, no torch needed)")
    parser.add_argument("--save-checkpoint",
                        help="with --train-synthetic, also save the trained "
                             "checkpoint to this .npz path")
    parser.add_argument("--threshold", type=_threshold_arg,
                        default=DEFAULT_THRESHOLD,
                        help="abstain below this confidence "
                             f"(default {DEFAULT_THRESHOLD})")
    parser.add_argument("--json-out",
                        help="also write the JSON result to this file")
    parser.add_argument("--annotated-out",
                        help="also write an annotated copy of the image "
                             "with the prediction banner to this file")
    parser.add_argument("--seed", type=int, default=3,
                        help="synthetic-data seed for --train-synthetic")
    parser.add_argument("--train-iterations", type=int, default=400,
                        help="logistic-regression iterations for "
                             "--train-synthetic (default 400)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.train_synthetic:
            checkpoint, _report = train_synthetic_checkpoint(
                iterations=args.train_iterations, seed=args.seed)
            source = "trained in memory on synthetic data"
            if args.save_checkpoint:
                saved = save_numpy_checkpoint(checkpoint, args.save_checkpoint)
                source = str(saved)
                print(f"saved checkpoint: {saved}", file=sys.stderr)
        else:
            if args.save_checkpoint:
                raise ValueError("--save-checkpoint only makes sense with "
                                 "--train-synthetic")
            checkpoint = load_checkpoint(args.checkpoint)
            source = str(args.checkpoint)
        result = predict_image(args.image, checkpoint,
                               threshold=args.threshold,
                               checkpoint_source=source)
        if args.annotated_out:
            annotated = annotate_image(args.image, args.annotated_out, result)
            result["annotated_image"] = str(annotated)
        text = json.dumps(result, indent=2)
        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
