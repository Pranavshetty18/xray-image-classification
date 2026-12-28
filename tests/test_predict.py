"""Demo-inference tests: image in -> prediction/confidence/abstain.

Numpy + pillow only; the torch-checkpoint test skips without torch.
All data here is synthetic or fabricated -- nothing diagnostic.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PIL import Image

from scripts import predict as predict_module
from scripts.predict import (DISCLAIMER, annotate_image, decide,
                             extract_features, load_checkpoint,
                             predict_image, preprocess_image,
                             save_numpy_checkpoint,
                             train_synthetic_checkpoint, validate_threshold)


def _write_image(path, array=None, mode="L"):
    if array is None:
        array = (np.random.default_rng(0).random((80, 100)) * 255)
    Image.fromarray(array.astype(np.uint8), mode=mode).save(path)
    return path


def _fabricated_checkpoint(bias=(2.0, 0.0)):
    """Zero weights: probabilities come only from the bias, so the
    expected confidence is known exactly."""
    return {
        "model_type": "numpy_logistic",
        "weights": np.zeros((256, 2)),
        "bias": np.array(bias, dtype=np.float64),
        "feature_mean": np.zeros(256),
        "feature_std": np.ones(256),
        "temperature": 1.0,
        "image_size": 64,
        "feature_size": 16,
        "class_names": ["normal", "abnormal"],
        "trained_on": "fabricated test checkpoint",
    }


def test_preprocess_any_format_to_unit_grayscale(tmp_path):
    rgb = _write_image(tmp_path / "rgb.png",
                       np.random.default_rng(1).integers(0, 255, (50, 70, 3)),
                       mode="RGB")
    rgba = _write_image(tmp_path / "rgba.png",
                        np.random.default_rng(2).integers(0, 255, (50, 70, 4)),
                        mode="RGBA")
    for path in (rgb, rgba):
        image = preprocess_image(path)
        assert image.shape == (64, 64)
        assert image.dtype == np.float32
        assert 0.0 <= image.min() <= image.max() <= 1.0


def test_preprocess_rejects_missing_and_corrupt(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "nope.png")
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"this is not an image")
    with pytest.raises(ValueError):
        preprocess_image(corrupt)


def test_extract_features_block_averages():
    image = np.zeros((64, 64), dtype=np.float32)
    image[:32, :32] = 1.0
    features = extract_features(image)
    assert features.shape == (256,)
    assert features.reshape(16, 16)[:8, :8].min() == 1.0
    assert features.reshape(16, 16)[8:, :].max() == 0.0
    with pytest.raises(ValueError):
        extract_features(np.zeros((10, 12), dtype=np.float32))


def test_decide_answers_above_threshold_and_abstains_below():
    answered = decide([0.95, 0.05], threshold=0.90)
    assert answered["prediction"] == "normal"
    assert answered["abstain"] is False
    assert answered["confidence"] == pytest.approx(0.95)

    abstained = decide([0.60, 0.40], threshold=0.90)
    assert abstained["prediction"] == "abstain"
    assert abstained["predicted_label"] == "normal"  # best guess kept
    assert abstained["abstain"] is True

    # Exactly at the floor answers; a floor of 1.0 abstains on anything
    # short of certainty.
    assert decide([0.90, 0.10], threshold=0.90)["abstain"] is False
    assert decide([0.99, 0.01], threshold=1.0)["abstain"] is True


def test_threshold_validation():
    assert validate_threshold(0.5) == 0.5
    for bad in (0.49, 1.01, float("nan")):
        with pytest.raises(ValueError):
            validate_threshold(bad)


def test_numpy_checkpoint_roundtrip_and_predict(tmp_path):
    image = _write_image(tmp_path / "input.png")
    checkpoint_path = save_numpy_checkpoint(
        _fabricated_checkpoint(), tmp_path / "ckpt.npz")
    checkpoint = load_checkpoint(checkpoint_path)

    result = predict_image(image, checkpoint, threshold=0.80,
                           checkpoint_source=str(checkpoint_path))
    # bias [2, 0] -> P(normal) = e^2 / (e^2 + 1) ~= 0.881
    assert result["prediction"] == "normal"
    assert result["confidence"] == pytest.approx(0.881, abs=1e-3)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["disclaimer"] == DISCLAIMER
    json.dumps(result)  # must be JSON-serializable as-is

    strict = predict_image(image, checkpoint, threshold=0.99)
    assert strict["prediction"] == "abstain"
    assert strict["predicted_label"] == "normal"


def test_load_checkpoint_rejects_unknown_and_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.npz")
    weird = tmp_path / "ckpt.bin"
    weird.write_bytes(b"junk")
    with pytest.raises(ValueError):
        load_checkpoint(weird)


def test_annotate_image_writes_banner_copy(tmp_path):
    image = _write_image(tmp_path / "input.png")
    result = predict_image(image, _fabricated_checkpoint(), threshold=0.99)
    out = annotate_image(image, tmp_path / "nested" / "annotated.png", result)
    with Image.open(out) as annotated:
        assert annotated.width >= 512
        assert annotated.height > 80  # original scaled + banner on top


def test_train_synthetic_checkpoint_then_predict(tmp_path):
    checkpoint, report = train_synthetic_checkpoint(
        n_patients=40, images_per_patient=2, iterations=60,
        log=lambda *a: None)
    assert report["temperature_fitted_on_val"] > 0
    assert 0.0 <= report["test_accuracy_synthetic"] <= 1.0
    assert "synthetic" in checkpoint["trained_on"]

    image = _write_image(tmp_path / "demo.png")
    result = predict_image(image, checkpoint, threshold=0.90)
    assert result["prediction"] in ("normal", "abnormal", "abstain")
    assert result["trained_on"] == checkpoint["trained_on"]
    assert "Not diagnostic" in result["disclaimer"]


def test_cli_train_synthetic_json_and_annotated_out(tmp_path, capsys):
    image = _write_image(tmp_path / "input.jpg")
    json_out = tmp_path / "prediction.json"
    annotated = tmp_path / "annotated.png"
    saved = tmp_path / "ckpt.npz"
    code = predict_module.main([
        str(image), "--train-synthetic", "--save-checkpoint", str(saved),
        "--threshold", "0.90", "--train-iterations", "60",
        "--json-out", str(json_out), "--annotated-out", str(annotated)])
    assert code == 0
    stdout_result = json.loads(capsys.readouterr().out)  # stdout is pure JSON
    assert json.loads(json_out.read_text()) == stdout_result
    assert stdout_result["annotated_image"] == str(annotated)
    assert annotated.is_file() and saved.is_file()

    # The saved checkpoint then loads through the CLI.
    code = predict_module.main([str(image), "--checkpoint", str(saved),
                                "--threshold", "0.5"])
    assert code == 0
    loaded_result = json.loads(capsys.readouterr().out)
    assert loaded_result["abstain"] is False  # floor 0.5 always answers
    assert loaded_result["checkpoint"] == str(saved)


def test_cli_errors_return_2(tmp_path, capsys):
    image = _write_image(tmp_path / "input.png")
    assert predict_module.main(
        [str(image), "--checkpoint", str(tmp_path / "missing.npz")]) == 2
    assert predict_module.main(
        [str(tmp_path / "missing.png"), "--train-synthetic"]) == 2
    with pytest.raises(SystemExit):  # argparse rejects a bad threshold
        predict_module.main([str(image), "--train-synthetic",
                             "--threshold", "0.2"])
    capsys.readouterr()


def test_torch_checkpoint_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from scripts.predict import save_torch_checkpoint
    from src.model import build_model

    image = _write_image(tmp_path / "input.png")
    path = save_torch_checkpoint(build_model(), tmp_path / "cnn.pt",
                                 temperature=1.5)
    checkpoint = load_checkpoint(path)
    assert checkpoint["model_type"] == "torch_small_cnn"
    result = predict_image(image, checkpoint, threshold=0.90)
    assert result["prediction"] in ("normal", "abnormal", "abstain")
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert torch is not None
