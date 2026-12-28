# Changelog

## 2026-12-28 — demo inference
- `scripts/predict.py`: one image in -> JSON prediction + confidence,
  abstaining below `--threshold` (default 0.90); optional `--json-out`
  and `--annotated-out` (banner copy). Loads `.npz` numpy or `.pt`
  torch checkpoints, or `--train-synthetic` one-shot.
- `scripts/train_checkpoint.py`: trains + saves a synthetic checkpoint
  (numpy logistic by default, seconds, no torch; `--model torch` for
  the SmallCNN), patient-disjoint, temperature fitted on validation;
  `--demo-image-out` writes a held-out synthetic image to predict on.
- Synthetic-only disclaimer embedded in checkpoint, JSON and annotated
  output. 12 new tests (24 total; torch tests skip without torch).

## 2026-12-28 — refinement
- Architecture, failure-modes and model-card docs.
- `scripts/ablations.py`: split / calibration / abstention / duplicate
  ablations in one run (numpy only). Documents the case where
  temperature scaling worsened test ECE.
- Validated `RunConfig`, edge-case tests (12 total, CNN test skips
  without torch), CI workflow, pyproject, Makefile, examples.

## 2026-12-28 — initial public version
- Patient-disjoint splitting (asserted), dHash near-duplicate audit,
  synthetic generator with per-patient anatomy, leakage demo
  (0.917 leaky vs 0.854 honest).
- Small CNN, temperature scaling on validation, ECE, abstention curve,
  contrast slices; synthetic run 0.833 accuracy, ECE 0.058 -> 0.032.
