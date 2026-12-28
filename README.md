# X-Ray Image Classification — leakage-proof, calibrated, abstaining

A CNN classifier for chest-X-ray-style images built around the three
things generic medical-ML demos get wrong:

1. **Patient leakage** — a random image split puts the same patient in
   train and test; the model memorises anatomy and reports fantasy
   accuracy. Here splits are patient-disjoint *and asserted*, with a
   perceptual-hash near-duplicate audit across splits.
2. **Uncalibrated confidence** — "90% abnormal" should be right ~90% of
   the time. Temperature scaling is fitted on validation (never test)
   and ECE is reported before/after.
3. **Forced guessing** — below a confidence floor the model abstains and
   refers to a human. Accuracy is reported as a coverage trade-off,
   plus per-slice (contrast band) accuracy so a failing subgroup is
   not hidden by the headline number.

## The leakage lie, measured

Same data, same model, two splits (`python -m scripts.leakage_demo`,
synthetic data, numpy logistic regression):

```
leaky image split accuracy : 0.917  (patient memorisation)
honest patient split       : 0.854  (generalisation)
leakage inflation          : +0.062
```

That +6.2 points is pure memorisation of per-patient anatomy baked into
the synthetic generator — exactly what happens silently with real
datasets split by image. Every number in this repo uses a patient split.

## Synthetic CNN run (pipeline check, not medicine)

`python -m scripts.run_synthetic` (287,586-parameter CNN, 12 epochs,
patient-disjoint 288/96/96 images): test accuracy **0.833**, ECE
0.058 -> **0.032** after temperature scaling fitted on validation;
abstaining below 0.90 confidence answers 43.8% of cases at 0.976
accuracy and refers the rest. Contrast slices: low 0.854, high 0.813.
These numbers validate the pipeline on synthetic blobs only.

## Run it

```bash
pip install -r requirements.txt        # numpy + pillow: data, calibration, tests
python -m pytest -q                    # 12 tests; CNN test skips without torch
python -m scripts.ablations            # split/calibration/abstention ablations
python -m scripts.leakage_demo

pip install -r requirements-train.txt  # torch (CPU is fine)
python -m scripts.run_synthetic        # train CNN, calibrate, abstain, slice
```

Real data: folder-per-class, filenames starting with a patient id
(`normal/patient042_img1.png`), loaded by `load_folder_dataset`.
No patient data is bundled with this repo.

## Layout

- `src/data.py` — synthetic generator with per-patient anatomy,
  patient-disjoint splitting (asserted), dHash near-duplicate audit,
  folder-dataset loader, dataset fingerprint
- `src/model.py` — small 3-block CNN (GAP + dropout); optional ResNet-18
  transfer backbone, chosen explicitly
- `src/calibration.py` — ECE, temperature scaling, abstention curve,
  slice metrics, all from scratch on numpy
- `src/train.py` — train → calibrate on validation → evaluate test once
- `src/config.py` — validated run configuration
- `scripts/leakage_demo.py`, `scripts/ablations.py`, `scripts/run_synthetic.py`
- `docs/architecture.md`, `docs/failure-modes.md`, `docs/model-card.md`, `examples/`

## Design choices, briefly

- **Small CNN over a big backbone by default**: on small datasets a huge
  model memorises patients faster; GAP + dropout + label smoothing +
  flip/brightness augmentation are the regularisation that matters.
  Pretrained ResNet-18 is one flag away for larger real datasets.
- **Temperature scaling over Platt/isotonic**: one parameter, cannot
  change accuracy, hard to overfit on a small validation set.
- **Abstention over threshold-tuning alone**: in a clinical workflow the
  useful question is accuracy at a coverage humans can staff.

## Honest limits

- **Synthetic data only in this repo; no diagnostic accuracy is claimed
  or implied.** Synthetic "abnormal" = a bright blob; real pathology is
  nothing like this. Numbers describe the pipeline, not medicine.
- Not a medical device; nothing here is validated for clinical use.
- Contrast-band slicing is a crude scanner-shift proxy, not a fairness
  audit. Real deployment needs site/scanner/age/sex subgroup evaluation
  on governed data.
- No DICOM handling, no multi-label findings, no localisation.

## Ablations (synthetic, numpy logistic model, `python -m scripts.ablations`)

| Piece | Result |
|---|---|
| Leaky image split | 0.917 accuracy (memorisation) |
| Patient split | 0.854 accuracy (honest) |
| Temperature T=1.75 (fit on val) | test ECE 0.058 -> 0.114 — calibration *worsened* here; CNN run improved 0.058 -> 0.032. Both printed, neither hidden |
| Abstention floor 0.90 | coverage 0.427, accuracy on answered 1.000, 55/96 referred |
| dHash audit train vs test | 1 cross-patient near-duplicate hit on synthetic data |
