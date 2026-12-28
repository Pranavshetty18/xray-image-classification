# Model card — synthetic pipeline demonstrator

- **Model**: 3-block CNN, 287,586 parameters, GAP + dropout 0.35;
  optional ResNet-18 transfer backbone (`pretrained=True`).
- **Training data**: synthetic images only (`make_synthetic`, seed 3):
  per-patient anatomy + opacity blob for "abnormal", fainter artefacts
  on some normals. No patient data bundled or used.
- **Intended use**: demonstrating leakage-proof splitting, calibration
  and abstention methodology. Education / interview discussion.
- **Out of scope**: diagnosis, triage, screening, any clinical decision.
  Not a medical device; not validated for clinical use.
- **Evaluation**: patient-disjoint split (asserted), temperature fitted
  on validation, test evaluated once; accuracy, ECE before/after,
  abstention coverage curve, contrast-slice accuracy, dataset
  fingerprint logged.
- **Synthetic results**: CNN test accuracy 0.833, ECE 0.058 -> 0.032;
  abstaining below 0.90 answers 43.8% at 0.976 accuracy. These describe
  the pipeline on synthetic blobs, never medicine.
- **Known limitations**: no DICOM, no multi-label findings, no
  localisation, no site/scanner/age/sex subgroup audit, calibration can
  worsen test ECE on small validation sets (see failure-modes.md).
- **Before any real use**: governed dataset with verified patient ids,
  external-site validation, subgroup evaluation, prospective silent
  trial, regulatory review. None of that has happened here.
