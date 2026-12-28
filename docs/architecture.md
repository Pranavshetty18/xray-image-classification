# Architecture

```mermaid
flowchart LR
  A[Synthetic generator or folder dataset] --> B[Patient-disjoint split<br/>asserted in code]
  B --> C[dHash near-duplicate audit]
  B --> D[Train small CNN<br/>augment + label smoothing]
  D --> E[Fit temperature<br/>VALIDATION only]
  E --> F[Evaluate test ONCE]
  F --> G[Accuracy + ECE before/after]
  F --> H[Abstention curve<br/>coverage vs accuracy]
  F --> I[Contrast-slice metrics]
```

## Layers
- `src/data.py` — data integrity: synthetic generator with per-patient
  anatomy, patient split (asserted disjoint), dHash audit, folder loader,
  dataset fingerprint. No model code lives here.
- `src/model.py` — model definition only (small CNN default, ResNet-18
  flag). Lazy torch import so data/calibration/tests run on numpy alone.
- `src/calibration.py` — ECE, temperature scaling, abstention, slices,
  from scratch on numpy; unit-testable without training anything.
- `src/train.py` — the only place order-of-operations lives:
  split -> train -> calibrate on validation -> test once.
- `src/config.py` — validated `RunConfig`; bad fractions/thresholds fail
  at startup instead of producing a plausible wrong report.
- `scripts/` — runnable entry points (`leakage_demo`, `ablations`,
  `run_synthetic`), each printing synthetic-only numbers.

## Invariants (enforced, not promised)
1. A patient id appears in exactly one split (`assert` in `patient_split`).
2. Temperature is fitted on validation logits only; test is touched once.
3. No patient data is bundled; real data enters via `load_folder_dataset`
   with patient id in the filename.
4. Every reported number names its split strategy and dataset fingerprint.
