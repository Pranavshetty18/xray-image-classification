# Failure modes — measured, not hypothetical

All numbers synthetic-pipeline behaviour; none is diagnostic accuracy.

| Failure | How it shows up | Defence here | Residual risk |
|---|---|---|---|
| Patient leakage | Leaky split 0.917 vs patient split 0.854 (+6.2 pts memorisation) | Patient-disjoint split, asserted | Patient ids wrong/missing in real data |
| Near-duplicate leakage | Re-saved image crosses splits | dHash audit (Hamming <= 4); 1 cross-patient hit on synthetic train/test | Crops/rotations can defeat dHash |
| Overconfident probabilities | "90% abnormal" right far less often | Temperature scaling on validation + ECE | See below: can worsen test ECE |
| Calibration overfit | Logistic ablation: T=1.75 fit on val, test ECE 0.058 -> 0.114 | Report ECE before AND after; never hide either | Small validation sets make T noisy |
| Forced guessing | Low-confidence cases guessed anyway | Abstention floor; at 0.90 coverage 0.427, answered acc 1.000 (synthetic) | Referral volume may exceed staffing |
| Hidden subgroup failure | Headline acc hides a failing slice | Contrast-band slice metrics | Contrast is a crude scanner proxy only |
| Shortcut learning | "Any bright blob = abnormal" | Normal scans get fainter artefacts 35% of the time | Synthetic shortcut structure != real pathology |
| Threshold gaming | Tuning floor on test | Floors reported as a curve, chosen on val/staffing | Curve still read by humans; discipline required |

## The calibration result we did not hide
In `scripts/ablations.py` (numpy logistic model), temperature scaling
fitted on validation *worsened* test ECE (0.058 -> 0.114), while in the
CNN run it improved ECE (0.058 -> 0.032). Same method, opposite outcome:
calibration transfer depends on validation size and model. That is why
this repo always prints ECE before and after, and why "we calibrated"
is not a safety claim by itself.
