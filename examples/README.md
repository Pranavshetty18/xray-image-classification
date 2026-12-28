# Examples

## Real-data folder layout (no patient data bundled)
```
dataset/
  normal/    patient042_img1.png  patient042_img2.png
  abnormal/  patient107_img1.png
```
Filename must start with the patient id before `_`; that id is what
keeps a patient in exactly one split.

```python
from src.data import load_folder_dataset, patient_split, audit_near_duplicates
samples = load_folder_dataset("dataset/", size=128)
train, val, test = patient_split(samples)
print(audit_near_duplicates(train, test))  # expect [] on clean data
```

## Abstain-or-answer decision
```python
def decide(prob_abnormal: float, floor: float = 0.90) -> str:
    confidence = max(prob_abnormal, 1 - prob_abnormal)
    if confidence < floor:
        return "refer_to_human"
    return "abnormal" if prob_abnormal >= 0.5 else "normal"
```
Choose `floor` from the abstention curve (`python -m scripts.ablations`)
against referral capacity — never by tuning on the test set.
