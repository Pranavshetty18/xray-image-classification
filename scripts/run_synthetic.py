"""End-to-end on synthetic data:  python -m scripts.run_synthetic
Numbers describe the PIPELINE on synthetic images. They are not, and
must never be quoted as, X-ray diagnostic accuracy."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import audit_near_duplicates, make_synthetic, patient_split
from src.train import train_and_evaluate


def main():
    samples = make_synthetic()
    train, val, test = patient_split(samples)
    dupes = audit_near_duplicates(train, test)
    print(f"near-duplicate audit train vs test: {len(dupes)} cross-patient hits")
    _, report = train_and_evaluate(samples)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
