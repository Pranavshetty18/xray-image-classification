.PHONY: test leakage ablations synthetic demo
test:
	python -m pytest -q
leakage:
	python -m scripts.leakage_demo
ablations:
	python -m scripts.ablations
synthetic:
	python -m scripts.run_synthetic
demo:
	python -m scripts.train_checkpoint --out checkpoints/synthetic_logistic.npz --demo-image-out examples/demo_synthetic_abnormal.png
	python -m scripts.predict examples/demo_synthetic_abnormal.png --checkpoint checkpoints/synthetic_logistic.npz --threshold 0.90 --json-out prediction.json --annotated-out annotated.png
