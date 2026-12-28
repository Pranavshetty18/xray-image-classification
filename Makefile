.PHONY: test leakage ablations synthetic
test:
	python -m pytest -q
leakage:
	python -m scripts.leakage_demo
ablations:
	python -m scripts.ablations
synthetic:
	python -m scripts.run_synthetic
