# Phase 1 pipeline. Run order: download -> master -> audit -> features -> validate -> baselines -> tables.
PY ?= python3

.PHONY: help setup test smoke download master audit text-features image-features validate baselines tables all clean

help:
	@echo "Targets: setup test smoke download master audit text-features image-features validate baselines tables all"

setup:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

# Full pipeline on synthetic data (no internet, no GPU). Implemented in Chunk 9.
smoke:
	$(PY) scripts/smoke_test.py

# Real-data steps (Colab). Scripts are added in Chunks 2-7.
download:
	$(PY) scripts/download_data.py
master:
	$(PY) scripts/build_master_table.py
audit:
	$(PY) scripts/audit_dataset.py
text-features:
	$(PY) scripts/extract_features.py --modality text
image-features:
	$(PY) scripts/extract_features.py --modality image
validate:
	$(PY) scripts/validate_features.py
baselines:
	$(PY) scripts/run_baselines.py
tables:
	$(PY) scripts/make_tables.py

all: download master audit text-features image-features validate baselines tables

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
