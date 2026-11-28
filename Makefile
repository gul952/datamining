# DS311 CrisisMMD pipeline targets. See README.md and docs/04_colab_run_guide.md.
PY ?= python3
PROCESSED ?= data/processed
FEATURES ?= features
RESULTS ?= results
TASKS ?= humanitarian informative
FEATURE_SET ?= text_mpnet text_tfidf image_clip image_resnet50
CLASSIFIERS ?= logistic_regression mlp

.PHONY: help setup setup-colab test smoke download master audit audit-core audit-leakage validate baselines ablation-check evaluate errors sensitivity tables clean

help:
	@echo 'setup setup-colab test smoke download master audit validate baselines ablation-check evaluate errors sensitivity tables clean'

setup:
	$(PY) -m pip install -r requirements-core.txt

setup-colab:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

smoke:
	$(PY) -m compileall -q src scripts tests
	@tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; $(PY) scripts/download_data.py --synthetic --output-dir "$$tmp/annotations"; test -s "$$tmp/annotations/synthetic_manifest.json"

download:
	$(PY) scripts/download_data.py

master:
	$(PY) scripts/build_master_table.py

audit-core:
	$(PY) scripts/audit_dataset.py

audit-leakage:
	$(PY) scripts/audit_leakage.py

audit: audit-core audit-leakage

validate:
	$(PY) scripts/validate_features.py --processed-dir $(PROCESSED) --features-dir $(FEATURES)

baselines:
	$(PY) scripts/run_baseline_suite.py --processed-dir $(PROCESSED) --features-dir $(FEATURES) --output-dir $(RESULTS)

ablation-check:
	$(PY) scripts/verify_ablation_coverage.py --processed-dir $(PROCESSED) --features-dir $(FEATURES) --results-dir $(RESULTS)

evaluate:
	@set -e; for task in $(TASKS); do for feature in $(FEATURE_SET); do for classifier in $(CLASSIFIERS); do model_id="$${task}__$${feature}__$${classifier}"; $(PY) scripts/evaluate_probabilities.py --processed-dir $(PROCESSED) --results-dir $(RESULTS) --task $$task --model-id $$model_id --split test; done; done; done

errors:
	@set -e; for task in $(TASKS); do for feature in $(FEATURE_SET); do for classifier in $(CLASSIFIERS); do model_id="$${task}__$${feature}__$${classifier}"; $(PY) scripts/analyze_errors.py --processed-dir $(PROCESSED) --results-dir $(RESULTS) --task $$task --model-id $$model_id --split test; done; done; done

sensitivity:
	@set -e; for task in $(TASKS); do for feature in $(FEATURE_SET); do for classifier in $(CLASSIFIERS); do model_id="$${task}__$${feature}__$${classifier}"; $(PY) scripts/run_overlap_sensitivity.py --processed-dir $(PROCESSED) --results-dir $(RESULTS) --task $$task --model-id $$model_id; done; done; done

tables:
	$(PY) scripts/build_baseline_table.py --results-dir $(RESULTS) --features-dir $(FEATURES)

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete