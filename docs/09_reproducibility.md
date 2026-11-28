# 09 — Reproducibility and usability

## 9A — README, setup and licence

`README.md` now documents dataset scope, the CC BY-NC-SA 4.0 attribution/share-alike/non-commercial requirements, environment installation, the two Colab notebooks, the local baseline/evaluation sequence, key artefacts, quality gates and the boundary between synthetic CI verification and real-data findings. The lightweight local environment uses `requirements-core.txt`; the Colab feature-extraction environment uses `requirements.txt`.

## 9B — Makefile and offline smoke test

The Makefile now exposes working targets for core setup, Colab setup, tests, offline smoke, data acquisition, master-table construction, core/leakage audit, feature validation, baseline suite, ablation coverage, test evaluation, error reports, overlap sensitivity and comparison tables. `make smoke` compiles the project and runs the synthetic acquisition CLI in a temporary directory, asserting the synthetic manifest exists. It never downloads CrisisMMD or pretrained weights.

Run:

```bash
make setup
make test
make smoke
```

The GitHub Actions workflow invokes `make smoke`, so the documented target is exercised on every relevant push.

## 9C — Fresh-checkout reproducibility audit

`scripts/reproducibility_audit.py` checks required source/docs/notebook/config files, compiles source/scripts/tests, executes `--help` for all supported user-facing CLIs, optionally runs the full test suite, and can require a clean Git working tree. CI runs it with `--skip-tests --require-clean` after the dedicated test and smoke steps. This catches missing entry points and checkout-only path/import issues without requiring dataset downloads or GPU weights.

Verification: branch-head CI run [46131826776](https://github.com/gul952/datamining/actions/runs/46131826776), commit `5065ff76b20a3f38843d40b9d53a5754e47de671`, passed compileall, **306 tests**, `make smoke`, and the clean-checkout CLI/repository audit. The audit reported a clean Git tree and all CLI help checks successful. This is a clean-source-checkout verification, not a real-data execution.