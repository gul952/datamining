# 07 — Baseline evaluation

## 7A — Core metrics and confidence intervals

Implementation: `src/crisismmd/evaluation.py`; CLI: `scripts/evaluate_probabilities.py`; tests: `tests/test_evaluation.py`.

The evaluator computes accuracy, macro-F1, weighted-F1, per-class precision/recall/F1/support and a fixed-order confusion matrix. All metrics use the 6A locked class order, including classes absent from a particular evaluation split or never predicted. Undefined per-class metrics use zero-division=0 and remain visible rather than silently dropping classes.

The primary uncertainty estimate is a seeded, stratified percentile bootstrap over the observed true classes. Each observed class is resampled with replacement at its original support size; macro-F1 is recomputed over the full declared class order on each of the default 1,000 replicates. This preserves observed class proportions and avoids replicates with zero support for a class that is present. A declared class absent from the evaluated sample remains in the macro average with zero F1; the bootstrap does not fabricate examples for it. The 95% interval uses the 2.5th and 97.5th percentiles. The bootstrap seed defaults to 42 and is persisted.

Evaluation joins the task label CSV to the saved prediction index by exact ordered `pair_key`, and refuses duplicate, missing or reordered keys before reading positional probabilities. The evaluator accepts only `dev` or `test`; final test metrics should be generated once for the chosen final reporting run. It writes JSON metrics, per-class CSV, labelled confusion-matrix CSV and bootstrap-score CSV. Reports contain safe pair-key hashes and artifact hashes, not tweet text or image contents.

Run the final test evaluation for one model:

```bash
python scripts/evaluate_probabilities.py \
  --processed-dir data/processed \
  --results-dir results \
  --task humanitarian \
  --model-id humanitarian__text_mpnet__logistic_regression \
  --split test
```

Use `--split dev` for development diagnostics; `--bootstrap 1000 --seed 42` are the defaults.

Verification: branch-head CI run [46130587712](https://github.com/gul952/datamining/actions/runs/46130587712), commit `7583794d90d6438cdb3752e90d1ad7fabde32bb2`, passed compileall, **291 tests**, and synthetic acquisition smoke test. Unit tests include hand-calculated metrics, absent predicted/true classes, deterministic stratified bootstrap, strict pair-key alignment and report persistence. These are synthetic tests; real test metrics remain pending the Colab data/features and baseline runs.