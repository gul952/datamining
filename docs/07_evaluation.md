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

## 7B — Per-event metrics and error analysis

Implementation: `src/crisismmd/error_analysis.py`; CLI: `scripts/analyze_errors.py`; tests: `tests/test_error_analysis.py`.

The analysis joins task labels and predictions by exact ordered `pair_key`, then maps each pair to `event_name` from the shared master pair table. It computes macro-F1, support, correct and error counts for each event. The macro-F1 uses the full task class order, so absent classes remain explicit zero-F1 contributions; small event groups are retained and clearly labelled with their sample count.

The report also ranks the most frequent true-class/predicted-class confusions and lists misclassified examples with only safe identifiers (`pair_key`, event name), true/predicted class and confidence. It never exports tweet text, image paths or image contents. Outputs are per-event CSV, top-confusions CSV, misclassified-pairs CSV and a JSON summary under `results/error_analysis/{model_id}/`.

Run after 7A for dev diagnostics or the final test report:

```bash
python scripts/analyze_errors.py \
  --processed-dir data/processed \
  --results-dir results \
  --task humanitarian \
  --model-id humanitarian__text_mpnet__logistic_regression \
  --split test
```

Verification: branch-head CI run [46130899924](https://github.com/gul952/datamining/actions/runs/46130899924), commit `339b68d4162ce41809062806e68ee27c8035d459`, passed compileall, **295 tests**, and synthetic acquisition smoke test. Tests cover per-event groups including one-row events and absent classes, top confusions, safe-ID-only misclassified reports, artifact persistence and pair-key validation. Results are synthetic-code-path tests; real per-event findings require Colab features and baseline predictions.


## 7C — Timing, comparison table and figures

Implementation: `src/crisismmd/comparison.py`; CLI: `scripts/build_baseline_table.py`; tests: `tests/test_comparison.py`.

The comparison builder requires a complete 6E suite manifest with zero failed experiments, each model's saved metadata, its final 7A test metrics report, and the feature-store manifest for its representation. It combines:

- Task/configuration, modality, extractor, classifier and feature dimension.
- Final test macro-F1 with bootstrap CI, accuracy and weighted-F1.
- Final refit fit time and test prediction time from model metadata. MLP times are summed across its five final ensemble members.
- Extraction time summed across train/dev/test only when all three split runtimes were measured and retained in the Colab feature-extraction summary.
- CPU encoder time per input from the saved 200-row CPU timing sample when available.
- Train/dev/test labelled row counts, selected hyperparameters, seed, device and batch size.

Missing timing evidence is represented as an empty CSV value and marked `partially_unavailable`; it is never estimated from another device or fabricated. Cached feature splits may not have runtime records. TF-IDF CPU encoder timing is not applicable and remains empty. The MLP training metadata now also records final test prediction time per seed and the ensemble total.

The builder writes the rubric-compatible `results/tables/baseline_table.csv`, a JSON evidence manifest, and (when Matplotlib is installed) per-task macro-F1 bar charts with bootstrap error bars under `results/figures/`.

Run after all baseline experiments and their final test evaluation reports have been generated:

```bash
python scripts/build_baseline_table.py --results-dir results --features-dir features
```

Verification: branch-head CI run [46131150976](https://github.com/gul952/datamining/actions/runs/46131150976), commit `751844b670f2e3ad0836579d5a2058c3cd990caf`, passed compileall, **298 tests**, and synthetic acquisition smoke test. Tests verify evidence aggregation, dimension/metric/timing fields, strict refusal of incomplete suites and null (not fabricated) extraction timing. Real comparison rows and figures require Colab-generated feature timing, actual model runs and final test metrics.


## 8A — Informative task and extractor ablation coverage

Implementation: `src/crisismmd/ablation.py`; CLI: `scripts/verify_ablation_coverage.py`; tests: `tests/test_ablation.py`.

The 6E default suite includes both the primary eight-class humanitarian task and the secondary informative/not-informative task across all four representations and both classifier families. The 8A verifier checks the resulting 16 model identities, official task class order in both `classes.json` and model metadata, dev-only selection/test isolation metadata, feature-store row order, and train OOF/dev/test probability shape, finiteness and row-normalisation. It verifies each prediction CSV's pair-key sequence against the labelled subset of the shared feature-store index, rather than assuming label CSV order matches feature order.

Run after the 6E suite has completed:

```bash
python scripts/verify_ablation_coverage.py
```

The verifier writes `results/tables/ablation_coverage.json` and fails on any missing model, class-order mismatch or alignment error. This is a coverage/contract check, not a claim that real data results exist. CI run [46131431505](https://github.com/gul952/datamining/actions/runs/46131431505), commit `82d20ffe66534c8ec52f319ade018efec537ff14`, passed compileall, **303 tests**, and synthetic acquisition smoke test.

## 8B — Train-overlap-filtered test sensitivity

Implementation: `src/crisismmd/sensitivity.py`; CLI: `scripts/run_overlap_sensitivity.py`; tests: `tests/test_sensitivity.py`.

This supplementary sensitivity analysis does not alter the official split or retrain/select a model. It identifies test pair keys that share a 2E cross-split duplicate group with at least one train row. Included issue types are repeated tweet ID, normalised-text duplicate, exact-image duplicate (reported as `split_leakage` by 2E), and perceptual-image split leakage. It removes only the implicated test rows from the evaluation population and re-evaluates the same saved test probabilities on the remaining rows.

For each model, the JSON report stores full-test and train-overlap-filtered metrics/95% bootstrap intervals, original/excluded/remaining counts, per-class population counts, and a hash of excluded test pair keys. It also writes an excluded-pair-key CSV with the exclusion reason. If no rows remain, the analysis fails clearly rather than reporting meaningless metrics. The official full-test results remain the primary results; this filtered population is labelled sensitivity-only and cannot replace them.

Example:

```bash
python scripts/run_overlap_sensitivity.py \
  --processed-dir data/processed \
  --results-dir results \
  --leakage-issues results/leakage_audit/leakage_issues.csv \
  --task humanitarian \
  --model-id humanitarian__text_mpnet__logistic_regression
```

CI run [46131431505](https://github.com/gul952/datamining/actions/runs/46131431505), commit `82d20ffe66534c8ec52f319ade018efec537ff14`, passed compileall, **303 tests**, and synthetic acquisition smoke test. Real overlap counts and sensitivity metrics require the actual 2E leakage audit and Colab-generated test probabilities.
