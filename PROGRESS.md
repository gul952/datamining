# PROGRESS — granular checkpoint tracker

Work proceeds through successive checkpoints during an active user-authorized continuation; do not wait for a new prompt between checkpoints. Preserve a separate implementation/test/documentation/verification gate for each checkpoint, and stop only for a genuine blocker or when the active session ends.

| Area | Checkpoint | Effort | Status |
|---|---|---:|---|
| Bootstrap | 0 — repository scaffold | Low | DONE (2026-11-27; existing tag `chunk0-done`) |
| Problem | 1 — problem formulation | High | DONE (2026-11-27; existing tag `chunk1-done`) |
| Data audit | 2A — reconnaissance and data contract | Low | DONE (2026-11-27; data contract + repo gap review committed) |
| Data audit | 2B — robust dataset acquisition | Medium-High | DONE (2026-11-28; CI green, 20 tests passed) |
| Data audit | 2C — pair keys, master table, label tables | High | DONE (2026-11-28; CI green, 34 tests passed) |
| Data audit | 2D — core data-quality audit | Medium-High | DONE (2026-11-28; CI green, 39 tests passed) |
| Data audit | 2E — duplicates, leakage, label consistency | High | DONE (2026-11-28; CI green, 45 tests passed) |
| Data audit | 2F — report and notebook integration | Medium-High | DONE (2026-11-28; CI green, 48 tests passed) |
| Text | 3A — cleaning contract and tests | Medium | DONE (2026-11-28; CI run 46060981557, 71 tests) |
| Text | 3B — MPNet embedding extractor | High | DONE (2026-11-28; CI run 46061512358, 94 tests) |
| Text | 3C — train-only TF-IDF and docs | Medium-High | DONE (2026-11-28; CI run 46061859803, 118 tests) |
| Images | 4A — path resolution and image quality | Medium | DONE (2026-11-28; CI run 46062395898, 148 tests) |
| Images | 4B — CLIP image extractor | High | DONE (2026-11-28; CI run 46062878754, 174 tests) |
| Images | 4C — ResNet-50 ablation extractor | Medium-High | DONE (2026-11-28; CI run 46063192900, 198 tests) |
| Storage | 4D — manifests, checkpoints, persistence | High | DONE (2026-11-28; CI run 46063748572, 221 tests) |
| Colab | 4E — download and audit notebook stages | High | DONE (notebook and 228-test CI gate; real Colab run pending) |
| Colab | 4F — extraction, validation, push notebook stages | High | DONE (notebook and 228-test CI gate; real Colab run/push pending) |
| Validation | 5A — structural and alignment checks | Medium-High | DONE (CI run 46066009425; 244 tests passed) |
| Validation | 5B — numerical/representation diagnostics | High | DONE (CI run 46068740748; 251 tests passed) |
| Validation | 5C — validation report and evidence | Medium | NOT STARTED |
| Baselines | 6A — experiment/split contract | Medium-High | NOT STARTED |
| Baselines | 6B — Logistic Regression | High | NOT STARTED |
| Baselines | 6C — MLP | High | NOT STARTED |
| Baselines | 6D — OOF probabilities and artefacts | High | NOT STARTED |
| Baselines | 6E — orchestration across tasks/modalities | Max | NOT STARTED |
| Evaluation | 7A — metrics and confidence intervals | High | NOT STARTED |
| Evaluation | 7B — error analysis and per-event results | Medium-High | NOT STARTED |
| Evaluation | 7C — timing, comparison tables, interpretation | High | NOT STARTED |
| Extras | 8A — informative task and extractor ablations | Medium-High | NOT STARTED |
| Extras | 8B — dedup sensitivity and optional analysis | Medium | NOT STARTED |
| Reproducibility | 9A — README/setup/licence instructions | Medium | NOT STARTED |
| Reproducibility | 9B — Makefile/CLI/synthetic smoke test | Medium | NOT STARTED |
| Reproducibility | 9C — fresh-checkout audit | Medium | NOT STARTED |
| Handover | 10A — Person 2 feature/experiment contract | Medium-High | NOT STARTED |
| Handover | 10B — defence preparation | High | NOT STARTED |
| Handover | 10C — Person 2 start-here and handoff review | Medium-High | NOT STARTED |
| Release | 11A — requirement-by-requirement compliance | High | NOT STARTED |
| Release | 11B — regression and release verification | Max | NOT STARTED |

## Current branch and next action

- Planning branch: `planning/fine-grained-workplan` (documentation-only snapshot).
- Active implementation branch: `phase1/person1-work` (created from the updated planning branch). All upcoming checkpoints must be committed here, not on `main`.
- Revised detailed workflow: `HANDOFF_PLAN.md`, section 8.
- Instructor approval: **user confirmed obtained on 2026-11-27**; approval is no longer a blocker.
- Repository access: connected GitHub App has push permission (verified 2026-11-27).
- **Next checkpoint:** `5C — validation report and evidence outputs` on `phase1/person1-work`; continue automatically within the active work session after each checkpoint passes its gates.
- 2A completed: official schema and split metadata documented in `docs/02_data_contract.md`; implementation gaps recorded; class-label metadata verification decision D25 logged.
- 2C completed: `build_master_tables` and `make_pair_key` in `src/crisismmd/data.py`; `scripts/build_master_table.py`; outputs are one `master_pairs.csv`, independent humanitarian/informative label tables, and a SHA-256/count manifest. D27 locks exact-duplicate handling and hard-fail conflict rules. CI run `46057236586` passed compile, **34 tests**, and synthetic acquisition smoke test.
- 2F completed: consolidated report `docs/02_dataset_audit.md`, integrated notebook `notebooks/02_dataset_audit.ipynb`, and `tests/test_audit_notebook.py`. The notebook runs 2D and 2E against the prebuilt 2C tables, checks acquisition provenance conservatively, displays summary/class/event/alignment/issue tables without raw tweet text, and retains all rows. GitHub Actions run [46060272485](https://github.com/gul952/datamining/actions/runs/46060272485) passed compilation, **48 tests**, the synthetic notebook integration test and synthetic acquisition smoke test. Real CrisisMMD findings remain pending.
- 2E implemented: `src/crisismmd/leakage.py`, `scripts/audit_leakage.py`, `tests/test_leakage_audit.py`, and `docs/02_leakage_audit.md`. Detects repeated tweet IDs, normalised-text groups, exact-image MD5 duplicates, cross-split pHash candidates (Hamming threshold 4), retweet markers, very short text, heuristic possible non-English text, cross-task pair overlap, duplicate/conflicting task labels, invalid index/name mapping, and label/master split mismatch. No rows are filtered; output includes issue severity and handling suggestions. GitHub Actions run [46059472979](https://github.com/gul952/datamining/actions/runs/46059472979) passed compileall, **45 tests**, and the synthetic acquisition smoke test. Synthetic-only verification; no real CrisisMMD findings claimed.
- 2D completed: `src/crisismmd/audit.py`, `scripts/audit_dataset.py`, `tests/test_dataset_audit.py`, and `docs/02_core_dataset_audit.md`. The non-destructive audit covers text missingness/lengths, image availability/decode/dimensions/tiny images, event and class counts by split/event, and master/task alignment. Explicit denominators and zero-count classes are included; 32 px default tiny threshold is configurable (D28). CI run [46058481506](https://github.com/gul952/datamining/actions/runs/46058481506) passed compileall, **39 tests**, and synthetic acquisition smoke test. No real CrisisMMD findings are claimed; timestamp distribution is unavailable from the 2C schema.
- 2B completed: robust loader, CLI, image materialiser, retry/snapshot fallback, JSONL export and manifest are committed. CI run `46055341295` succeeded: `compileall` passed, **20 tests passed**, and synthetic CLI smoke test passed. Real Hub download remains unverified here; the sandbox cannot access `huggingface.co`.

- 4D completed: `src/crisismmd/feature_store.py` persists dense `.npy` and sparse CSR `.npz` splits with ordered, unique `pair_key` indexes, per-split manifests, matrix/row-index/part SHA-256 hashes, shape/dtype/extractor metadata, atomic writes, resumable parts, and default 90 MiB per-part enforcement. `load_feature_split` validates and reconstructs the exact row order; `tests/test_feature_store.py` covers round-trips, forced dense/sparse splitting, interrupted resume/repair, incompatibility, and tampering; `docs/04_feature_storage.md` documents the format. CI run [46063748572](https://github.com/gul952/datamining/actions/runs/46063748572) passed compileall, **221 tests**, and synthetic acquisition smoke test. No real dataset features have been persisted yet.
- 4C completed: `extract_resnet50_embeddings` in `src/crisismmd/image_features.py` uses Torchvision ResNet-50 with explicit `IMAGENET1K_V2` weights and the weight-provided transform, replaces `fc` with Identity to emit 2048-d pooled features, and returns float32 L2-normalised features with row-aligned zero/status records for invalid images. Config and D31 pin the weights/normalisation. CI run [46063192900](https://github.com/gul952/datamining/actions/runs/46063192900) passed compileall, **198 tests**, and synthetic acquisition smoke test. Real ResNet weights/inference and extraction timing remain pending Colab.
- 4B completed: `extract_clip_embeddings` in `src/crisismmd/image_features.py` uses OpenCLIP ViT-B/32 with the QuickGELU-compatible OpenAI weights configuration, batches valid images, returns 512-d float32 L2-normalised vectors, preserves original rows with zero vectors and structured failure statuses, and reports valid indices/timing. Lazy model loading avoids weight downloads when every input is invalid. D30 records the activation compatibility. `tests/test_clip_features.py` mocks both injected and lazy real-model paths without downloading weights. CI run [46062878754](https://github.com/gul952/datamining/actions/runs/46062878754) passed compileall, **174 tests**, and synthetic acquisition smoke test. Real CLIP weights/inference and hardware timing remain pending Colab.
- 4A completed: `src/crisismmd/image_features.py` now provides `ImagePreprocessResult` and `preprocess_image` for dataset-relative/absolute-under-root paths, PIL images, encoded bytes and Hugging Face image dictionaries. It rejects traversal and symlink escapes; distinguishes missing/unsafe/corrupt/unsupported sources; applies EXIF orientation; converts grayscale and other modes to RGB; composites alpha on white; reports dimensions and D28 tiny status without filtering. `tests/test_image_preprocessing.py` covers the source types and edge cases; `docs/04_image_preprocessing.md` defines the contract. CI run [46062395898](https://github.com/gul952/datamining/actions/runs/46062395898) passed compileall, **148 tests**, and synthetic acquisition smoke test. Real corpus image counts/quality remain pending Colab.
- 3C completed: `fit_tfidf_features`, `transform_tfidf_features`, and `load_tfidf_vectorizer` in `src/crisismmd/text_features.py` fit word 1–2 gram TF-IDF on train only, transform dev/test without refitting, preserve row order in float32 CSR matrices, and persist vocabulary/vectorizer/metadata with integrity hashes. Tests prove dev/test-only terms cannot enter the vocabulary and fitted vocabulary/IDF remain unchanged after transforms. CI run [46061859803](https://github.com/gul952/datamining/actions/runs/46061859803) passed compileall, **118 tests**, and synthetic acquisition smoke test. Real-corpus matrices and vocabulary remain pending Colab.
- 3B completed: `src/crisismmd/text_features.py` implements batched MPNet extraction with lazy CUDA/MPS/CPU selection, 768-d float32 output, L2 normalisation, zero-vector empty-row handling, timing metadata, input/settings fingerprints, atomic per-batch checkpoints and SHA-256 verification. Complete checkpoints reconstruct without reloading the model; partial checkpoints encode only missing batches. Added fake-model tests in `tests/test_text_features.py` and updated `docs/03_text_preprocessing.md`. CI run [46061512358](https://github.com/gul952/datamining/actions/runs/46061512358) passed compileall, **94 tests**, and synthetic acquisition smoke test. Real weights/inference and accelerator timings remain pending Colab.
- 3A completed: `src/crisismmd/text_clean.py`, `tests/test_text_clean.py`, and `docs/03_text_preprocessing.md` implement and test light neural cleaning and stronger lowercased TF-IDF normalisation. Coverage includes URLs, mentions, RT prefixes, hashtag words, emoji, whitespace, null/NaN/blank values, deterministic output, and clean-to-empty fallback/opt-out. CI run [46060981557](https://github.com/gul952/datamining/actions/runs/46060981557) passed compileall, **71 tests**, and the synthetic acquisition smoke test. An initial test run identified a retweet-author colon edge case; the regex was corrected before the passing run. Synthetic tests only; no real corpus distribution or model inference is claimed.

## Completion and environment notes

- Chunk 0 scaffold: `configs/config.yaml`, requirements files, Makefile, licence note, decisions D01-D22, source skeleton, and 4 passing tests were recorded in the existing progress history.
- Chunk 1: `docs/01_problem_formulation.md` includes the problem card, objective, modalities, target, outcome, success criteria, evaluation design, scope, assumptions/risks, and ethics/licence notes.
- Real class counts and all final real-data metrics remain pending until the Colab real-data workflow has been executed.
- Sandbox limitation recorded in D22: no GPU and no access to `huggingface.co`; use synthetic data for code-path tests and clearly label them. Do not present synthetic test output as dataset findings.
- Never mark any real-data-dependent checkpoint DONE before the Colab outputs have been generated and verified.


- 4E completed (notebook implementation/static gate): `notebooks/04_colab_download_audit.ipynb` downloads both approved task configs across all three official splits in Colab, builds 2C tables, runs the 2D/2E audits, and records provenance. Reruns verify annotation JSONL SHA-256/size, master source/output hashes, and audit input/output hashes before reuse. Acquisition manifests now include `annotation_file_name`, `annotation_sha256`, and `annotation_size_bytes`. `tests/test_colab_notebooks.py` compiles every cell and checks the real-data/no-secret/no-raw-text gates; `tests/test_data.py` verifies annotation hashes. CI run [46065077188](https://github.com/gul952/datamining/actions/runs/46065077188) passed compileall and **228 tests**. **Real Colab download and audit remain pending.**
- 4F completed (notebook implementation/static gate): `notebooks/04_colab_feature_extraction.ipynb` extracts train-only TF-IDF, MPNet, CLIP and ResNet for train/dev/test, persists outputs/checkpoints in Drive, checks exact `pair_key` alignment and numeric/size constraints, runs up to 200-pair CPU timing, and optionally pushes only `features/` using a Colab Secret. Raw data, images, model weights and tokens are never staged. CI run [46064745567](https://github.com/gul952/datamining/actions/runs/46064745567) passed **228 tests** including notebook compile and static secret/staging checks. **Real model inference and optional push remain pending Colab.** See `docs/04_colab_run_guide.md`.

- 5A completed: `src/crisismmd/validation.py`, `scripts/validate_features.py`, `tests/test_feature_validation.py`, `docs/05_feature_validation.md`, and the 4F notebook integration provide structural checks for master/label tables, exact feature pair-key order, feature-store hashes/shapes, finite values, L2 norms, MPNet empty-text zeros, image sidecar hashes/order/status and row semantics. CI run [46066009425](https://github.com/gul952/datamining/actions/runs/46066009425) at commit `6a4b4220cafe693bc50191c201d684316ba251ec` passed compileall, **244 tests**, and the synthetic acquisition smoke test. This is synthetic code-path evidence only; real-data validation remains pending the Colab 4E/4F run.

- 5B completed: `src/crisismmd/feature_diagnostics.py`, `scripts/diagnose_features.py`, `tests/test_feature_diagnostics.py`, and the expanded `docs/05_feature_validation.md` implement read-only per-dimension variance, duplicate-row diagnostics, labelled cosine nearest-neighbour purity, class-centroid separation, bounded PCA/TruncatedSVD and t-SNE projections, and cross-modal similarity-structure agreement. The orchestrator requires 5A to pass and verifies the source feature hashes remain unchanged. CI run [46068740748](https://github.com/gul952/datamining/actions/runs/46068740748) at commit `1a16471462a1178ef51d57405e642857db6755de` passed compileall, **251 tests**, and synthetic acquisition smoke test. Synthetic-only verification; real corpus diagnostics remain pending Colab.
