# Defence Q&A — DS311 CrisisMMD Person 1

These answers describe the implemented design. **No real CrisisMMD benchmark result is claimed until both Colab notebooks, the baseline suite and final evaluation have run successfully.** Cite the linked source/docs during the demo.

## Problem and dataset

### 1. What is the research question?
Whether combining tweet text and attached images gives a meaningful improvement in humanitarian classification over either modality alone, and whether any gain justifies added complexity. Person 1 supplies unimodal baselines; Person 2 owns fusion and complexity analysis. Evidence: `HANDOFF_PLAN.md`, `README.md`.

### 2. Why CrisisMMD?
It is a public multimodal disaster-response dataset containing tweet text, associated images and humanitarian/informative annotations. The instructor-approved dataset supports the project's text-image comparison. Evidence: `docs/02_data_contract.md`, `docs/02_dataset_audit.md`.

### 3. What are the prediction tasks?
Primary: eight-class humanitarian category classification. Secondary: binary informative vs not_informative classification. The image-only `damage` configuration is excluded to keep the objective text-image compatible. Evidence: `src/crisismmd/data.py` (`EXPECTED_LABEL_NAMES`), `DECISIONS.md` D01.

### 4. What is one observation?
One annotated tweet-image pair, identified by a stable string `pair_key` derived from tweet and image identifiers. A tweet with multiple annotated images can contribute multiple distinct pair rows. Evidence: `src/crisismmd/data.py`, `docs/02_pair_tables.md`.

### 5. Why preserve official train/dev/test splits?
To respect the dataset protocol and avoid contaminating model selection with final evaluation data. Dev is used for hyperparameter selection/early stopping; test is inference-only until final reporting. Evidence: `src/crisismmd/experiment.py`, `src/crisismmd/models.py`.

### 6. What is the dataset licence?
The project records CC BY-NC-SA 4.0: provide attribution, link the licence, indicate changes, share adaptations under the same licence, and do not use the dataset/adaptations commercially. Third-party content terms also need review. Evidence: `README.md`, `LICENSE_NOTE.md`.

## Data quality and preprocessing

### 7. How do you know text and image rows align?
The shared master pair table defines pair identity and official split. Each feature split stores an ordered `row_index.jsonl` with unique pair keys, hashes and a manifest. Validators compare every feature's row order and task-label subset against this source index. Evidence: `src/crisismmd/feature_store.py`, `src/crisismmd/validation.py`.

### 8. Do you silently remove missing images or poor-quality rows?
No. Preprocessing records image status and preserves row positions. Feature validation reports zero vectors/statuses and does not silently drop rows; the approved common-row policy is enforced explicitly by the validation contract. Evidence: `src/crisismmd/image_features.py`, `docs/04_image_preprocessing.md`, `src/crisismmd/validation.py`.

### 9. How is text cleaned for MPNet?
Lightly: remove URLs, mentions and leading retweet marker/author, normalise whitespace, preserve casing, punctuation and emoji, and retain hashtag words without the `#`. Empty/blank inputs have explicit handling. Evidence: `src/crisismmd/text_clean.py`, `docs/03_text_preprocessing.md`.

### 10. Why have a separate TF-IDF cleaner?
TF-IDF benefits from lowercasing and word-token normalisation, while neural encoders benefit from natural text. Both cleaners retain stopwords by default and their distinct behaviour is documented. Evidence: `src/crisismmd/text_clean.py`, `src/crisismmd/text_features.py`.

### 11. Why MPNet?
`sentence-transformers/all-mpnet-base-v2` produces 768-dimensional sentence embeddings, giving a strong frozen semantic text representation without task-specific fine-tuning. Outputs are float32 and L2-normalised. Evidence: `src/crisismmd/text_features.py`.

### 12. Why CLIP?
OpenCLIP ViT-B/32 with OpenAI weights provides a 512-dimensional image representation aligned with broad visual semantics. The QuickGELU architecture variant matches the OpenAI weights. Evidence: `src/crisismmd/image_features.py`, `DECISIONS.md` D30.

### 13. Why TF-IDF and ResNet-50?
They provide complementary low-cost/classical ablations: sparse word 1–2-gram TF-IDF fitted on train only, and a 2048-dimensional pooled ImageNet ResNet-50 representation. Evidence: `src/crisismmd/text_features.py`, `src/crisismmd/image_features.py`.

### 14. Why L2-normalise features?
It controls vector magnitude and gives consistent row-scale for cosine-like representations and comparable downstream baselines. Validation checks finite values and non-zero row norms; zero vectors for invalid/empty modalities are handled explicitly. Evidence: `src/crisismmd/validation.py`.

### 15. How are features stored safely?
Dense matrices use NPY and sparse TF-IDF uses CSR NPZ. Manifests include dimensions, dtype, row-index/matrix/part hashes and extractor metadata; writes are atomic and large outputs are split below the configured 90 MiB per-file limit. Evidence: `src/crisismmd/feature_store.py`.

## Modelling and leakage prevention

### 16. Which classifiers are compared?
Logistic Regression and a one-hidden-layer MLP are used consistently across feature representations. The MLP is implemented with sklearn `MLPClassifier.partial_fit`, weighted sample losses and five seeds (42–46). Evidence: `src/crisismmd/models.py`, `DECISIONS.md` D07/D21.

### 17. How is class imbalance handled?
Balanced class weights are computed from training labels only. No oversampling is used in the baseline. For OOF folds, weights are recomputed from each fold's fit rows only. Evidence: `src/crisismmd/experiment.py`, `src/crisismmd/probabilities.py`.

### 18. How is Logistic Regression tuned?
A fixed C grid is evaluated on dev using macro-F1; ties choose the smaller C. The selected C is refitted on train+dev for test inference. Test labels are not accepted by the training function. Evidence: `src/crisismmd/models.py`.

### 19. How is the MLP tuned?
Hidden width and learning rate are selected using mean dev macro-F1 over five seeds. Epoch-level early stopping uses dev; the selected seed checkpoints are refitted on train+dev for their chosen epoch counts before test inference. Evidence: `src/crisismmd/models.py`.

### 20. Why no scaling by default?
The selected dense embeddings and TF-IDF are already row L2-normalised; additional scaling is therefore not the default. An optional standard-scaling ablation exists, with the scaler fitted only on the relevant training population (and separately inside each OOF fold). Evidence: `src/crisismmd/experiment.py`, `src/crisismmd/probabilities.py`, D32.

### 21. What is out-of-fold probability generation?
Each training row receives one prediction from a stratified fold model that did not train on that row. These train OOF probabilities support Person 2's stacking/fusion without in-fold prediction leakage. Evidence: `src/crisismmd/probabilities.py`, `docs/06_unimodal_baselines.md`.

### 22. How do you avoid leakage during OOF MLP early stopping?
The held-out OOF fold is not used for fitting, class weights or early stopping. The fixed official dev split controls epoch stopping for each fold model. Evidence: `src/crisismmd/probabilities.py`.

### 23. Does the model ever see test labels?
No. Baseline fit/selection and probability generation APIs do not accept test labels. Test labels are read only by the final evaluation/sensitivity reporting functions after model outputs exist. Evidence: `src/crisismmd/models.py`, `src/crisismmd/probabilities.py`, `src/crisismmd/evaluation.py`.

### 24. How are probability columns aligned?
All probabilities use the locked task class order stored in `results/probabilities/classes.json`; estimator class order is explicitly mapped into it. Prediction files and probability arrays are checked against pair-key order. Evidence: `src/crisismmd/models.py`, `src/crisismmd/ablation.py`.

## Evaluation, interpretation and limitations

### 25. Why macro-F1?
Class imbalance means accuracy can hide poor minority-class performance. Macro-F1 gives each declared class equal weight and is the primary selection/reporting metric; accuracy and weighted-F1 are supplementary. Evidence: `src/crisismmd/evaluation.py`.

### 26. What does the bootstrap confidence interval mean?
It is a seeded stratified percentile interval from 1,000 resamples by observed true class, preserving each observed class's support. It quantifies test-sample variability under this resampling scheme, not uncertainty across datasets or training runs. Evidence: `src/crisismmd/evaluation.py`.

### 27. What happens if a class is absent in a small event group?
The full declared class order is retained; undefined class precision/recall/F1 uses zero-division=0. Per-event reports include support so small groups are visible and not over-interpreted. Evidence: `src/crisismmd/error_analysis.py`.

### 28. How are errors analysed without exposing content?
Reports include pair key, event, true/predicted class and confidence. They do not copy raw tweet text, local image paths or image bytes. Evidence: `src/crisismmd/error_analysis.py`.

### 29. What is the dedup sensitivity analysis?
It excludes test pairs linked to train through 2E cross-split repeated tweet/text/exact-image/perceptual-image groups, then reevaluates the same saved probabilities. Full official test metrics remain primary; filtered metrics are supplementary and do not change training or official splits. Evidence: `src/crisismmd/sensitivity.py`, `src/crisismmd/leakage.py`.

### 30. How do you report execution time?
Feature extractors record runtime/device/batch metadata; the Colab notebook measures a CPU sample (up to 200 pairs). Model metadata records final fit and test-prediction time; MLP totals cover five ensemble members. Missing timing evidence is left blank, never fabricated. Evidence: `src/crisismmd/comparison.py`, `notebooks/04_colab_feature_extraction.ipynb`.

### 31. What does the current CI test count prove?
It proves synthetic unit/integration paths, compilation, Makefile smoke and clean-checkout CLI checks pass. It does not prove real CrisisMMD download, pretrained inference, benchmark performance or GPU timing. Those require the Colab run. Evidence: `PROGRESS.md`, `docs/04_colab_run_guide.md`.

### 32. What are the key limitations?
Pretrained encoders are frozen; no end-to-end multimodal fine-tuning is performed by Person 1. Text may contain language/domain variation; image availability/quality may vary; event groups can be small; CPU timing depends on hardware; bootstrap CIs do not measure dataset-shift uncertainty. Person 2's fusion comparison is needed to answer the central multimodal question.

### 33. Why are there no performance numbers in the current handoff?
The sandbox cannot access Hugging Face or run Colab/GPU inference. All code gates use clearly labelled synthetic fixtures. Reporting invented or mock-derived F1, counts, event patterns or runtime would be misleading. The real metrics must be generated from the approved Colab run.

### 34. What exactly does Person 2 receive?
Validated shared feature stores and pair-key indexes, task-specific label tables, class order, train OOF/dev/test probability matrices, prediction CSVs, per-model metadata, and the baseline table/evaluation outputs. `PERSON2_START_HERE.md` and `HANDOFF.md` describe the paths and checks.

### 35. What is the next action before final presentation?
Run the two Colab notebooks, inspect acquisition/leakage/feature validation reports, push derived feature artifacts, run the 16 baseline experiments, generate final test/error/timing tables, execute ablation and sensitivity checks, then give Person 2 the verified manifest and start-here guide.
