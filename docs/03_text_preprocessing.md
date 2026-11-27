# Text preprocessing contract (Checkpoint 3A)

## Scope and status

This document records the deterministic D16 cleaning contract, the MPNet extractor (3B), and the train-only TF-IDF extractor (3C). It does **not** claim real CrisisMMD feature results; real acquisition and neural inference remain a Colab gate.

Implementation: `src/crisismmd/text_clean.py`.

## Neural-text path

Use `clean_text_neural(text)` before the frozen
`sentence-transformers/all-mpnet-base-v2` encoder.

- Remove a leading retweet marker (`RT`, case-insensitive; an optional colon is accepted).
- Remove URL strings beginning with `http://`, `https://`, `ftp://`, or `www.`.
- Remove @handles.
- Remove the `#` symbol but retain the hashtag word (for example, `#FloodRelief` becomes `FloodRelief`).
- Keep natural casing, ordinary punctuation, and emoji.
- Collapse whitespace and trim the ends.
- Null, NaN-like and blank values become the empty string.

This is deliberately light cleaning: it preserves the natural-language signal expected
by a sentence transformer and does not remove stopwords, punctuation, or emoji.

## TF-IDF path

Use `clean_text_tfidf(text)` before a word-level TF-IDF vectorizer.

It removes the same artifacts as the neural path, then lowercases the result. It
intentionally retains stopwords; the configured vectorizer uses word unigrams and
bigrams (`ngram_range=(1, 2)`), with `max_features=20000`, and fits on the training
split only (implemented in checkpoint 3C). Tokenisation and vocabulary construction
belong to that fitted vectorizer, not to this cleaning function.

## Empty-after-cleaning fallback

D16/config.yaml set `fallback_to_original_if_empty: true`. If a non-blank string
contains only removable artifacts, both cleaners return the whitespace-normalised
original (lowercased for TF-IDF) rather than silently converting that input to an
empty model input. This rule can be disabled explicitly with
`fallback_to_original_if_empty=False`. Truly null or blank inputs always remain
empty. The fallback is a protective rule, not a claim that URL-only or mention-only
text carries useful semantics; it should be considered during the audit and reported
as a limitation if encountered.

## Contract examples

| Input | Neural output | TF-IDF output |
|---|---|---|
| `RT @team: #FloodRelief NOW!` | `FloodRelief NOW!` | `floodrelief now!` |
| `Need help ❤️🙏` | `Need help ❤️🙏` | `need help ❤️🙏` |
| `Flood update https://example.org/report` | `Flood update` | `flood update` |
| `Visit @helper at www.example.org` | `Visit at` | `visit at` |
| `None` (null input) | empty string | empty string |
| `https://example.org` | original URL (fallback) | original URL, lowercased (fallback) |

## Tests and reproducibility

Run:

```bash
python -m pytest -q tests/test_text_clean.py
python -m pytest -q tests
```

The focused tests cover URLs, mentions, retweet markers, hashtags, emoji, whitespace,
null/NaN/blank values, clean-to-empty fallback and its opt-out, determinism, casing,
and preservation of stopwords. The same text and option values always produce the
same output; no random state or external resource is used.

The cleaning functions accept scalar values. They are not a language detector,
translator, URL resolver, HTML parser, or emoji decoder.

## MPNet feature extraction (Checkpoint 3B)

Implementation: `src/crisismmd/text_features.py`, public entry point
`extract_mpnet_embeddings(texts, ...)`.

- Default encoder: `sentence-transformers/all-mpnet-base-v2`; expected output dimension: 768.
- Device selection is lazy: explicit `device` wins; otherwise CUDA, then Apple MPS, then CPU is selected. PyTorch and sentence-transformers are imported only when a real model needs to be loaded.
- Inputs are passed through `clean_text_neural` so the same D16 rule is applied at extraction time.
- The extractor batches only non-empty rows. Null/blank/clean-to-empty rows receive a 768-dimensional all-zero vector, are not submitted to the encoder, and retain their original row positions. No rows are filtered or reordered.
- Output is always a two-dimensional float32 NumPy array. L2 normalisation is on by default; zero rows remain zero. Tests can inject a small fake encoder and an explicit `expected_dim`, without downloading a real model.
- `return_metadata=True` returns a second dictionary with device, model name, row counts, batch size, total elapsed seconds, time per input row, and checkpoint reuse/encode counts.

### Resumable batch checkpoints

Pass `checkpoint_dir` to write one atomically replaced float32 .npy file per completed batch and a `checkpoint_manifest.json`. The manifest records the SHA-256 fingerprint of the cleaned input sequence, extraction settings, each batch's original row indices, shape, dtype and file SHA-256. It does not store raw tweet text. Reusing a directory with changed inputs or settings fails clearly rather than mixing incompatible vectors. A chunk is verified before it is reused. If every batch is already complete and valid, the extractor returns the reconstructed matrix without loading PyTorch or the MPNet model; for a partial checkpoint it loads the model only to compute missing batches.

Example (the model is downloaded only on first real extraction):

```python
from crisismmd.text_features import extract_mpnet_embeddings

vectors, timing = extract_mpnet_embeddings(
    cleaned_texts,
    batch_size=32,
    checkpoint_dir="features/checkpoints/text_mpnet",
    return_metadata=True,
)
assert vectors.shape == (len(cleaned_texts), 768)
```

### Verification boundary

CI tests inject a deterministic fake encoder to verify dimensions, float32 dtype, finite values, L2 norms, batching, row alignment, empty-text handling, model errors, checkpoint resume, and SHA-256 tamper detection. They do **not** download MPNet weights or constitute real CrisisMMD inference. Actual model loading, GPU/device behaviour, extraction timing and output validation remain a Colab verification gate.

## Train-only TF-IDF features (Checkpoint 3C)

Implementation: `src/crisismmd/text_features.py`.

Use `fit_tfidf_features(train_texts, dev_texts=..., test_texts=...)` to fit the
vectorizer on the training split and transform optional development/test splits.
The function makes exactly one fitting call, `fit_transform(cleaned_train)`;
development and test rows are passed only to `transform`. The fitted vocabulary
and IDF weights are therefore determined by train text alone.

Default settings follow D06 and D16:

| Setting | Value |
|---|---|
| Analyzer | word |
| N-gram range | (1, 2) |
| Maximum vocabulary size | 20,000 |
| Token pattern | `(?u)\b\w+\b` (single-character tokens allowed) |
| Stopwords | none removed |
| Normalisation | L2 |
| Matrix dtype/format | float32 / SciPy CSR |
| Text normaliser | `clean_text_tfidf` (lowercase, remove URLs/mentions/leading RT, keep hashtag words) |

The function returns an insertion-ordered dictionary of matrices (train first,
then dev/test if supplied), the fitted vectorizer, and metadata. Every matrix
keeps the exact input row count and order. A token that appears only in dev or
test cannot add a column; such a token contributes no non-zero value unless it
also exists in the train-fitted vocabulary.

### Persisted vectorizer artifacts

Pass `artifact_dir="features/tfidf"` to persist:

- `vectorizer.joblib`: the fitted scikit-learn vectorizer, including vocabulary and IDF weights.
- `vocabulary.json`: explicit term-to-column-index mapping.
- `metadata.json`: fit split, train-text fingerprint, row counts, parameters, library version, feature count, vocabulary/IDF hashes, and artifact file hashes.

No tweet text is persisted. `load_tfidf_vectorizer(artifact_dir)` verifies the
artifact hashes and the train-only metadata before returning the vectorizer.
Only load joblib files from this repository or another trusted source because
joblib uses Python object deserialisation.

For a later split, use `transform_tfidf_features(fitted_vectorizer, split_texts)`;
it never refits. The vectorizer must already be fitted.

Example:

```python
from crisismmd.text_features import fit_tfidf_features, transform_tfidf_features

matrices, vectorizer, metadata = fit_tfidf_features(
    train_texts,
    dev_texts=dev_texts,
    test_texts=test_texts,
    artifact_dir="features/tfidf",
)
# Later, after loading a trusted saved vectorizer:
# dev_matrix = transform_tfidf_features(vectorizer, dev_texts)
```

### Verification boundary

The tests use small controlled texts to prove that dev/test-only tokens do not
enter the vocabulary, transforms do not mutate the vocabulary or IDF values,
row counts/order are preserved, matrices are sparse float32 CSR, stopwords and
one-character terms follow the configured token pattern, and persisted artifacts
round-trip with hash checks. This verifies code behaviour only; final vocabulary
size, real train/dev/test matrices, and corpus-specific text quality are pending
the real-data Colab run.

Run the focused tests with:

```bash
python -m pytest -q tests/test_tfidf_features.py
python -m pytest -q tests
```
