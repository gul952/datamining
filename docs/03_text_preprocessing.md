# Text preprocessing contract (Checkpoint 3A)

## Scope and status

This checkpoint defines the two deterministic text-cleaning paths required by D16.
It does **not** download models, fit a vectorizer, or claim anything about the real
CrisisMMD corpus. Those are handled by checkpoints 3B, 3C and the later Colab run.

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
