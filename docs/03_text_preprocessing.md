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
