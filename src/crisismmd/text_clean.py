"""Deterministic text cleaning for neural and TF-IDF representations.

The two functions intentionally share conservative artifact removal while keeping
different casing behaviour. Neural text preserves natural casing and emoji;
TF-IDF text is lowercased. Hashtag words are retained by removing only '#'.
"""
from __future__ import annotations

import re
from typing import Any

_URL_RE = re.compile(r"""(?ix)
    (?:https?://|ftp://|www\.)   # URL scheme or www prefix
    [^\s<>()\[\]{}"']+         # URL body
""")
_MENTION_RE = re.compile(r"(?<![\w])@[\w_]+", flags=re.UNICODE)
_RT_PREFIX_RE = re.compile(r"^\s*RT\b\s*:?[ \t]*", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def _as_text(value: Any) -> str:
    """Convert a scalar input to text; null-like values become an empty string."""
    if value is None:
        return ""
    # pandas.NA / numpy.nan should not leak their textual sentinel into features.
    try:
        if value != value:  # NaN-like scalar; safe for ordinary strings/numbers.
            return ""
    except (TypeError, ValueError):
        pass
    try:
        import pandas as pd
        if value is pd.NA:
            return ""
    except ImportError:
        pass
    return str(value)


def _remove_artifacts(text: str) -> str:
    """Remove the D16 artifacts without deleting hashtag words or emoji."""
    text = _RT_PREFIX_RE.sub("", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("#", "")
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_text_neural(
    text: Any,
    *,
    fallback_to_original_if_empty: bool = True,
) -> str:
    """Light cleaning for sentence-transformer input.

    URLs, @mentions and a leading retweet marker are removed. Hashtag words,
    punctuation, casing and emoji are retained. If artifact removal empties a
    non-empty input, the whitespace-normalised original is returned by default
    (D16), preventing accidental empty model inputs. Null/blank inputs stay "".
    """
    original = _as_text(text)
    if not original.strip():
        return ""
    cleaned = _remove_artifacts(original)
    if cleaned:
        return cleaned
    if fallback_to_original_if_empty:
        return _WHITESPACE_RE.sub(" ", original).strip()
    return ""


def clean_text_tfidf(
    text: Any,
    *,
    fallback_to_original_if_empty: bool = True,
) -> str:
    """Stronger, deterministic normalisation for the word TF-IDF baseline.

    Uses the same artifact removal as neural cleaning, but lowercases text.
    Stopwords are deliberately retained; tokenisation and n-gram generation
    belong to the fitted train-only vectorizer, not this cleaning function.
    """
    original = _as_text(text)
    if not original.strip():
        return ""
    cleaned = _remove_artifacts(original).lower()
    if cleaned:
        return cleaned
    if fallback_to_original_if_empty:
        return _WHITESPACE_RE.sub(" ", original).strip().lower()
    return ""


# Explicit aliases make the cleaning contract easy to discover from notebooks.
clean_neural_text = clean_text_neural
clean_tfidf_text = clean_text_tfidf
