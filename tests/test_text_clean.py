from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.text_clean import (
    clean_neural_text,
    clean_text_neural,
    clean_text_tfidf,
    clean_tfidf_text,
)


@pytest.mark.parametrize(
    "source, expected",
    [
        ("Flood update https://example.com/a?b=1 now", "Flood update now"),
        ("Visit www.example.org for details", "Visit for details"),
        ("RT @relief_team: Flood rescue underway", "Flood rescue underway"),
        ("Thanks @user_name for #ReliefNow", "Thanks for ReliefNow"),
        ("#FloodRelief #Aid2026", "FloodRelief Aid2026"),
        ("Help is needed ❤️🙏", "Help is needed ❤️🙏"),
        ("  Multiple\tspaces\nand lines  ", "Multiple spaces and lines"),
    ],
)
def test_neural_cleaning_contract(source, expected):
    assert clean_text_neural(source) == expected


@pytest.mark.parametrize(
    "source, expected",
    [
        ("Flood UPDATE https://example.com/a", "flood update"),
        ("RT @team: #FloodRelief NOW!", "floodrelief now!"),
        ("Visit www.example.org @helper", "visit"),
        ("Aid ❤️ Needed", "aid ❤️ needed"),
    ],
)
def test_tfidf_cleaning_is_lowercase_and_keeps_terms(source, expected):
    assert clean_text_tfidf(source) == expected


def test_cleaning_functions_are_deterministic_and_aliases_match():
    source = "RT @user: #Help NOW https://x.test"
    assert clean_text_neural(source) == clean_neural_text(source)
    assert clean_text_tfidf(source) == clean_tfidf_text(source)
    assert clean_text_neural(source) == clean_text_neural(source)
    assert clean_text_tfidf(source) == clean_text_tfidf(source)


@pytest.mark.parametrize("empty", [None, "", "   ", "\t\n"])
def test_null_and_blank_inputs_remain_empty(empty):
    assert clean_text_neural(empty) == ""
    assert clean_text_tfidf(empty) == ""


def test_nan_and_pandas_na_are_treated_as_missing():
    assert clean_text_neural(np.nan) == ""
    assert clean_text_tfidf(pd.NA) == ""


def test_clean_to_empty_falls_back_to_original_by_default():
    source = "https://example.com/path"
    assert clean_text_neural(source) == source
    assert clean_text_tfidf(source) == source.lower()


def test_clean_to_empty_can_be_disabled_explicitly():
    source = "RT @helper https://example.com"
    assert clean_text_neural(source, fallback_to_original_if_empty=False) == ""
    assert clean_text_tfidf(source, fallback_to_original_if_empty=False) == ""


def test_retweet_marker_is_only_removed_at_the_start():
    assert clean_text_neural("This is an RT update") == "This is an RT update"
    assert clean_text_neural("rt: urgent update") == "urgent update"


def test_mentions_require_a_handle_and_do_not_remove_email_addresses():
    assert clean_text_neural("email help@example.org @valid_handle") == "email help@example.org"


def test_hashtag_symbol_is_removed_without_losing_hashtag_word():
    assert clean_text_neural("#SaveLives") == "SaveLives"
    assert clean_text_tfidf("#SaveLives") == "savelives"


def test_tfidf_cleaning_does_not_remove_stopwords():
    assert clean_text_tfidf("This is a rescue update") == "this is a rescue update"
