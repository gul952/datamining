from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.text_features import (
    fit_tfidf_features,
    load_tfidf_vectorizer,
    transform_tfidf_features,
)


def test_tfidf_outputs_csr_float32_and_keeps_split_row_counts():
    matrices, vectorizer, metadata = fit_tfidf_features(
        ["Flood rescue now", "Aid for flood victims", None],
        dev_texts=["Rescue is needed", None],
        test_texts=["Flood response", "  "],
    )
    assert list(matrices) == ["train", "dev", "test"]
    assert sparse.isspmatrix_csr(matrices["train"])
    assert sparse.isspmatrix_csr(matrices["dev"])
    assert all(matrix.dtype == np.float32 for matrix in matrices.values())
    assert [matrix.shape[0] for matrix in matrices.values()] == [3, 2, 2]
    assert matrices["train"].shape[1] == metadata["n_features"]
    assert metadata["row_counts"] == {"train": 3, "dev": 2, "test": 2}
    assert metadata["fit_split"] == "train"
    assert vectorizer.norm == "l2"


def test_dev_and_test_only_terms_never_enter_train_vocabulary():
    matrices, vectorizer, metadata = fit_tfidf_features(
        ["flood rescue", "rescue aid"],
        dev_texts=["validationonlytoken rescue"],
        test_texts=["testonlytoken"],
        ngram_range=(1, 1),
    )
    vocabulary = vectorizer.vocabulary_
    assert "flood" in vocabulary
    assert "rescue" in vocabulary
    assert "validationonlytoken" not in vocabulary
    assert "testonlytoken" not in vocabulary
    assert matrices["dev"].shape[1] == matrices["train"].shape[1]
    assert matrices["test"].shape[1] == matrices["train"].shape[1]
    assert matrices["dev"].nnz == 1
    assert matrices["test"].nnz == 0
    assert metadata["fit_split"] == "train"


def test_transform_function_never_changes_fitted_vocabulary_or_idf():
    matrices, vectorizer, _ = fit_tfidf_features(
        ["flood rescue", "rescue aid"], ngram_range=(1, 1)
    )
    before_vocab = dict(vectorizer.vocabulary_)
    before_idf = vectorizer.idf_.copy()
    dev = transform_tfidf_features(vectorizer, ["brandnewterm rescue"])
    test = transform_tfidf_features(vectorizer, ["anothernewterm"])
    assert dev.shape[1] == matrices["train"].shape[1]
    assert test.shape[1] == matrices["train"].shape[1]
    assert dict(vectorizer.vocabulary_) == before_vocab
    assert np.array_equal(vectorizer.idf_, before_idf)
    assert dev.nnz == 1
    assert test.nnz == 0


def test_train_row_order_is_preserved():
    matrices, _, _ = fit_tfidf_features(
        ["flood rescue", "aid needed", "flood rescue"],
        ngram_range=(1, 1),
    )
    matrix = matrices["train"]
    assert (matrix.getrow(0) != matrix.getrow(2)).nnz == 0
    assert (matrix.getrow(0) != matrix.getrow(1)).nnz > 0


def test_stopwords_and_single_character_tokens_are_retained_by_contract():
    matrices, vectorizer, _ = fit_tfidf_features(
        ["the aid is needed", "a rescue is needed"],
        ngram_range=(1, 1),
    )
    assert "the" in vectorizer.vocabulary_
    assert "is" in vectorizer.vocabulary_
    assert "a" in vectorizer.vocabulary_
    assert matrices["train"].shape[1] == len(vectorizer.vocabulary_)


def test_train_rows_with_empty_text_keep_zero_rows():
    matrices, _, metadata = fit_tfidf_features(
        ["flood response", None, "", "rescue needed"],
        dev_texts=[None, "unseenonlyword"],
        ngram_range=(1, 1),
    )
    assert matrices["train"].shape[0] == 4
    assert matrices["train"].getrow(1).nnz == 0
    assert matrices["train"].getrow(2).nnz == 0
    assert matrices["dev"].shape[0] == 2
    assert matrices["dev"].getrow(0).nnz == 0
    assert metadata["row_counts"]["train"] == 4


def test_train_non_empty_rows_are_l2_normalised():
    matrices, _, _ = fit_tfidf_features(
        ["flood rescue", "aid response"], ngram_range=(1, 1)
    )
    norms = np.sqrt(np.asarray(matrices["train"].multiply(matrices["train"]).sum(axis=1)).ravel())
    assert np.allclose(norms, 1.0)


def test_artifacts_round_trip_and_transform_identically(tmp_path):
    train = ["flood rescue", "aid response", "flood relief"]
    dev = ["rescue relief", "newterm"]
    matrices, _, metadata = fit_tfidf_features(
        train,
        dev_texts=dev,
        test_texts=["flood"],
        artifact_dir=tmp_path / "tfidf",
    )
    loaded, loaded_metadata = load_tfidf_vectorizer(tmp_path / "tfidf")
    loaded_dev = transform_tfidf_features(loaded, dev)
    assert (loaded_dev != matrices["dev"]).nnz == 0
    assert loaded_metadata["fit_split"] == "train"
    assert metadata["vocabulary_sha256"] == loaded_metadata["vocabulary_sha256"]
    assert (tmp_path / "tfidf" / "vectorizer.joblib").is_file()
    assert (tmp_path / "tfidf" / "vocabulary.json").is_file()
    assert (tmp_path / "tfidf" / "metadata.json").is_file()
    serialized_metadata = json.loads((tmp_path / "tfidf" / "metadata.json").read_text())
    assert serialized_metadata["fit_split"] == "train"
    assert serialized_metadata["row_counts"] == {"train": 3, "dev": 2, "test": 1}
    assert "flood rescue" not in json.dumps(serialized_metadata)


def test_artifact_vocabulary_tampering_is_detected(tmp_path):
    fit_tfidf_features(
        ["flood rescue", "aid response"],
        artifact_dir=tmp_path / "tfidf",
    )
    path = tmp_path / "tfidf" / "vocabulary.json"
    vocabulary = json.loads(path.read_text())
    vocabulary["injected_leak_term"] = 999
    path.write_text(json.dumps(vocabulary), encoding="utf-8")
    with pytest.raises(ValueError, match="vocabulary JSON"):
        load_tfidf_vectorizer(tmp_path / "tfidf")


def test_artifact_vectorizer_tampering_is_detected(tmp_path):
    fit_tfidf_features(
        ["flood rescue", "aid response"],
        artifact_dir=tmp_path / "tfidf",
    )
    path = tmp_path / "tfidf" / "vectorizer.joblib"
    path.write_bytes(path.read_bytes() + b"unexpected bytes")
    with pytest.raises(ValueError, match="vectorizer file"):
        load_tfidf_vectorizer(tmp_path / "tfidf")


def test_unfitted_vectorizer_cannot_transform():
    from sklearn.feature_extraction.text import TfidfVectorizer

    with pytest.raises(ValueError, match="not fitted"):
        transform_tfidf_features(TfidfVectorizer(), ["text"])


@pytest.mark.parametrize("train", [[], [None, "", "  "]])
def test_empty_training_corpus_fails_with_actionable_message(train):
    with pytest.raises(ValueError, match="training split"):
        fit_tfidf_features(train)


def test_tokenless_training_corpus_reports_empty_vocabulary():
    with pytest.raises(ValueError, match="could not build a vocabulary"):
        fit_tfidf_features(["!!!", "..."])


def test_scalar_missing_value_is_accepted_for_transform():
    matrices, vectorizer, _ = fit_tfidf_features(["flood rescue"])
    result = transform_tfidf_features(vectorizer, pd.NA)
    assert result.shape == (1, matrices["train"].shape[1])
    assert result.nnz == 0


@pytest.mark.parametrize("max_features", [0, -1, True, 1.5])
def test_invalid_max_features_is_rejected(max_features):
    with pytest.raises(ValueError, match="max_features"):
        fit_tfidf_features(["flood rescue"], max_features=max_features)


@pytest.mark.parametrize("ngram_range", [(0, 1), (2, 1), (1,), [1, 2]])
def test_invalid_ngram_range_is_rejected(ngram_range):
    with pytest.raises(ValueError, match="ngram_range"):
        fit_tfidf_features(["flood rescue"], ngram_range=ngram_range)


def test_invalid_token_pattern_is_rejected():
    with pytest.raises(ValueError, match="token_pattern"):
        fit_tfidf_features(["flood rescue"], token_pattern="")
