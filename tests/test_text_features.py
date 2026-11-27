from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.text_features import (
    DEFAULT_MPNET_DIM,
    detect_torch_device,
    extract_mpnet_embeddings,
)


class FakeSentenceTransformer:
    embedding_dim = 4

    def __init__(self, *, fail=False, bad_shape=False, non_finite=False):
        self.calls = []
        self.device = "cpu"
        self.fail = fail
        self.bad_shape = bad_shape
        self.non_finite = non_finite

    def get_sentence_embedding_dimension(self):
        return self.embedding_dim

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        if self.fail:
            raise OSError("synthetic model failure")
        if self.bad_shape:
            return np.ones((1, self.embedding_dim), dtype=np.float64)
        rows = []
        for text in texts:
            rows.append([len(text), 1.0, 2.0, 2.0])
        result = np.asarray(rows, dtype=np.float64)
        if self.non_finite:
            result[0, 0] = np.inf
        return result


def test_extractor_preserves_row_order_and_zero_fills_empty_text():
    model = FakeSentenceTransformer()
    matrix, metadata = extract_mpnet_embeddings(
        ["hello", None, "RT @helper: world", "   "],
        model=model,
        batch_size=1,
        expected_dim=4,
        return_metadata=True,
    )
    assert matrix.shape == (4, 4)
    assert matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(matrix[[0, 2]], axis=1), 1.0)
    assert np.array_equal(matrix[1], np.zeros(4, dtype=np.float32))
    assert np.array_equal(matrix[3], np.zeros(4, dtype=np.float32))
    assert [call[0][0] for call in model.calls] == ["hello", "world"]
    assert metadata["encoded_row_count"] == 2
    assert metadata["empty_row_count"] == 2
    assert metadata["device"] == "cpu"


def test_extractor_batches_only_non_empty_rows():
    model = FakeSentenceTransformer()
    matrix = extract_mpnet_embeddings(
        ["a", "", "bb", "ccc", None, "dddd"],
        model=model,
        batch_size=2,
        expected_dim=4,
    )
    assert matrix.shape == (6, 4)
    assert [len(call[0]) for call in model.calls] == [2, 2]
    assert np.array_equal(matrix[1], np.zeros(4, dtype=np.float32))
    assert np.array_equal(matrix[4], np.zeros(4, dtype=np.float32))


def test_cleaning_is_applied_before_encoding():
    model = FakeSentenceTransformer()
    extract_mpnet_embeddings(
        ["RT @team: #FloodRelief https://example.org"],
        model=model,
        expected_dim=4,
    )
    assert model.calls[0][0] == ["FloodRelief"]


def test_normalisation_can_be_disabled():
    model = FakeSentenceTransformer()
    matrix = extract_mpnet_embeddings(["hello"], model=model, expected_dim=4, normalize=False)
    assert matrix.dtype == np.float32
    assert not np.isclose(np.linalg.norm(matrix[0]), 1.0)


def test_all_empty_input_does_not_load_model_or_require_torch():
    matrix, metadata = extract_mpnet_embeddings(
        [None, "", "  "],
        expected_dim=DEFAULT_MPNET_DIM,
        return_metadata=True,
    )
    assert matrix.shape == (3, DEFAULT_MPNET_DIM)
    assert np.count_nonzero(matrix) == 0
    assert metadata["device"] == "not_loaded_all_inputs_empty"
    assert metadata["time_per_input_ms"] is not None


def test_string_input_is_treated_as_one_row():
    model = FakeSentenceTransformer()
    matrix = extract_mpnet_embeddings("single row", model=model, expected_dim=4)
    assert matrix.shape == (1, 4)
    assert len(model.calls) == 1


def test_scalar_pandas_na_is_treated_as_one_empty_row():
    matrix = extract_mpnet_embeddings(pd.NA, expected_dim=4)
    assert matrix.shape == (1, 4)
    assert np.count_nonzero(matrix) == 0


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_size_fails_clearly(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        extract_mpnet_embeddings(["text"], model=FakeSentenceTransformer(), batch_size=batch_size)


def test_model_dimension_mismatch_fails_before_encoding():
    model = FakeSentenceTransformer()
    with pytest.raises(ValueError, match="embedding dimension"):
        extract_mpnet_embeddings(["text"], model=model, expected_dim=768)
    assert model.calls == []


def test_bad_output_shape_fails_clearly():
    model = FakeSentenceTransformer(bad_shape=True)
    with pytest.raises(ValueError, match="returned shape"):
        extract_mpnet_embeddings(["one", "two"], model=model, expected_dim=4)


def test_non_finite_output_fails_clearly():
    model = FakeSentenceTransformer(non_finite=True)
    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_mpnet_embeddings(["text"], model=model, expected_dim=4)


def test_model_errors_are_wrapped_with_batch_context():
    model = FakeSentenceTransformer(fail=True)
    with pytest.raises(RuntimeError, match="batch 0"):
        extract_mpnet_embeddings(["text"], model=model, expected_dim=4)


def test_explicit_device_does_not_require_torch():
    assert detect_torch_device("cpu") == "cpu"


def test_batch_checkpoints_resume_without_reencoding(tmp_path, monkeypatch):
    texts = ["alpha", "", "bravo", "charlie", "delta"]
    first_model = FakeSentenceTransformer()
    first, first_meta = extract_mpnet_embeddings(
        texts,
        model=first_model,
        expected_dim=4,
        batch_size=2,
        checkpoint_dir=tmp_path / "mpnet",
        return_metadata=True,
    )
    assert len(first_model.calls) == 2
    assert first_meta["encoded_batches"] == 2

    import crisismmd.text_features as text_features

    monkeypatch.setattr(
        text_features,
        "detect_torch_device",
        lambda *_: pytest.fail("a complete checkpoint must not reload PyTorch or MPNet"),
    )
    second, second_meta = extract_mpnet_embeddings(
        texts,
        expected_dim=4,
        batch_size=2,
        checkpoint_dir=tmp_path / "mpnet",
        return_metadata=True,
    )
    assert np.array_equal(first, second)
    assert second_meta["reused_batches"] == 2
    assert second_meta["encoded_batches"] == 0
    assert second_meta["device"] == "checkpoint_cache_reuse_no_model_load"

    manifest = json.loads((tmp_path / "mpnet" / "checkpoint_manifest.json").read_text())
    assert manifest["input_sha256"]
    assert len(manifest["batches"]) == 2
    assert "alpha" not in json.dumps(manifest)


def test_checkpoint_rejects_different_inputs(tmp_path):
    extract_mpnet_embeddings(
        ["first text"], model=FakeSentenceTransformer(), expected_dim=4,
        checkpoint_dir=tmp_path / "mpnet",
    )
    with pytest.raises(ValueError, match="input_sha256"):
        extract_mpnet_embeddings(
            ["different text"], model=FakeSentenceTransformer(), expected_dim=4,
            checkpoint_dir=tmp_path / "mpnet",
        )


def test_checkpoint_verifies_chunk_hash_before_reuse(tmp_path):
    checkpoint = tmp_path / "mpnet"
    extract_mpnet_embeddings(
        ["first text"], model=FakeSentenceTransformer(), expected_dim=4,
        checkpoint_dir=checkpoint,
    )
    chunk = checkpoint / "batch_000000.npy"
    chunk.write_bytes(chunk.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="SHA-256"):
        extract_mpnet_embeddings(
            ["first text"], model=FakeSentenceTransformer(), expected_dim=4,
            checkpoint_dir=checkpoint,
        )


def test_checkpoint_rejects_changed_batch_size(tmp_path):
    extract_mpnet_embeddings(
        ["first", "second"], model=FakeSentenceTransformer(), expected_dim=4,
        batch_size=1, checkpoint_dir=tmp_path / "mpnet",
    )
    with pytest.raises(ValueError, match="batch_size"):
        extract_mpnet_embeddings(
            ["first", "second"], model=FakeSentenceTransformer(), expected_dim=4,
            batch_size=2, checkpoint_dir=tmp_path / "mpnet",
        )


def test_no_checkpoint_files_are_created_when_checkpointing_disabled(tmp_path):
    extract_mpnet_embeddings(
        ["text"], model=FakeSentenceTransformer(), expected_dim=4,
    )
    assert list(tmp_path.iterdir()) == []


def test_partial_checkpoint_only_encodes_missing_batches(tmp_path):
    import crisismmd.text_features as text_features

    checkpoint = tmp_path / "partial"
    texts = ["alpha", "bravo", "charlie", "delta"]
    extract_mpnet_embeddings(
        texts, model=FakeSentenceTransformer(), expected_dim=4,
        batch_size=2, checkpoint_dir=checkpoint,
    )
    manifest_path = checkpoint / "checkpoint_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    removed = manifest["batches"].pop("1")
    (checkpoint / removed["file"]).unlink()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    model = FakeSentenceTransformer()
    result, metadata = extract_mpnet_embeddings(
        texts, model=model, expected_dim=4, batch_size=2,
        checkpoint_dir=checkpoint, return_metadata=True,
    )
    assert result.shape == (4, 4)
    assert metadata["reused_batches"] == 1
    assert metadata["encoded_batches"] == 1
    assert model.calls[0][0] == ["charlie", "delta"]


def test_empty_list_returns_well_shaped_empty_matrix():
    matrix = extract_mpnet_embeddings([], expected_dim=4)
    assert matrix.shape == (0, 4)
    assert matrix.dtype == np.float32
