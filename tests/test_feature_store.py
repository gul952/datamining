from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.feature_store import (
    DEFAULT_MAX_FILE_MB,
    load_feature_split,
    write_feature_split,
)


METADATA = {
    "extractor": "synthetic-test",
    "model_name": "fixture",
    "normalised": True,
}


def _ids(prefix: str, count: int) -> list[str]:
    return [f"{prefix}-{index:04d}" for index in range(count)]


def _dense(rows=9, cols=7, dtype=np.float32):
    values = np.arange(rows * cols, dtype=dtype).reshape(rows, cols)
    return values / max(1, rows * cols)


def _sparse(rows=13, cols=11, dtype=np.float32):
    dense = np.zeros((rows, cols), dtype=dtype)
    for row in range(rows):
        dense[row, row % cols] = row + 1
        dense[row, (row * 3 + 2) % cols] = (row + 1) / 2
    return sparse.csr_matrix(dense)


def test_dense_feature_split_round_trip_preserves_row_ids_shape_dtype_and_metadata(tmp_path):
    matrix = _dense(dtype=np.float32)
    row_ids = _ids("pair", matrix.shape[0])
    result = write_feature_split(
        tmp_path / "dense",
        matrix,
        row_ids,
        feature_name="text_mpnet",
        split="train",
        extractor_metadata=METADATA,
    )

    loaded, loaded_ids, manifest = load_feature_split(tmp_path / "dense")
    assert np.array_equal(loaded, matrix)
    assert loaded.shape == matrix.shape
    assert loaded.dtype == np.float32
    assert loaded_ids == row_ids
    assert manifest["feature_name"] == "text_mpnet"
    assert manifest["split"] == "train"
    assert manifest["extractor_metadata"] == METADATA
    assert manifest["status"] == "complete"
    assert result["status"] == "complete"
    assert result["kind"] == "dense"
    assert result["part_count"] == 1
    assert (tmp_path / "dense" / "row_index.jsonl").is_file()
    assert (tmp_path / "dense" / "manifest.json").is_file()
    assert list((tmp_path / "dense").glob("*.npy"))


def test_sparse_feature_split_round_trip_preserves_csr_format_and_values(tmp_path):
    matrix = _sparse()
    result = write_feature_split(
        tmp_path / "tfidf",
        matrix,
        _ids("tfidf", matrix.shape[0]),
        feature_name="text_tfidf",
        split="dev",
        extractor_metadata={"extractor": "sklearn-tfidf", "fit_split": "train"},
    )
    loaded, loaded_ids, manifest = load_feature_split(tmp_path / "tfidf")
    assert sparse.isspmatrix_csr(loaded)
    assert (loaded != matrix).nnz == 0
    assert loaded.dtype == matrix.dtype
    assert loaded_ids == _ids("tfidf", matrix.shape[0])
    assert manifest["kind"] == "sparse_csr"
    assert result["kind"] == "sparse_csr"
    assert list((tmp_path / "tfidf").glob("*.npz"))


def test_dense_matrix_is_split_below_configured_file_size(tmp_path):
    matrix = _dense(rows=100, cols=32, dtype=np.float32)
    maximum = int(0.004 * 1024 * 1024)
    result = write_feature_split(
        tmp_path / "dense_parts",
        matrix,
        _ids("dense", matrix.shape[0]),
        feature_name="resnet_features",
        split="train",
        extractor_metadata=METADATA,
        max_file_mb=0.004,
    )
    files = sorted((tmp_path / "dense_parts").glob("*.npy"))
    assert result["part_count"] > 1
    assert len(files) == result["part_count"]
    assert all(path.stat().st_size <= maximum for path in files)
    loaded, row_ids, manifest = load_feature_split(tmp_path / "dense_parts")
    assert np.array_equal(loaded, matrix)
    assert row_ids == _ids("dense", matrix.shape[0])
    assert manifest["max_file_bytes"] == maximum
    assert all(part["size_bytes"] <= maximum for part in manifest["parts"])


def test_sparse_matrix_is_split_and_reconstructed_below_file_limit(tmp_path):
    matrix = _sparse(rows=240, cols=40)
    maximum = int(0.002 * 1024 * 1024)
    result = write_feature_split(
        tmp_path / "sparse_parts",
        matrix,
        _ids("sparse", matrix.shape[0]),
        feature_name="text_tfidf",
        split="test",
        extractor_metadata=METADATA,
        max_file_mb=0.002,
    )
    files = sorted((tmp_path / "sparse_parts").glob("*.npz"))
    assert result["part_count"] > 1
    assert len(files) == result["part_count"]
    assert all(path.stat().st_size <= maximum for path in files)
    loaded, row_ids, _ = load_feature_split(tmp_path / "sparse_parts")
    assert sparse.isspmatrix_csr(loaded)
    assert (loaded != matrix).nnz == 0
    assert row_ids == _ids("sparse", matrix.shape[0])


def test_completed_write_reuses_all_verified_parts(tmp_path):
    matrix = _dense(rows=100, cols=32)
    folder = tmp_path / "resume"
    first = write_feature_split(
        folder, matrix, _ids("row", 100), feature_name="clip", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    second = write_feature_split(
        folder, matrix, _ids("row", 100), feature_name="clip", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    assert first["written_parts"] == first["part_count"]
    assert second["written_parts"] == 0
    assert second["reused_parts"] == second["part_count"]


def test_interrupted_write_reuses_existing_parts_and_writes_missing_part(tmp_path):
    matrix = _dense(rows=100, cols=32)
    folder = tmp_path / "partial"
    write_feature_split(
        folder, matrix, _ids("row", 100), feature_name="clip", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    removed_entry = manifest["parts"].pop()
    (folder / removed_entry["file"]).unlink()
    manifest["status"] = "writing"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    resumed = write_feature_split(
        folder, matrix, _ids("row", 100), feature_name="clip", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    assert resumed["reused_parts"] == resumed["part_count"] - 1
    assert resumed["written_parts"] == 1
    loaded, row_ids, _ = load_feature_split(folder)
    assert np.array_equal(loaded, matrix)
    assert row_ids == _ids("row", 100)


def test_corrupt_part_is_repaired_on_resume(tmp_path):
    matrix = _dense(rows=100, cols=32)
    folder = tmp_path / "corrupt"
    write_feature_split(
        folder, matrix, _ids("row", 100), feature_name="clip", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    entry = manifest["parts"][0]
    (folder / entry["file"]).write_bytes(b"tampered bytes")

    repaired = write_feature_split(
        folder, matrix, _ids("row", 100), feature_name="clip", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    assert repaired["written_parts"] == 1
    loaded, _, _ = load_feature_split(folder)
    assert np.array_equal(loaded, matrix)


def test_loader_detects_feature_part_tampering(tmp_path):
    matrix = _dense()
    folder = tmp_path / "tamper"
    write_feature_split(
        folder, matrix, _ids("row", len(matrix)), feature_name="mpnet", split="train",
        extractor_metadata=METADATA,
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    part = folder / manifest["parts"][0]["file"]
    part.write_bytes(part.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        load_feature_split(folder)


def test_loader_detects_row_index_tampering(tmp_path):
    matrix = _dense()
    folder = tmp_path / "row_tamper"
    write_feature_split(
        folder, matrix, _ids("row", len(matrix)), feature_name="mpnet", split="train",
        extractor_metadata=METADATA,
    )
    with (folder / "row_index.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('"injected-row"\n')
    with pytest.raises(ValueError, match="row index"):
        load_feature_split(folder)


def test_incompatible_inputs_cannot_be_mixed_into_existing_feature_directory(tmp_path):
    matrix = _dense()
    folder = tmp_path / "contract"
    row_ids = _ids("row", len(matrix))
    write_feature_split(
        folder, matrix, row_ids, feature_name="mpnet", split="train",
        extractor_metadata=METADATA,
    )
    with pytest.raises(ValueError, match="different inputs/settings"):
        write_feature_split(
            folder, matrix + 1, row_ids, feature_name="mpnet", split="train",
            extractor_metadata=METADATA,
        )
    with pytest.raises(ValueError, match="different inputs/settings"):
        write_feature_split(
            folder, matrix, _ids("other", len(matrix)), feature_name="mpnet", split="train",
            extractor_metadata=METADATA,
        )
    with pytest.raises(ValueError, match="different inputs/settings"):
        write_feature_split(
            folder, matrix, row_ids, feature_name="mpnet", split="train",
            extractor_metadata={"extractor": "different"},
        )


def test_writer_rejects_invalid_row_ids_and_bad_contract_values(tmp_path):
    matrix = _dense(rows=3)
    common = dict(
        output_dir=tmp_path / "invalid",
        matrix=matrix,
        feature_name="test",
        split="train",
        extractor_metadata=METADATA,
    )
    with pytest.raises(ValueError, match="row_ids contains"):
        write_feature_split(row_ids=["one"], **common)
    with pytest.raises(ValueError, match="unique"):
        write_feature_split(row_ids=["same", "same", "other"], **common)
    with pytest.raises(ValueError, match="blank"):
        write_feature_split(row_ids=["one", "", "three"], **common)
    with pytest.raises(ValueError, match="split"):
        write_feature_split(row_ids=_ids("x", 3), **{**common, "split": "validation"})
    with pytest.raises(ValueError, match="feature_name"):
        write_feature_split(row_ids=_ids("x", 3), **{**common, "feature_name": "../escape"})
    with pytest.raises(ValueError, match="max_file_mb"):
        write_feature_split(row_ids=_ids("x", 3), **common, max_file_mb=float("nan"))


@pytest.mark.parametrize(
    "matrix",
    [
        np.asarray([1, 2, 3]),
        np.asarray([[1.0, np.nan]], dtype=np.float32),
        np.asarray([[1.0, np.inf]], dtype=np.float32),
        np.asarray([["a", "b"]], dtype=object),
        np.asarray([[1 + 1j, 2 + 0j]]),
        np.empty((2, 0), dtype=np.float32),
    ],
)
def test_writer_rejects_invalid_matrices(tmp_path, matrix):
    with pytest.raises(ValueError):
        write_feature_split(
            tmp_path / "invalid",
            matrix,
            _ids("row", matrix.shape[0]),
            feature_name="invalid",
            split="train",
            extractor_metadata=METADATA,
        )


def test_one_row_larger_than_limit_fails_instead_of_violating_limit(tmp_path):
    matrix = np.ones((1, 1000), dtype=np.float32)
    with pytest.raises(ValueError, match="One dense feature row"):
        write_feature_split(
            tmp_path / "too_small",
            matrix,
            ["row-1"],
            feature_name="wide",
            split="train",
            extractor_metadata=METADATA,
            max_file_mb=0.0005,
        )


def test_empty_matrix_is_supported_with_empty_row_index_and_no_parts(tmp_path):
    matrix = np.empty((0, 5), dtype=np.float32)
    result = write_feature_split(
        tmp_path / "empty",
        matrix,
        [],
        feature_name="empty_features",
        split="dev",
        extractor_metadata=METADATA,
    )
    loaded, row_ids, manifest = load_feature_split(tmp_path / "empty")
    assert loaded.shape == (0, 5)
    assert loaded.dtype == np.float32
    assert row_ids == []
    assert manifest["part_count"] == 0
    assert result["part_count"] == 0


def test_float16_dense_dtype_is_preserved(tmp_path):
    matrix = _dense(rows=6, cols=4, dtype=np.float16)
    write_feature_split(
        tmp_path / "half",
        matrix,
        _ids("half", len(matrix)),
        feature_name="large_embeddings",
        split="test",
        extractor_metadata=METADATA,
    )
    loaded, _, manifest = load_feature_split(tmp_path / "half")
    assert loaded.dtype == np.float16
    assert np.array_equal(loaded, matrix)
    assert manifest["dtype"] == np.dtype(np.float16).str


def test_default_file_limit_matches_project_policy():
    assert DEFAULT_MAX_FILE_MB == 90


def test_loader_rejects_incomplete_manifest(tmp_path):
    folder = tmp_path / "incomplete"
    write_feature_split(
        folder, _dense(), _ids("row", 9), feature_name="mpnet", split="train",
        extractor_metadata=METADATA,
    )
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "writing"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="not complete"):
        load_feature_split(folder)


def test_loader_detects_part_range_gap(tmp_path):
    folder = tmp_path / "range_gap"
    write_feature_split(
        folder, _dense(rows=100, cols=32), _ids("row", 100),
        feature_name="mpnet", split="train",
        extractor_metadata=METADATA, max_file_mb=0.004,
    )
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["parts"][1]["row_start"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="row ranges"):
        load_feature_split(folder)
