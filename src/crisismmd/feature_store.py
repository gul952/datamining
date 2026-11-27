"""Hash-verified, row-aligned, file-size-safe feature persistence (4D)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import sparse

SCHEMA_VERSION = 1
DEFAULT_MAX_FILE_MB = 90
VALID_SPLITS = ("train", "dev", "test")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(payload: Any) -> bytes:
    try:
        return (
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Feature metadata must be finite, JSON-serialisable data.") from exc


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: dict) -> None:
    _atomic_write_bytes(path, _json_bytes(payload))


def _prepare_matrix(matrix: Any):
    """Return a validated dense ndarray or canonical CSR matrix."""
    if sparse.issparse(matrix):
        prepared = matrix.tocsr(copy=True)
        prepared.sort_indices()
        if prepared.ndim != 2 or prepared.shape[1] < 1:
            raise ValueError("Feature matrix must be two-dimensional with at least one column.")
        if not np.issubdtype(prepared.dtype, np.number) or np.issubdtype(
            prepared.dtype, np.complexfloating
        ):
            raise ValueError("Sparse feature matrix must have a real numeric dtype.")
        if not np.isfinite(prepared.data).all():
            raise ValueError("Feature matrix contains NaN or infinite values.")
        return prepared, "sparse_csr"

    prepared = np.asarray(matrix)
    if prepared.ndim != 2 or prepared.shape[1] < 1:
        raise ValueError("Feature matrix must be two-dimensional with at least one column.")
    if not np.issubdtype(prepared.dtype, np.number) or np.issubdtype(
        prepared.dtype, np.complexfloating
    ):
        raise ValueError("Dense feature matrix must have a real numeric dtype.")
    if not np.isfinite(prepared).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return np.ascontiguousarray(prepared), "dense"


def _matrix_sha256(matrix: Any, kind: str) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(matrix.shape)).encode("ascii"))
    digest.update(np.dtype(matrix.dtype).str.encode("ascii"))
    if kind == "sparse_csr":
        for part in (matrix.indptr, matrix.indices, matrix.data):
            contiguous = np.ascontiguousarray(part)
            digest.update(contiguous.dtype.str.encode("ascii"))
            digest.update(contiguous.tobytes())
    else:
        digest.update(np.ascontiguousarray(matrix).tobytes(order="C"))
    return digest.hexdigest()


def _normalise_row_ids(row_ids: Iterable[Any], expected_rows: int) -> list[str]:
    ids = [str(value) if value is not None else "" for value in row_ids]
    if len(ids) != expected_rows:
        raise ValueError(
            f"row_ids contains {len(ids)} entries; expected {expected_rows} matrix rows."
        )
    if any(not value.strip() for value in ids):
        raise ValueError("row_ids must not contain null or blank identifiers.")
    if len(set(ids)) != len(ids):
        raise ValueError("row_ids must be unique within a feature split.")
    return ids


def _row_index_bytes(row_ids: list[str]) -> bytes:
    return b"".join(
        (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")
        for value in row_ids
    )


def _max_bytes(max_file_mb: float) -> int:
    if isinstance(max_file_mb, bool) or not isinstance(max_file_mb, (int, float)):
        raise ValueError("max_file_mb must be a positive finite number")
    if not math.isfinite(float(max_file_mb)) or max_file_mb <= 0:
        raise ValueError("max_file_mb must be a positive finite number")
    return int(float(max_file_mb) * 1024 * 1024)


def _row_ranges(matrix: Any, kind: str, maximum_bytes: int) -> list[tuple[int, int]]:
    n_rows, n_features = matrix.shape
    if n_rows == 0:
        return []
    safety_margin = min(1024 * 1024, max(256, maximum_bytes // 100))
    budget = maximum_bytes - safety_margin
    if budget <= 0:
        raise ValueError("max_file_mb is too small to hold a feature part.")

    if kind == "dense":
        row_bytes = n_features * np.dtype(matrix.dtype).itemsize
        if row_bytes > budget:
            raise ValueError(
                f"One dense feature row needs about {row_bytes} bytes, exceeding "
                f"the per-file limit of {maximum_bytes} bytes. Increase max_file_mb."
            )
        rows_per_part = max(1, budget // max(row_bytes, 1))
        return [
            (start, min(n_rows, start + rows_per_part))
            for start in range(0, n_rows, rows_per_part)
        ]

    data_index_bytes = matrix.data.dtype.itemsize + matrix.indices.dtype.itemsize
    pointer_bytes = matrix.indptr.dtype.itemsize
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n_rows:
        end = start
        estimated = pointer_bytes
        while end < n_rows:
            row_nnz = int(matrix.indptr[end + 1] - matrix.indptr[end])
            row_cost = row_nnz * data_index_bytes + pointer_bytes
            if end > start and estimated + row_cost > budget:
                break
            if estimated + row_cost > budget:
                raise ValueError(
                    f"Sparse feature row {end} exceeds the per-file limit. "
                    "Increase max_file_mb or inspect unusually dense rows."
                )
            estimated += row_cost
            end += 1
        if end == start:
            raise RuntimeError("Internal sparse row-splitting error.")
        ranges.append((start, end))
        start = end
    return ranges


def _part_source_hash(matrix: Any, kind: str, start: int, end: int) -> str:
    return _matrix_sha256(matrix[start:end], kind)


def _save_part(path: Path, matrix: Any, kind: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        if kind == "sparse_csr":
            sparse.save_npz(handle, matrix, compressed=True)
        else:
            np.save(handle, matrix, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _load_part(path: Path, kind: str):
    if kind == "sparse_csr":
        return sparse.load_npz(path).tocsr()
    return np.load(path, allow_pickle=False)


def _valid_existing_part(
    directory: Path,
    entry: dict | None,
    *,
    part_index: int,
    start: int,
    end: int,
    expected_shape: tuple[int, int],
    expected_dtype: str,
    source_sha256: str,
    kind: str,
    maximum_bytes: int,
) -> bool:
    if not isinstance(entry, dict):
        return False
    expected_suffix = ".npz" if kind == "sparse_csr" else ".npy"
    filename = entry.get("file")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not filename.endswith(expected_suffix)
        or entry.get("part_index") != part_index
        or entry.get("row_start") != start
        or entry.get("row_end") != end
        or entry.get("source_sha256") != source_sha256
    ):
        return False
    path = directory / filename
    if not path.is_file() or path.stat().st_size > maximum_bytes:
        return False
    if _sha256_file(path) != entry.get("file_sha256"):
        return False
    try:
        loaded = _load_part(path, kind)
        return (
            tuple(loaded.shape) == expected_shape
            and np.dtype(loaded.dtype).str == expected_dtype
            and (
                np.isfinite(loaded.data).all()
                if kind == "sparse_csr"
                else np.isfinite(loaded).all()
            )
        )
    except Exception:
        return False


def write_feature_split(
    output_dir: str | Path,
    matrix: Any,
    row_ids: Iterable[Any],
    *,
    feature_name: str,
    split: str,
    extractor_metadata: dict[str, Any],
    max_file_mb: float = DEFAULT_MAX_FILE_MB,
) -> dict[str, Any]:
    """Persist one dense/sparse feature split with resumable, verified parts.

    The writer creates/updates a manifest after each part. Re-running with the
    identical matrix, row IDs, extractor metadata and settings verifies and
    reuses completed parts, then writes only missing/corrupted parts. An
    incompatible existing manifest is rejected; use a new output directory for
    a different feature run. Dense data is stored as .npy; sparse data as .npz.
    Row IDs are stored in a JSONL index in exact matrix order.

    max_file_mb limits each feature part file (not the manifest or row index).
    """
    if not isinstance(feature_name, str) or not feature_name.strip():
        raise ValueError("feature_name must be a non-empty string")
    if any(char in feature_name for char in ("/", "\\", "\0")) or feature_name in (".", ".."):
        raise ValueError("feature_name must be a simple name, not a path.")
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}.")
    if not isinstance(extractor_metadata, dict):
        raise ValueError("extractor_metadata must be a dictionary.")

    prepared, kind = _prepare_matrix(matrix)
    ids = _normalise_row_ids(row_ids, prepared.shape[0])
    index_bytes = _row_index_bytes(ids)
    index_sha256 = _sha256_bytes(index_bytes)
    matrix_sha256 = _matrix_sha256(prepared, kind)
    maximum_bytes = _max_bytes(max_file_mb)
    ranges = _row_ranges(prepared, kind, maximum_bytes)
    metadata_bytes = _json_bytes(extractor_metadata)

    contract = {
        "schema_version": SCHEMA_VERSION,
        "feature_name": feature_name,
        "split": split,
        "kind": kind,
        "shape": list(prepared.shape),
        "dtype": np.dtype(prepared.dtype).str,
        "row_count": len(ids),
        "row_index_sha256": index_sha256,
        "matrix_sha256": matrix_sha256,
        "extractor_metadata": json.loads(metadata_bytes.decode("utf-8")),
        "max_file_bytes": maximum_bytes,
        "part_ranges": [[start, end] for start, end in ranges],
    }
    input_sha256 = _sha256_bytes(_json_bytes(contract))

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    index_path = directory / "row_index.jsonl"

    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read existing feature manifest: {manifest_path}") from exc
        if manifest.get("input_sha256") != input_sha256:
            raise ValueError(
                "Existing feature directory belongs to different inputs/settings. "
                "Use a new output directory rather than mixing feature runs."
            )
        if not isinstance(manifest.get("parts"), list):
            raise ValueError("Existing feature manifest has no valid parts list.")
        previous_parts = {
            item.get("part_index"): item
            for item in manifest["parts"]
            if isinstance(item, dict) and isinstance(item.get("part_index"), int)
        }
    else:
        manifest = {
            **contract,
            "input_sha256": input_sha256,
            "status": "writing",
            "row_index_file": index_path.name,
            "row_index_file_sha256": index_sha256,
            "parts": [],
        }
        previous_parts = {}
        _atomic_write_json(manifest_path, manifest)

    if not index_path.is_file() or _sha256_file(index_path) != index_sha256:
        _atomic_write_bytes(index_path, index_bytes)

    written_parts = 0
    reused_parts = 0
    completed_parts: list[dict[str, Any]] = []
    suffix = ".npz" if kind == "sparse_csr" else ".npy"

    for part_index, (start, end) in enumerate(ranges):
        chunk = prepared[start:end]
        source_sha256 = _part_source_hash(prepared, kind, start, end)
        filename = f"part_{part_index:05d}{suffix}"
        entry = previous_parts.get(part_index)
        if _valid_existing_part(
            directory,
            entry,
            part_index=part_index,
            start=start,
            end=end,
            expected_shape=(end - start, prepared.shape[1]),
            expected_dtype=np.dtype(prepared.dtype).str,
            source_sha256=source_sha256,
            kind=kind,
            maximum_bytes=maximum_bytes,
        ):
            completed_parts.append(entry)
            reused_parts += 1
        else:
            part_path = directory / filename
            _save_part(part_path, chunk, kind)
            size_bytes = part_path.stat().st_size
            if size_bytes > maximum_bytes:
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"Feature part {filename} is {size_bytes} bytes, exceeding "
                    f"the configured per-file limit {maximum_bytes}. Increase "
                    "max_file_mb or use smaller parts."
                )
            entry = {
                "part_index": part_index,
                "file": filename,
                "format": "npz" if kind == "sparse_csr" else "npy",
                "row_start": start,
                "row_end": end,
                "shape": [end - start, prepared.shape[1]],
                "dtype": np.dtype(prepared.dtype).str,
                "source_sha256": source_sha256,
                "file_sha256": _sha256_file(part_path),
                "size_bytes": size_bytes,
            }
            completed_parts.append(entry)
            written_parts += 1

        manifest["status"] = "writing"
        manifest["parts"] = sorted(completed_parts, key=lambda item: item["part_index"])
        _atomic_write_json(manifest_path, manifest)

    manifest["status"] = "complete"
    manifest["parts"] = sorted(completed_parts, key=lambda item: item["part_index"])
    manifest["part_count"] = len(completed_parts)
    manifest["row_index_file"] = index_path.name
    manifest["row_index_file_sha256"] = index_sha256
    _atomic_write_json(manifest_path, manifest)

    return {
        "manifest_path": str(manifest_path),
        "status": manifest["status"],
        "part_count": len(completed_parts),
        "written_parts": written_parts,
        "reused_parts": reused_parts,
        "shape": list(prepared.shape),
        "dtype": np.dtype(prepared.dtype).str,
        "kind": kind,
        "matrix_sha256": matrix_sha256,
        "row_index_sha256": index_sha256,
    }


def load_feature_split(
    output_dir: str | Path,
    *,
    verify_hashes: bool = True,
):
    """Load and reconstruct a complete split, verifying order, shape and hashes."""
    directory = Path(output_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Feature manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read feature manifest: {manifest_path}") from exc

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported feature manifest schema version.")
    if manifest.get("status") != "complete":
        raise ValueError("Feature split is not complete; resume writing before loading.")

    index_name = manifest.get("row_index_file")
    if not isinstance(index_name, str) or Path(index_name).name != index_name:
        raise ValueError("Feature manifest has an unsafe row-index filename.")
    index_path = directory / index_name
    if not index_path.is_file():
        raise FileNotFoundError(f"Feature row index is missing: {index_path}")
    if verify_hashes and _sha256_file(index_path) != manifest.get("row_index_file_sha256"):
        raise ValueError("Feature row index failed SHA-256 verification.")
    try:
        row_ids = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
        ]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Feature row index is not valid JSONL.") from exc

    if (
        len(row_ids) != manifest.get("row_count")
        or any(not isinstance(value, str) or not value.strip() for value in row_ids)
        or len(set(row_ids)) != len(row_ids)
    ):
        raise ValueError("Feature row index does not match the manifest row count/uniqueness contract.")
    row_sha256 = _sha256_bytes(_row_index_bytes(row_ids))
    if verify_hashes and row_sha256 != manifest.get("row_index_sha256"):
        raise ValueError("Feature row index content hash does not match the manifest.")

    kind = manifest.get("kind")
    shape = manifest.get("shape")
    dtype_name = manifest.get("dtype")
    if kind not in ("dense", "sparse_csr") or not (
        isinstance(shape, list) and len(shape) == 2
    ):
        raise ValueError("Feature manifest has an invalid matrix shape or kind.")
    if shape[0] != len(row_ids) or shape[1] < 1:
        raise ValueError("Feature manifest shape does not match the row index.")
    expected_dtype = np.dtype(dtype_name)
    parts = manifest.get("parts")
    if not isinstance(parts, list):
        raise ValueError("Feature manifest has no valid part list.")

    loaded_parts = []
    next_row = 0
    for part_index, entry in enumerate(parts):
        if not isinstance(entry, dict):
            raise ValueError("Feature manifest contains a malformed part entry.")
        if entry.get("part_index") != part_index or entry.get("row_start") != next_row:
            raise ValueError("Feature part row ranges are missing, duplicated or out of order.")
        filename = entry.get("file")
        suffix = ".npz" if kind == "sparse_csr" else ".npy"
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.endswith(suffix)
        ):
            raise ValueError("Feature manifest contains an unsafe part filename.")
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Feature part is missing: {path}")
        if verify_hashes and _sha256_file(path) != entry.get("file_sha256"):
            raise ValueError(f"Feature part {filename} failed SHA-256 verification.")
        if path.stat().st_size != entry.get("size_bytes"):
            raise ValueError(f"Feature part {filename} has an unexpected file size.")
        if path.stat().st_size > manifest.get("max_file_bytes", DEFAULT_MAX_FILE_MB * 1024 * 1024):
            raise ValueError(f"Feature part {filename} exceeds the configured size limit.")

        chunk = _load_part(path, kind)
        expected_chunk_shape = tuple(entry.get("shape", []))
        if (
            tuple(chunk.shape) != expected_chunk_shape
            or chunk.shape[1] != shape[1]
            or np.dtype(chunk.dtype) != expected_dtype
            or chunk.shape[0] != entry.get("row_end", 0) - entry.get("row_start", 0)
        ):
            raise ValueError(f"Feature part {filename} has an inconsistent shape or dtype.")
        if not (
            np.isfinite(chunk.data).all()
            if kind == "sparse_csr"
            else np.isfinite(chunk).all()
        ):
            raise ValueError(f"Feature part {filename} contains non-finite values.")
        next_row = entry["row_end"]
        loaded_parts.append(chunk)

    if next_row != shape[0]:
        raise ValueError("Feature parts do not cover every row in the manifest.")
    if kind == "sparse_csr":
        matrix = (
            sparse.vstack(loaded_parts, format="csr")
            if loaded_parts
            else sparse.csr_matrix((0, shape[1]), dtype=expected_dtype)
        )
    else:
        matrix = (
            np.concatenate(loaded_parts, axis=0)
            if loaded_parts
            else np.empty((0, shape[1]), dtype=expected_dtype)
        )

    if tuple(matrix.shape) != tuple(shape) or np.dtype(matrix.dtype) != expected_dtype:
        raise ValueError("Reconstructed matrix shape or dtype does not match the manifest.")
    if verify_hashes and _matrix_sha256(matrix, kind) != manifest.get("matrix_sha256"):
        raise ValueError("Reconstructed feature matrix failed its SHA-256 content check.")
    return matrix, row_ids, manifest
