"""Text representation extractors: MPNet embeddings (D04, checkpoint 3B)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from crisismmd.text_clean import clean_text_neural

DEFAULT_MPNET_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_MPNET_DIM = 768


def detect_torch_device(preferred: str | None = None) -> str:
    """Select an explicit device or the best available CUDA/MPS/CPU device."""
    if preferred is not None:
        if not isinstance(preferred, str) or not preferred.strip():
            raise ValueError("device must be a non-empty device string or None")
        return preferred.strip()
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to detect an accelerator and load MPNet. "
            "Install the full requirements in Colab, or inject a model in tests."
        ) from exc
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _load_sentence_transformer(model_name: str, device: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run this extractor in the "
            "Colab environment after installing requirements.txt."
        ) from exc
    try:
        return SentenceTransformer(model_name, device=device)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load MPNet model {model_name!r} on device {device!r}. "
            "Check the Colab internet/model cache and available memory."
        ) from exc


def _as_numpy(value: Any) -> np.ndarray:
    """Convert common sentence-transformer return values to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_fingerprint(cleaned_texts: list[str]) -> str:
    payload = json.dumps(cleaned_texts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _encode_batch(model, batch_texts: list[str], *, batch_number: int) -> np.ndarray:
    try:
        encoded = model.encode(
            batch_texts,
            batch_size=len(batch_texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"MPNet encoding failed for batch {batch_number}. "
            "Check model availability, device memory, and input text values."
        ) from exc
    result = _as_numpy(encoded)
    if result.ndim != 2 or result.shape[0] != len(batch_texts):
        raise ValueError(
            f"MPNet batch {batch_number} returned shape {result.shape}; "
            f"expected ({len(batch_texts)}, embedding_dim)."
        )
    try:
        result = np.asarray(result, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MPNet batch {batch_number} is not numeric.") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"MPNet batch {batch_number} contains NaN or infinite values.")
    return result


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(
        matrix,
        norms,
        out=np.zeros_like(matrix, dtype=np.float32),
        where=norms > 0,
    )


def extract_mpnet_embeddings(
    texts: Iterable[Any] | Any,
    *,
    model: Any | None = None,
    model_name: str = DEFAULT_MPNET_MODEL,
    batch_size: int = 32,
    device: str | None = None,
    normalize: bool = True,
    expected_dim: int = DEFAULT_MPNET_DIM,
    checkpoint_dir: str | Path | None = None,
    return_metadata: bool = False,
):
    """Extract row-aligned MPNet vectors, returning zeros for empty input rows.

    Inputs pass through the 3A neural cleaner. Empty/blank rows are not sent to
    the encoder and receive all-zero vectors, preserving exact row order. The
    model is loaded lazily, so all-empty input and injected test models do not
    require a Hub download or a PyTorch device probe.

    When checkpoint_dir is supplied, each successfully encoded batch is
    saved atomically as a float32 .npy chunk with a SHA-256 entry in
    checkpoint_manifest.json. Re-running with exactly the same cleaned
    texts and extraction settings resumes from valid chunks. Raw text is never
    written to the checkpoint directory.

    Returns an (n_rows, expected_dim) float32 array. With
    return_metadata=True, returns (array, metadata).
    """
    if isinstance(texts, (str, bytes)) or texts is None:
        source_texts = [texts]
    else:
        try:
            source_texts = list(texts)
        except TypeError:
            source_texts = [texts]
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim < 1:
        raise ValueError("expected_dim must be a positive integer")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    started = time.perf_counter()
    cleaned = [clean_text_neural(value) for value in source_texts]
    active_rows = [index for index, value in enumerate(cleaned) if value]
    output = np.zeros((len(cleaned), expected_dim), dtype=np.float32)

    if not active_rows:
        metadata = {
            "model_name": model_name,
            "device": "not_loaded_all_inputs_empty",
            "row_count": len(cleaned),
            "encoded_row_count": 0,
            "empty_row_count": len(cleaned),
            "embedding_dim": expected_dim,
            "dtype": "float32",
            "l2_normalized": bool(normalize),
            "batch_size": batch_size,
            "total_time_s": round(time.perf_counter() - started, 6),
            "time_per_input_ms": (
                round((time.perf_counter() - started) * 1000 / len(cleaned), 6)
                if cleaned else None
            ),
            "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
            "reused_batches": 0,
            "encoded_batches": 0,
        }
        return (output, metadata) if return_metadata else output

    # Fast path: if every batch is already present and verified, reuse the
    # feature matrix without importing PyTorch or loading/downloading MPNet.
    if checkpoint_dir is not None:
        preflight_dir = Path(checkpoint_dir)
        preflight_manifest_path = preflight_dir / "checkpoint_manifest.json"
        if preflight_manifest_path.is_file():
            try:
                cached_manifest = json.loads(
                    preflight_manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Cannot read MPNet checkpoint manifest: {preflight_manifest_path}"
                ) from exc
            expected_contract = {
                "format_version": 1,
                "input_sha256": _input_fingerprint(cleaned),
                "model_name": model_name,
                "batch_size": batch_size,
                "expected_dim": expected_dim,
                "normalize": bool(normalize),
                "row_count": len(cleaned),
                "active_row_count": len(active_rows),
            }
            for key, value in expected_contract.items():
                if cached_manifest.get(key) != value:
                    raise ValueError(
                        f"MPNet checkpoint is incompatible: {key} differs. "
                        "Use a new checkpoint_dir or the original extraction inputs/settings."
                    )
            cached_batches = cached_manifest.get("batches")
            if not isinstance(cached_batches, dict):
                raise ValueError("MPNet checkpoint manifest has no valid batch map.")
            expected_batch_count = (len(active_rows) + batch_size - 1) // batch_size
            expected_keys = {str(i) for i in range(expected_batch_count)}
            if expected_keys.issubset(cached_batches):
                for batch_number, offset in enumerate(range(0, len(active_rows), batch_size)):
                    row_indices = active_rows[offset : offset + batch_size]
                    entry = cached_batches[str(batch_number)]
                    filename = entry.get("file")
                    if not isinstance(filename, str) or Path(filename).name != filename:
                        raise ValueError(
                            f"MPNet checkpoint batch {batch_number} has an unsafe filename."
                        )
                    chunk_path = preflight_dir / filename
                    if entry.get("row_indices") != row_indices or not chunk_path.is_file():
                        raise ValueError(
                            f"MPNet checkpoint batch {batch_number} is missing or has incompatible row indices."
                        )
                    if _sha256_file(chunk_path) != entry.get("sha256"):
                        raise ValueError(
                            f"MPNet checkpoint batch {batch_number} failed SHA-256 verification."
                        )
                    chunk = np.load(chunk_path, allow_pickle=False)
                    if (
                        chunk.shape != (len(row_indices), expected_dim)
                        or chunk.dtype != np.float32
                        or entry.get("shape") != list(chunk.shape)
                        or entry.get("dtype") != "float32"
                    ):
                        raise ValueError(
                            f"MPNet checkpoint batch {batch_number} has an invalid shape or dtype."
                        )
                    if not np.isfinite(chunk).all():
                        raise ValueError(
                            f"MPNet checkpoint batch {batch_number} contains non-finite values."
                        )
                    output[row_indices] = chunk
                total_time = time.perf_counter() - started
                metadata = {
                    "model_name": model_name,
                    "device": "checkpoint_cache_reuse_no_model_load",
                    "row_count": len(cleaned),
                    "encoded_row_count": len(active_rows),
                    "empty_row_count": len(cleaned) - len(active_rows),
                    "embedding_dim": expected_dim,
                    "dtype": "float32",
                    "l2_normalized": bool(normalize),
                    "batch_size": batch_size,
                    "total_time_s": round(total_time, 6),
                    "time_per_input_ms": (
                        round(total_time * 1000 / len(cleaned), 6) if cleaned else None
                    ),
                    "checkpoint_dir": str(preflight_dir),
                    "reused_batches": expected_batch_count,
                    "encoded_batches": 0,
                    "total_batches": expected_batch_count,
                }
                return (output, metadata) if return_metadata else output

    if model is None:
        selected_device = detect_torch_device(device)
        model = _load_sentence_transformer(model_name, selected_device)
    else:
        selected_device = (
            str(device) if device is not None else str(getattr(model, "device", "injected"))
        )

    model_dim = None
    dimension_getter = getattr(model, "get_sentence_embedding_dimension", None)
    if callable(dimension_getter):
        model_dim = dimension_getter()
    elif hasattr(model, "embedding_dim"):
        model_dim = model.embedding_dim
    if model_dim is not None and int(model_dim) != expected_dim:
        raise ValueError(
            f"Loaded model reports embedding dimension {model_dim}, "
            f"but expected_dim={expected_dim}."
        )

    checkpoint_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    manifest_path = checkpoint_path / "checkpoint_manifest.json" if checkpoint_path else None
    input_hash = _input_fingerprint(cleaned)
    manifest = None
    if checkpoint_path is not None:
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        contract = {
            "format_version": 1,
            "input_sha256": input_hash,
            "model_name": model_name,
            "batch_size": batch_size,
            "expected_dim": expected_dim,
            "normalize": bool(normalize),
            "row_count": len(cleaned),
            "active_row_count": len(active_rows),
        }
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Cannot read MPNet checkpoint manifest: {manifest_path}") from exc
            for key, value in contract.items():
                if manifest.get(key) != value:
                    raise ValueError(
                        f"MPNet checkpoint is incompatible: {key} differs. "
                        "Use a new checkpoint_dir or the original extraction inputs/settings."
                    )
            if not isinstance(manifest.get("batches"), dict):
                raise ValueError("MPNet checkpoint manifest has no valid batch map.")
        else:
            manifest = {**contract, "batches": {}}
            _atomic_write_json(manifest_path, manifest)

    encoded_batches = 0
    reused_batches = 0
    total_batches = (len(active_rows) + batch_size - 1) // batch_size
    for batch_number, offset in enumerate(range(0, len(active_rows), batch_size)):
        row_indices = active_rows[offset : offset + batch_size]
        key = str(batch_number)
        entry = manifest["batches"].get(key) if manifest is not None else None

        if entry is not None:
            chunk_path = checkpoint_path / entry.get("file", "")
            if entry.get("row_indices") != row_indices or not chunk_path.is_file():
                raise ValueError(
                    f"MPNet checkpoint batch {batch_number} is missing or has incompatible row indices."
                )
            if _sha256_file(chunk_path) != entry.get("sha256"):
                raise ValueError(f"MPNet checkpoint batch {batch_number} failed SHA-256 verification.")
            chunk = np.load(chunk_path, allow_pickle=False)
            if chunk.shape != (len(row_indices), expected_dim) or chunk.dtype != np.float32:
                raise ValueError(f"MPNet checkpoint batch {batch_number} has an invalid shape or dtype.")
            if not np.isfinite(chunk).all():
                raise ValueError(f"MPNet checkpoint batch {batch_number} contains non-finite values.")
            output[row_indices] = chunk
            reused_batches += 1
            continue

        batch_texts = [cleaned[index] for index in row_indices]
        chunk = _encode_batch(model, batch_texts, batch_number=batch_number)
        if chunk.shape[1] != expected_dim:
            raise ValueError(
                f"MPNet produced {chunk.shape[1]} dimensions; expected {expected_dim}."
            )
        if normalize:
            chunk = _normalise_rows(chunk)

        if checkpoint_path is not None:
            filename = f"batch_{batch_number:06d}.npy"
            chunk_path = checkpoint_path / filename
            temporary = checkpoint_path / (filename + ".tmp")
            with temporary.open("wb") as handle:
                np.save(handle, chunk.astype(np.float32, copy=False), allow_pickle=False)
            os.replace(temporary, chunk_path)
            manifest["batches"][key] = {
                "file": filename,
                "row_indices": row_indices,
                "shape": list(chunk.shape),
                "dtype": "float32",
                "sha256": _sha256_file(chunk_path),
            }
            _atomic_write_json(manifest_path, manifest)

        output[row_indices] = chunk
        encoded_batches += 1

    total_time = time.perf_counter() - started
    metadata = {
        "model_name": model_name,
        "device": selected_device,
        "row_count": len(cleaned),
        "encoded_row_count": len(active_rows),
        "empty_row_count": len(cleaned) - len(active_rows),
        "embedding_dim": expected_dim,
        "dtype": "float32",
        "l2_normalized": bool(normalize),
        "batch_size": batch_size,
        "total_time_s": round(total_time, 6),
        "time_per_input_ms": round(total_time * 1000 / len(cleaned), 6) if cleaned else None,
        "checkpoint_dir": str(checkpoint_path) if checkpoint_path is not None else None,
        "reused_batches": reused_batches,
        "encoded_batches": encoded_batches,
        "total_batches": total_batches,
    }
    return (output, metadata) if return_metadata else output
