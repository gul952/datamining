"""CrisisMMD v2.0 acquisition and annotation export (checkpoint 2B).

The loader writes JSONL metadata and, when requested, materialises image files under
a local data directory. It deliberately does not build pair keys or a cross-task
master table; those belong to checkpoint 2C.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from numbers import Integral
from typing import Any, Callable

DATASET_ID = "QCRI/CrisisMMD"
SUPPORTED_CONFIGS = ("humanitarian", "informative")
OFFICIAL_SPLITS = ("train", "dev", "test")
REQUIRED_COLUMNS = (
    "event_name", "tweet_id", "image_id", "tweet_text",
    "image_path", "image", "label",
)
EXPECTED_LABEL_NAMES = {
    "humanitarian": (
        "affected_individuals",
        "infrastructure_and_utility_damage",
        "injured_or_dead_people",
        "missing_or_found_people",
        "not_humanitarian",
        "other_relevant_information",
        "rescue_volunteering_or_donation_effort",
        "vehicle_damage",
    ),
    "informative": ("informative", "not_informative"),
}


class DataAcquisitionError(RuntimeError):
    """Raised when source data cannot be loaded or safely normalised."""


def validate_config_name(config_name: str) -> str:
    """Reject unsupported dataset configurations before network access."""
    if config_name not in SUPPORTED_CONFIGS:
        raise ValueError(
            f"Unsupported CrisisMMD config {config_name!r}. "
            f"Choose one of: {', '.join(SUPPORTED_CONFIGS)}."
        )
    return config_name


def _label_names_from_features(features: Any) -> tuple[str, ...] | None:
    try:
        feature = features["label"]
    except (KeyError, TypeError, AttributeError):
        return None
    names = getattr(feature, "names", None)
    if names is None and isinstance(feature, Mapping):
        names = feature.get("names")
        if names is None and isinstance(feature.get("class_label"), Mapping):
            names = feature["class_label"].get("names")
    if names is None:
        return None
    if isinstance(names, Mapping):
        try:
            names = [names[k] for k in sorted(names, key=lambda v: int(v))]
        except (TypeError, ValueError):
            names = list(names.values())
    return tuple(str(value) for value in names)


def validate_dataset_schema(
    column_names: Sequence[str], features: Any, config_name: str, split: str
) -> tuple[str, ...]:
    """Validate required fields and the exact ClassLabel mapping (D25)."""
    validate_config_name(config_name)
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected {OFFICIAL_SPLITS}.")
    missing = [name for name in REQUIRED_COLUMNS if name not in set(column_names)]
    if missing:
        raise DataAcquisitionError(
            f"CrisisMMD config={config_name} split={split} is missing columns "
            f"{missing}. Available columns: {list(column_names)}."
        )
    observed = _label_names_from_features(features)
    if observed is None:
        raise DataAcquisitionError(
            f"CrisisMMD config={config_name} split={split} does not expose "
            "features['label'].names. Refusing to guess integer-to-label mappings."
        )
    expected = EXPECTED_LABEL_NAMES[config_name]
    if observed != expected:
        raise DataAcquisitionError(
            f"Label mapping mismatch for config={config_name} split={split}. "
            f"Expected {list(expected)}, observed {list(observed)}. "
            "Check the dataset revision; do not silently remap labels."
        )
    return observed


def normalise_label(raw_label: Any, class_names: Sequence[str]) -> tuple[int, str]:
    """Convert a label index/name to a checked (index, class_name) pair."""
    if isinstance(raw_label, bool):
        raise DataAcquisitionError("Boolean values are not valid CrisisMMD labels.")
    if isinstance(raw_label, Integral):
        index = raw_label
        if index < 0 or index >= len(class_names):
            raise DataAcquisitionError(
                f"Label index {index} is outside valid range 0..{len(class_names)-1}."
            )
        return index, str(class_names[index])
    if isinstance(raw_label, str):
        try:
            index = list(class_names).index(raw_label)
        except ValueError as exc:
            raise DataAcquisitionError(
                f"Unknown label name {raw_label!r}; expected one of {list(class_names)}."
            ) from exc
        return index, raw_label
    raise DataAcquisitionError(
        f"Unsupported label value type {type(raw_label).__name__}; expected int or str."
    )


def safe_image_relative_path(value: Any) -> Path | None:
    """Validate a dataset-relative image path and reject traversal/absolute paths."""
    if value is None:
        return None
    raw = str(value).strip().replace("\\", "/")
    if not raw:
        return None
    posix = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise DataAcquisitionError(f"Image path must be relative: {value!r}")
    if not posix.parts or any(part in ("", ".", "..") for part in posix.parts):
        raise DataAcquisitionError(f"Unsafe or empty image path: {value!r}")
    return Path(*posix.parts)


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _resolve_local_image(
    path_value: Any, snapshot_dir: Path | None, relative_path: Path
) -> Path | None:
    candidates: list[Path] = []
    if path_value:
        path = Path(str(path_value)).expanduser()
        candidates.append(path)
        if not path.is_absolute() and snapshot_dir is not None:
            candidates.append(snapshot_dir / path)
    if snapshot_dir is not None:
        candidates.append(snapshot_dir / relative_path)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def materialise_image(
    image_value: Any,
    image_path: Any,
    image_root: str | Path,
    snapshot_dir: str | Path | None = None,
    overwrite: bool = False,
) -> tuple[str, str | None]:
    """Materialise HF path/bytes records, local paths or decoded PIL images.

    Returns a status and a path relative to image_root. It never writes image bytes
    or decoded objects into annotation JSONL.
    """
    relative = safe_image_relative_path(image_path)
    if relative is None:
        return "missing_path", None
    root = Path(image_root).resolve()
    # Dataset paths are commonly rooted at data_image/. Strip that prefix once
    # when image_root already points at the local data_image directory.
    if relative.parts and relative.parts[0] == "data_image":
        relative = Path(*relative.parts[1:])
    if not relative.parts:
        return "missing_path", None
    destination = (root / relative).resolve()
    if root not in destination.parents:
        raise DataAcquisitionError(f"Image path escapes image root: {image_path!r}")
    if destination.is_file() and not overwrite:
        return "already_present", relative.as_posix()
    destination.parent.mkdir(parents=True, exist_ok=True)

    source_path = None
    image_bytes = None
    decoded_image = None
    if isinstance(image_value, Mapping):
        source_path = image_value.get("path")
        raw = image_value.get("bytes")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            image_bytes = bytes(raw)
    elif isinstance(image_value, (str, os.PathLike)):
        source_path = image_value
    elif image_value is not None and callable(getattr(image_value, "save", None)):
        decoded_image = image_value
        source_path = getattr(image_value, "filename", None)
    else:
        return "missing_image", relative.as_posix()

    if image_bytes:
        _atomic_write_bytes(destination, image_bytes)
        return "written_from_bytes", relative.as_posix()

    snapshot = Path(snapshot_dir).resolve() if snapshot_dir is not None else None
    source = _resolve_local_image(source_path, snapshot, relative)
    if source is not None:
        if source != destination:
            shutil.copy2(source, destination)
        return "copied", relative.as_posix()

    if decoded_image is not None:
        # Keep the annotation's file suffix; PNG and JPEG are the supported
        # common formats. Pillow infers other supported formats from the suffix.
        decoded_image.save(destination)
        return "saved_decoded_image", relative.as_posix()

    return "missing_local_file", relative.as_posix()


def _normalise_identifier(value: Any, field: str) -> str:
    if value is None or str(value).strip() == "":
        raise DataAcquisitionError(f"Required identifier {field!r} is null or empty.")
    return str(value).strip()


def normalise_annotation_row(
    row: Mapping[str, Any],
    config_name: str,
    split: str,
    row_index: int,
    class_names: Sequence[str],
    image_root: str | Path,
    snapshot_dir: str | Path | None = None,
    materialize_images: bool = True,
    synthetic: bool = False,
    overwrite_images: bool = False,
) -> dict[str, Any]:
    """Convert one source row to JSON-safe source metadata (not a pair/master key)."""
    event = row.get("event_name")
    event = str(event) if event is not None else None
    tweet_text = row.get("tweet_text")
    if tweet_text is not None and not isinstance(tweet_text, str):
        raise DataAcquisitionError(
            f"tweet_text must be string or null, got {type(tweet_text).__name__}."
        )
    tweet_id = _normalise_identifier(row.get("tweet_id"), "tweet_id")
    image_id = _normalise_identifier(row.get("image_id"), "image_id")
    image_path = safe_image_relative_path(row.get("image_path"))
    image_path_text = image_path.as_posix() if image_path else None
    label_index, label_name = normalise_label(row.get("label"), class_names)

    if synthetic:
        image_status, local_image_path = "synthetic_placeholder", image_path_text
    elif not materialize_images:
        image_status = "not_materialized" if row.get("image") is not None else "missing_image"
        local_image_path = image_path_text
    else:
        image_status, local_image_path = materialise_image(
            row.get("image"), image_path_text, image_root,
            snapshot_dir=snapshot_dir, overwrite=overwrite_images,
        )

    return {
        "source_config": config_name,
        "source_split": split,
        "source_row_index": int(row_index),
        "event_name": event,
        "tweet_id": tweet_id,
        "image_id": image_id,
        "tweet_text": tweet_text,
        "image_path": image_path_text,
        "image_local_path": local_image_path,
        "label_index": label_index,
        "label_name": label_name,
        "image_status": image_status,
    }


def _atomic_write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _atomic_write_json(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _import_hf_dependencies():
    try:
        import datasets
        from datasets import Image
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise DataAcquisitionError(
            "Real CrisisMMD download requires 'datasets' and 'huggingface_hub'. "
            "Install requirements.txt in Colab before running this command."
        ) from exc
    return datasets, Image, HfApi, snapshot_download


def _read_snapshot_label_names(readme_path: Path, config_name: str) -> tuple[str, ...]:
    """Read the fallback snapshot's YAML ClassLabel mapping; never infer IDs."""
    try:
        import yaml
    except ImportError as exc:
        raise DataAcquisitionError(
            "The snapshot fallback needs PyYAML to validate the dataset-card label mapping."
        ) from exc
    if not readme_path.is_file():
        raise DataAcquisitionError(f"Snapshot has no README.md dataset card: {readme_path}")
    text = readme_path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise DataAcquisitionError("Dataset README has no YAML front matter; cannot verify labels.")
    try:
        _, front_matter, _ = text.split("---", 2)
        metadata = yaml.safe_load(front_matter) or {}
    except Exception as exc:
        raise DataAcquisitionError(f"Cannot parse dataset-card YAML front matter: {exc}") from exc
    entries = metadata.get("dataset_info", [])
    if isinstance(entries, Mapping):
        entries = [entries]
    entry = next((item for item in entries if item.get("config_name") == config_name), None)
    if entry is None:
        raise DataAcquisitionError(f"Dataset card has no dataset_info entry for {config_name!r}.")
    label_feature = next(
        (item for item in entry.get("features", []) if item.get("name") == "label"), None
    )
    try:
        names = tuple(label_feature["dtype"]["class_label"]["names"])
    except (TypeError, KeyError):
        raise DataAcquisitionError(
            f"Dataset card exposes no ClassLabel names for {config_name!r}; refusing to guess."
        )
    expected = EXPECTED_LABEL_NAMES[config_name]
    if names != expected:
        raise DataAcquisitionError(
            f"Snapshot label mapping mismatch for {config_name}: expected {list(expected)}, "
            f"observed {list(names)}."
        )
    return names


def _fallback_features(datasets_module: Any, image_feature_cls: Any, names: Sequence[str]):
    return datasets_module.Features({
        "event_name": datasets_module.Value("string"),
        "tweet_id": datasets_module.Value("string"),
        "image_id": datasets_module.Value("string"),
        "tweet_text": datasets_module.Value("string"),
        "image_path": datasets_module.Value("string"),
        "image": image_feature_cls(decode=False),
        "label": datasets_module.ClassLabel(names=list(names)),
    })


def _load_split(
    dataset_id: str,
    config_name: str,
    split: str,
    revision: str,
    load_dataset_fn: Callable[..., Any],
    snapshot_download_fn: Callable[..., Any],
    datasets_module: Any,
    image_feature_cls: Any,
    retries: int,
    retry_wait_seconds: float,
    sleep_fn: Callable[[float], Any],
):
    primary_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            dataset = load_dataset_fn(
                dataset_id, config_name, split=split, revision=revision
            )
            return dataset, "load_dataset", None
        except Exception as exc:
            primary_error = exc
            if attempt < retries and retry_wait_seconds > 0:
                sleep_fn(min(retry_wait_seconds * (2 ** attempt), 30.0))

    fallback_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            snapshot_dir = Path(snapshot_download_fn(
                repo_id=dataset_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=["**/*.json", "data_image/**", "README.md"],
            ))
            readme = snapshot_dir / "README.md"
            names = _read_snapshot_label_names(readme, config_name)
            candidates = [
                snapshot_dir / config_name / f"{split}.json",
                snapshot_dir / f"{config_name}_{split}.json",
            ]
            candidates.extend(
                p for p in snapshot_dir.rglob(f"{split}.json")
                if config_name in p.parts
            )
            annotation_file = next((p for p in candidates if p.is_file()), None)
            if annotation_file is None:
                raise FileNotFoundError(
                    f"No {split}.json annotation file for {config_name!r} in {snapshot_dir}."
                )
            features = _fallback_features(datasets_module, image_feature_cls, names)
            dataset = load_dataset_fn(
                "json",
                data_files={split: str(annotation_file)},
                split=split,
                features=features,
            )
            return dataset, "snapshot_json_fallback", snapshot_dir
        except Exception as exc:
            fallback_error = exc
            if attempt < retries and retry_wait_seconds > 0:
                sleep_fn(min(retry_wait_seconds * (2 ** attempt), 30.0))

    raise DataAcquisitionError(
        f"Could not load {dataset_id} config={config_name} split={split} "
        f"at revision={revision!r}. Primary load_dataset failed after {retries + 1} "
        f"attempt(s): {type(primary_error).__name__}: {primary_error}. "
        f"Filtered snapshot fallback failed after {retries + 1} attempt(s): "
        f"{type(fallback_error).__name__}: {fallback_error}. "
        "Check the repository ID, selected revision and Colab internet access."
    ) from fallback_error


def _resolve_revision(hf_api_factory: Callable[[], Any], dataset_id: str, revision: str):
    """Resolve a branch/tag to an immutable commit SHA when the Hub API responds."""
    try:
        info = hf_api_factory().dataset_info(dataset_id, revision=revision)
        sha = getattr(info, "sha", None)
        if sha:
            return str(sha), None
        return revision, "Hub metadata returned no commit SHA; recorded requested revision."
    except Exception as exc:
        return revision, (
            f"Could not resolve revision to a commit SHA ({type(exc).__name__}: {exc}); "
            "the requested revision string is recorded."
        )


def download_crisismmd(
    output_dir: str | Path = "data/annotations",
    image_root: str | Path = "data_image",
    dataset_id: str = DATASET_ID,
    configs: Sequence[str] = SUPPORTED_CONFIGS,
    splits: Sequence[str] = OFFICIAL_SPLITS,
    revision: str = "main",
    materialize_images: bool = True,
    overwrite: bool = False,
    max_rows_per_split: int | None = None,
    load_dataset_fn: Callable[..., Any] | None = None,
    snapshot_download_fn: Callable[..., Any] | None = None,
    datasets_module: Any | None = None,
    image_feature_cls: Any | None = None,
    hf_api_factory: Callable[[], Any] | None = None,
    retries: int = 2,
    retry_wait_seconds: float = 2.0,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> dict[str, Any]:
    """Download selected official splits to JSONL and write a source manifest."""
    selected_configs = tuple(validate_config_name(c) for c in configs)
    selected_splits = tuple(splits)
    if not selected_configs:
        raise ValueError("At least one supported config must be selected.")
    if not selected_splits or any(s not in OFFICIAL_SPLITS for s in selected_splits):
        raise ValueError(f"Splits must be a non-empty subset of {OFFICIAL_SPLITS}.")
    if max_rows_per_split is not None and max_rows_per_split < 1:
        raise ValueError("max_rows_per_split must be >= 1 when provided.")
    if retries < 0 or retry_wait_seconds < 0:
        raise ValueError("Retry count and wait seconds must be non-negative.")

    output = Path(output_dir)
    images = Path(image_root)
    output.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "download_manifest.json"
    expected_outputs = [
        output / f"{config}_{split}.jsonl"
        for config in selected_configs for split in selected_splits
    ]
    if not overwrite:
        existing = [str(p) for p in expected_outputs + [manifest_path] if p.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing acquisition outputs: "
                + ", ".join(existing)
                + ". Choose a new output directory or pass overwrite=True."
            )

    imported = None
    if (load_dataset_fn is None or snapshot_download_fn is None
            or datasets_module is None or image_feature_cls is None
            or hf_api_factory is None):
        imported = _import_hf_dependencies()
        imported_datasets, imported_image, imported_api, imported_snapshot = imported
        datasets_module = datasets_module or imported_datasets
        image_feature_cls = image_feature_cls or imported_image
        hf_api_factory = hf_api_factory or imported_api
        load_dataset_fn = load_dataset_fn or imported_datasets.load_dataset
        snapshot_download_fn = snapshot_download_fn or imported_snapshot

    resolved_revision, revision_warning = _resolve_revision(
        hf_api_factory, dataset_id, revision
    )
    manifest: dict[str, Any] = {
        "dataset_id": dataset_id,
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
        "revision_warning": revision_warning,
        "configs": list(selected_configs),
        "splits": list(selected_splits),
        "materialize_images": bool(materialize_images),
        "max_rows_per_split": max_rows_per_split,
        "completed": [],
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "running",
    }
    try:
        for config_name in selected_configs:
            for split in selected_splits:
                dataset, loader_mode, snapshot_dir = _load_split(
                    dataset_id, config_name, split, resolved_revision,
                    load_dataset_fn, snapshot_download_fn, datasets_module,
                    image_feature_cls, retries, retry_wait_seconds, sleep_fn,
                )
                # Prefer undecoded image path/bytes records to avoid decoding every
                # image simply to export annotation metadata.
                try:
                    dataset = dataset.cast_column("image", image_feature_cls(decode=False))
                    image_mode = "undecoded_path_bytes"
                except Exception:
                    image_mode = "native_or_decoded_image"

                column_names = list(getattr(dataset, "column_names", []))
                features = getattr(dataset, "features", None)
                class_names = validate_dataset_schema(
                    column_names, features, config_name, split
                )
                limit = min(len(dataset), max_rows_per_split) if max_rows_per_split else len(dataset)
                rows = []
                status_counts: Counter[str] = Counter()
                for index in range(limit):
                    record = normalise_annotation_row(
                        dataset[index], config_name, split, index, class_names,
                        images, snapshot_dir=snapshot_dir,
                        materialize_images=materialize_images,
                        overwrite_images=overwrite,
                    )
                    rows.append(record)
                    status_counts[record["image_status"]] += 1

                output_file = output / f"{config_name}_{split}.jsonl"
                _atomic_write_jsonl(rows, output_file)
                manifest["completed"].append({
                    "config": config_name,
                    "split": split,
                    "rows_written": len(rows),
                    "source_columns": column_names,
                    "label_names": list(class_names),
                    "loader_mode": loader_mode,
                    "image_mode": image_mode,
                    "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
                    "image_status_counts": dict(status_counts),
                    "annotation_file": str(output_file),
                })
        manifest["status"] = "complete"
        _atomic_write_json(manifest, manifest_path)
        return manifest
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(manifest, manifest_path)
        if isinstance(exc, (DataAcquisitionError, ValueError, FileExistsError)):
            raise
        raise DataAcquisitionError(f"CrisisMMD acquisition failed: {exc}") from exc


def write_synthetic_annotations(
    output_dir: str | Path,
    configs: Sequence[str] = SUPPORTED_CONFIGS,
    splits: Sequence[str] = OFFICIAL_SPLITS,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write clearly labelled synthetic fixtures for offline smoke testing."""
    selected_configs = tuple(validate_config_name(c) for c in configs)
    if not selected_configs or not splits or any(s not in OFFICIAL_SPLITS for s in splits):
        raise ValueError("Choose supported configs and a non-empty subset of official splits.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outputs = [output / f"{c}_{s}.jsonl" for c in selected_configs for s in splits]
    manifest_path = output / "synthetic_manifest.json"
    if not overwrite and any(p.exists() for p in outputs + [manifest_path]):
        raise FileExistsError("Synthetic outputs already exist; use --overwrite or a new directory.")

    completed = []
    for config_name in selected_configs:
        names = EXPECTED_LABEL_NAMES[config_name]
        for split in splits:
            rows = []
            for idx, label_name in enumerate(names):
                rows.append({
                    "source_config": config_name,
                    "source_split": split,
                    "source_row_index": idx,
                    "event_name": "synthetic_event",
                    "tweet_id": f"synthetic_{config_name}_{split}_{idx}",
                    "image_id": f"synthetic_{config_name}_{split}_{idx}_0",
                    "tweet_text": f"Synthetic example for {label_name}",
                    "image_path": f"data_image/synthetic/{split}/{idx}.jpg",
                    "image_local_path": f"synthetic/{split}/{idx}.jpg",
                    "label_index": idx,
                    "label_name": label_name,
                    "image_status": "synthetic_placeholder",
                })
            path = output / f"{config_name}_{split}.jsonl"
            _atomic_write_jsonl(rows, path)
            completed.append({
                "config": config_name, "split": split, "rows_written": len(rows),
                "annotation_file": str(path), "label_names": list(names),
            })
    manifest = {
        "mode": "synthetic_only_not_crisismmd",
        "warning": "Synthetic fixtures are not CrisisMMD observations or results.",
        "configs": list(selected_configs),
        "splits": list(splits),
        "completed": completed,
        "status": "complete",
    }
    _atomic_write_json(manifest, manifest_path)
    return manifest
