"""Cross-modal feature, pair-index and task-label alignment validation (5A)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from crisismmd.data import (EXPECTED_LABEL_NAMES, OFFICIAL_SPLITS, TASK_SPLIT_COLUMNS, task_split_for_row, pair_is_in_feature_split)
from crisismmd.feature_store import load_feature_split
from crisismmd.text_clean import clean_text_neural

DEFAULT_EXPECTED_DIMENSIONS = {
    "text_mpnet": 768,
    "image_clip": 512,
    "image_resnet50": 2048,
}
DEFAULT_FEATURES = ("text_mpnet", "text_tfidf", "image_clip", "image_resnet50")
LABEL_FILES = {
    "humanitarian": "humanitarian_labels.csv",
    "informative": "informative_labels.csv",
}


class FeatureValidationError(RuntimeError):
    """Raised when feature arrays, row indexes, labels or sidecars are misaligned."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temp, path)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows, columns=list(columns)).to_csv(temp, index=False)
    os.replace(temp, path)


def _matrix_row_norms(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        squared = np.asarray(matrix.multiply(matrix).sum(axis=1)).reshape(-1)
        return np.sqrt(squared)
    return np.linalg.norm(np.asarray(matrix), axis=1)


def _matrix_is_finite(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool(np.isfinite(values).all())


def _read_pair_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Master pair table is missing: {path}")
    frame = pd.read_csv(path, dtype={"pair_key": str, "source_split": str})
    required = {"pair_key", "tweet_text"}
    missing = required - set(frame.columns)
    present_task_split_columns = set(TASK_SPLIT_COLUMNS.values()).intersection(frame.columns)
    has_task_splits = bool(present_task_split_columns)
    if has_task_splits:
        missing_task_split_columns = set(TASK_SPLIT_COLUMNS.values()) - set(frame.columns)
        missing.update(missing_task_split_columns)
    elif "source_split" not in frame.columns:
        missing.add("source_split or task-specific split columns")
    if missing:
        raise FeatureValidationError(
            f"Master pair table is missing required columns: {sorted(missing)}"
        )
    if frame.empty:
        raise FeatureValidationError("Master pair table contains no rows.")
    if frame["pair_key"].isna().any() or frame["pair_key"].str.strip().eq("").any():
        raise FeatureValidationError("Master pair table contains blank pair_key values.")
    if frame["pair_key"].duplicated().any():
        duplicates = frame.loc[frame["pair_key"].duplicated(), "pair_key"].head(5).tolist()
        raise FeatureValidationError(f"Master pair_key values are not unique: {duplicates}")
    if has_task_splits:
        invalid_by_task = {
            task: sorted(
                set(frame[column].dropna().astype(str))
                - {"", *OFFICIAL_SPLITS}
            )
            for task, column in TASK_SPLIT_COLUMNS.items()
            if column in frame.columns
        }
        invalid_by_task = {task: values for task, values in invalid_by_task.items() if values}
        if invalid_by_task:
            raise FeatureValidationError(
                f"Master pair table has unsupported task-specific splits: {invalid_by_task}"
            )
    else:
        invalid_splits = sorted(set(frame["source_split"].dropna()) - set(OFFICIAL_SPLITS))
        if invalid_splits or frame["source_split"].isna().any():
            raise FeatureValidationError(
                f"Master pair table has unsupported or missing splits: {invalid_splits}"
            )
    return frame


def _validate_task_labels(
    processed_root: Path,
    master: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    label_summary: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    master_records = master.to_dict("records")

    for config, filename in LABEL_FILES.items():
        master_splits = {
            str(row["pair_key"]): task_split_for_row(row, config)
            for row in master_records
        }
        path = processed_root / filename
        if not path.is_file():
            issues.append({
                "scope": "labels",
                "feature": config,
                "split": None,
                "issue": "missing_label_table",
                "detail": f"Required task-label table is missing: {path}",
            })
            continue
        try:
            labels = pd.read_csv(
                path,
                dtype={"pair_key": str, "source_split": str, "label_name": str},
            )
        except Exception as exc:
            issues.append({
                "scope": "labels", "feature": config, "split": None,
                "issue": "unreadable_label_table", "detail": str(exc),
            })
            continue

        required = {"pair_key", "source_split", "label_index", "label_name"}
        missing = required - set(labels.columns)
        if missing:
            issues.append({
                "scope": "labels", "feature": config, "split": None,
                "issue": "label_columns_missing",
                "detail": f"Missing columns: {sorted(missing)}",
            })
            continue
        if labels["pair_key"].isna().any() or labels["pair_key"].str.strip().eq("").any():
            issues.append({
                "scope": "labels", "feature": config, "split": None,
                "issue": "blank_label_pair_key",
                "detail": "Task-label table contains blank pair keys.",
            })
        duplicate_mask = labels["pair_key"].duplicated(keep=False)
        if duplicate_mask.any():
            issues.append({
                "scope": "labels", "feature": config, "split": None,
                "issue": "duplicate_label_pair_key",
                "detail": f"{int(duplicate_mask.sum())} rows share duplicate pair keys.",
            })

        orphan = labels.loc[~labels["pair_key"].isin(master_splits)]
        if not orphan.empty:
            issues.append({
                "scope": "labels", "feature": config, "split": None,
                "issue": "orphan_label_pair_key",
                "detail": f"{len(orphan)} labels refer to pair keys absent from the master table.",
            })

        split_mismatch = labels[
            labels["pair_key"].isin(master_splits)
            & labels.apply(
                lambda row: master_splits.get(row["pair_key"]) != row["source_split"],
                axis=1,
            )
        ]
        if not split_mismatch.empty:
            issues.append({
                "scope": "labels", "feature": config, "split": None,
                "issue": "label_split_mismatch",
                "detail": f"{len(split_mismatch)} label rows disagree with master pair split.",
            })

        expected_names = EXPECTED_LABEL_NAMES[config]
        valid_indices = set(range(len(expected_names)))
        for row_number, row in labels.iterrows():
            try:
                numeric_index = int(row["label_index"])
                exact_integer = float(row["label_index"]) == numeric_index
            except (TypeError, ValueError, OverflowError):
                numeric_index, exact_integer = -1, False
            if (
                not exact_integer
                or numeric_index not in valid_indices
                or row["label_name"] != expected_names[numeric_index]
            ):
                issues.append({
                    "scope": "labels",
                    "feature": config,
                    "split": row.get("source_split"),
                    "issue": "invalid_label_value",
                    "detail": (
                        f"Row {row_number}: label_index={row.get('label_index')!r}, "
                        f"label_name={row.get('label_name')!r}."
                    ),
                })
                if len([issue for issue in issues if issue["issue"] == "invalid_label_value" and issue["feature"] == config]) >= 20:
                    break

        for split in OFFICIAL_SPLITS:
            task_split_values = pd.Series(
                [task_split_for_row(row, config) for row in master.to_dict("records")],
                index=master.index,
                dtype="object",
            )
            master_count = int((task_split_values == split).sum())
            split_labels = labels[labels["source_split"] == split]
            label_summary.append({
                "task": config,
                "split": split,
                "master_pair_rows": master_count,
                "label_rows": int(len(split_labels)),
                "unlabelled_pair_rows": int(max(0, master_count - len(split_labels))),
                "label_class_counts": {
                    str(name): int(count)
                    for name, count in split_labels["label_name"].value_counts(dropna=False).items()
                },
            })

    return label_summary, issues


def _validate_image_sidecar(
    feature_dir: Path,
    pair_ids: list[str],
    manifest: dict[str, Any],
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    sidecar_path = feature_dir / "image_status.jsonl"
    metadata = manifest.get("extractor_metadata", {})
    expected_hash = metadata.get("image_status_sha256")
    if not sidecar_path.is_file():
        return {}, [{
            "scope": "image_sidecar", "feature": manifest.get("feature_name"),
            "split": manifest.get("split"), "issue": "missing_image_status_sidecar",
            "detail": f"Image status sidecar is missing: {sidecar_path}",
        }]
    actual_hash = _sha256_file(sidecar_path)
    if not expected_hash or expected_hash != actual_hash:
        issues.append({
            "scope": "image_sidecar", "feature": manifest.get("feature_name"),
            "split": manifest.get("split"), "issue": "image_sidecar_hash_mismatch",
            "detail": "Image status sidecar SHA-256 does not match feature manifest metadata.",
        })
    try:
        rows = [
            json.loads(line)
            for line in sidecar_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {}, issues + [{
            "scope": "image_sidecar", "feature": manifest.get("feature_name"),
            "split": manifest.get("split"), "issue": "invalid_image_status_sidecar",
            "detail": str(exc),
        }]
    sidecar_ids = [row.get("pair_key") for row in rows]
    if sidecar_ids != pair_ids:
        issues.append({
            "scope": "image_sidecar", "feature": manifest.get("feature_name"),
            "split": manifest.get("split"), "issue": "image_sidecar_pair_order_mismatch",
            "detail": "Sidecar pair_key sequence differs from the master pair sequence.",
        })
    counts: dict[str, int] = {}
    for index, row in enumerate(rows):
        status = row.get("feature_status")
        counts[str(status)] = counts.get(str(status), 0) + 1
        if index >= len(pair_ids):
            break
        if row.get("pair_key") != pair_ids[index]:
            continue
        if status not in ("encoded", "not_encoded", "preprocess_failed"):
            issues.append({
                "scope": "image_sidecar", "feature": manifest.get("feature_name"),
                "split": manifest.get("split"), "issue": "invalid_image_feature_status",
                "detail": f"Row {index}: unexpected feature_status {status!r}.",
            })
    if len(rows) != len(pair_ids):
        issues.append({
            "scope": "image_sidecar", "feature": manifest.get("feature_name"),
            "split": manifest.get("split"), "issue": "image_sidecar_row_count_mismatch",
            "detail": f"Sidecar has {len(rows)} rows; expected {len(pair_ids)}.",
        })
    return counts, issues


def validate_feature_alignment(
    processed_dir: str | Path,
    features_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    expected_features: Sequence[str] = DEFAULT_FEATURES,
    expected_dimensions: Mapping[str, int] | None = None,
    expected_splits: Sequence[str] = OFFICIAL_SPLITS,
    norm_tolerance: float = 2e-3,
    fail_on_error: bool = True,
) -> dict[str, Any]:
    """Validate pair order, task labels, feature dimensions, norms and sidecars.

    A feature split contains the union of master pairs assigned to that split by
    either task configuration. A pair may therefore appear in multiple feature
    splits; task-label tables retain their own official split and select only
    their task's rows. Labels must have unique known pair keys and legal values.
    Dense/sparse matrices are loaded through the hash-verifying feature store.
    Missing/invalid rows must be zero vectors; encoded image rows must be
    non-zero. The function writes a JSON summary and CSV detail reports when
    output_dir is provided, then raises FeatureValidationError on errors unless
    fail_on_error=False.

    TF-IDF dimensions are corpus-dependent but must be positive and equal across
    train/dev/test. The three neural feature dimensions default to 768/512/2048.
    """
    if (
        isinstance(norm_tolerance, bool)
        or not isinstance(norm_tolerance, (int, float))
        or not math.isfinite(float(norm_tolerance))
        or norm_tolerance < 0
    ):
        raise ValueError("norm_tolerance must be a finite non-negative number")
    selected_splits = tuple(expected_splits)
    if (
        not selected_splits
        or len(set(selected_splits)) != len(selected_splits)
        or any(split not in OFFICIAL_SPLITS for split in selected_splits)
    ):
        raise ValueError(f"expected_splits must be a non-empty subset of {OFFICIAL_SPLITS}.")
    selected_features = tuple(expected_features)
    if not selected_features or len(set(selected_features)) != len(selected_features):
        raise ValueError("expected_features must be non-empty and unique.")
    known = set(DEFAULT_FEATURES)
    unknown = set(selected_features) - known
    if unknown:
        raise ValueError(f"Unknown feature names: {sorted(unknown)}.")
    dimensions = dict(DEFAULT_EXPECTED_DIMENSIONS)
    if expected_dimensions is not None:
        dimensions.update(expected_dimensions)
    for name, dim in dimensions.items():
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"Expected dimension for {name} must be a positive integer.")

    processed_root = Path(processed_dir)
    feature_root = Path(features_dir)
    master = _read_pair_table(processed_root / "master_pairs.csv")
    master_records = master.to_dict("records")
    feature_split_masks = {
        split: pd.Series(
            [pair_is_in_feature_split(row, split) for row in master_records],
            index=master.index,
            dtype=bool,
        )
        for split in selected_splits
    }
    master_counts = {
        split: int(mask.sum()) for split, mask in feature_split_masks.items()
    }
    available_splits = {
        split for split in OFFICIAL_SPLITS
        if any(pair_is_in_feature_split(row, split) for row in master_records)
    }
    missing_requested_splits = set(selected_splits) - available_splits
    if missing_requested_splits:
        raise FeatureValidationError(
            f"Master table is missing requested splits: {sorted(missing_requested_splits)}."
        )

    label_summary, issues = _validate_task_labels(processed_root, master)
    split_reports: list[dict[str, Any]] = []
    modality_dimensions: dict[str, int] = {}

    for split in selected_splits:
        split_master = master.loc[feature_split_masks[split]].reset_index(drop=True)
        expected_ids = split_master["pair_key"].astype(str).tolist()
        split_report: dict[str, Any] = {
            "split": split,
            "master_pair_rows": len(expected_ids),
            "features": {},
        }

        for feature_name in selected_features:
            folder = feature_root / feature_name / split
            try:
                matrix, saved_ids, manifest = load_feature_split(folder)
            except Exception as exc:
                issues.append({
                    "scope": "feature_store", "feature": feature_name,
                    "split": split, "issue": "feature_load_failed",
                    "detail": str(exc),
                })
                continue

            if saved_ids != expected_ids:
                first_mismatch = next(
                    (
                        index for index, (actual, expected) in enumerate(zip(saved_ids, expected_ids))
                        if actual != expected
                    ),
                    min(len(saved_ids), len(expected_ids)),
                )
                issues.append({
                    "scope": "pair_alignment", "feature": feature_name,
                    "split": split, "issue": "pair_key_order_mismatch",
                    "detail": (
                        f"Saved {len(saved_ids)} row IDs; master has {len(expected_ids)}. "
                        f"First mismatch at row {first_mismatch}."
                    ),
                })
            if tuple(matrix.shape)[0] != len(expected_ids):
                issues.append({
                    "scope": "pair_alignment", "feature": feature_name,
                    "split": split, "issue": "feature_row_count_mismatch",
                    "detail": f"Feature matrix has {matrix.shape[0]} rows; master has {len(expected_ids)}.",
                })

            expected_dim = dimensions.get(feature_name)
            if expected_dim is not None and matrix.shape[1] != expected_dim:
                issues.append({
                    "scope": "feature_shape", "feature": feature_name,
                    "split": split, "issue": "feature_dimension_mismatch",
                    "detail": f"Found {matrix.shape[1]} columns; expected {expected_dim}.",
                })
            observed_previous = modality_dimensions.setdefault(feature_name, int(matrix.shape[1]))
            if observed_previous != matrix.shape[1]:
                issues.append({
                    "scope": "feature_shape", "feature": feature_name,
                    "split": split, "issue": "cross_split_dimension_mismatch",
                    "detail": (
                        f"Dimension {matrix.shape[1]} differs from prior split "
                        f"dimension {observed_previous}."
                    ),
                })

            if not _matrix_is_finite(matrix):
                issues.append({
                    "scope": "feature_values", "feature": feature_name,
                    "split": split, "issue": "non_finite_feature_value",
                    "detail": "Feature matrix contains NaN or infinite values.",
                })
            norms = _matrix_row_norms(matrix)
            zero_mask = norms <= 1e-8
            nonzero_norms = norms[~zero_mask]
            if nonzero_norms.size and not np.allclose(
                nonzero_norms, 1.0, atol=norm_tolerance, rtol=norm_tolerance
            ):
                bad_count = int(
                    np.count_nonzero(
                        ~np.isclose(nonzero_norms, 1.0, atol=norm_tolerance, rtol=norm_tolerance)
                    )
                )
                issues.append({
                    "scope": "feature_values", "feature": feature_name,
                    "split": split, "issue": "l2_norm_mismatch",
                    "detail": f"{bad_count} non-zero feature rows are outside L2 tolerance {norm_tolerance}.",
                })

            manifest_meta = manifest.get("extractor_metadata", {})
            if feature_name == "text_tfidf" and manifest_meta.get("norm") != "l2":
                issues.append({
                    "scope": "feature_metadata", "feature": feature_name,
                    "split": split, "issue": "tfidf_norm_metadata_mismatch",
                    "detail": "TF-IDF metadata must record norm='l2'.",
                })
            if feature_name != "text_tfidf" and manifest_meta.get("l2_normalized") is not True:
                issues.append({
                    "scope": "feature_metadata", "feature": feature_name,
                    "split": split, "issue": "normalisation_metadata_mismatch",
                    "detail": "Neural feature metadata must set l2_normalized=true.",
                })

            zero_semantics_counts: dict[str, int] = {}
            if feature_name == "text_mpnet":
                texts = split_master["tweet_text"].fillna("").astype(str).tolist()
                empty_input = np.asarray([not clean_text_neural(text) for text in texts])
                if len(empty_input) == len(zero_mask):
                    unexpected_nonzero = int(np.count_nonzero(empty_input & ~zero_mask))
                    missing_nonzero = int(np.count_nonzero(~empty_input & zero_mask))
                    if unexpected_nonzero:
                        issues.append({
                            "scope": "feature_values", "feature": feature_name,
                            "split": split, "issue": "empty_text_not_zero_filled",
                            "detail": f"{unexpected_nonzero} empty/clean-to-empty rows have non-zero embeddings.",
                        })
                    if missing_nonzero:
                        issues.append({
                            "scope": "feature_values", "feature": feature_name,
                            "split": split, "issue": "nonempty_text_zero_embedding",
                            "detail": f"{missing_nonzero} non-empty texts have all-zero embeddings.",
                        })
                    zero_semantics_counts = {
                        "empty_text_rows": int(empty_input.sum()),
                        "zero_feature_rows": int(zero_mask.sum()),
                    }

            sidecar_counts: dict[str, int] = {}
            if feature_name in ("image_clip", "image_resnet50"):
                sidecar_counts, sidecar_issues = _validate_image_sidecar(
                    folder, expected_ids, manifest
                )
                issues.extend(sidecar_issues)
                sidecar_path = folder / "image_status.jsonl"
                if sidecar_path.is_file():
                    try:
                        sidecar = [
                            json.loads(line)
                            for line in sidecar_path.read_text(encoding="utf-8").splitlines()
                            if line.strip()
                        ]
                        for row_index, row in enumerate(sidecar[: len(zero_mask)]):
                            is_zero = bool(zero_mask[row_index])
                            is_encoded = row.get("feature_status") == "encoded"
                            if is_encoded == is_zero:
                                issues.append({
                                    "scope": "image_sidecar",
                                    "feature": feature_name,
                                    "split": split,
                                    "issue": "image_status_zero_vector_mismatch",
                                    "detail": (
                                        f"Row {row_index} status={row.get('feature_status')!r} "
                                        f"but zero_vector={is_zero}."
                                    ),
                                })
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        pass

            split_report["features"][feature_name] = {
                "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
                "dtype": str(matrix.dtype),
                "zero_rows": int(zero_mask.sum()),
                "nonzero_rows": int((~zero_mask).sum()),
                "min_nonzero_l2_norm": float(nonzero_norms.min()) if nonzero_norms.size else None,
                "max_nonzero_l2_norm": float(nonzero_norms.max()) if nonzero_norms.size else None,
                "matrix_sha256": manifest.get("matrix_sha256"),
                "part_count": int(manifest.get("part_count", len(manifest.get("parts", [])))),
                "sidecar_feature_status_counts": sidecar_counts,
                "zero_semantics": zero_semantics_counts,
            }

        split_reports.append(split_report)

    report = {
        "schema_version": 1,
        "status": "complete" if not issues else "failed",
        "processed_dir": str(processed_root),
        "features_dir": str(feature_root),
        "splits": list(selected_splits),
        "features": list(selected_features),
        "master_pair_rows": int(len(master)),
        "master_pair_rows_by_split": master_counts,
        "rows_filtered": 0,
        "label_validation": label_summary,
        "feature_reports": split_reports,
        "issues": issues,
        "issue_count": len(issues),
        "norm_tolerance": norm_tolerance,
        "expected_dimensions": dimensions,
    }

    if output_dir is not None:
        destination = Path(output_dir)
        _atomic_write_json(destination / "feature_alignment_report.json", report)
        _atomic_write_csv(
            destination / "feature_alignment_by_split.csv",
            [
                {
                    "split": split_item["split"],
                    "master_pair_rows": split_item["master_pair_rows"],
                    "feature": feature,
                    **details,
                    "sidecar_feature_status_counts": json.dumps(
                        details["sidecar_feature_status_counts"], sort_keys=True
                    ),
                    "zero_semantics": json.dumps(details["zero_semantics"], sort_keys=True),
                }
                for split_item in split_reports
                for feature, details in split_item["features"].items()
            ],
            (
                "split", "master_pair_rows", "feature", "shape", "dtype",
                "zero_rows", "nonzero_rows", "min_nonzero_l2_norm",
                "max_nonzero_l2_norm", "matrix_sha256", "part_count",
                "sidecar_feature_status_counts", "zero_semantics",
            ),
        )
        _atomic_write_csv(
            destination / "label_validation.csv",
            [
                {
                    **item,
                    "label_class_counts": json.dumps(item["label_class_counts"], sort_keys=True),
                }
                for item in label_summary
            ],
            (
                "task", "split", "master_pair_rows", "label_rows",
                "unlabelled_pair_rows", "label_class_counts",
            ),
        )

    if issues and fail_on_error:
        raise FeatureValidationError(
            f"Feature alignment validation failed with {len(issues)} issue(s). "
            "See feature_alignment_report.json for details."
        )
    return report
