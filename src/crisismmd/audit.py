"""Core CrisisMMD dataset-quality audit (checkpoint 2D).

The audit preserves every master pair row and reports quality/alignment issues rather
than filtering examples. It produces deterministic CSV/JSON artefacts with explicit
population denominators. It does not perform duplicate/leakage analysis (checkpoint 2E).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from statistics import mean, median
from typing import Any, Mapping, Sequence

from .data import EXPECTED_LABEL_NAMES, TASK_SPLIT_COLUMNS, task_split_for_row


class DatasetAuditError(RuntimeError):
    """Raised when the 2C table inputs cannot be read or audited safely."""


MASTER_REQUIRED = (
    "pair_key", "tweet_id", "image_id", "event_name", "tweet_text",
    "image_path", "image_local_path", "source_split",
    "has_humanitarian_label", "has_informative_label",
)
LABEL_REQUIRED = ("pair_key", "source_split", "label_index", "label_name")
AUDIT_OUTPUTS = (
    "pair_quality.csv", "text_quality.csv", "image_quality.csv",
    "event_counts.csv", "class_counts.csv", "alignment_checks.csv",
    "dataset_audit.json",
)
TEXT_COLUMNS = (
    "task", "source_split", "event_name", "pair_count", "denominator",
    "null_or_empty_text_field_count", "whitespace_only_text_count", "nonempty_text_count",
    "char_min", "char_median", "char_mean", "char_max",
    "word_min", "word_median", "word_mean", "word_max",
)
IMAGE_COLUMNS = (
    "pair_key", "source_split", "humanitarian_source_split", "informative_source_split",
    "event_name", "image_path",
    "image_local_path", "acquisition_statuses", "resolved_relative_path",
    "file_exists", "decode_status", "quality_status", "width", "height",
    "format", "min_dimension", "tiny_threshold_pixels",
)
PAIR_COLUMNS = (
    "pair_key", "tweet_id", "image_id", "source_split",
    "humanitarian_source_split", "informative_source_split", "event_name",
    "text_is_null_or_empty_field", "text_is_whitespace_only",
    "text_char_count", "text_word_count", "image_path", "image_local_path",
    "image_quality_status", "image_decode_status", "image_width",
    "image_height", "has_humanitarian_label", "has_informative_label",
)
EVENT_COLUMNS = (
    "task", "source_split", "event_name", "pair_count", "split_denominator",
    "share_of_split",
)
CLASS_COLUMNS = (
    "task", "source_split", "event_name", "label_index", "label_name",
    "count", "denominator", "share_of_group",
)
ALIGNMENT_COLUMNS = ("check_name", "status", "numerator", "denominator", "details")


def _read_csv(path: Path, required: Sequence[str]) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise DatasetAuditError(f"Required 2C input is missing: {path}. Run scripts/build_master_table.py first.")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            missing = [name for name in required if name not in columns]
            if missing:
                raise DatasetAuditError(f"{path} is missing required columns: {missing}.")
            return [dict(row) for row in reader], columns
    except OSError as exc:
        raise DatasetAuditError(f"Could not read {path}: {exc}") from exc


def _is_missing(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _event(value: Any) -> str:
    return "__missing_event__" if _is_missing(value) else str(value)


def _number(value: Any) -> int | None:
    if _is_missing(value):
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _safe_relative(value: Any) -> str | None:
    if _is_missing(value):
        return None
    raw = str(value).strip().replace("\\", "/")
    posix, windows = PurePosixPath(raw), PureWindowsPath(raw)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        return None
    if not posix.parts or any(part in ("", ".", "..") for part in posix.parts):
        return None
    parts = list(posix.parts)
    if parts and parts[0] == "data_image":
        parts = parts[1:]
    return PurePosixPath(*parts).as_posix() if parts else None


def _image_audit(row: Mapping[str, Any], image_root: Path, tiny_threshold: int) -> dict[str, Any]:
    local = row.get("image_local_path")
    original = row.get("image_path")
    path_value = local if not _is_missing(local) else original
    relative = _safe_relative(path_value)
    result: dict[str, Any] = {
        "resolved_relative_path": relative or "",
        "file_exists": "false",
        "decode_status": "missing_path",
        "quality_status": "unavailable",
        "width": "",
        "height": "",
        "format": "",
        "min_dimension": "",
    }
    if relative is None:
        # A populated but unsafe path is different from a genuinely absent path.
        if not _is_missing(path_value):
            result["decode_status"] = "unsafe_path"
        return result

    root = image_root.expanduser().resolve()
    candidate = (root / Path(*PurePosixPath(relative).parts)).resolve()
    if candidate == root or root not in candidate.parents:
        result["decode_status"] = "unsafe_path"
        return result
    result["resolved_relative_path"] = PurePosixPath(relative).as_posix()
    if not candidate.is_file():
        result["decode_status"] = "missing_file"
        return result
    result["file_exists"] = "true"

    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise DatasetAuditError("Pillow is required for image decoding checks; install requirements-core.txt.") from exc

    try:
        with Image.open(candidate) as image:
            image.verify()
        with Image.open(candidate) as image:
            width, height = image.size
            image_format = image.format or ""
    except (OSError, ValueError, UnidentifiedImageError, SyntaxError):
        result["decode_status"] = "corrupt_or_unreadable"
        result["quality_status"] = "unreadable"
        return result
    except Exception:
        result["decode_status"] = "corrupt_or_unreadable"
        result["quality_status"] = "unreadable"
        return result

    min_dimension = min(width, height)
    result.update({
        "decode_status": "decoded",
        "quality_status": "tiny" if min_dimension < tiny_threshold else "usable_dimensions",
        "width": width,
        "height": height,
        "format": image_format,
        "min_dimension": min_dimension,
    })
    return result


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _write_json(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"min": "", "median": "", "mean": "", "max": ""}
    return {
        "min": min(values),
        "median": round(float(median(values)), 3),
        "mean": round(float(mean(values)), 3),
        "max": max(values),
    }


def _check(checks: list[dict[str, Any]], name: str, numerator: int, denominator: int, details: str) -> None:
    status = "pass" if numerator == denominator else "warning"
    if denominator == 0:
        status = "not_applicable"
    checks.append({
        "check_name": name,
        "status": status,
        "numerator": numerator,
        "denominator": denominator,
        "details": details,
    })


def run_core_audit(
    processed_dir: str | Path = "data/processed",
    image_root: str | Path = "data_image",
    output_dir: str | Path = "results/audit",
    tiny_threshold: int = 32,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Audit all 2C master pairs and task labels without dropping any row."""
    if tiny_threshold < 1:
        raise ValueError("tiny_threshold must be a positive number of pixels.")
    processed = Path(processed_dir)
    images = Path(image_root)
    output = Path(output_dir)
    targets = [output / name for name in AUDIT_OUTPUTS]
    if not overwrite:
        existing = [str(path) for path in targets if path.exists()]
        if existing:
            raise FileExistsError("Refusing to overwrite audit outputs: " + ", ".join(existing) + ". Pass overwrite=True or choose a new output directory.")

    master_path = processed / "master_pairs.csv"
    master_rows, master_columns = _read_csv(master_path, MASTER_REQUIRED)
    if not master_rows:
        raise DatasetAuditError("master_pairs.csv has no rows; there is no pair population to audit.")

    tasks: dict[str, list[dict[str, str]]] = {}
    task_paths: dict[str, Path] = {}
    for task in EXPECTED_LABEL_NAMES:
        label_path = processed / f"{task}_labels.csv"
        if label_path.is_file():
            rows, _ = _read_csv(label_path, LABEL_REQUIRED)
            tasks[task] = rows
            task_paths[task] = label_path
    if not tasks:
        raise DatasetAuditError("Neither humanitarian_labels.csv nor informative_labels.csv exists.")

    master_by_key: dict[str, dict[str, str]] = {}
    master_keys: set[str] = set()
    duplicate_master_keys = 0
    for row in master_rows:
        key = row.get("pair_key", "")
        if key in master_keys:
            duplicate_master_keys += 1
        master_keys.add(key)
        master_by_key.setdefault(key, row)

    quality_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    image_decode_counts: Counter[str] = Counter()
    image_dimension_counts: Counter[str] = Counter()
    text_groups: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"pairs": 0, "null": 0, "empty": 0, "chars": [], "words": []}
    )
    event_counts: Counter[tuple[str, str, str]] = Counter()
    split_counts: Counter[tuple[str, str]] = Counter()
    all_text_chars: list[int] = []
    all_text_words: list[int] = []

    for row in master_rows:
        legacy_split = row.get("source_split", "") or "__missing_split__"
        task_splits = {task: task_split_for_row(row, task) for task in tasks}
        event = _event(row.get("event_name"))
        key = row.get("pair_key", "")
        text_value = row.get("tweet_text")
        is_null = text_value is None or text_value == ""
        is_empty = not is_null and str(text_value).strip() == ""
        text_chars = len(str(text_value)) if not is_null else None
        text_words = len(str(text_value).split()) if not is_null else None
        image_info = _image_audit(row, images, tiny_threshold)
        image_decode_counts[str(image_info["decode_status"])] += 1
        if image_info["decode_status"] == "decoded":
            image_dimension_counts[str(image_info["quality_status"])] += 1

        quality_rows.append({
            "pair_key": key,
            "tweet_id": row.get("tweet_id", ""),
            "image_id": row.get("image_id", ""),
            "source_split": legacy_split,
            "humanitarian_source_split": task_splits.get("humanitarian") or "",
            "informative_source_split": task_splits.get("informative") or "",
            "event_name": event,
            "text_is_null_or_empty_field": str(is_null).lower(),
            "text_is_whitespace_only": str(is_empty).lower(),
            "text_char_count": "" if text_chars is None else text_chars,
            "text_word_count": "" if text_words is None else text_words,
            "image_path": row.get("image_path", ""),
            "image_local_path": row.get("image_local_path", ""),
            "image_quality_status": image_info["quality_status"],
            "image_decode_status": image_info["decode_status"],
            "image_width": image_info["width"],
            "image_height": image_info["height"],
            "has_humanitarian_label": row.get("has_humanitarian_label", ""),
            "has_informative_label": row.get("has_informative_label", ""),
        })
        image_rows.append({
            "pair_key": key,
            "source_split": legacy_split,
            "humanitarian_source_split": task_splits.get("humanitarian") or "",
            "informative_source_split": task_splits.get("informative") or "",
            "event_name": event,
            "image_path": row.get("image_path", ""),
            "image_local_path": row.get("image_local_path", ""),
            "acquisition_statuses": row.get("image_statuses", ""),
            **image_info,
            "tiny_threshold_pixels": tiny_threshold,
        })

        if is_null:
            all_text_chars_for_row = None
        elif is_empty:
            all_text_chars_for_row = None
        else:
            all_text_chars.append(text_chars)
            all_text_words.append(text_words)

        # Text and event distributions are reported independently for each task,
        # because the same pair can have different official splits across tasks.
        for task, split_value in task_splits.items():
            if not split_value:
                continue
            split = str(split_value)
            group = text_groups[(task, split, event)]
            group["pairs"] += 1
            split_counts[(task, split)] += 1
            event_counts[(task, split, event)] += 1
            if is_null:
                group["null"] += 1
            elif is_empty:
                group["empty"] += 1
            else:
                group["chars"].append(text_chars)
                group["words"].append(text_words)

    text_rows: list[dict[str, Any]] = []
    for (task, split, event), group in sorted(text_groups.items()):
        char_stats, word_stats = _stats(group["chars"]), _stats(group["words"])
        text_rows.append({
            "task": task,
            "source_split": split,
            "event_name": event,
            "pair_count": group["pairs"],
            "denominator": group["pairs"],
            "null_or_empty_text_field_count": group["null"],
            "whitespace_only_text_count": group["empty"],
            "nonempty_text_count": len(group["chars"]),
            "char_min": char_stats["min"],
            "char_median": char_stats["median"],
            "char_mean": char_stats["mean"],
            "char_max": char_stats["max"],
            "word_min": word_stats["min"],
            "word_median": word_stats["median"],
            "word_mean": word_stats["mean"],
            "word_max": word_stats["max"],
        })

    event_rows: list[dict[str, Any]] = []
    for (task, split, event), count in sorted(event_counts.items()):
        denominator = split_counts[(task, split)]
        event_rows.append({
            "task": task,
            "source_split": split,
            "event_name": event,
            "pair_count": count,
            "split_denominator": denominator,
            "share_of_split": round(count / denominator, 8) if denominator else "",
        })

    alignment: list[dict[str, Any]] = []
    _check(alignment, "master_pair_key_unique", len(master_keys), len(master_rows),
           f"{duplicate_master_keys} repeated master pair_key row(s).")
    task_summary: dict[str, Any] = {}
    class_rows: list[dict[str, Any]] = []
    class_group_counts: Counter[tuple[str, str, str, int, str]] = Counter()
    class_group_denominators: Counter[tuple[str, str, str]] = Counter()

    for task, labels in tasks.items():
        seen_label_keys: set[str] = set()
        duplicate_labels = 0
        matched = 0
        split_matches = 0
        label_mapping_matches = 0
        flag_matches = 0
        for label in labels:
            key = label.get("pair_key", "")
            master = master_by_key.get(key)
            if key in seen_label_keys:
                duplicate_labels += 1
            seen_label_keys.add(key)
            if master is None:
                continue
            matched += 1
            if label.get("source_split") == (task_split_for_row(master, task) or ""):
                split_matches += 1
            label_index = _number(label.get("label_index"))
            expected = EXPECTED_LABEL_NAMES[task]
            if label_index is not None and 0 <= label_index < len(expected) and label.get("label_name") == expected[label_index]:
                label_mapping_matches += 1
            event = _event(master.get("event_name"))
            split = label.get("source_split", "") or "__missing_split__"
            class_group_denominators[(task, split, event)] += 1
            display_index = label_index if label_index is not None else -1
            display_name = label.get("label_name") or "__missing_label__"
            class_group_counts[(task, split, event, display_index, display_name)] += 1

        flag_name = f"has_{task}_label"
        for key, master in master_by_key.items():
            actual = key in seen_label_keys
            expected_flag = str(master.get(flag_name, "")).lower() == "true"
            if actual == expected_flag:
                flag_matches += 1

        _check(alignment, f"{task}_label_keys_in_master", matched, len(labels),
               f"{len(labels) - matched} label row(s) reference no master pair.")
        _check(alignment, f"{task}_label_split_matches_master", split_matches, matched,
               f"{matched - split_matches} matched label row(s) disagree on official split.")
        _check(alignment, f"{task}_label_pair_key_unique", len(seen_label_keys), len(labels),
               f"{duplicate_labels} repeated label pair_key row(s).")
        _check(alignment, f"{task}_label_index_name_mapping", label_mapping_matches, matched,
               f"{matched - label_mapping_matches} matched label row(s) do not match the locked ClassLabel order.")
        _check(alignment, f"{task}_coverage_flag_matches_labels", flag_matches, len(master_by_key),
               "Compares every master-pair coverage flag with actual membership in the task label table.")
        task_summary[task] = {
            "label_rows_denominator": len(labels),
            "unique_label_pair_keys": len(seen_label_keys),
            "label_rows_matching_master_pair": matched,
            "label_pairs_missing_from_master": len(labels) - matched,
            "duplicate_label_rows_by_pair_key": duplicate_labels,
            "label_rows_with_matching_split": split_matches,
            "label_rows_with_expected_index_name": label_mapping_matches,
            "master_pairs_with_task_label": len(seen_label_keys.intersection(master_keys)),
            "master_pairs_without_task_label": len(master_keys - seen_label_keys),
        }

        # Include every expected class, including zero-count classes, for each
        # task/split/event group represented in the task's matched label rows.
        groups = sorted(key for key in class_group_denominators if key[0] == task)
        for _, split, event in groups:
            denominator = class_group_denominators[(task, split, event)]
            for index, label_name in enumerate(EXPECTED_LABEL_NAMES[task]):
                count = class_group_counts[(task, split, event, index, label_name)]
                class_rows.append({
                    "task": task,
                    "source_split": split,
                    "event_name": event,
                    "label_index": index,
                    "label_name": label_name,
                    "count": count,
                    "denominator": denominator,
                    "share_of_group": round(count / denominator, 8) if denominator else "",
                })
            # Keep unexpected/malformed labels visible instead of dropping them.
            unexpected = [
                (key[3], key[4], count)
                for key, count in class_group_counts.items()
                if key[:3] == (task, split, event)
                and (key[3] < 0 or key[3] >= len(EXPECTED_LABEL_NAMES[task])
                     or key[4] != EXPECTED_LABEL_NAMES[task][key[3]])
            ]
            for index, label_name, count in unexpected:
                class_rows.append({
                    "task": task, "source_split": split, "event_name": event,
                    "label_index": index, "label_name": label_name, "count": count,
                    "denominator": denominator,
                    "share_of_group": round(count / denominator, 8) if denominator else "",
                })

    pair_denominator = len(master_rows)
    null_text_count = sum(row["text_is_null_or_empty_field"] == "true" for row in quality_rows)
    empty_text_count = sum(row["text_is_whitespace_only"] == "true" for row in quality_rows)
    usable_text_count = pair_denominator - null_text_count - empty_text_count
    text_char_stats, text_word_stats = _stats(all_text_chars), _stats(all_text_words)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "audit_scope": "2D_core_quality_only",
        "dataset_id": "QCRI/CrisisMMD",
        "input_master_pairs": str(master_path),
        "input_master_pairs_sha256": _sha256(master_path),
        "input_label_files": {
            task: {"path": str(path), "sha256": _sha256(path), "rows": len(tasks[task])}
            for task, path in sorted(task_paths.items())
        },
        "pair_population_denominator": pair_denominator,
        "pair_quality_rows_written": len(quality_rows),
        "null_or_empty_text_field_pairs": null_text_count,
        "whitespace_only_text_pairs": empty_text_count,
        "nonempty_text_pairs": usable_text_count,
        "text_character_count_stats_nonempty_only": text_char_stats,
        "text_whitespace_word_count_stats_nonempty_only": text_word_stats,
        "image_decode_status_counts_over_all_master_pairs": dict(sorted(image_decode_counts.items())),
        "image_decode_status_denominator": pair_denominator,
        "decoded_image_dimension_quality_counts": dict(sorted(image_dimension_counts.items())),
        "decoded_image_dimension_quality_denominator": sum(image_dimension_counts.values()),
        "event_counts": {
            task: {
                split: dict(sorted(
                    (event, count) for (group_task, group_split, event), count in event_counts.items()
                    if group_task == task and group_split == split
                ))
                for (group_task, split) in sorted(split_counts) if group_task == task
            }
            for task in tasks
        },
        "event_count_denominators": {
            task: {
                split: count for (group_task, split), count in sorted(split_counts.items())
                if group_task == task
            }
            for task in tasks
        },
        "task_label_audits": task_summary,
        "alignment_checks": alignment,
        "temporal_distribution": {
            "status": "not_available_in_2C_master_schema",
            "available_date_or_timestamp_columns": [
                name for name in master_columns
                if any(token in name.lower() for token in ("date", "time", "timestamp", "created_at"))
            ],
            "reason": "The locked 2C master table stores event_name but no timestamp/date field. Tweet IDs are not treated as timestamps.",
        },
        "tiny_image_threshold_pixels": tiny_threshold,
        "rows_filtered": 0,
        "warning": "Counts describe the input files only. When inputs are synthetic fixtures, these counts are not CrisisMMD findings.",
        "output_files": {},
        "status": "complete",
    }

    output.mkdir(parents=True, exist_ok=True)
    output_rows = {
        "pair_quality.csv": (quality_rows, PAIR_COLUMNS),
        "text_quality.csv": (text_rows, TEXT_COLUMNS),
        "image_quality.csv": (image_rows, IMAGE_COLUMNS),
        "event_counts.csv": (event_rows, EVENT_COLUMNS),
        "class_counts.csv": (class_rows, CLASS_COLUMNS),
        "alignment_checks.csv": (alignment, ALIGNMENT_COLUMNS),
    }
    for filename, (rows, columns) in output_rows.items():
        _write_csv(output / filename, rows, columns)
    summary["output_files"] = {
        name: {"sha256": _sha256(output / name), "size_bytes": (output / name).stat().st_size}
        for name in output_rows
    }
    _write_json(summary, output / "dataset_audit.json")
    return summary
