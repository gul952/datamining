"""Non-destructive duplicate, split-leakage and label-consistency audit (2E)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence

from .data import EXPECTED_LABEL_NAMES, TASK_SPLIT_COLUMNS, task_split_for_row


class LeakageAuditError(RuntimeError):
    """Raised when 2E inputs cannot be audited safely."""


MASTER_REQUIRED = ("pair_key", "tweet_id", "image_path", "image_local_path", "tweet_text", "source_split")
LABEL_REQUIRED = ("pair_key", "source_split", "label_index", "label_name")
ISSUE_COLUMNS = ("issue_id", "issue_type", "severity", "entity_type", "entity_value",
                "pair_keys", "splits", "tasks", "details", "recommended_handling")
ENTITY_COLUMNS = ("entity_type", "entity_value", "pair_key", "tweet_id", "source_split",
                  "humanitarian_source_split", "informative_source_split",
                  "event_name", "image_md5", "image_phash")
LABEL_COLUMNS = ("task", "pair_key", "source_split", "label_index", "label_name",
                 "status", "expected_label_name", "details")
OUTPUTS = ("duplicate_entities.csv", "leakage_issues.csv", "label_consistency.csv", "leakage_audit.json")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION_RE = re.compile(r"(?<!\w)@\w+")
SPACE_RE = re.compile(r"\s+")


def _read(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise LeakageAuditError(f"Missing required input: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise LeakageAuditError(f"{path} missing required columns: {missing}")
        return [dict(r) for r in reader]


def normalise_text(value: Any) -> str:
    """Conservative duplicate key: NFKC, casefold, URLs/mentions removed, punctuation spaced."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return SPACE_RE.sub(" ", text).strip()


def _safe_image(value: Any, root: Path) -> Path | None:
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip().replace("\\", "/")
    posix, win = PurePosixPath(raw), PureWindowsPath(raw)
    if posix.is_absolute() or win.is_absolute() or win.drive or ".." in posix.parts:
        return None
    parts = list(posix.parts)
    if parts and parts[0] == "data_image":
        parts = parts[1:]
    if not parts:
        return None
    base = root.expanduser().resolve()
    path = (base / Path(*parts)).resolve()
    return path if base in path.parents and path.is_file() else None


def _image_hashes(row: Mapping[str, Any], root: Path) -> tuple[str, str]:
    path = _safe_image(row.get("image_local_path") or row.get("image_path"), root)
    if path is None:
        return "", ""
    try:
        raw = path.read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        from PIL import Image
        import imagehash
        with Image.open(path) as im:
            phash = str(imagehash.phash(im.convert("RGB")))
        return md5, phash
    except Exception:
        return "", ""


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def _cross_split_tasks(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    """Tasks for which two records occupy different official splits."""
    result = []
    for task in TASK_SPLIT_COLUMNS:
        left_split = task_split_for_row(left, task)
        right_split = task_split_for_row(right, task)
        if left_split and right_split and left_split != right_split:
            result.append(task)
    return result


def _split_assignments(row: Mapping[str, Any]) -> list[str]:
    return [
        f"{task}:{split}"
        for task in TASK_SPLIT_COLUMNS
        if (split := task_split_for_row(row, task))
    ]


def _phash_cross_split_pairs(records: list[dict[str, Any]], threshold: int) -> list[tuple[dict[str, Any], dict[str, Any], int]]:
    """Candidate generation by sixteen 4-bit bands; <=4 bit differences share a band."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    found: set[tuple[int, int]] = set()
    result = []
    for i, rec in enumerate(records):
        value = rec.get("image_phash", "")
        if not value:
            continue
        try: bits = int(value, 16)
        except ValueError: continue
        candidates: set[int] = set()
        for band in range(16):
            candidates.update(buckets[(band, (bits >> (band * 4)) & 0xF)])
        for j in candidates:
            other = records[j]
            if not _cross_split_tasks(rec, other):
                continue
            pair = (j, i)
            if pair in found: continue
            distance = (bits ^ int(other["image_phash"], 16)).bit_count()
            if distance <= threshold:
                found.add(pair)
                result.append((other, rec, distance))
        for band in range(16):
            buckets[(band, (bits >> (band * 4)) & 0xF)].append(i)
    return result


def run_leakage_audit(processed_dir: str | Path = "data/processed",
                      image_root: str | Path = "data_image",
                      output_dir: str | Path = "results/leakage_audit",
                      phash_threshold: int = 4,
                      short_word_threshold: int = 3,
                      overwrite: bool = False) -> dict[str, Any]:
    """Audit all master pairs and labels. Never removes or rewrites source rows."""
    if not 0 <= phash_threshold <= 4:
        raise ValueError("phash_threshold must be between 0 and 4 (inclusive).")
    if short_word_threshold < 1:
        raise ValueError("short_word_threshold must be positive.")
    processed, root, output = Path(processed_dir), Path(image_root), Path(output_dir)
    existing = [str(output / n) for n in OUTPUTS if (output / n).exists()]
    if existing and not overwrite:
        raise FileExistsError("Refusing to overwrite: " + ", ".join(existing))
    master_path = processed / "master_pairs.csv"
    master = _read(master_path, MASTER_REQUIRED)
    if not master:
        raise LeakageAuditError("master_pairs.csv contains no pairs.")

    records: list[dict[str, Any]] = []
    for row in master:
        text_norm = normalise_text(row.get("tweet_text"))
        md5, phash = _image_hashes(row, root)
        words = text_norm.split()
        records.append({
            **row, "source_split": row.get("source_split") or "__missing_split__",
            "normalised_text": text_norm,
            "text_sha256": hashlib.sha256(text_norm.encode("utf-8")).hexdigest() if text_norm else "",
            "normalised_word_count": len(words),
            "image_md5": md5, "image_phash": phash,
        })

    issues: list[dict[str, Any]] = []
    entities: list[dict[str, Any]] = []
    def add_issue(kind: str, severity: str, entity: str, value: str,
                  rows: Sequence[Mapping[str, Any]], details: str, handling: str) -> None:
        pair_keys = sorted({str(r.get("pair_key", "")) for r in rows})
        splits = sorted({assignment for row in rows for assignment in _split_assignments(row)})
        tasks = sorted({t for r in rows for t in r.get("_tasks", [])})
        issues.append({
            "issue_id": f"I{len(issues)+1:05d}", "issue_type": kind, "severity": severity,
            "entity_type": entity, "entity_value": value, "pair_keys": ";".join(pair_keys),
            "splits": ";".join(splits), "tasks": ";".join(tasks), "details": details,
            "recommended_handling": handling,
        })

    def grouped(field: str) -> dict[str, list[dict[str, Any]]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            value = str(r.get(field) or "")
            if value: groups[value].append(r)
        return groups

    for field, kind in (("tweet_id", "repeated_tweet_id"),
                        ("text_sha256", "normalised_text_duplicate"),
                        ("image_md5", "exact_image_duplicate")):
        for value, rows in sorted(grouped(field).items()):
            if len(rows) < 2: continue
            cross_tasks = sorted({
                task
                for index, left in enumerate(rows)
                for right in rows[index + 1:]
                for task in _cross_split_tasks(left, right)
            })
            cross = bool(cross_tasks)
            entities.extend({k: r.get(k, "") for k in ENTITY_COLUMNS} | {
                "entity_type": kind, "entity_value": value,
            } for r in rows)
            add_issue("split_leakage" if cross else kind,
                      "high" if cross else "review", kind, value, rows,
                      f"{len(rows)} master rows share this identity; cross-split tasks={cross_tasks or 'none'}.",
                      "Keep official task splits unchanged; inspect group and report dedup-sensitivity separately.")

    for left, right, distance in _phash_cross_split_pairs(records, phash_threshold):
        add_issue("perceptual_image_split_leakage", "high", "image_phash",
                  f"{left['image_phash']}~{right['image_phash']}", [left, right],
                  f"Perceptual hash Hamming distance={distance} (threshold={phash_threshold}); pairs may be visually near-identical.",
                  "Manually verify candidate images; do not auto-remove or merge.")

    # Short/non-English and retweet diagnostics are flags, not exclusion rules.
    for r in records:
        text = str(r.get("tweet_text") or "")
        norm = r["normalised_text"]
        if re.match(r"^\s*RT\s+@", text, flags=re.I):
            add_issue("retweet_marker", "info", "pair_key", str(r.get("pair_key", "")), [r],
                      "Text begins with an RT @ retweet marker.", "Retain; consider grouping retweets for sensitivity analysis.")
        if norm and r["normalised_word_count"] < short_word_threshold:
            add_issue("very_short_text", "info", "pair_key", str(r.get("pair_key", "")), [r],
                      f"Normalised text has {r['normalised_word_count']} words (<{short_word_threshold}).",
                      "Retain; interpret text-feature performance with this limitation.")
        letters = [c for c in norm if c.isalpha()]
        if letters:
            non_ascii = sum(ord(c) > 127 for c in letters) / len(letters)
            if non_ascii > 0.20:
                add_issue("possible_non_english_text", "info", "pair_key", str(r.get("pair_key", "")), [r],
                          f"{non_ascii:.3f} of alphabetic characters are non-ASCII; heuristic only, not language identification.",
                          "Retain; use a language-identification model or manual review before language-specific claims.")

    labels_by_task: dict[str, list[dict[str, str]]] = {}
    label_audits: list[dict[str, Any]] = []
    labels_index: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    master_by_key: dict[str, dict[str, Any]] = {}
    for r in records:
        master_by_key.setdefault(r["pair_key"], r)
    for task, expected_names in EXPECTED_LABEL_NAMES.items():
        path = processed / f"{task}_labels.csv"
        if not path.exists(): continue
        labels = _read(path, LABEL_REQUIRED)
        labels_by_task[task] = labels
        for label in labels:
            labels_index[task][label["pair_key"]].append(label)
            idx_text = label.get("label_index", "")
            try: idx = int(idx_text)
            except (ValueError, TypeError): idx = -1
            expected = expected_names[idx] if 0 <= idx < len(expected_names) else ""
            status = "pass" if expected and expected == label.get("label_name") else "invalid_or_mismatched_label"
            label_audits.append({
                "task": task, "pair_key": label["pair_key"], "source_split": label["source_split"],
                "label_index": idx_text, "label_name": label["label_name"], "status": status,
                "expected_label_name": expected,
                "details": "" if status == "pass" else "label_index is outside the locked class order or label_name does not match it.",
            })
            if status != "pass":
                add_issue("invalid_or_mismatched_label", "high", "pair_key", label["pair_key"],
                          [master_by_key.get(label["pair_key"], {"pair_key": label["pair_key"], "source_split": label["source_split"]})],
                          f"{task}: index={idx_text}, name={label['label_name']!r}, expected={expected!r}.",
                          "Correct from authoritative dataset ClassLabel metadata; never guess a remapping.")
            if label["pair_key"] not in master_by_key:
                add_issue("label_pair_missing_from_master", "high", "pair_key", label["pair_key"],
                          [label], f"{task} label references no master pair.",
                          "Rebuild or reconcile the 2C master and task-label exports.")
            if label["pair_key"] in master_by_key and label["source_split"] != (task_split_for_row(master_by_key[label["pair_key"]], task) or ""):
                add_issue("label_master_split_mismatch", "high", "pair_key", label["pair_key"],
                          [master_by_key[label["pair_key"]], label],
                          f"{task} label split={label['source_split']} but master {task} split={task_split_for_row(master_by_key[label['pair_key']], task)!r}.",
                          "Resolve from source annotations; do not alter official splits silently.")
            if len(labels_index[task][label["pair_key"]]) > 1:
                add_issue("duplicate_task_label_row", "high", "pair_key", label["pair_key"],
                          [master_by_key.get(label["pair_key"], {"pair_key": label["pair_key"], "source_split": label["source_split"]})],
                          f"Multiple {task} label rows reference the same pair_key.",
                          "Resolve duplicate/conflicting source rows before modelling.")

    # Cross-task overlap is expected; the two tasks have distinct target spaces.
    for task, by_key in labels_index.items():
        for key, rows in by_key.items():
            distinct = {(r["label_index"], r["label_name"]) for r in rows}
            if len(distinct) > 1:
                add_issue("conflicting_duplicate_labels", "high", "pair_key", key,
                          [master_by_key.get(key, {"pair_key": key, "source_split": rows[0]["source_split"]})],
                          f"{task} has conflicting labels: {sorted(distinct)}.",
                          "Return to source annotation and resolve; do not choose one arbitrarily.")

    # Duplicate pair keys and repeated tweet IDs are surfaced in master table too.
    master_key_counts: dict[str, int] = defaultdict(int)
    for r in records: master_key_counts[r["pair_key"]] += 1
    for key, count in sorted(master_key_counts.items()):
        if count > 1:
            add_issue("duplicate_master_pair_key", "high", "pair_key", key, master_by_key and [x for x in records if x["pair_key"] == key] or [],
                      f"master_pairs.csv contains {count} rows for this pair_key.",
                      "Rebuild 2C master tables after resolving source pair-key duplication.")

    # Attach task membership to duplicate entity output.
    for row in entities:
        row["_tasks"] = sorted(task for task, by_key in labels_index.items() if row["pair_key"] in by_key)
    # Update task metadata in issues from label tables.
    for issue in issues:
        if not issue["tasks"]:
            keys = set(issue["pair_keys"].split(";")) if issue["pair_keys"] else set()
            issue["tasks"] = ";".join(sorted(task for task, by_key in labels_index.items() if keys.intersection(by_key)))

    issue_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    for issue in issues:
        issue_counts[issue["issue_type"]] += 1
        severity_counts[issue["severity"]] += 1

    output.mkdir(parents=True, exist_ok=True)
    _atomic_csv(output / "duplicate_entities.csv", entities, ENTITY_COLUMNS)
    _atomic_csv(output / "leakage_issues.csv", issues, ISSUE_COLUMNS)
    _atomic_csv(output / "label_consistency.csv", label_audits, LABEL_COLUMNS)
    summary = {
        "schema_version": 1, "audit_scope": "2E_duplicate_leakage_label_consistency",
        "master_pair_rows_input": len(master), "master_pair_rows_audited": len(records),
        "rows_filtered": 0, "tweet_ids_audited": sum(bool(r.get("tweet_id")) for r in records),
        "normalised_nonempty_texts_audited": sum(bool(r["normalised_text"]) for r in records),
        "images_with_md5": sum(bool(r["image_md5"]) for r in records),
        "images_with_phash": sum(bool(r["image_phash"]) for r in records),
        "task_label_rows": {task: len(rows) for task, rows in labels_by_task.items()},
        "cross_task_pair_overlap_count": len(set(labels_index.get("humanitarian", {})) & set(labels_index.get("informative", {}))),
        "issue_counts": dict(sorted(issue_counts.items())),
        "severity_counts": dict(sorted(severity_counts.items())),
        "phash_hamming_threshold": phash_threshold,
        "short_text_word_threshold": short_word_threshold,
        "normalisation": "Unicode NFKC + casefold + URL/mention removal + punctuation-to-space + whitespace collapse",
        "language_detection": "heuristic non-ASCII alphabetic-character share > 0.20; not a language classifier",
        "source_master_sha256": hashlib.sha256(master_path.read_bytes()).hexdigest(),
        "status": "complete",
        "warning": "Synthetic fixture counts are not CrisisMMD findings; inspect real-data outputs before making leakage claims.",
        "output_files": {},
    }
    summary["output_files"] = {
        name: {"sha256": hashlib.sha256((output / name).read_bytes()).hexdigest(),
               "size_bytes": (output / name).stat().st_size}
        for name in OUTPUTS[:-1]
    }
    _atomic_json(output / "leakage_audit.json", summary)
    return summary
