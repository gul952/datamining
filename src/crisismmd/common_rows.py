"""D05 common-row selection: drop every pair whose image is missing/unreadable from ALL configurations.

Image extractors keep row positions (invalid images become zero vectors with a status record in
``image_status.jsonl``). This module turns those records into one auditable exclusion list so text-only,
image-only and later fused experiments are all trained and scored on identical pairs (D05, D40).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from crisismmd.data import OFFICIAL_SPLITS

IMAGE_FEATURES = ("image_clip", "image_resnet50")
COMMON_ROWS_FILENAME = "common_rows.json"
DEFAULT_MAX_EXCLUDED_FRACTION = 0.10   # same 90% decode floor as the Colab image preflight (D39)


class CommonRowsError(ValueError):
    """Raised when sidecars are missing/inconsistent or too many pairs would be dropped."""


def _sha256_keys(keys: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(keys)) + "\n").encode("utf-8")).hexdigest()


def _read_sidecar(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise CommonRowsError(f"Missing image status sidecar: {path}")
    rows: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = record.get("pair_key")
        if not isinstance(key, str) or not key:
            raise CommonRowsError(f"{path}:{number} has no pair_key.")
        if key in rows:
            raise CommonRowsError(f"{path}:{number} repeats pair_key {key!r}.")
        rows[key] = record
    return rows


def _is_valid(record: Mapping[str, Any]) -> bool:
    return record.get("image_status") == "decoded" and record.get("feature_status") == "encoded"


def compute_common_rows(
    features_dir: str | Path,
    *,
    image_features: Iterable[str] = IMAGE_FEATURES,
    splits: Iterable[str] = OFFICIAL_SPLITS,
    max_excluded_fraction: float = DEFAULT_MAX_EXCLUDED_FRACTION,
) -> dict[str, Any]:
    """Union of invalid-image pairs over all image extractors, per split. Never drops rows silently:
    the result lists every excluded ``pair_key`` with its reason and counts."""
    root = Path(features_dir)
    present = [name for name in image_features if (root / name).is_dir()]
    if not present:
        raise CommonRowsError(f"No image feature folders ({list(image_features)}) under {root}; cannot apply D05.")
    per_split: dict[str, Any] = {}
    for split in splits:
        sidecars = {name: _read_sidecar(root / name / split / "image_status.jsonl") for name in present}
        key_sets = {name: set(rows) for name, rows in sidecars.items()}
        reference = key_sets[present[0]]
        for name in present[1:]:
            if key_sets[name] != reference:
                raise CommonRowsError(f"{split}: {name} and {present[0]} sidecars cover different pair_keys.")
        reasons: dict[str, str] = {}
        for name, rows in sidecars.items():
            for key, record in rows.items():
                if not _is_valid(record) and key not in reasons:
                    reasons[key] = str(record.get("image_status") or record.get("feature_status") or "invalid")
        excluded = sorted(reasons)
        total = len(reference)
        if total == 0:
            raise CommonRowsError(f"{split}: image sidecar is empty.")
        if len(excluded) / total > max_excluded_fraction:
            raise CommonRowsError(
                f"{split}: {len(excluded)}/{total} pairs have invalid images (> {max_excluded_fraction:.0%}); "
                "check image download/paths before applying D05.")
        counts: dict[str, int] = {}
        for reason in reasons.values():
            counts[reason] = counts.get(reason, 0) + 1
        per_split[split] = {
            "n_pairs": total,
            "n_excluded": len(excluded),
            "reason_counts": dict(sorted(counts.items())),
            "excluded_pair_keys": excluded,
            "excluded_sha256": _sha256_keys(excluded),
        }
    return {
        "schema_version": 1,
        "policy": "D05: pair dropped from every configuration if any image extractor marks its image invalid",
        "image_features_checked": present,
        "splits": per_split,
    }


def write_common_rows(path: str | Path, features_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
    payload = compute_common_rows(features_dir, **kwargs)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return payload


def load_common_rows(path: str | Path) -> dict[str, set[str]]:
    """Load excluded pair keys per split, verifying the stored hash and counts."""
    source = Path(path)
    if not source.is_file():
        raise CommonRowsError(f"Common-row file not found: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for split, info in payload.get("splits", {}).items():
        keys = list(info["excluded_pair_keys"])
        if len(keys) != info["n_excluded"] or _sha256_keys(keys) != info["excluded_sha256"]:
            raise CommonRowsError(f"{source}: {split} exclusion list fails its count/hash check (file edited?).")
        out[split] = set(keys)
    if not out:
        raise CommonRowsError(f"{source} contains no splits.")
    return out


def resolve_excluded_pairs(features_dir: str | Path, common_rows_path: str | Path | None = None) -> set[str] | None:
    """Explicit path must exist. Otherwise ``<features_dir>/common_rows.json`` is applied if present."""
    if common_rows_path is not None:
        loaded = load_common_rows(common_rows_path)
    else:
        default = Path(features_dir) / COMMON_ROWS_FILENAME
        if not default.is_file():
            return None
        loaded = load_common_rows(default)
    return set().union(*loaded.values())
