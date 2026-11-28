"""Read-only numerical and representation diagnostics for saved feature matrices (5B)."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity

from crisismmd.data import OFFICIAL_SPLITS, pair_is_in_feature_split
from crisismmd.feature_store import load_feature_split
from crisismmd.validation import validate_feature_alignment

DEFAULT_DIAGNOSTIC_FEATURES = ("text_mpnet", "text_tfidf", "image_clip", "image_resnet50")
TASK_LABEL_FILES = {
    "humanitarian": "humanitarian_labels.csv",
    "informative": "informative_labels.csv",
}


class FeatureDiagnosticsError(ValueError):
    """Raised when feature diagnostics receive incompatible inputs."""


def _is_finite(matrix: Any) -> bool:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    return bool(np.isfinite(values).all())


def _row_norms(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).reshape(-1))
    return np.linalg.norm(np.asarray(matrix), axis=1)


def _variance_summary(matrix: Any) -> dict[str, Any]:
    n_rows, n_features = matrix.shape
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).reshape(-1).astype(np.float64)
        mean_square = np.asarray(matrix.multiply(matrix).mean(axis=0)).reshape(-1).astype(np.float64)
        variances = np.maximum(mean_square - mean * mean, 0.0)
    else:
        variances = np.var(np.asarray(matrix, dtype=np.float64), axis=0)
    if not np.isfinite(variances).all():
        raise FeatureDiagnosticsError("Per-dimension variance calculation produced non-finite values.")
    lowest = np.argsort(variances, kind="stable")[: min(20, len(variances))]
    return {
        "dimension_count": int(n_features),
        "min": float(variances.min()) if variances.size else None,
        "median": float(np.median(variances)) if variances.size else None,
        "mean": float(variances.mean()) if variances.size else None,
        "max": float(variances.max()) if variances.size else None,
        "zero_variance_dimensions": int(np.count_nonzero(variances <= 1e-12)),
        "near_zero_variance_dimensions": int(np.count_nonzero(variances <= 1e-8)),
        "lowest_variance_dimension_indices": [int(i) for i in lowest],
        "lowest_variance_values": [float(variances[i]) for i in lowest],
        "calculation_rows": int(n_rows),
    }


def _row_digest(matrix: Any, row_index: int, decimals: int) -> str:
    digest = hashlib.sha256()
    if sparse.issparse(matrix):
        row = matrix.getrow(row_index)
        values = np.round(row.data.astype(np.float64), decimals=decimals)
        digest.update(np.asarray(row.indices, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
        digest.update(np.asarray([matrix.shape[1]], dtype=np.int64).tobytes())
    else:
        values = np.round(np.asarray(matrix[row_index], dtype=np.float64), decimals=decimals)
        digest.update(values.tobytes())
    return digest.hexdigest()


def _duplicate_summary(matrix: Any, zero_mask: np.ndarray, decimals: int = 6) -> dict[str, Any]:
    buckets: dict[str, list[int]] = {}
    for row_index in range(matrix.shape[0]):
        buckets.setdefault(_row_digest(matrix, row_index, decimals), []).append(row_index)
    groups = [indices for indices in buckets.values() if len(indices) > 1]
    groups.sort(key=lambda indices: (-len(indices), indices[0]))
    zero_duplicates = sum(len(group) - 1 for group in groups if all(zero_mask[i] for i in group))
    nonzero_duplicates = sum(len(group) - 1 for group in groups if not any(zero_mask[i] for i in group))
    mixed_groups = sum(1 for group in groups if any(zero_mask[i] for i in group) and not all(zero_mask[i] for i in group))
    return {
        "rounding_decimals": int(decimals),
        "duplicate_groups": int(len(groups)),
        "duplicate_rows_beyond_first": int(sum(len(group) - 1 for group in groups)),
        "zero_vector_duplicate_rows_beyond_first": int(zero_duplicates),
        "nonzero_duplicate_rows_beyond_first": int(nonzero_duplicates),
        "mixed_zero_nonzero_groups": int(mixed_groups),
        "largest_groups": [
            {"row_indices": [int(i) for i in group[:25]], "group_size": int(len(group))}
            for group in groups[:10]
        ],
    }


def _nearest_neighbour_purity(
    matrix: Any,
    labels: np.ndarray | None,
    valid_indices: np.ndarray,
    *,
    max_query_samples: int,
    seed: int,
) -> dict[str, Any]:
    if labels is None:
        return {"status": "skipped", "reason": "labels_not_supplied"}
    valid_labels = labels[valid_indices]
    classes = np.unique(valid_labels)
    if len(valid_indices) < 3 or len(classes) < 2:
        return {
            "status": "skipped",
            "reason": "requires_at_least_three_nonzero_rows_and_two_classes",
            "eligible_rows": int(len(valid_indices)),
            "class_count": int(len(classes)),
        }
    rng = np.random.default_rng(seed)
    query_local = np.arange(len(valid_indices))
    if len(query_local) > max_query_samples:
        query_local = np.sort(rng.choice(query_local, size=max_query_samples, replace=False))
    valid_matrix = matrix[valid_indices]
    model = NearestNeighbors(n_neighbors=2, metric="cosine", algorithm="brute", n_jobs=1)
    model.fit(valid_matrix)
    neighbours = model.kneighbors(valid_matrix[query_local], return_distance=False)
    matches: list[bool] = []
    for query_local_index, nearest in zip(query_local, neighbours):
        candidates = [int(i) for i in nearest if int(i) != int(query_local_index)]
        if not candidates:
            continue
        matches.append(bool(valid_labels[candidates[0]] == valid_labels[query_local_index]))
    if not matches:
        return {"status": "skipped", "reason": "no_nonself_nearest_neighbours"}
    return {
        "status": "complete",
        "metric": "cosine",
        "eligible_rows": int(len(valid_indices)),
        "query_rows": int(len(matches)),
        "class_count": int(len(classes)),
        "same_class_nearest_neighbour_fraction": float(np.mean(matches)),
    }


def _centroid_separation(
    matrix: Any,
    labels: np.ndarray | None,
    valid_indices: np.ndarray,
) -> dict[str, Any]:
    if labels is None:
        return {"status": "skipped", "reason": "labels_not_supplied"}
    if len(valid_indices) < 3:
        return {"status": "skipped", "reason": "fewer_than_three_nonzero_rows"}
    y = labels[valid_indices]
    classes = np.unique(y)
    if len(classes) < 2:
        return {"status": "skipped", "reason": "fewer_than_two_classes"}
    centroids: list[np.ndarray] = []
    within_distances: list[float] = []
    class_sizes: dict[str, int] = {}
    for class_value in classes:
        local_positions = np.flatnonzero(y == class_value)
        class_sizes[str(class_value)] = int(len(local_positions))
        class_matrix = matrix[valid_indices[local_positions]]
        centroid = np.asarray(class_matrix.mean(axis=0)).reshape(-1).astype(np.float64)
        centroid_norm = float(np.linalg.norm(centroid))
        if not math.isfinite(centroid_norm) or centroid_norm <= 1e-12:
            continue
        centroids.append(centroid / centroid_norm)
        if len(local_positions) >= 2:
            if sparse.issparse(class_matrix):
                dots = np.asarray(class_matrix.dot(centroid)).reshape(-1)
            else:
                dots = np.asarray(class_matrix).dot(centroid)
            norms = _row_norms(class_matrix)
            similarities = np.divide(dots, norms * centroid_norm, out=np.zeros_like(dots, dtype=float), where=norms > 1e-12)
            within_distances.extend((1.0 - np.clip(similarities, -1.0, 1.0)).tolist())
    if len(centroids) < 2:
        return {"status": "skipped", "reason": "fewer_than_two_nonzero_class_centroids"}
    centroid_matrix = np.vstack(centroids)
    similarity = np.clip(centroid_matrix @ centroid_matrix.T, -1.0, 1.0)
    upper = similarity[np.triu_indices_from(similarity, k=1)]
    interclass_distance = float(np.mean(1.0 - upper)) if upper.size else None
    intraclass_distance = float(np.mean(within_distances)) if within_distances else None
    ratio = (
        float(interclass_distance / max(intraclass_distance, 1e-12))
        if interclass_distance is not None and intraclass_distance is not None
        else None
    )
    return {
        "status": "complete",
        "metric": "cosine_distance",
        "class_count": int(len(centroids)),
        "class_sizes": class_sizes,
        "mean_interclass_centroid_distance": interclass_distance,
        "mean_intraclass_to_centroid_distance": intraclass_distance,
        "inter_to_intra_distance_ratio": ratio,
    }


def _projection(
    matrix: Any,
    labels: np.ndarray | None,
    *,
    method: str,
    max_samples: int,
    seed: int,
) -> dict[str, Any]:
    n_rows, n_features = matrix.shape
    if n_rows < 3 or n_features < 2:
        return {"status": "skipped", "reason": "requires_at_least_three_rows_and_two_dimensions", "method": method}
    rng = np.random.default_rng(seed)
    selected = np.arange(n_rows)
    if len(selected) > max_samples:
        selected = np.sort(rng.choice(selected, size=max_samples, replace=False))
    sample = matrix[selected]
    sample_labels = labels[selected] if labels is not None else None
    if method == "pca":
        if sparse.issparse(sample):
            coordinates = TruncatedSVD(n_components=2, random_state=seed).fit_transform(sample)
            algorithm = "TruncatedSVD (sparse-compatible PCA-style projection)"
        else:
            coordinates = PCA(n_components=2, random_state=seed).fit_transform(np.asarray(sample))
            algorithm = "PCA"
    elif method == "tsne":
        reduced_dims = min(50, n_features, len(selected) - 1)
        if sparse.issparse(sample):
            if sample.shape[1] > reduced_dims:
                reduced = TruncatedSVD(n_components=reduced_dims, random_state=seed).fit_transform(sample)
            else:
                reduced = sample.toarray()
        else:
            values = np.asarray(sample, dtype=np.float32)
            if values.shape[1] > reduced_dims:
                reduced = PCA(n_components=reduced_dims, random_state=seed).fit_transform(values)
            else:
                reduced = values
        perplexity = min(30.0, max(1.0, (len(selected) - 1) / 3.0))
        coordinates = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=seed,
            method="barnes_hut",
        ).fit_transform(reduced)
        algorithm = "PCA/TruncatedSVD pre-reduction + t-SNE"
    else:
        raise FeatureDiagnosticsError(f"Unsupported projection method: {method}")
    return {
        "status": "complete",
        "method": method,
        "algorithm": algorithm,
        "sample_size": int(len(selected)),
        "source_row_indices": [int(i) for i in selected],
        "labels": [str(x) for x in sample_labels] if sample_labels is not None else None,
        "coordinates": np.asarray(coordinates, dtype=np.float64).tolist(),
    }


def diagnose_feature_matrix(
    matrix: Any,
    labels: Sequence[Any] | None = None,
    *,
    max_neighbour_queries: int = 2000,
    max_projection_samples: int = 400,
    seed: int = 42,
    run_tsne: bool = True,
) -> dict[str, Any]:
    """Summarise one matrix without mutating it; optional labels enable class diagnostics."""
    if not hasattr(matrix, "shape") or len(matrix.shape) != 2:
        raise FeatureDiagnosticsError("Feature matrix must be a two-dimensional array.")
    if matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise FeatureDiagnosticsError("Feature matrix must have at least one row and one column.")
    if max_neighbour_queries < 1 or max_projection_samples < 1:
        raise FeatureDiagnosticsError("Sample limits must be positive integers.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise FeatureDiagnosticsError("seed must be an integer.")
    working = matrix.tocsr(copy=True) if sparse.issparse(matrix) else np.asarray(matrix)
    if sparse.issparse(working):
        working.sum_duplicates()
        working.sort_indices()
    if not _is_finite(working):
        raise FeatureDiagnosticsError("Feature matrix contains NaN or infinite values.")
    y: np.ndarray | None = None
    if labels is not None:
        y = np.asarray([str(value) for value in labels], dtype=str)
        if y.ndim != 1 or len(y) != working.shape[0]:
            raise FeatureDiagnosticsError("labels must be a one-dimensional sequence aligned to matrix rows.")
    norms = _row_norms(working)
    zero_mask = norms <= 1e-8
    valid_indices = np.flatnonzero(~zero_mask)
    projections = {
        "pca": _projection(working, y, method="pca", max_samples=max_projection_samples, seed=seed),
    }
    if run_tsne:
        projections["tsne"] = _projection(
            working, y, method="tsne", max_samples=max_projection_samples, seed=seed
        )
    return {
        "row_count": int(working.shape[0]),
        "dimension_count": int(working.shape[1]),
        "zero_vector_rows": int(zero_mask.sum()),
        "nonzero_vector_rows": int((~zero_mask).sum()),
        "zero_vector_fraction": float(zero_mask.mean()),
        "variance": _variance_summary(working),
        "duplicates": _duplicate_summary(working, zero_mask),
        "nearest_neighbour_label_purity": _nearest_neighbour_purity(
            working, y, valid_indices, max_query_samples=max_neighbour_queries, seed=seed
        ),
        "centroid_separation": _centroid_separation(working, y, valid_indices),
        "projections": projections,
    }


def cross_modal_similarity_agreement(
    matrices: Mapping[str, Any],
    labels: Sequence[Any],
    *,
    max_samples: int = 250,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare pairwise cosine-similarity geometry for aligned, labelled, nonzero rows."""
    if max_samples < 4:
        raise FeatureDiagnosticsError("max_samples must be at least 4.")
    if not matrices:
        return []
    label_array = np.asarray([str(value) for value in labels], dtype=str)
    if any(matrix.shape[0] != len(label_array) for matrix in matrices.values()):
        raise FeatureDiagnosticsError("All modality matrices and labels must share the same row order.")
    norms = {name: _row_norms(matrix) for name, matrix in matrices.items()}
    results: list[dict[str, Any]] = []
    for first_name, second_name in itertools.combinations(sorted(matrices), 2):
        eligible = np.flatnonzero((norms[first_name] > 1e-8) & (norms[second_name] > 1e-8))
        if len(eligible) > max_samples:
            rng = np.random.default_rng(seed)
            eligible = np.sort(rng.choice(eligible, size=max_samples, replace=False))
        record: dict[str, Any] = {
            "feature_a": first_name,
            "feature_b": second_name,
            "aligned_nonzero_rows": int(len(eligible)),
        }
        if len(eligible) < 5:
            record.update({"status": "skipped", "reason": "fewer_than_five_shared_nonzero_labelled_rows"})
            results.append(record)
            continue
        first_similarity = cosine_similarity(matrices[first_name][eligible])
        second_similarity = cosine_similarity(matrices[second_name][eligible])
        upper = np.triu_indices(len(eligible), k=1)
        left, right = first_similarity[upper], second_similarity[upper]
        if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
            record.update({"status": "skipped", "reason": "constant_pairwise_similarity"})
        else:
            correlation = spearmanr(left, right)
            value = float(correlation.statistic)
            record.update({
                "status": "complete" if math.isfinite(value) else "skipped",
                "pairwise_similarity_spearman": value if math.isfinite(value) else None,
                "pair_count": int(len(left)),
                "method": "Spearman correlation of upper-triangle pairwise cosine similarities",
            })
            if not math.isfinite(value):
                record["reason"] = "non_finite_rank_correlation"
        results.append(record)
    return results


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_projection_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "task", "split", "feature", "method", "sample_index", "source_row_index",
        "label", "component_1", "component_2",
    )
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def run_feature_diagnostics(
    processed_dir: str | Path,
    features_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    feature_names: Sequence[str] = DEFAULT_DIAGNOSTIC_FEATURES,
    tasks: Sequence[str] = ("humanitarian", "informative"),
    splits: Sequence[str] = OFFICIAL_SPLITS,
    expected_dimensions: Mapping[str, int] | None = None,
    max_neighbour_queries: int = 2000,
    max_projection_samples: int = 400,
    max_agreement_samples: int = 250,
    seed: int = 42,
    run_tsne: bool = True,
) -> dict[str, Any]:
    """Run read-only labelled diagnostics over each selected task/split/feature."""
    feature_names = tuple(feature_names)
    tasks = tuple(tasks)
    splits = tuple(splits)
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise FeatureDiagnosticsError("feature_names must be non-empty and unique.")
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(TASK_LABEL_FILES):
        raise FeatureDiagnosticsError(f"tasks must be a non-empty subset of {tuple(TASK_LABEL_FILES)}.")
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(OFFICIAL_SPLITS):
        raise FeatureDiagnosticsError(f"splits must be a non-empty subset of {OFFICIAL_SPLITS}.")
    processed_root, feature_root = Path(processed_dir), Path(features_dir)
    # Structural integrity is a hard prerequisite, not silently repaired here.
    validate_feature_alignment(
        processed_root,
        feature_root,
        expected_features=feature_names,
        expected_splits=splits,
        expected_dimensions=expected_dimensions,
        fail_on_error=True,
    )
    master = pd.read_csv(processed_root / "master_pairs.csv", dtype={"pair_key": str, "source_split": str})
    label_frames = {
        task: pd.read_csv(
            processed_root / TASK_LABEL_FILES[task],
            dtype={"pair_key": str, "source_split": str, "label_name": str},
        )
        for task in tasks
    }
    results: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete",
        "seed": int(seed),
        "feature_names": list(feature_names),
        "tasks": list(tasks),
        "splits": list(splits),
        "settings": {
            "max_neighbour_queries": int(max_neighbour_queries),
            "max_projection_samples": int(max_projection_samples),
            "max_agreement_samples": int(max_agreement_samples),
            "tsne_enabled": bool(run_tsne),
            "source_features_modified": False,
        },
        "diagnostics": {},
    }
    projection_rows: list[dict[str, Any]] = []
    for split in splits:
        feature_mask = [pair_is_in_feature_split(row, split) for row in master.to_dict("records")]
        split_master = master.loc[feature_mask].reset_index(drop=True)
        pair_ids = split_master["pair_key"].astype(str).tolist()
        pair_to_row = {pair_id: row for row, pair_id in enumerate(pair_ids)}
        matrices: dict[str, Any] = {}
        for feature_name in feature_names:
            matrix, saved_ids, _manifest = load_feature_split(feature_root / feature_name / split)
            if saved_ids != pair_ids or matrix.shape[0] != len(pair_ids):
                raise FeatureDiagnosticsError(
                    f"{feature_name}/{split} is not pair-key aligned to the master table."
                )
            matrices[feature_name] = matrix
        for task in tasks:
            label_frame = label_frames[task]
            task_rows = label_frame.loc[label_frame["source_split"] == split]
            missing_ids = sorted(set(task_rows["pair_key"].astype(str)) - set(pair_to_row))
            if missing_ids:
                raise FeatureDiagnosticsError(f"{task}/{split} label rows are not in the master table: {missing_ids[:5]}")
            row_indices = np.asarray([pair_to_row[key] for key in task_rows["pair_key"].astype(str)], dtype=int)
            labels = task_rows["label_name"].astype(str).to_numpy()
            task_feature_matrices: dict[str, Any] = {}
            feature_results: dict[str, Any] = {}
            for feature_name, matrix in matrices.items():
                labelled_matrix = matrix[row_indices]
                task_feature_matrices[feature_name] = labelled_matrix
                diagnostic = diagnose_feature_matrix(
                    labelled_matrix,
                    labels,
                    max_neighbour_queries=max_neighbour_queries,
                    max_projection_samples=max_projection_samples,
                    seed=seed,
                    run_tsne=run_tsne,
                )
                for method, projection in diagnostic["projections"].items():
                    if projection["status"] != "complete":
                        continue
                    point_labels = projection["labels"] or [None] * projection["sample_size"]
                    for sample_index, (source_index, label, coordinate) in enumerate(zip(
                        projection["source_row_indices"], point_labels, projection["coordinates"]
                    )):
                        projection_rows.append({
                            "task": task, "split": split, "feature": feature_name,
                            "method": method, "sample_index": sample_index,
                            "source_row_index": source_index, "label": label,
                            "component_1": float(coordinate[0]), "component_2": float(coordinate[1]),
                        })
                diagnostic["projections"] = {
                    method: {
                        "status": value["status"],
                        "algorithm": value.get("algorithm"),
                        "sample_size": value.get("sample_size", 0),
                    }
                    for method, value in diagnostic["projections"].items()
                }
                feature_results[feature_name] = diagnostic
            agreement = cross_modal_similarity_agreement(
                task_feature_matrices, labels, max_samples=max_agreement_samples, seed=seed
            )
            results["diagnostics"].setdefault(task, {})[split] = {
                "labelled_rows": int(len(labels)),
                "class_count": int(len(np.unique(labels))),
                "features": feature_results,
                "cross_modal_similarity_agreement": agreement,
            }
    if output_dir is not None:
        destination = Path(output_dir)
        results["projection_coordinates_csv"] = str(destination / "projection_coordinates.csv")
        results["json_report"] = str(destination / "feature_diagnostics.json")
        _write_json(destination / "feature_diagnostics.json", results)
        _write_projection_csv(destination / "projection_coordinates.csv", projection_rows)
    return results
