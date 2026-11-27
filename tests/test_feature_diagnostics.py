from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.data import OFFICIAL_SPLITS
from crisismmd.feature_store import write_feature_split
from crisismmd.feature_diagnostics import (
    FeatureDiagnosticsError,
    cross_modal_similarity_agreement,
    diagnose_feature_matrix,
    run_feature_diagnostics,
)


def _clustered_rows(n_per_class=8, dimensions=6):
    rng = np.random.default_rng(17)
    first = rng.normal(0.0, 0.04, size=(n_per_class, dimensions))
    second = rng.normal(0.0, 0.04, size=(n_per_class, dimensions))
    first[:, 0] += 2.0
    second[:, 1] += 2.0
    values = np.vstack([first, second]).astype(np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / norms, np.array(["a"] * n_per_class + ["b"] * n_per_class)


def test_dense_diagnostics_cover_variance_duplicates_neighbours_and_centroids():
    matrix, labels = _clustered_rows()
    matrix[2] = matrix[1]
    before = matrix.copy()
    report = diagnose_feature_matrix(matrix, labels, run_tsne=False, max_projection_samples=20)

    assert report["row_count"] == len(labels)
    assert report["variance"]["dimension_count"] == matrix.shape[1]
    assert report["duplicates"]["nonzero_duplicate_rows_beyond_first"] >= 1
    assert report["nearest_neighbour_label_purity"]["status"] == "complete"
    assert report["nearest_neighbour_label_purity"]["same_class_nearest_neighbour_fraction"] > 0.8
    assert report["centroid_separation"]["status"] == "complete"
    assert report["projections"]["pca"]["status"] == "complete"
    np.testing.assert_array_equal(matrix, before)


def test_sparse_diagnostics_supports_tfidf_like_matrices_without_mutation():
    dense, labels = _clustered_rows(n_per_class=5, dimensions=8)
    dense[np.abs(dense) < 0.25] = 0
    matrix = sparse.csr_matrix(dense)
    before_data = matrix.data.copy()
    before_indices = matrix.indices.copy()
    before_indptr = matrix.indptr.copy()

    report = diagnose_feature_matrix(matrix, labels, run_tsne=False)

    assert report["variance"]["dimension_count"] == 8
    assert report["nearest_neighbour_label_purity"]["status"] == "complete"
    np.testing.assert_array_equal(matrix.data, before_data)
    np.testing.assert_array_equal(matrix.indices, before_indices)
    np.testing.assert_array_equal(matrix.indptr, before_indptr)


def test_tsne_projection_is_bounded_and_deterministic():
    matrix, labels = _clustered_rows(n_per_class=6)
    first = diagnose_feature_matrix(matrix, labels, max_projection_samples=10, seed=9, run_tsne=True)
    second = diagnose_feature_matrix(matrix, labels, max_projection_samples=10, seed=9, run_tsne=True)
    one, two = first["projections"]["tsne"], second["projections"]["tsne"]

    assert one["status"] == "complete"
    assert one["sample_size"] == 10
    np.testing.assert_allclose(one["coordinates"], two["coordinates"], atol=1e-6)


def test_too_small_or_single_class_inputs_skip_class_and_projection_metrics():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    report = diagnose_feature_matrix(matrix, ["only", "only"], run_tsne=True)

    assert report["nearest_neighbour_label_purity"]["status"] == "skipped"
    assert report["centroid_separation"]["status"] == "skipped"
    assert report["projections"]["pca"]["status"] == "skipped"
    assert report["projections"]["tsne"]["status"] == "skipped"


def test_diagnostics_reject_misaligned_labels_and_non_finite_matrices():
    with pytest.raises(FeatureDiagnosticsError, match="aligned"):
        diagnose_feature_matrix(np.ones((4, 3)), ["a", "b"])
    bad = np.ones((4, 3), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(FeatureDiagnosticsError, match="NaN or infinite"):
        diagnose_feature_matrix(bad, ["a", "a", "b", "b"])


def test_cross_modal_agreement_uses_only_aligned_nonzero_rows():
    matrix, labels = _clustered_rows(n_per_class=6)
    second = matrix.copy()
    second[0] = 0.0
    rows = cross_modal_similarity_agreement(
        {"text": matrix, "image": second},
        labels,
        max_samples=10,
        seed=3,
    )

    assert len(rows) == 1
    assert rows[0]["status"] == "complete"
    assert rows[0]["aligned_nonzero_rows"] == 10
    assert -1.0 <= rows[0]["pairwise_similarity_spearman"] <= 1.0


def _write_small_store(root: Path):
    processed = root / "processed"
    features = root / "features"
    processed.mkdir(parents=True)
    master_rows = []
    for i in range(12):
        master_rows.append({
            "pair_key": f"train-pair-{i}",
            "source_split": "train",
            "tweet_text": f"synthetic message {i}",
        })
    master = pd.DataFrame(master_rows)
    master.to_csv(processed / "master_pairs.csv", index=False)
    for task in ("humanitarian", "informative"):
        if task == "humanitarian":
            label_indices = [0] * 6 + [7] * 6
            label_names = ["affected_individuals"] * 6 + ["vehicle_damage"] * 6
        else:
            label_indices = [0] * 6 + [1] * 6
            label_names = ["informative"] * 6 + ["not_informative"] * 6
        pd.DataFrame([
            {
                "pair_key": f"train-pair-{i}",
                "source_split": "train",
                "label_index": label_indices[i],
                "label_name": label_names[i],
            }
            for i in range(12)
        ]).to_csv(processed / f"{task}_labels.csv", index=False)
    matrix, _ = _clustered_rows(n_per_class=6, dimensions=6)
    sparse_matrix = sparse.csr_matrix(matrix)
    for name, value in (
        ("text_mpnet", matrix),
        ("text_tfidf", sparse_matrix),
        ("image_clip", matrix),
        ("image_resnet50", matrix),
    ):
        folder = features / name / "train"
        metadata = (
            {"norm": "l2", "fit_split": "train"}
            if name == "text_tfidf"
            else {"l2_normalized": True}
        )
        if name in ("image_clip", "image_resnet50"):
            sidecar = folder / "image_status.jsonl"
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(
                "".join(
                    json.dumps({
                        "pair_key": pair_key,
                        "row_index": index,
                        "feature_status": "encoded",
                        "image_status": "decoded",
                    }, sort_keys=True) + "\n"
                    for index, pair_key in enumerate(master["pair_key"].tolist())
                ),
                encoding="utf-8",
            )
            metadata["image_status_sha256"] = hashlib.sha256(sidecar.read_bytes()).hexdigest()
        write_feature_split(
            folder,
            value,
            master["pair_key"].tolist(),
            feature_name=name,
            split="train",
            extractor_metadata=metadata,
        )
    return processed, features


def test_orchestrator_writes_read_only_diagnostics_and_projection_csv(tmp_path):
    processed, features = _write_small_store(tmp_path)
    before = {}
    for name in ("text_mpnet", "text_tfidf", "image_clip", "image_resnet50"):
        from crisismmd.feature_store import load_feature_split
        value, _, manifest = load_feature_split(features / name / "train")
        before[name] = manifest["matrix_sha256"]

    output = tmp_path / "diagnostics"
    report = run_feature_diagnostics(
        processed,
        features,
        output_dir=output,
        splits=("train",),
        max_projection_samples=10,
        max_agreement_samples=10,
        run_tsne=False,
        expected_dimensions={
            "text_mpnet": 6, "text_tfidf": 6,
            "image_clip": 6, "image_resnet50": 6,
        },
    )

    assert report["settings"]["source_features_modified"] is False
    assert (output / "feature_diagnostics.json").is_file()
    assert (output / "projection_coordinates.csv").is_file()
    saved = json.loads((output / "feature_diagnostics.json").read_text(encoding="utf-8"))
    assert saved["diagnostics"]["humanitarian"]["train"]["features"]["text_mpnet"]["nearest_neighbour_label_purity"]["status"] == "complete"
    for name, expected_hash in before.items():
        _, _, manifest = load_feature_split(features / name / "train")
        assert manifest["matrix_sha256"] == expected_hash
