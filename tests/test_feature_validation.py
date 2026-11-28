from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.data import EXPECTED_LABEL_NAMES, OFFICIAL_SPLITS
from crisismmd.feature_store import write_feature_split
from crisismmd.validation import (
    FeatureValidationError,
    validate_feature_alignment,
)


EXPECTED = {
    "text_mpnet": 3,
    "text_tfidf": 5,
    "image_clip": 2,
    "image_resnet50": 4,
}
FEATURES = tuple(EXPECTED)


def _unit_rows(count: int, dim: int) -> np.ndarray:
    values = np.arange(1, count * dim + 1, dtype=np.float32).reshape(count, dim)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / norms


def _build_fixture(root: Path) -> tuple[Path, Path]:
    processed = root / "processed"
    features = root / "features"
    processed.mkdir(parents=True, exist_ok=True)

    master_rows = []
    for split in OFFICIAL_SPLITS:
        for index in range(3):
            master_rows.append({
                "pair_key": f"{split}-pair-{index}",
                "source_split": split,
                "tweet_text": "" if index == 1 else f"rescue flood {split} {index}",
            })
    master = pd.DataFrame(master_rows)
    master.to_csv(processed / "master_pairs.csv", index=False)

    for task in ("humanitarian", "informative"):
        label_rows = []
        label_names = EXPECTED_LABEL_NAMES[task]
        for split in OFFICIAL_SPLITS:
            label_rows.append({
                "pair_key": f"{split}-pair-0",
                "source_split": split,
                "label_index": 0,
                "label_name": label_names[0],
            })
            label_rows.append({
                "pair_key": f"{split}-pair-2",
                "source_split": split,
                "label_index": min(1, len(label_names) - 1),
                "label_name": label_names[min(1, len(label_names) - 1)],
            })
        pd.DataFrame(label_rows).to_csv(
            processed / f"{task}_labels.csv", index=False
        )

    for split in OFFICIAL_SPLITS:
        frame = master[master["source_split"] == split]
        pair_ids = frame["pair_key"].tolist()

        mpnet = _unit_rows(3, EXPECTED["text_mpnet"])
        mpnet[1] = 0.0  # empty source text preserves the row as a zero vector
        write_feature_split(
            features / "text_mpnet" / split,
            mpnet,
            pair_ids,
            feature_name="text_mpnet",
            split=split,
            extractor_metadata={"l2_normalized": True, "model_name": "synthetic"},
        )

        tfidf_dense = np.zeros((3, EXPECTED["text_tfidf"]), dtype=np.float32)
        tfidf_dense[0, :2] = [0.6, 0.8]
        tfidf_dense[2, 2:4] = [0.6, 0.8]
        tfidf = sparse.csr_matrix(tfidf_dense)
        write_feature_split(
            features / "text_tfidf" / split,
            tfidf,
            pair_ids,
            feature_name="text_tfidf",
            split=split,
            extractor_metadata={"norm": "l2", "fit_split": "train"},
        )

        for name, dim in (("image_clip", EXPECTED["image_clip"]), ("image_resnet50", EXPECTED["image_resnet50"])):
            image_matrix = _unit_rows(3, dim)
            image_matrix[1] = 0.0
            folder = features / name / split
            folder.mkdir(parents=True, exist_ok=True)
            rows = [
                {"pair_key": pair_ids[0], "row_index": 0, "feature_status": "encoded", "image_status": "decoded"},
                {"pair_key": pair_ids[1], "row_index": 1, "feature_status": "not_encoded", "image_status": "missing_image"},
                {"pair_key": pair_ids[2], "row_index": 2, "feature_status": "encoded", "image_status": "decoded"},
            ]
            sidecar = folder / "image_status.jsonl"
            sidecar.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                encoding="utf-8",
            )
            sidecar_hash = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            write_feature_split(
                folder,
                image_matrix,
                pair_ids,
                feature_name=name,
                split=split,
                extractor_metadata={
                    "l2_normalized": True,
                    "image_status_sha256": sidecar_hash,
                    "model_name": "synthetic",
                },
            )

    return processed, features


def _validate(processed, features, **kwargs):
    return validate_feature_alignment(
        processed,
        features,
        expected_dimensions=EXPECTED,
        **kwargs,
    )


def test_valid_feature_store_labels_and_pair_alignment_pass(tmp_path):
    processed, features = _build_fixture(tmp_path)
    output = tmp_path / "report"
    report = _validate(processed, features, output_dir=output)

    assert report["status"] == "complete"
    assert report["issue_count"] == 0
    assert report["rows_filtered"] == 0
    assert report["master_pair_rows"] == 9
    assert report["master_pair_rows_by_split"] == {"train": 3, "dev": 3, "test": 3}
    assert len(report["label_validation"]) == 6
    assert all(item["label_rows"] == 2 for item in report["label_validation"])
    assert all(
        split["features"]["text_mpnet"]["zero_rows"] == 1
        for split in report["feature_reports"]
    )
    assert (output / "feature_alignment_report.json").is_file()
    assert (output / "feature_alignment_by_split.csv").is_file()
    assert (output / "label_validation.csv").is_file()


def test_task_specific_split_union_allows_pair_in_multiple_feature_stores(tmp_path):
    from scipy import sparse as sparse_module
    from crisismmd.feature_store import load_feature_split

    processed, features = _build_fixture(tmp_path)
    master_path = processed / "master_pairs.csv"
    master = pd.read_csv(master_path, dtype={"pair_key": str, "source_split": str})
    master["humanitarian_source_split"] = master["source_split"]
    master["informative_source_split"] = master["source_split"]
    shared = "train-pair-0"
    master.loc[master["pair_key"] == shared, "informative_source_split"] = "dev"
    master.loc[
        master["humanitarian_source_split"] != master["informative_source_split"],
        "source_split",
    ] = ""
    master.to_csv(master_path, index=False)

    labels_path = processed / "informative_labels.csv"
    labels = pd.read_csv(labels_path, dtype={"pair_key": str, "source_split": str})
    labels.loc[labels["pair_key"] == shared, "source_split"] = "dev"
    labels.to_csv(labels_path, index=False)

    # The dev feature split is the union of humanitarian-dev and informative-dev
    # pairs, in master order. The shared pair therefore leads the dev feature index
    # even though its humanitarian split remains train.
    for feature in FEATURES:
        train_matrix, train_ids, train_manifest = load_feature_split(features / feature / "train")
        dev_matrix, dev_ids, dev_manifest = load_feature_split(features / feature / "dev")
        assert train_ids[0] == shared
        expected_dev_ids = [shared, *dev_ids]
        if sparse.issparse(dev_matrix):
            combined = sparse_module.vstack([train_matrix[:1], dev_matrix], format="csr")
        else:
            combined = np.vstack([train_matrix[:1], dev_matrix])
        folder = features / feature / "dev"
        metadata = dict(dev_manifest["extractor_metadata"])
        sidecar_combined_rows = None
        if feature in ("image_clip", "image_resnet50"):
            train_sidecar = features / feature / "train" / "image_status.jsonl"
            dev_sidecar = features / feature / "dev" / "image_status.jsonl"
            train_rows = [json.loads(line) for line in train_sidecar.read_text().splitlines() if line.strip()]
            dev_rows = [json.loads(line) for line in dev_sidecar.read_text().splitlines() if line.strip()]
            sidecar_combined_rows = [train_rows[0], *dev_rows]
        shutil.rmtree(folder)
        if sidecar_combined_rows is not None:
            dev_sidecar.parent.mkdir(parents=True, exist_ok=True)
            dev_sidecar.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\\n" for row in sidecar_combined_rows),
                encoding="utf-8",
            )
            metadata["image_status_sha256"] = hashlib.sha256(dev_sidecar.read_bytes()).hexdigest()
        write_feature_split(
            folder, combined, expected_dev_ids, feature_name=feature, split="dev",
            extractor_metadata=metadata,
        )

    report = _validate(processed, features)
    assert report["status"] == "complete"
    assert report["master_pair_rows"] == 9
    assert report["master_pair_rows_by_split"] == {"train": 3, "dev": 4, "test": 3}
    informative = {item["split"]: item for item in report["label_validation"] if item["task"] == "informative"}
    assert informative["train"]["master_pair_rows"] == 2
    assert informative["dev"]["master_pair_rows"] == 4
    assert informative["dev"]["label_rows"] == 3


def test_pair_key_order_mismatch_is_reported_and_raises(tmp_path):
    processed, features = _build_fixture(tmp_path)
    split = "train"
    ids = [f"{split}-pair-2", f"{split}-pair-1", f"{split}-pair-0"]
    matrix = _unit_rows(3, EXPECTED["text_mpnet"])
    matrix[1] = 0.0
    shutil.rmtree(features / "text_mpnet" / split)
    write_feature_split(
        features / "text_mpnet" / split,
        matrix,
        ids,
        feature_name="text_mpnet",
        split=split,
        extractor_metadata={"l2_normalized": True, "model_name": "synthetic"},
    )
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "pair_key_order_mismatch"
        for issue in report["issues"]
    )


def test_expected_neural_dimension_is_enforced(tmp_path):
    processed, features = _build_fixture(tmp_path)
    split = "dev"
    ids = [f"{split}-pair-{i}" for i in range(3)]
    matrix = _unit_rows(3, 7)
    matrix[1] = 0.0
    shutil.rmtree(features / "text_mpnet" / split)
    write_feature_split(
        features / "text_mpnet" / split,
        matrix,
        ids,
        feature_name="text_mpnet",
        split=split,
        extractor_metadata={"l2_normalized": True},
    )
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "feature_dimension_mismatch"
        and issue["split"] == "dev"
        for issue in report["issues"]
    )


def test_image_sidecar_hash_mismatch_is_detected(tmp_path):
    processed, features = _build_fixture(tmp_path)
    sidecar = features / "image_clip" / "train" / "image_status.jsonl"
    sidecar.write_text(sidecar.read_text() + "\n", encoding="utf-8")
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "image_sidecar_hash_mismatch"
        for issue in report["issues"]
    )


def test_encoded_image_cannot_have_zero_vector_and_missing_image_must_be_zero(tmp_path):
    processed, features = _build_fixture(tmp_path)
    split = "test"
    ids = [f"{split}-pair-{i}" for i in range(3)]
    folder = features / "image_clip" / split
    shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    status = [
        {"pair_key": ids[0], "row_index": 0, "feature_status": "encoded", "image_status": "decoded"},
        {"pair_key": ids[1], "row_index": 1, "feature_status": "encoded", "image_status": "missing_image"},
        {"pair_key": ids[2], "row_index": 2, "feature_status": "encoded", "image_status": "decoded"},
    ]
    sidecar = folder / "image_status.jsonl"
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in status), encoding="utf-8")
    sidecar_hash = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    matrix = _unit_rows(3, EXPECTED["image_clip"])
    matrix[1] = 0
    write_feature_split(
        folder,
        matrix,
        ids,
        feature_name="image_clip",
        split=split,
        extractor_metadata={"l2_normalized": True, "image_status_sha256": sidecar_hash},
    )
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "image_status_zero_vector_mismatch"
        and issue["feature"] == "image_clip"
        and issue["split"] == "test"
        for issue in report["issues"]
    )


def test_invalid_task_label_name_is_flagged(tmp_path):
    processed, features = _build_fixture(tmp_path)
    labels_path = processed / "humanitarian_labels.csv"
    labels = pd.read_csv(labels_path)
    labels.loc[0, "label_name"] = "not_an_official_class"
    labels.to_csv(labels_path, index=False)
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "invalid_label_value"
        and issue["feature"] == "humanitarian"
        for issue in report["issues"]
    )


def test_orphan_and_wrong_split_task_labels_are_flagged(tmp_path):
    processed, features = _build_fixture(tmp_path)
    labels_path = processed / "informative_labels.csv"
    labels = pd.read_csv(labels_path)
    labels.loc[0, "pair_key"] = "orphan-pair"
    labels.loc[1, "source_split"] = "test"  # Actual pair is from train.
    labels.to_csv(labels_path, index=False)
    report = _validate(processed, features, fail_on_error=False)
    assert any(issue["issue"] == "orphan_label_pair_key" for issue in report["issues"])
    assert any(issue["issue"] == "label_split_mismatch" for issue in report["issues"])


def test_non_unit_feature_vectors_are_flagged(tmp_path):
    processed, features = _build_fixture(tmp_path)
    split = "dev"
    ids = [f"{split}-pair-{i}" for i in range(3)]
    matrix = _unit_rows(3, EXPECTED["text_mpnet"])
    matrix[0] *= 2.0
    matrix[1] = 0.0
    shutil.rmtree(features / "text_mpnet" / split)
    write_feature_split(
        features / "text_mpnet" / split,
        matrix,
        ids,
        feature_name="text_mpnet",
        split=split,
        extractor_metadata={"l2_normalized": True},
    )
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "l2_norm_mismatch"
        and issue["feature"] == "text_mpnet"
        and issue["split"] == "dev"
        for issue in report["issues"]
    )


def test_missing_feature_split_is_reported(tmp_path):
    processed, features = _build_fixture(tmp_path)
    (features / "image_resnet50" / "test" / "manifest.json").unlink()
    report = _validate(processed, features, fail_on_error=False)
    assert any(
        issue["issue"] == "feature_load_failed"
        and issue["feature"] == "image_resnet50"
        and issue["split"] == "test"
        for issue in report["issues"]
    )


def test_duplicate_master_pairs_fail_before_feature_checks(tmp_path):
    processed, features = _build_fixture(tmp_path)
    master_path = processed / "master_pairs.csv"
    master = pd.read_csv(master_path)
    master.loc[1, "pair_key"] = master.loc[0, "pair_key"]
    master.to_csv(master_path, index=False)
    with pytest.raises(FeatureValidationError, match="not unique"):
        _validate(processed, features)


@pytest.mark.parametrize("tolerance", [-1, float("nan"), "close"])
def test_invalid_norm_tolerance_is_rejected(tmp_path, tolerance):
    processed, features = _build_fixture(tmp_path)
    with pytest.raises(ValueError, match="norm_tolerance"):
        _validate(processed, features, norm_tolerance=tolerance)


def test_empty_tfidf_rows_are_allowed_and_dimension_must_be_positive(tmp_path):
    processed, features = _build_fixture(tmp_path)
    report = _validate(processed, features)
    tfidf = report["feature_reports"][0]["features"]["text_tfidf"]
    assert tfidf["zero_rows"] == 1
    assert tfidf["shape"][1] == EXPECTED["text_tfidf"]


def test_label_coverage_is_reported_without_filtering_pairs(tmp_path):
    processed, features = _build_fixture(tmp_path)
    report = _validate(processed, features)
    assert report["rows_filtered"] == 0
    assert all(row["unlabelled_pair_rows"] == 1 for row in report["label_validation"])
