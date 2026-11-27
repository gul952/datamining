from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.data import (
    DATASET_ID,
    EXPECTED_LABEL_NAMES,
    DataAcquisitionError,
    _read_snapshot_label_names,
    download_crisismmd,
    materialise_image,
    normalise_annotation_row,
    normalise_label,
    safe_image_relative_path,
    validate_config_name,
    validate_dataset_schema,
    write_synthetic_annotations,
)


class FakeLabel:
    def __init__(self, names):
        self.names = names


class FakeImageFeature:
    def __init__(self, decode=True):
        self.decode = decode


class FakeDataset:
    def __init__(self, rows, config="humanitarian"):
        self.rows = rows
        self.column_names = [
            "event_name", "tweet_id", "image_id", "tweet_text",
            "image_path", "image", "label",
        ]
        self.features = {"label": FakeLabel(EXPECTED_LABEL_NAMES[config])}
        self._fingerprint = "fake-fingerprint"
        self.cast_calls = []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def cast_column(self, name, feature):
        self.cast_calls.append((name, feature.decode))
        return self


def source_row(config="humanitarian", label=0, image=None, image_path="data_image/event/a.jpg"):
    return {
        "event_name": "synthetic_event",
        "tweet_id": 123456789012345678,
        "image_id": "123456789012345678_0",
        "tweet_text": "Flooding reported",
        "image_path": image_path,
        "image": image,
        "label": label,
    }


class FakeDatasetsModule:
    @staticmethod
    def Value(name):
        return ("value", name)

    @staticmethod
    def ClassLabel(names):
        return ("class_label", tuple(names))

    @staticmethod
    def Features(value):
        return value


def test_only_supported_configs_are_allowed():
    assert validate_config_name("humanitarian") == "humanitarian"
    assert validate_config_name("informative") == "informative"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_config_name("damage")


def test_schema_requires_expected_columns_and_exact_labels():
    names = EXPECTED_LABEL_NAMES["humanitarian"]
    assert validate_dataset_schema(
        ["event_name", "tweet_id", "image_id", "tweet_text", "image_path", "image", "label"],
        {"label": FakeLabel(names)}, "humanitarian", "train",
    ) == names
    with pytest.raises(DataAcquisitionError, match="missing columns"):
        validate_dataset_schema(["tweet_id"], {"label": FakeLabel(names)}, "humanitarian", "train")
    with pytest.raises(DataAcquisitionError, match="mapping mismatch"):
        validate_dataset_schema(
            ["event_name", "tweet_id", "image_id", "tweet_text", "image_path", "image", "label"],
            {"label": FakeLabel(tuple(reversed(names)))}, "humanitarian", "train",
        )


def test_label_mapping_accepts_index_and_name_but_rejects_invalid_values():
    names = EXPECTED_LABEL_NAMES["informative"]
    assert normalise_label(0, names) == (0, "informative")
    assert normalise_label("not_informative", names) == (1, "not_informative")
    for invalid in (-1, 2, True, None, "unknown"):
        with pytest.raises(DataAcquisitionError):
            normalise_label(invalid, names)


def test_safe_image_path_rejects_absolute_and_traversal_paths():
    assert safe_image_relative_path("data_image/event/a.jpg").as_posix() == "data_image/event/a.jpg"
    assert safe_image_relative_path(None) is None
    with pytest.raises(DataAcquisitionError):
        safe_image_relative_path("../outside.jpg")
    with pytest.raises(DataAcquisitionError):
        safe_image_relative_path("/tmp/outside.jpg")
    with pytest.raises(DataAcquisitionError):
        safe_image_relative_path("C:\\outside.jpg")


def test_materialise_image_writes_hf_bytes_record(tmp_path):
    image_root = tmp_path / "data_image"
    status, relative = materialise_image(
        {"path": None, "bytes": b"not-decoded-image-bytes"},
        "data_image/event/a.jpg", image_root,
    )
    target = image_root / "event" / "a.jpg"
    assert status == "written_from_bytes"
    assert relative == "event/a.jpg"
    assert target.read_bytes() == b"not-decoded-image-bytes"


def test_materialise_image_copies_path_only_record(tmp_path):
    source = tmp_path / "snapshot" / "data_image" / "event" / "a.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"image-file")
    status, relative = materialise_image(
        {"path": "data_image/event/a.jpg", "bytes": None},
        "data_image/event/a.jpg", tmp_path / "local-images",
        snapshot_dir=tmp_path / "snapshot",
    )
    assert status == "copied"
    assert relative == "event/a.jpg"
    assert (tmp_path / "local-images" / "event" / "a.jpg").read_bytes() == b"image-file"


def test_materialise_image_saves_decoded_pil_object(tmp_path):
    image = pytest.importorskip("PIL.Image")
    picture = image.new("RGB", (2, 2), color=(20, 40, 60))
    status, relative = materialise_image(
        picture, "data_image/event/picture.png", tmp_path / "data_image",
    )
    assert status == "saved_decoded_image"
    assert relative == "event/picture.png"
    with image.open(tmp_path / "data_image" / relative) as result:
        assert result.size == (2, 2)


def test_missing_image_is_recorded_not_dropped(tmp_path):
    row = normalise_annotation_row(
        source_row(image=None), "humanitarian", "train", 0,
        EXPECTED_LABEL_NAMES["humanitarian"], tmp_path / "images",
    )
    assert row["image_status"] == "missing_image"
    assert row["tweet_id"] == "123456789012345678"
    assert row["image_id"] == "123456789012345678_0"
    assert "pair_key" not in row


def test_normalised_record_is_json_serialisable(tmp_path):
    row = normalise_annotation_row(
        source_row(image={"path": None, "bytes": b"data"}),
        "humanitarian", "train", 0,
        EXPECTED_LABEL_NAMES["humanitarian"], tmp_path / "images",
    )
    assert row["image_status"] == "written_from_bytes"
    encoded = json.dumps(row)
    assert "image" not in row and "bytes" not in row  # raw image payloads never enter JSONL
    assert json.loads(encoded)["label_name"] == "affected_individuals"


def test_synthetic_mode_writes_all_config_split_files_and_manifest(tmp_path):
    manifest = write_synthetic_annotations(tmp_path)
    assert manifest["mode"] == "synthetic_only_not_crisismmd"
    assert len(manifest["completed"]) == 6
    assert sum(item["rows_written"] for item in manifest["completed"]) == 30
    assert (tmp_path / "humanitarian_train.jsonl").is_file()
    first = json.loads((tmp_path / "humanitarian_train.jsonl").read_text().splitlines()[0])
    assert first["label_name"] == "affected_individuals"
    assert "pair_key" not in first
    with pytest.raises(FileExistsError):
        write_synthetic_annotations(tmp_path)


def test_download_uses_resolved_revision_and_exports_manifest(tmp_path):
    dataset = FakeDataset([source_row(image=None)])
    calls = []

    def loader(dataset_id, config, **kwargs):
        calls.append((dataset_id, config, kwargs))
        return dataset

    class FakeApi:
        def dataset_info(self, dataset_id, revision):
            return SimpleNamespace(sha="a" * 40)

    manifest = download_crisismmd(
        output_dir=tmp_path / "annotations",
        image_root=tmp_path / "images",
        configs=("humanitarian",), splits=("train",),
        load_dataset_fn=loader, snapshot_download_fn=lambda **kw: pytest.fail("no fallback"),
        datasets_module=FakeDatasetsModule, image_feature_cls=FakeImageFeature,
        hf_api_factory=FakeApi, sleep_fn=lambda _: None,
    )
    assert calls[0][0] == DATASET_ID
    assert calls[0][2]["revision"] == "a" * 40
    assert manifest["resolved_revision"] == "a" * 40
    completed = manifest["completed"][0]
    annotation_path = tmp_path / "annotations" / "humanitarian_train.jsonl"
    assert completed["annotation_file_name"] == annotation_path.name
    assert completed["annotation_size_bytes"] == annotation_path.stat().st_size
    assert completed["annotation_sha256"] == hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    record = json.loads(annotation_path.read_text())
    assert record["label_name"] == "affected_individuals"
    assert record["source_row_index"] == 0


def test_download_retries_transient_primary_failure(tmp_path):
    dataset = FakeDataset([source_row(image=None)])
    attempts = []

    def loader(dataset_id, config, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("temporary network failure")
        return dataset

    class FakeApi:
        def dataset_info(self, dataset_id, revision):
            return SimpleNamespace(sha="b" * 40)

    download_crisismmd(
        output_dir=tmp_path / "annotations", image_root=tmp_path / "images",
        configs=("humanitarian",), splits=("train",), retries=1,
        retry_wait_seconds=0.01, load_dataset_fn=loader,
        snapshot_download_fn=lambda **kw: pytest.fail("no fallback"),
        datasets_module=FakeDatasetsModule, image_feature_cls=FakeImageFeature,
        hf_api_factory=FakeApi, sleep_fn=lambda _: None,
    )
    assert len(attempts) == 2


def test_download_fails_actionably_if_load_and_fallback_fail(tmp_path):
    def loader(*args, **kwargs):
        raise OSError("offline")

    class FakeApi:
        def dataset_info(self, dataset_id, revision):
            return SimpleNamespace(sha="c" * 40)

    with pytest.raises(DataAcquisitionError, match="Primary load_dataset failed"):
        download_crisismmd(
            output_dir=tmp_path / "annotations", image_root=tmp_path / "images",
            configs=("humanitarian",), splits=("train",), retries=0,
            load_dataset_fn=loader, snapshot_download_fn=lambda **kw: (_ for _ in ()).throw(OSError("hub offline")),
            datasets_module=FakeDatasetsModule, image_feature_cls=FakeImageFeature,
            hf_api_factory=FakeApi, sleep_fn=lambda _: None,
        )


def test_snapshot_card_label_mapping_is_read_and_checked(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "---\ndataset_info:\n"
        "  - config_name: informative\n"
        "    features:\n"
        "      - name: label\n"
        "        dtype:\n"
        "          class_label:\n"
        "            names: [informative, not_informative]\n"
        "---\nCard\n",
        encoding="utf-8",
    )
    assert _read_snapshot_label_names(readme, "informative") == ("informative", "not_informative")
    readme.write_text("---\ndataset_info: []\n---\n", encoding="utf-8")
    with pytest.raises(DataAcquisitionError, match="no dataset_info entry"):
        _read_snapshot_label_names(readme, "informative")


def test_cli_synthetic_generation_smoke(tmp_path):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
    import subprocess
    completed = subprocess.run(
        [sys.executable, str(script_path), "--synthetic", "--output-dir", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "not CrisisMMD data" in completed.stdout
    assert len(list(tmp_path.glob("*.jsonl"))) == 6


def test_snapshot_fallback_loads_json_and_validates_card_labels(tmp_path):
    snapshot = tmp_path / "snapshot"
    annotation = snapshot / "humanitarian" / "train.json"
    annotation.parent.mkdir(parents=True)
    annotation.write_text("[]", encoding="utf-8")
    (snapshot / "README.md").write_text(
        "---\ndataset_info:\n"
        "  - config_name: humanitarian\n"
        "    features:\n"
        "      - name: label\n"
        "        dtype:\n"
        "          class_label:\n"
        "            names: [affected_individuals, infrastructure_and_utility_damage, "
        "injured_or_dead_people, missing_or_found_people, not_humanitarian, "
        "other_relevant_information, rescue_volunteering_or_donation_effort, vehicle_damage]\n"
        "---\nCard\n",
        encoding="utf-8",
    )
    dataset = FakeDataset([source_row(image=None)])
    calls = []

    def loader(dataset_id, config=None, **kwargs):
        calls.append((dataset_id, config, kwargs))
        if dataset_id == DATASET_ID:
            raise OSError("primary Hub route unavailable")
        assert dataset_id == "json"
        assert kwargs["data_files"]["train"] == str(annotation)
        return dataset

    class FakeApi:
        def dataset_info(self, dataset_id, revision):
            return SimpleNamespace(sha="d" * 40)

    manifest = download_crisismmd(
        output_dir=tmp_path / "annotations", image_root=tmp_path / "images",
        configs=("humanitarian",), splits=("train",), retries=0,
        load_dataset_fn=loader, snapshot_download_fn=lambda **kw: snapshot,
        datasets_module=FakeDatasetsModule, image_feature_cls=FakeImageFeature,
        hf_api_factory=FakeApi, sleep_fn=lambda _: None,
    )
    assert manifest["completed"][0]["loader_mode"] == "snapshot_json_fallback"
    assert any(call[0] == "json" for call in calls)
