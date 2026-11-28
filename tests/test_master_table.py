from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.data import (
    DataAcquisitionError,
    EXPECTED_LABEL_NAMES,
    MasterTableError,
    build_master_tables,
    make_pair_key,
)


CONFIGS = ("humanitarian", "informative")
SPLITS = ("train", "dev", "test")


def record(
    config="humanitarian",
    split="train",
    tweet_id="100",
    image_id="100_0",
    label_index=0,
    event_name="floods",
    tweet_text="Flooding reported",
    image_path="data_image/floods/100.jpg",
    local_image_path="floods/100.jpg",
    image_status="written_from_bytes",
):
    return {
        "source_config": config,
        "source_split": split,
        "source_row_index": 0,
        "event_name": event_name,
        "tweet_id": tweet_id,
        "image_id": image_id,
        "tweet_text": tweet_text,
        "image_path": image_path,
        "image_local_path": local_image_path,
        "label_index": label_index,
        "label_name": EXPECTED_LABEL_NAMES[config][label_index],
        "image_status": image_status,
    }


def write_inputs(root: Path, rows_by_file: dict[str, list[dict]]):
    root.mkdir(parents=True, exist_ok=True)
    for config in CONFIGS:
        for split in SPLITS:
            path = root / f"{config}_{split}.jsonl"
            rows = rows_by_file.get(f"{config}_{split}", [])
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
    return root


def read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build(root: Path, out: Path, **kwargs):
    return build_master_tables(
        input_dir=root, output_dir=out, configs=CONFIGS, splits=SPLITS, **kwargs
    )


def test_pair_key_preserves_string_identifiers_and_distinguishes_images():
    assert make_pair_key("00123", "00123_0") == "00123_00123_0"
    assert make_pair_key("00123", "00123_1") != make_pair_key("00123", "00123_0")
    with pytest.raises(DataAcquisitionError):
        make_pair_key(None, "x")


def test_union_keeps_two_images_for_same_tweet_and_cross_task_overlap(tmp_path):
    shared = record("humanitarian", "train", "t1", "t1_0", 0)
    second_image = record("humanitarian", "train", "t1", "t1_1", 1,
                          image_path="data_image/floods/t1_1.jpg",
                          local_image_path="floods/t1_1.jpg")
    shared_informative = record("informative", "train", "t1", "t1_0", 0,
                                image_status="already_present")
    info_only = record("informative", "train", "t2", "t2_0", 1,
                       image_path="data_image/floods/t2.jpg",
                       local_image_path="floods/t2.jpg")
    root = write_inputs(tmp_path / "annotations", {
        "humanitarian_train": [shared, second_image],
        "informative_train": [shared_informative, info_only],
    })

    manifest = build(root, tmp_path / "processed")
    master = read_csv(tmp_path / "processed" / "master_pairs.csv")
    humanitarian = read_csv(tmp_path / "processed" / "humanitarian_labels.csv")
    informative = read_csv(tmp_path / "processed" / "informative_labels.csv")

    assert manifest["source_rows_total"] == 4
    assert manifest["unique_pair_rows"] == 3
    assert manifest["cross_task_overlap_pairs"] == 1
    assert manifest["pairs_missing_humanitarian_label"] == 1
    assert manifest["pairs_missing_informative_label"] == 1
    assert len(master) == 3
    assert len(humanitarian) == 2
    assert len(informative) == 2

    by_key = {row["pair_key"]: row for row in master}
    shared_key = make_pair_key("t1", "t1_0")
    other_image_key = make_pair_key("t1", "t1_1")
    informative_only_key = make_pair_key("t2", "t2_0")
    assert by_key[shared_key]["source_configs"] == "humanitarian;informative"
    assert by_key[shared_key]["has_humanitarian_label"] == "true"
    assert by_key[shared_key]["has_informative_label"] == "true"
    assert by_key[other_image_key]["has_informative_label"] == "false"
    assert by_key[informative_only_key]["has_humanitarian_label"] == "false"
    assert set(row["pair_key"] for row in humanitarian) == {shared_key, other_image_key}
    assert set(row["pair_key"] for row in informative) == {shared_key, informative_only_key}
    assert by_key[shared_key]["image_statuses"] == "already_present;written_from_bytes"


def test_identical_duplicate_rows_are_deduplicated_and_counted(tmp_path):
    row = record()
    root = write_inputs(tmp_path / "annotations", {"humanitarian_train": [row, dict(row)]})
    manifest = build(root, tmp_path / "processed")
    assert manifest["source_rows_total"] == 2
    assert manifest["unique_pair_rows"] == 1
    assert manifest["identical_duplicate_rows_removed"] == {"humanitarian/train": 1}
    assert len(read_csv(tmp_path / "processed" / "master_pairs.csv")) == 1
    assert len(read_csv(tmp_path / "processed" / "humanitarian_labels.csv")) == 1


def test_duplicate_pair_with_conflicting_label_fails_before_writing(tmp_path):
    first = record(label_index=0)
    conflicting = record(label_index=1)
    root = write_inputs(tmp_path / "annotations", {"humanitarian_train": [first, conflicting]})
    output = tmp_path / "processed"
    with pytest.raises(MasterTableError, match="Conflicting labels"):
        build(root, output)
    assert not (output / "master_pairs.csv").exists()


def test_split_conflict_within_one_config_is_rejected(tmp_path):
    train_row = record(split="train")
    test_row = record(split="test")
    root = write_inputs(tmp_path / "annotations", {
        "humanitarian_train": [train_row],
        "humanitarian_test": [test_row],
    })
    with pytest.raises(MasterTableError, match="Conflicting official split membership"):
        build(root, tmp_path / "processed")


def test_cross_task_split_difference_is_preserved_as_task_specific_membership(tmp_path):
    humanitarian = record("humanitarian", "train")
    informative = record("informative", "dev", label_index=0)
    root = write_inputs(tmp_path / "annotations", {
        "humanitarian_train": [humanitarian],
        "informative_dev": [informative],
    })
    output = tmp_path / "processed"
    manifest = build(root, output)
    master = read_csv(output / "master_pairs.csv")
    human_labels = read_csv(output / "humanitarian_labels.csv")
    info_labels = read_csv(output / "informative_labels.csv")

    assert len(master) == 1
    assert master[0]["humanitarian_source_split"] == "train"
    assert master[0]["informative_source_split"] == "dev"
    # The compatibility field is deliberately blank when no single split exists.
    assert master[0]["source_split"] == ""
    assert human_labels[0]["source_split"] == "train"
    assert info_labels[0]["source_split"] == "dev"
    assert manifest["cross_task_split_conflict_pairs"] == 1
    assert manifest["feature_pair_counts_by_split"] == {"train": 1, "dev": 1, "test": 0}
    assert manifest["label_counts_by_config_split"]["humanitarian"] == {
        "train": 1, "dev": 0, "test": 0
    }
    assert manifest["label_counts_by_config_split"]["informative"] == {
        "train": 0, "dev": 1, "test": 0
    }


def test_shared_metadata_conflict_across_tasks_is_rejected(tmp_path):
    humanitarian = record("humanitarian", "train", tweet_text="Flooding reported")
    informative = record("informative", "train", label_index=0, tweet_text="Different text")
    root = write_inputs(tmp_path / "annotations", {
        "humanitarian_train": [humanitarian],
        "informative_train": [informative],
    })
    with pytest.raises(MasterTableError, match="Conflicting shared pair metadata"):
        build(root, tmp_path / "processed")


def test_ambiguous_pair_key_collision_is_rejected(tmp_path):
    first = record("humanitarian", "train", tweet_id="a", image_id="b_c")
    second = record("humanitarian", "train", tweet_id="a_b", image_id="c", label_index=1)
    root = write_inputs(tmp_path / "annotations", {"humanitarian_train": [first, second]})
    with pytest.raises(MasterTableError, match="Pair-key collision"):
        build(root, tmp_path / "processed")


def test_source_config_split_and_stored_label_are_validated(tmp_path):
    wrong_source = record("humanitarian", "train")
    wrong_source["source_split"] = "test"
    root = write_inputs(tmp_path / "annotations", {"humanitarian_train": [wrong_source]})
    with pytest.raises(MasterTableError, match="source_config/source_split mismatch"):
        build(root, tmp_path / "processed")

    bad_label = record("humanitarian", "train")
    bad_label["label_name"] = "vehicle_damage"
    root = write_inputs(tmp_path / "annotations", {"humanitarian_train": [bad_label]})
    with pytest.raises(MasterTableError, match="label_index"):
        build(root, tmp_path / "processed")


def test_output_order_and_bytes_are_deterministic(tmp_path):
    rows = [
        record("humanitarian", "train", "z", "z_0", 0, event_name="z_event",
               image_path="data_image/z_event/z.jpg", local_image_path="z_event/z.jpg"),
        record("humanitarian", "train", "a", "a_0", 1, event_name="a_event",
               image_path="data_image/a_event/a.jpg", local_image_path="a_event/a.jpg"),
    ]
    dev_row = record("humanitarian", "dev", "m", "m_0", 2, event_name="m_event",
                     image_path="data_image/m_event/m.jpg", local_image_path="m_event/m.jpg")
    test_row = record("humanitarian", "test", "0", "0_0", 3, event_name="0_event",
                      image_path="data_image/0_event/0.jpg", local_image_path="0_event/0.jpg")
    root = write_inputs(tmp_path / "annotations", {
        "humanitarian_train": rows,
        "humanitarian_dev": [dev_row],
        "humanitarian_test": [test_row],
    })
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    build(root, out1)
    build(root, out2)
    assert (out1 / "master_pairs.csv").read_bytes() == (out2 / "master_pairs.csv").read_bytes()
    assert (out1 / "humanitarian_labels.csv").read_bytes() == (out2 / "humanitarian_labels.csv").read_bytes()
    keys = [row["pair_key"] for row in read_csv(out1 / "master_pairs.csv")]
    assert keys == [
        make_pair_key("a", "a_0"), make_pair_key("z", "z_0"),
        make_pair_key("m", "m_0"), make_pair_key("0", "0_0"),
    ]


def test_missing_source_file_is_actionable_and_no_outputs_written(tmp_path):
    root = tmp_path / "incomplete"
    root.mkdir()
    with pytest.raises(MasterTableError, match="Missing acquisition file"):
        build(root, tmp_path / "processed")
    assert not (tmp_path / "processed" / "master_pairs.csv").exists()


def test_only_selected_config_writes_only_its_label_table(tmp_path):
    root = write_inputs(tmp_path / "annotations", {"informative_train": [record("informative", "train", label_index=1)]})
    manifest = build_master_tables(
        root, tmp_path / "processed", configs=("informative",), splits=SPLITS
    )
    assert manifest["unique_pair_rows"] == 1
    assert (tmp_path / "processed" / "informative_labels.csv").is_file()
    assert not (tmp_path / "processed" / "humanitarian_labels.csv").exists()


def test_overwrite_is_explicit(tmp_path):
    root = write_inputs(tmp_path / "annotations", {"humanitarian_train": [record()]})
    out = tmp_path / "processed"
    build(root, out)
    with pytest.raises(FileExistsError, match="overwrite"):
        build(root, out)
    build(root, out, overwrite=True)


def test_cli_builds_tables_from_synthetic_acquisition(tmp_path):
    from crisismmd.data import write_synthetic_annotations
    annotations = tmp_path / "annotations"
    processed = tmp_path / "processed"
    write_synthetic_annotations(annotations)
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_master_table.py"
    completed = subprocess.run(
        [sys.executable, str(script_path), "--input-dir", str(annotations),
         "--output-dir", str(processed)],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Master-table build: complete" in completed.stdout
    assert len(read_csv(processed / "master_pairs.csv")) == 30
