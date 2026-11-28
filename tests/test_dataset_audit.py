from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.audit import run_core_audit
from crisismmd.data import EXPECTED_LABEL_NAMES


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_pair(key: str, *, event="storm", text="Emergency update", local="", image="",
              humanitarian=False, informative=False) -> dict:
    return {
        "pair_key": key,
        "tweet_id": f"tweet-{key}",
        "image_id": f"image-{key}",
        "event_name": event,
        "tweet_text": text,
        "image_path": image,
        "image_local_path": local,
        "image_statuses": "written_from_bytes" if local else "missing_path",
        "source_split": "train",
        "has_humanitarian_label": str(humanitarian).lower(),
        "has_informative_label": str(informative).lower(),
    }


def make_label(task: str, key: str, index: int, split="train") -> dict:
    return {
        "pair_key": key,
        "source_split": split,
        "label_index": index,
        "label_name": EXPECTED_LABEL_NAMES[task][index],
    }


def prepare_fixture(tmp_path: Path) -> tuple[Path, Path]:
    processed = tmp_path / "processed"
    images = tmp_path / "data_image"
    (images / "event").mkdir(parents=True)
    Image.new("RGB", (50, 40)).save(images / "event" / "valid.jpg")
    Image.new("RGB", (8, 12)).save(images / "event" / "tiny.png")
    (images / "event" / "corrupt.jpg").write_bytes(b"not an image")

    pairs = [
        make_pair("p-valid", text="Flood waters rising quickly",
                  local="event/valid.jpg", image="data_image/event/valid.jpg",
                  humanitarian=True, informative=True),
        make_pair("p-tiny", text="   ", local="event/tiny.png",
                  image="data_image/event/tiny.png", humanitarian=True),
        make_pair("p-corrupt", text="", local="event/corrupt.jpg",
                  image="data_image/event/corrupt.jpg", humanitarian=True),
        make_pair("p-missing", text="Need urgent shelter now", local="event/absent.jpg",
                  image="data_image/event/absent.jpg", humanitarian=True, informative=True),
        make_pair("p-no-path", event="wildfire", text="Update from the scene"),
    ]
    master_columns = tuple(pairs[0].keys())
    write_csv(processed / "master_pairs.csv", master_columns, pairs)
    human_labels = [
        make_label("humanitarian", "p-valid", 0),
        make_label("humanitarian", "p-tiny", 1),
        make_label("humanitarian", "p-corrupt", 2),
        make_label("humanitarian", "p-missing", 3),
    ]
    info_labels = [
        make_label("informative", "p-valid", 0),
        make_label("informative", "p-missing", 1),
    ]
    label_columns = ("pair_key", "source_split", "label_index", "label_name")
    write_csv(processed / "humanitarian_labels.csv", label_columns, human_labels)
    write_csv(processed / "informative_labels.csv", label_columns, info_labels)
    return processed, images


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_core_audit_reports_all_pairs_and_explicit_denominators(tmp_path):
    processed, images = prepare_fixture(tmp_path)
    output = tmp_path / "audit"
    summary = run_core_audit(processed, images, output)

    assert summary["pair_population_denominator"] == 5
    assert summary["pair_quality_rows_written"] == 5
    assert summary["rows_filtered"] == 0
    assert summary["image_decode_status_denominator"] == 5
    assert summary["image_decode_status_counts_over_all_master_pairs"] == {
        "corrupt_or_unreadable": 1,
        "decoded": 2,
        "missing_file": 1,
        "missing_path": 1,
    }
    assert summary["decoded_image_dimension_quality_counts"] == {
        "tiny": 1, "usable_dimensions": 1,
    }
    assert summary["null_or_empty_text_field_pairs"] == 1
    assert summary["whitespace_only_text_pairs"] == 1
    assert summary["nonempty_text_pairs"] == 3

    quality = read_csv(output / "pair_quality.csv")
    assert len(quality) == 5
    assert {row["pair_key"] for row in quality} == {
        "p-valid", "p-tiny", "p-corrupt", "p-missing", "p-no-path",
    }
    image_rows = {row["pair_key"]: row for row in read_csv(output / "image_quality.csv")}
    assert image_rows["p-valid"]["decode_status"] == "decoded"
    assert image_rows["p-valid"]["quality_status"] == "usable_dimensions"
    assert image_rows["p-tiny"]["quality_status"] == "tiny"
    assert image_rows["p-corrupt"]["decode_status"] == "corrupt_or_unreadable"
    assert image_rows["p-missing"]["decode_status"] == "missing_file"
    assert image_rows["p-no-path"]["decode_status"] == "missing_path"

    event = read_csv(output / "event_counts.csv")
    storm = next(row for row in event if row["event_name"] == "storm")
    assert storm["pair_count"] == "4"
    assert storm["split_denominator"] == "5"
    assert float(storm["share_of_split"]) == 0.8

    text = next(row for row in read_csv(output / "text_quality.csv")
                if row["event_name"] == "storm")
    assert text["denominator"] == "4"
    assert text["null_or_empty_text_field_count"] == "1"
    assert text["whitespace_only_text_count"] == "1"
    assert text["nonempty_text_count"] == "2"

    classes = read_csv(output / "class_counts.csv")
    human_storm = [row for row in classes
                   if row["task"] == "humanitarian" and row["event_name"] == "storm"]
    assert len(human_storm) == 8
    assert sum(int(row["count"]) for row in human_storm) == 4
    assert next(row for row in human_storm if row["label_index"] == "7")["count"] == "0"

    assert summary["temporal_distribution"]["status"] == "not_available_in_2C_master_schema"
    assert all(item["status"] == "pass" for item in summary["alignment_checks"])
    assert (output / "dataset_audit.json").is_file()
    stored = json.loads((output / "dataset_audit.json").read_text(encoding="utf-8"))
    assert stored["pair_population_denominator"] == 5


def test_core_audit_uses_each_tasks_official_split(tmp_path):
    processed, images = prepare_fixture(tmp_path)
    master_path = processed / "master_pairs.csv"
    master = read_csv(master_path)
    for row in master:
        row["humanitarian_source_split"] = row["source_split"]
        row["informative_source_split"] = row["source_split"]
    shared = next(row for row in master if row["pair_key"] == "p-valid")
    shared["informative_source_split"] = "dev"
    shared["source_split"] = ""
    write_csv(master_path, tuple(master[0].keys()), master)

    labels_path = processed / "informative_labels.csv"
    labels = read_csv(labels_path)
    next(row for row in labels if row["pair_key"] == "p-valid")["source_split"] = "dev"
    write_csv(labels_path, ("pair_key", "source_split", "label_index", "label_name"), labels)

    output = tmp_path / "task-aware-audit"
    summary = run_core_audit(processed, images, output)
    checks = {row["check_name"]: row for row in read_csv(output / "alignment_checks.csv")}
    assert checks["informative_label_split_matches_master"]["status"] == "pass"
    informative_dev = [
        row for row in read_csv(output / "event_counts.csv")
        if row["task"] == "informative" and row["source_split"] == "dev"
    ]
    assert sum(int(row["pair_count"]) for row in informative_dev) == 1
    informative_summary = summary["task_label_audits"]["informative"]
    assert informative_summary["label_rows_with_matching_split"] == 2
    assert summary["rows_filtered"] == 0


def test_alignment_issues_are_reported_without_dropping_or_rewriting_rows(tmp_path):
    processed, images = prepare_fixture(tmp_path)
    labels_path = processed / "humanitarian_labels.csv"
    labels = read_csv(labels_path)
    labels[0]["source_split"] = "test"
    labels.append(make_label("humanitarian", "not-in-master", 4))
    write_csv(labels_path, ("pair_key", "source_split", "label_index", "label_name"), labels)
    master_path = processed / "master_pairs.csv"
    master_rows = read_csv(master_path)
    next(row for row in master_rows if row["pair_key"] == "p-tiny")["has_humanitarian_label"] = "false"
    write_csv(master_path, tuple(master_rows[0].keys()), master_rows)

    output = tmp_path / "audit"
    summary = run_core_audit(processed, images, output)
    assert summary["pair_population_denominator"] == 5
    assert summary["pair_quality_rows_written"] == 5
    checks = {row["check_name"]: row for row in read_csv(output / "alignment_checks.csv")}
    assert checks["humanitarian_label_keys_in_master"]["status"] == "warning"
    assert checks["humanitarian_label_split_matches_master"]["status"] == "warning"
    assert checks["humanitarian_coverage_flag_matches_labels"]["status"] == "warning"
    assert len(read_csv(output / "pair_quality.csv")) == 5
    assert summary["task_label_audits"]["humanitarian"]["label_pairs_missing_from_master"] == 1


def test_unsafe_image_path_is_reported_not_followed(tmp_path):
    processed, images = prepare_fixture(tmp_path)
    master_path = processed / "master_pairs.csv"
    rows = read_csv(master_path)
    rows[0]["image_local_path"] = "../../outside.jpg"
    rows[0]["image_path"] = ""
    write_csv(master_path, tuple(rows[0].keys()), rows)

    output = tmp_path / "audit"
    run_core_audit(processed, images, output)
    first = next(row for row in read_csv(output / "image_quality.csv")
                 if row["pair_key"] == "p-valid")
    assert first["decode_status"] == "unsafe_path"
    assert first["file_exists"] == "false"


def test_audit_cli_runs_on_synthetic_table_fixture(tmp_path):
    processed, images = prepare_fixture(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_dataset.py"
    result = subprocess.run(
        [sys.executable, str(script), "--processed-dir", str(processed),
         "--image-root", str(images), "--output-dir", str(tmp_path / "audit")],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Core dataset audit: complete" in result.stdout
    assert "Pair rows audited: 5" in result.stdout


def test_overwrite_guard_and_tiny_threshold_validation(tmp_path):
    processed, images = prepare_fixture(tmp_path)
    output = tmp_path / "audit"
    run_core_audit(processed, images, output)
    try:
        run_core_audit(processed, images, output)
        assert False, "Expected overwrite guard."
    except FileExistsError:
        pass
    try:
        run_core_audit(processed, images, tmp_path / "other", tiny_threshold=0)
        assert False, "Expected tiny threshold validation."
    except ValueError as exc:
        assert "positive" in str(exc)
