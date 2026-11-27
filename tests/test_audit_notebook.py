from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]


def test_integrated_audit_notebook_is_valid_and_unexecuted():
    notebook_path = ROOT / "notebooks" / "02_dataset_audit.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)

    assert notebook.nbformat == 4
    assert notebook.metadata.kernelspec.name == "python3"
    assert len(notebook.cells) >= 10

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell.execution_count is None
        assert cell.outputs == []
        ast.parse(cell.source)

    code = "\n".join(cell.source for cell in code_cells)
    for expected in (
        "run_core_audit",
        "run_leakage_audit",
        "download_manifest.json",
        "synthetic_manifest.json",
        "class_counts.csv",
        "event_counts.csv",
        "alignment_checks.csv",
        "label_consistency.csv",
        "leakage_issues.csv",
        "rows_filtered",
        "DATA_PROVENANCE",
    ):
        assert expected in code
    assert "download_crisismmd(" not in code


def test_consolidated_report_covers_chunk_2_and_real_data_gate():
    report = (ROOT / "docs" / "02_dataset_audit.md").read_text(encoding="utf-8")
    for expected in (
        "2A", "2B", "2C", "2D", "2E",
        "humanitarian", "informative", "train", "dev", "test",
        "pair_key", "ClassLabel", "32 pixels", "pHash",
        "High — block", "Warning — quantify", "Informational — retain",
        "Pending", "real-data execution remains pending",
        "rows_filtered",
    ):
        assert expected.lower() in report.lower()


def test_notebook_runs_both_audits_on_synthetic_fixture(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    annotations = tmp_path / "annotations"
    images = tmp_path / "images"
    quality_out = tmp_path / "quality"
    leakage_out = tmp_path / "leakage"
    processed.mkdir()
    annotations.mkdir()
    images.mkdir()
    (annotations / "synthetic_manifest.json").write_text(
        json.dumps({"mode": "synthetic_only_not_crisismmd",
                    "warning": "Synthetic fixtures are not CrisisMMD observations."}),
        encoding="utf-8",
    )

    master_columns = (
        "pair_key", "tweet_id", "image_id", "event_name", "tweet_text",
        "image_path", "image_local_path", "image_statuses", "source_configs",
        "source_split", "has_humanitarian_label", "has_informative_label",
    )
    master_row = {
        "pair_key": "tweet-1_image-0", "tweet_id": "tweet-1", "image_id": "image-0",
        "event_name": "synthetic_event", "tweet_text": "Flood emergency rescue",
        "image_path": "", "image_local_path": "", "image_statuses": "missing_path",
        "source_configs": "humanitarian;informative", "source_split": "train",
        "has_humanitarian_label": "true", "has_informative_label": "true",
    }
    with (processed / "master_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=master_columns)
        writer.writeheader()
        writer.writerow(master_row)

    label_columns = ("pair_key", "source_split", "label_index", "label_name")
    label_rows = {
        "humanitarian_labels.csv": {
            "pair_key": "tweet-1_image-0", "source_split": "train",
            "label_index": 0, "label_name": "affected_individuals",
        },
        "informative_labels.csv": {
            "pair_key": "tweet-1_image-0", "source_split": "train",
            "label_index": 0, "label_name": "informative",
        },
    }
    for name, row in label_rows.items():
        with (processed / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=label_columns)
            writer.writeheader()
            writer.writerow(row)

    monkeypatch.setenv("CRISISMMD_PROCESSED_DIR", str(processed))
    monkeypatch.setenv("CRISISMMD_ANNOTATIONS_DIR", str(annotations))
    monkeypatch.setenv("CRISISMMD_IMAGE_ROOT", str(images))
    monkeypatch.setenv("CRISISMMD_QUALITY_OUTPUT_DIR", str(quality_out))
    monkeypatch.setenv("CRISISMMD_LEAKAGE_OUTPUT_DIR", str(leakage_out))

    notebook = nbformat.read(ROOT / "notebooks" / "02_dataset_audit.ipynb", as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    namespace = {}
    for cell in code_cells[:4]:
        exec(compile(cell.source, "02_dataset_audit.ipynb", "exec"), namespace)

    assert namespace["DATA_PROVENANCE"].startswith("SYNTHETIC_FIXTURES")
    assert namespace["quality_summary"]["pair_population_denominator"] == 1
    assert namespace["leakage_summary"]["master_pair_rows_audited"] == 1
    assert namespace["leakage_summary"]["cross_task_pair_overlap_count"] == 1
    assert namespace["quality_summary"]["rows_filtered"] == 0
    assert namespace["leakage_summary"]["rows_filtered"] == 0
    assert (quality_out / "dataset_audit.json").is_file()
    assert (leakage_out / "leakage_audit.json").is_file()
