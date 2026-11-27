from __future__ import annotations

import ast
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
