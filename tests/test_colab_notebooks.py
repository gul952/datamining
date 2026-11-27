from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "04_colab_download_audit.ipynb",
]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_colab_notebook_schema_and_python_cells_compile(name):
    path = REPO_ROOT / "notebooks" / name
    assert path.is_file(), f"Missing notebook: {path}"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    assert notebook.cells, "Notebook must contain explanatory and executable cells."

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells, "Notebook must contain executable code cells."
    for index, cell in enumerate(code_cells):
        compile(cell.source, f"{name}:cell_{index}", "exec")


def test_download_audit_notebook_has_real_data_gates_and_never_uses_synthetic_mode():
    path = REPO_ROOT / "notebooks" / "04_colab_download_audit.ipynb"
    notebook = nbformat.read(path, as_version=4)
    source = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )
    assert "QCRI/CrisisMMD" in source or "QCRI/CrisisMMD" in "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    assert "humanitarian" in source
    assert "informative" in source
    assert "train" in source and "dev" in source and "test" in source
    assert "download_crisismmd(" in source
    assert "build_master_tables(" in source
    assert "run_core_audit(" in source
    assert "run_leakage_audit(" in source
    assert 'assert download_manifest["status"] == "complete"' in source
    assert 'assert core_audit["rows_filtered"] == 0' in source
    assert 'assert leakage_audit["rows_filtered"] == 0' in source
    assert "write_synthetic_annotations" not in source
    assert "max_rows_per_split=None" in source


def test_download_audit_notebook_does_not_embed_or_print_secrets_or_tweet_text():
    path = REPO_ROOT / "notebooks" / "04_colab_download_audit.ipynb"
    notebook_text = path.read_text(encoding="utf-8")
    notebook = json.loads(notebook_text)
    source = "\n".join(
        cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "GITHUB_TOKEN" not in source
    assert "HF_TOKEN" not in source
    assert "tweet_text" not in source
    assert "print(token)" not in source
    assert "password" not in source.lower()
