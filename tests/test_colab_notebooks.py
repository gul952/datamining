from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "04_colab_download_audit.ipynb",
    "04_colab_feature_extraction.ipynb",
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
    assert "annotation_sha256" in source
    assert "annotation_file_name" in source
    assert "annotation_files_match_hashes" in source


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



def test_feature_notebook_extracts_all_modalities_and_checks_pair_alignment():
    path = REPO_ROOT / "notebooks" / "04_colab_feature_extraction.ipynb"
    notebook = nbformat.read(path, as_version=4)
    source = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )
    for required in (
        "extract_mpnet_embeddings(",
        "fit_tfidf_features(",
        "extract_clip_embeddings(",
        "extract_resnet50_embeddings(",
        "write_feature_split(",
        "load_feature_split(",
        "validate_feature_alignment(",
        "CPU_SAMPLE_SIZE = 200",
        "saved_ids == expected_ids",
        "FEATURES_ROOT = WORKSPACE / \"features\"",
    ):
        assert required in source
    assert "source_split" in source
    assert "pair_key" in source
    assert "IMAGE_ROOT" in source
    assert "FEATURE_REBUILD = False" in source
    assert "master_manifest[\"status\"] == \"complete\"" in source
    assert "core_audit_manifest[\"rows_filtered\"] == 0" in source
    assert "leakage_audit_manifest[\"rows_filtered\"] == 0" in source


def test_feature_notebook_secret_and_push_policy_is_constrained():
    path = REPO_ROOT / "notebooks" / "04_colab_feature_extraction.ipynb"
    notebook = nbformat.read(path, as_version=4)
    source = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )
    assert 'userdata.get("GITHUB_TOKEN")' in source
    assert 'push_env["GH_TOKEN"] = github_token' in source
    assert 'run(["git", "push", "origin", BRANCH]' in source
    assert 'run(["git", "add", "-f", "--all", "features/"]' in source
    assert "print(github_token)" not in source
    assert "print(GH_TOKEN)" not in source
    assert "ghp_" not in source
    assert "github_pat_" not in source
    assert 'run(["git", "add", "--all", "data/"]' not in source
    assert 'run(["git", "add", "--all", "data_image/"]' not in source
    assert "PUSH_FEATURE_ARTIFACTS = True" in source


def test_download_notebook_imports_json_before_rerun_cache_checks():
    path = REPO_ROOT / "notebooks" / "04_colab_download_audit.ipynb"
    notebook = nbformat.read(path, as_version=4)
    code_cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    setup_source = code_cells[0]
    assert "import json" in setup_source
    assert "def file_sha256(path):" in setup_source
    assert "download_manifest_path" in "\n".join(code_cells)
    assert "cached_master" in "\n".join(code_cells)
    assert "audit_outputs_match" in "\n".join(code_cells)



def test_feature_validation_cli_is_available_and_documented():
    path = REPO_ROOT / "scripts" / "validate_features.py"
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")
    assert "validate_feature_alignment(" in source
    assert "--processed-dir" in source
    assert "--features-dir" in source
    assert "--output-dir" in source


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_cells_do_not_use_undefined_module_aliases(name):
    """Regression: cell 11 of the extraction notebook used ``np`` without importing it (NameError after GPU extraction)."""
    import ast
    notebook = nbformat.read(REPO_ROOT / "notebooks" / name, as_version=4)
    defined: set[str] = set()
    aliases = {"np", "pd"}
    for index, cell in enumerate(c for c in notebook.cells if c.cell_type == "code"):
        tree = ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                defined.update((a.asname or a.name.split(".")[0]) for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                defined.update((a.asname or a.name) for a in node.names)
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in aliases}
        assert used <= defined, f"{name} code cell {index} uses {sorted(used - defined)} before importing it"


def test_extraction_notebook_writes_common_rows_before_push():
    notebook = nbformat.read(REPO_ROOT / "notebooks" / "04_colab_feature_extraction.ipynb", as_version=4)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    common = next(i for i, src in enumerate(code) if "write_common_rows" in src)
    push = next(i for i, src in enumerate(code) if '"git", "add", "-f"' in src)
    assert common < push, "D05 common_rows.json must exist in features/ before the push cell stages it"
