from __future__ import annotations
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_readme_has_licence_real_data_boundary_and_pipeline_order():
    text=(ROOT/"README.md").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in text
    assert "NonCommercial" in text
    assert "synthetic data" in text
    assert "04_colab_download_audit.ipynb" in text
    assert "04_colab_feature_extraction.ipynb" in text
    assert "run_baseline_suite.py" in text

def test_makefile_targets_reference_existing_scripts_and_core_requirements():
    text=(ROOT/"Makefile").read_text(encoding="utf-8")
    assert "requirements-core.txt" in text
    assert "scripts/download_data.py --synthetic" in text
    for name in ("run_baseline_suite.py","verify_ablation_coverage.py",
                 "evaluate_probabilities.py","analyze_errors.py","build_baseline_table.py"):
        assert (ROOT/"scripts"/name).is_file()
    assert "requirements.txt" not in text.split("setup:")[1].split("setup-colab:")[0]

def test_fresh_checkout_audit_has_required_contract_and_cli_entrypoints():
    from importlib.util import spec_from_file_location,module_from_spec
    path=ROOT/"scripts"/"reproducibility_audit.py"
    spec=spec_from_file_location("reproducibility_audit",path)
    module=module_from_spec(spec);spec.loader.exec_module(module)
    assert all((ROOT/name).is_file() for name in module.REQUIRED_FILES)
    assert all((ROOT/"scripts"/name).is_file() for name in module.CLI_SCRIPTS)


def test_defence_and_person2_handoff_are_non_placeholder_and_complete():
    qa=(ROOT/"DEFENSE_QA.md").read_text(encoding="utf-8")
    start=(ROOT/"PERSON2_START_HERE.md").read_text(encoding="utf-8")
    assert sum(1 for line in qa.splitlines() if line.startswith("### "))>=30
    assert "train_oof" in start and "classes.json" in start and "pair_key" in start
    assert "fusion" in start.lower() and "missing-modality" in start.lower()
