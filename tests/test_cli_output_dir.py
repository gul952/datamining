"""CLI-level regression: run_oof_probabilities.py must honour --output-dir for models.

Before the fix the script wrote model files to a hardcoded cwd-relative results/models,
leaking artefacts into the repo tree whenever --output-dir pointed elsewhere.
"""
from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from crisismmd.feature_store import write_feature_split


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_inputs(base: Path):
    rng = np.random.default_rng(0)
    classes = ["informative", "not_informative"]
    sizes = {"train": 40, "dev": 12, "test": 12}
    processed = base / "processed"; processed.mkdir()
    features = base / "features"
    rows = []
    for split, n in sizes.items():
        labels = np.array([i % 2 for i in range(n)])
        matrix = rng.normal(size=(n, 6)).astype("float32")
        matrix[:, 0] += labels * 2.0  # class signal
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = [f"{split}_{i}" for i in range(n)]
        write_feature_split(features / "text_mpnet" / split, matrix, ids,
                            feature_name="text_mpnet", split=split,
                            extractor_metadata={"extractor": "synthetic"})
        rows += [{"pair_key": k, "source_split": split, "label_index": int(l),
                  "label_name": classes[l]} for k, l in zip(ids, labels)]
    pd.DataFrame(rows).to_csv(processed / "informative_labels.csv", index=False)
    return processed, features


def test_oof_script_writes_models_under_output_dir_not_cwd(tmp_path, monkeypatch, capsys):
    processed, features = _build_inputs(tmp_path)
    work = tmp_path / "cwd"; work.mkdir(); monkeypatch.chdir(work)
    out = tmp_path / "out"
    script = _load_script("run_oof_probabilities")
    code = script.main(["--processed-dir", str(processed), "--features-dir", str(features),
                        "--task", "informative", "--feature", "text_mpnet",
                        "--classifier", "logistic_regression", "--folds", "3",
                        "--output-dir", str(out)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert list((out / "models").glob("*.joblib")), "model must be written under --output-dir/models"
    assert not (work / "results").exists(), "nothing may be written to cwd results/ when --output-dir is set"
    assert json.loads(captured.out)["model_id"]
