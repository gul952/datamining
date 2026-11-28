"""D05 common-row selection: invalid-image pairs are removed from every configuration."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.common_rows import (CommonRowsError, compute_common_rows, load_common_rows, resolve_excluded_pairs,
                                   write_common_rows)
from crisismmd.data import EXPECTED_LABEL_NAMES
from crisismmd.feature_store import write_feature_split

REPO = Path(__file__).resolve().parents[1]
INF = EXPECTED_LABEL_NAMES["informative"]
SIZES = {"train": 40, "dev": 12, "test": 12}
BAD = {"train": {3: "missing_file", 7: "corrupt_or_unreadable"}, "dev": {1: "missing_image"}, "test": {}}


def _keys(split):
    return [f"{ {'train': 'tr', 'dev': 'dv', 'test': 'te'}[split] }{i:03d}" for i in range(SIZES[split])]


def _sidecar(folder: Path, split: str, resnet_extra_bad: tuple[int, ...] = ()):
    rows = []
    for i, key in enumerate(_keys(split)):
        bad = BAD[split].get(i)
        if i in resnet_extra_bad:
            bad = "corrupt_or_unreadable"
        rows.append({"pair_key": key, "image_status": bad or "decoded", "feature_status": "preprocess_failed" if bad else "encoded"})
    (folder).mkdir(parents=True, exist_ok=True)
    (folder / "image_status.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture()
def workspace(tmp_path):
    feats, processed = tmp_path / "features", tmp_path / "processed"
    processed.mkdir()
    rng = np.random.default_rng(0)
    for name, dim in (("text_mpnet", 8), ("image_clip", 6), ("image_resnet50", 10)):
        for split in SIZES:
            m = rng.normal(size=(SIZES[split], dim)).astype("float32")
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            folder = feats / name / split
            write_feature_split(folder, m, _keys(split), feature_name=name, split=split, extractor_metadata={"extractor": name})
            if name.startswith("image_"):
                _sidecar(folder, split)
    rows = [{"pair_key": k, "source_split": s, "label_index": i % 2, "label_name": INF[i % 2]}
            for s in SIZES for i, k in enumerate(_keys(s))]
    pd.DataFrame(rows).to_csv(processed / "informative_labels.csv", index=False)
    return tmp_path, feats, processed


def test_compute_lists_every_invalid_pair_with_reason_and_counts(workspace):
    _, feats, _ = workspace
    out = compute_common_rows(feats)
    assert out["splits"]["train"]["excluded_pair_keys"] == ["tr003", "tr007"]
    assert out["splits"]["train"]["reason_counts"] == {"corrupt_or_unreadable": 1, "missing_file": 1}
    assert out["splits"]["dev"]["n_excluded"] == 1 and out["splits"]["test"]["n_excluded"] == 0
    assert out["splits"]["train"]["n_pairs"] == 40


def test_pair_invalid_in_any_image_extractor_is_dropped_from_all(workspace):
    _, feats, _ = workspace
    _sidecar(feats / "image_resnet50" / "test", "test", resnet_extra_bad=(2,))
    assert compute_common_rows(feats)["splits"]["test"]["excluded_pair_keys"] == ["te002"]


def test_too_many_invalid_pairs_or_missing_inputs_fail_loudly(workspace, tmp_path):
    _, feats, _ = workspace
    with pytest.raises(CommonRowsError, match="invalid images"):
        compute_common_rows(feats, max_excluded_fraction=0.01)
    with pytest.raises(CommonRowsError, match="No image feature folders"):
        compute_common_rows(tmp_path / "empty")
    (feats / "image_clip" / "dev" / "image_status.jsonl").unlink()
    with pytest.raises(CommonRowsError, match="Missing image status sidecar"):
        compute_common_rows(feats)


def test_write_load_roundtrip_and_tamper_detection(workspace):
    _, feats, _ = workspace
    path = feats / "common_rows.json"
    write_common_rows(path, feats)
    loaded = load_common_rows(path)
    assert loaded["train"] == {"tr003", "tr007"} and loaded["test"] == set()
    assert resolve_excluded_pairs(feats) == {"tr003", "tr007", "dv001"}
    payload = json.loads(path.read_text())
    payload["splits"]["train"]["excluded_pair_keys"] = ["tr003"]
    path.write_text(json.dumps(payload))
    with pytest.raises(CommonRowsError, match="count/hash"):
        load_common_rows(path)


def test_resolve_returns_none_without_file_and_errors_on_bad_explicit_path(workspace):
    _, feats, _ = workspace
    assert resolve_excluded_pairs(feats) is None
    with pytest.raises(CommonRowsError):
        resolve_excluded_pairs(feats, feats / "nope.json")


def test_contract_drops_excluded_pairs_identically_for_text_and_image(workspace):
    from crisismmd.experiment import build_experiment_contract
    _, feats, processed = workspace
    frame = pd.read_csv(processed / "informative_labels.csv", dtype={"pair_key": str})
    labels = {s: frame[frame.source_split == s] for s in SIZES}
    ids = {s: _keys(s) for s in SIZES}
    excluded = {"tr003", "tr007", "dv001"}
    c_text = build_experiment_contract("informative", "text_mpnet", "logistic_regression", labels, ids, excluded_pair_ids=excluded)
    c_img = build_experiment_contract("informative", "image_clip", "logistic_regression", labels, ids, excluded_pair_ids=excluded)
    for split in SIZES:
        assert c_text["splits"][split]["row_indices"] == c_img["splits"][split]["row_indices"]
    assert c_text["splits"]["train"]["labelled_row_count"] == 38 and c_text["splits"]["train"]["d05_excluded_labelled_rows"] == 2
    assert 3 not in c_text["splits"]["train"]["row_indices"] and c_text["common_row_policy"] == "d05_drop_invalid_image_pairs"
    base = build_experiment_contract("informative", "text_mpnet", "logistic_regression", labels, ids)
    assert base["splits"]["train"]["labelled_row_count"] == 40 and base["common_row_policy"] == "none_applied"


def test_cli_contract_picks_up_common_rows_by_default(workspace):
    tmp, feats, processed = workspace
    script = lambda *extra: subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_experiment_contract.py"), "--task", "informative", "--feature", "text_mpnet",
         "--classifier", "logistic_regression", "--features-dir", str(feats), "--processed-dir", str(processed),
         "--output-dir", str(tmp / "out"), *extra], capture_output=True, text=True, cwd=REPO)
    before = script(); assert before.returncode == 0, before.stderr
    assert subprocess.run([sys.executable, str(REPO / "scripts" / "build_common_rows.py"), "--features-dir", str(feats)],
                          capture_output=True, text=True, cwd=REPO).returncode == 0
    after = script(); assert after.returncode == 0, after.stderr
    contract = json.loads(next((tmp / "out").rglob("experiment_contract.json")).read_text())
    assert contract["common_row_policy"] == "d05_drop_invalid_image_pairs"
    assert contract["splits"]["train"]["labelled_row_count"] == 38 and contract["splits"]["dev"]["labelled_row_count"] == 11


def _run(script, *args):
    return subprocess.run([sys.executable, str(REPO / "scripts" / script), *map(str, args)], capture_output=True, text=True, cwd=REPO)


def test_end_to_end_text_and_image_use_identical_rows_through_evaluation(workspace):
    tmp, feats, processed = workspace
    assert _run("build_common_rows.py", "--features-dir", feats).returncode == 0
    results = tmp / "results"
    for feature in ("text_mpnet", "image_clip"):
        r = _run("run_oof_probabilities.py", "--task", "informative", "--feature", feature, "--classifier", "logistic_regression",
                 "--features-dir", feats, "--processed-dir", processed, "--output-dir", results, "--folds", "3")
        assert r.returncode == 0, r.stderr
    sizes = {}
    for feature in ("text_mpnet", "image_clip"):
        model = f"informative__{feature}__logistic_regression"
        assert [np.load(results / "probabilities" / f"{model}_{s}.npy").shape[0] for s in ("train_oof", "dev", "test")] == [38, 11, 12]
        r = _run("evaluate_probabilities.py", "--task", "informative", "--model-id", model, "--split", "dev", "--processed-dir", processed,
                 "--results-dir", results, "--features-dir", feats, "--bootstrap", "20")
        assert r.returncode == 0, r.stderr
        sizes[feature] = json.loads(r.stdout)["n_samples"]
    assert sizes == {"text_mpnet": 11, "image_clip": 11}
    # Evaluating without the exclusion list must fail loudly instead of silently misaligning labels.
    bad = _run("evaluate_probabilities.py", "--task", "informative", "--model-id", "informative__text_mpnet__logistic_regression",
               "--split", "dev", "--processed-dir", processed, "--results-dir", results, "--features-dir", tmp / "no_common_rows",
               "--bootstrap", "20")
    assert bad.returncode == 1 and "order differs" in bad.stderr
    cov = _run("verify_ablation_coverage.py", "--processed-dir", processed, "--features-dir", feats, "--results-dir", results,
               "--tasks", "informative", "--features", "text_mpnet", "image_clip", "--classifiers", "logistic_regression")
    assert cov.returncode == 0 and json.loads(cov.stdout)["status"] == "complete", cov.stderr


# ---- D10/D41: median-of-N timing does not change models or probabilities -------------------------------
def _toy(n=90, d=6, seed=3):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = rng.normal(size=(n, d)); X[:, 0] += y
    return X, y


def test_logistic_regression_timing_repeats_report_median_and_keep_probabilities():
    from crisismmd.models import train_logistic_regression_baseline
    X, y = _toy(); cls = ["a", "b", "c"]; w = {"a": 1.0, "b": 1.0, "c": 1.0}
    kw = dict(class_order=cls, train_class_weights=w, seed=1)
    one = train_logistic_regression_baseline(X[:60], y[:60], X[60:75], y[60:75], X[75:], timing_repeats=1, **kw)
    three = train_logistic_regression_baseline(X[:60], y[:60], X[60:75], y[60:75], X[75:], timing_repeats=3, **kw)
    meta = three["metadata"]
    assert np.allclose(one["test_probabilities"], three["test_probabilities"])
    assert meta["timing_repeats"] == 3 and len(meta["final_fit_time_s_runs"]) == 3 and len(meta["test_predict_time_s_runs"]) == 3
    assert meta["final_fit_time_s"] == pytest.approx(float(np.median(meta["final_fit_time_s_runs"])))
    assert meta["test_predict_time_s"] == pytest.approx(float(np.median(meta["test_predict_time_s_runs"])))
    with pytest.raises(Exception, match="timing_repeats"):
        train_logistic_regression_baseline(X[:60], y[:60], X[60:75], y[60:75], X[75:], timing_repeats=0, **kw)


def test_mlp_timing_repeats_report_per_seed_median_and_keep_probabilities():
    from crisismmd.models import train_mlp_baseline
    X, y = _toy(); cls = ["a", "b", "c"]; w = {"a": 1.0, "b": 1.0, "c": 1.0}
    kw = dict(class_order=cls, train_class_weights=w, hidden_grid=[8], learning_rate_grid=[0.01], seeds=[42, 43], max_epochs=3, patience=2, batch_size=32)
    one = train_mlp_baseline(X[:60], y[:60], X[60:75], y[60:75], X[75:], timing_repeats=1, **kw)
    three = train_mlp_baseline(X[:60], y[:60], X[60:75], y[60:75], X[75:], timing_repeats=3, **kw)
    meta = three["metadata"]
    assert np.allclose(one["test_probabilities"], three["test_probabilities"])
    for seed, runs in meta["final_fit_time_s_runs_by_seed"].items():
        assert len(runs) == 3 and meta["final_fit_time_s_by_seed"][seed] == pytest.approx(float(np.median(runs)))
