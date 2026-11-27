import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.config import load_config, REPO_ROOT
from crisismmd.utils import set_seed, sha256_file
import numpy as np


def test_config_loads_and_has_locked_values():
    cfg = load_config()
    assert cfg["seed"] == 42                                  # D11
    assert cfg["mlp_seeds"] == [42, 43, 44, 45, 46]           # D11
    assert cfg["features"]["text_primary"]["dim"] == 768      # D04
    assert cfg["features"]["image_primary"]["dim"] == 512     # D05
    assert cfg["features"]["image_ablation"]["dim"] == 2048   # D06
    assert cfg["features"]["text_ablation"]["max_features"] == 20000
    assert cfg["evaluation"]["bootstrap_resamples"] == 1000   # D08
    assert cfg["models"]["oof_folds"] == 5                    # D08
    assert cfg["dataset"]["configs"] == ["humanitarian", "informative"]


def test_paths_are_absolute_under_repo():
    cfg = load_config()
    for p in cfg["paths"].values():
        assert Path(p).is_absolute() and str(REPO_ROOT) in p


def test_seed_is_deterministic():
    set_seed(42); a = np.random.rand(3)
    set_seed(42); b = np.random.rand(3)
    assert (a == b).all()


def test_sha256_file(tmp_path):
    f = tmp_path / "x.txt"; f.write_text("abc")
    assert sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
