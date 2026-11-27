"""Load configs/config.yaml and resolve project paths (D20)."""
from __future__ import annotations
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Return the config dict. Paths in cfg['paths'] are made absolute under the repo root."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: str((REPO_ROOT / v).resolve()) for k, v in cfg["paths"].items()}
    return cfg


def ensure_dirs(cfg: dict) -> None:
    """Create output directories (not the raw image dir)."""
    for key, p in cfg["paths"].items():
        if key != "images":
            Path(p).mkdir(parents=True, exist_ok=True)
