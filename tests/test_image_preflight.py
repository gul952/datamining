from __future__ import annotations
import sys
from pathlib import Path
import pytest
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.image_features import ImagePreflightError, preflight_image_sample


def _make_images(root: Path, n: int):
    (root / "event").mkdir(parents=True)
    names = []
    for i in range(n):
        Image.new("RGB", (64, 64), (i % 255, 5, 5)).save(root / "event" / f"{i}.jpg")
        names.append(f"data_image/event/{i}.jpg")
    return names


def test_preflight_passes_when_images_decode(tmp_path):
    root = tmp_path / "data_image"
    names = _make_images(root, 12)
    summary = preflight_image_sample(names, image_root=root, sample_size=5)
    assert summary["sampled"] == 5 and summary["usable_fraction"] == 1.0


def test_preflight_fails_clearly_on_wrong_root(tmp_path):
    root = tmp_path / "data_image"
    names = _make_images(root, 12)
    with pytest.raises(ImagePreflightError, match="IMAGE_ROOT"):
        preflight_image_sample(names, image_root=tmp_path / "elsewhere", sample_size=5)


def test_preflight_threshold_and_determinism(tmp_path):
    root = tmp_path / "data_image"
    names = _make_images(root, 10)
    names += [f"data_image/event/missing_{i}.jpg" for i in range(10)]  # half missing
    with pytest.raises(ImagePreflightError):
        preflight_image_sample(names, image_root=root, sample_size=20, min_usable_fraction=0.9)
    ok = preflight_image_sample(names, image_root=root, sample_size=20, min_usable_fraction=0.4)
    again = preflight_image_sample(names, image_root=root, sample_size=20, min_usable_fraction=0.4)
    assert ok == again and ok["usable"] == 10


def test_preflight_rejects_empty_and_bad_arguments(tmp_path):
    with pytest.raises(ImagePreflightError):
        preflight_image_sample([], image_root=tmp_path)
    with pytest.raises(ValueError):
        preflight_image_sample(["a.jpg"], image_root=tmp_path, sample_size=0)
    with pytest.raises(ValueError):
        preflight_image_sample(["a.jpg"], image_root=tmp_path, min_usable_fraction=0)
