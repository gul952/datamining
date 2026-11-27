from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.image_features import preprocess_image


def _bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_rgb_path_is_resolved_and_returned_as_detached_rgb(tmp_path):
    root = tmp_path / "data_image"
    root.mkdir()
    Image.new("RGB", (80, 64), (30, 60, 90)).save(root / "storm.png")

    result = preprocess_image("data_image/storm.png", image_root=root)
    assert result.status == "decoded"
    assert result.quality_status == "usable_dimensions"
    assert result.source_kind == "path"
    assert result.resolved_path == "storm.png"
    assert result.image.mode == "RGB"
    assert result.image.size == (80, 64)
    assert result.image.getpixel((0, 0)) == (30, 60, 90)
    assert result.is_usable
    assert not result.is_tiny


def test_relative_path_without_dataset_prefix_is_supported(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("RGB", (40, 50)).save(root / "one.png")
    result = preprocess_image("one.png", image_root=root)
    assert result.status == "decoded"
    assert result.resolved_path == "one.png"


def test_missing_path_and_missing_file_are_distinct(tmp_path):
    root = tmp_path / "data_image"
    root.mkdir()
    no_input = preprocess_image(None, image_root=root)
    no_file = preprocess_image("event/missing.jpg", image_root=root)
    assert no_input.status == "missing_image"
    assert no_file.status == "missing_file"
    assert no_file.resolved_path == "event/missing.jpg"
    assert no_file.image is None


@pytest.mark.parametrize(
    "unsafe",
    ["../outside.jpg", "event/../../outside.jpg", "/etc/passwd", r"C:\outside.jpg", ""],
)
def test_unsafe_or_empty_path_is_never_opened(tmp_path, unsafe):
    result = preprocess_image(unsafe, image_root=tmp_path)
    if unsafe:
        assert result.status == "unsafe_path"
    else:
        assert result.status == "missing_image"
    assert result.image is None


def test_symlink_escape_is_rejected(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    outside = tmp_path / "outside.jpg"
    Image.new("RGB", (40, 40)).save(outside)
    link = root / "escape.jpg"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks are not available on this platform")
    result = preprocess_image("escape.jpg", image_root=root)
    assert result.status == "unsafe_path"
    assert result.image is None


def test_corrupt_file_is_recorded_without_raising(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    (root / "corrupt.jpg").write_bytes(b"not an image")
    result = preprocess_image("corrupt.jpg", image_root=root)
    assert result.status == "corrupt_or_unreadable"
    assert result.quality_status == "unavailable"
    assert result.image is None


def test_grayscale_image_is_converted_to_rgb(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("L", (50, 45), 120).save(root / "gray.png")
    result = preprocess_image("gray.png", image_root=root)
    assert result.status == "decoded"
    assert result.original_mode == "L"
    assert result.image.mode == "RGB"
    assert result.image.getpixel((0, 0)) == (120, 120, 120)
    assert "converted_l_to_rgb" in result.notes


def test_rgba_alpha_is_composited_on_white():
    image = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    image.putpixel((0, 0), (255, 0, 0, 128))
    result = preprocess_image(image)
    assert result.status == "decoded"
    assert result.original_mode == "RGBA"
    assert result.image.mode == "RGB"
    pixel = result.image.getpixel((0, 0))
    assert pixel[0] >= 254
    assert 126 <= pixel[1] <= 129
    assert 126 <= pixel[2] <= 129
    assert "alpha_composited_on_white" in result.notes


def test_palette_transparency_is_composited_on_white():
    palette = Image.new("P", (36, 36), 0)
    palette.putpalette([255, 0, 0] + [0, 0, 0] * 255)
    palette.info["transparency"] = 0
    result = preprocess_image(palette)
    assert result.status == "decoded"
    assert result.image.mode == "RGB"
    assert result.image.getpixel((0, 0)) == (255, 255, 255)


def test_pil_image_is_copied_without_mutating_source():
    source = Image.new("L", (45, 45), 75)
    result = preprocess_image(source)
    assert result.status == "decoded"
    assert result.image.mode == "RGB"
    assert source.mode == "L"
    assert source.getpixel((0, 0)) == 75


def test_huggingface_bytes_payload_is_supported_and_takes_precedence(tmp_path):
    encoded = _bytes(Image.new("RGB", (42, 43), (1, 2, 3)))
    result = preprocess_image(
        {"bytes": encoded, "path": "does-not-exist.jpg"},
        image_root=tmp_path,
    )
    assert result.status == "decoded"
    assert result.source_kind == "huggingface_bytes"
    assert result.image.size == (42, 43)
    assert result.image.getpixel((0, 0)) == (1, 2, 3)


def test_huggingface_path_payload_is_supported(tmp_path):
    root = tmp_path / "data_image"
    (root / "event").mkdir(parents=True)
    Image.new("RGB", (42, 43)).save(root / "event" / "item.png")
    result = preprocess_image(
        {"bytes": None, "path": "data_image/event/item.png"},
        image_root=root,
    )
    assert result.status == "decoded"
    assert result.source_kind == "huggingface_path"
    assert result.resolved_path == "event/item.png"


def test_empty_huggingface_record_is_missing_image():
    result = preprocess_image({"bytes": None, "path": None})
    assert result.status == "missing_image"
    assert result.image is None


def test_raw_encoded_bytes_are_supported():
    encoded = _bytes(Image.new("RGB", (40, 44), (10, 20, 30)))
    result = preprocess_image(encoded)
    assert result.status == "decoded"
    assert result.source_kind == "bytes"
    assert result.image.size == (40, 44)


def test_tiny_image_is_flagged_but_not_filtered():
    image = Image.new("RGB", (20, 40), (1, 2, 3))
    result = preprocess_image(image)
    assert result.status == "decoded"
    assert result.quality_status == "tiny"
    assert result.min_dimension == 20
    assert result.image is not None
    assert result.is_usable
    assert result.is_tiny


def test_custom_tiny_threshold_is_respected():
    image = Image.new("RGB", (40, 40))
    assert preprocess_image(image, tiny_threshold=32).quality_status == "usable_dimensions"
    assert preprocess_image(image, tiny_threshold=41).quality_status == "tiny"


@pytest.mark.parametrize("threshold", [0, -1, True, 1.5])
def test_invalid_tiny_threshold_fails_fast(threshold):
    with pytest.raises(ValueError, match="tiny_threshold"):
        preprocess_image(None, tiny_threshold=threshold)


@pytest.mark.parametrize("source", [123, object()])
def test_unsupported_source_has_structured_status(source):
    result = preprocess_image(source)
    assert result.status == "unsupported_source"
    assert result.image is None


def test_exif_orientation_is_applied_before_dimension_reporting():
    # Orientation 6 means 90 degrees clockwise: stored 60x30 becomes 30x60.
    image = Image.new("RGB", (60, 30))
    exif = image.getexif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    result = preprocess_image(buffer.getvalue())
    assert result.status == "decoded"
    assert result.width == 30
    assert result.height == 60


def test_output_image_is_independent_of_closed_input_file(tmp_path):
    path = tmp_path / "image.png"
    Image.new("RGB", (45, 45), (8, 9, 10)).save(path)
    result = preprocess_image(path, image_root=tmp_path)
    path.unlink()
    assert result.image.getpixel((0, 0)) == (8, 9, 10)


def test_absolute_path_inside_image_root_is_supported(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    image_path = root / "absolute.png"
    Image.new("RGB", (45, 45), (11, 12, 13)).save(image_path)
    result = preprocess_image(image_path, image_root=root)
    assert result.status == "decoded"
    assert result.resolved_path == "absolute.png"


def test_absolute_path_outside_image_root_is_rejected(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    outside = tmp_path / "outside.png"
    Image.new("RGB", (45, 45)).save(outside)
    result = preprocess_image(outside, image_root=root)
    assert result.status == "unsafe_path"
