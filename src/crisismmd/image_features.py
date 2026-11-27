"""Image loading and RGB preprocessing (4A), plus model extractors added later."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

DEFAULT_TINY_THRESHOLD = 32
DATASET_IMAGE_PREFIX = "data_image"


@dataclass(frozen=True)
class ImagePreprocessResult:
    """One input image's decoded RGB image and non-destructive quality metadata."""

    image: Any | None
    status: str
    quality_status: str
    source_kind: str
    resolved_path: str | None
    original_mode: str | None
    image_format: str | None
    width: int | None
    height: int | None
    min_dimension: int | None
    tiny_threshold: int
    notes: tuple[str, ...]

    @property
    def is_usable(self) -> bool:
        """True when an RGB image was decoded, including tiny-image candidates."""
        return self.image is not None and self.status == "decoded"

    @property
    def is_tiny(self) -> bool:
        return self.quality_status == "tiny"


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _validate_tiny_threshold(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("tiny_threshold must be a positive integer")
    return value


def _safe_relative_path(value: Any) -> PurePosixPath | None:
    """Normalise a dataset path while rejecting absolute paths and traversal."""
    if _missing(value):
        return None
    raw = str(value).strip().replace("\\", "/")
    posix = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        return None
    if not posix.parts or any(part in ("", ".", "..") for part in posix.parts):
        return None
    parts = list(posix.parts)
    if parts and parts[0] == DATASET_IMAGE_PREFIX:
        parts = parts[1:]
    if not parts:
        return None
    return PurePosixPath(*parts)


def _open_image(source: Any):
    """Open a path/byte/PIL source and return a detached RGB image plus metadata."""
    from PIL import Image, ImageOps

    image_format = None
    if isinstance(source, Image.Image):
        opened = source.copy()
        image_format = source.format
    elif isinstance(source, (bytes, bytearray, memoryview)):
        with Image.open(BytesIO(bytes(source))) as handle:
            handle.load()
            opened = handle.copy()
            image_format = handle.format
    elif isinstance(source, (str, Path)):
        with Image.open(source) as handle:
            handle.load()
            opened = handle.copy()
            image_format = handle.format
    else:
        raise TypeError(
            "Unsupported image source. Expected a dataset path, bytes, PIL image, "
            "or Hugging Face image dictionary containing path/bytes."
        )

    source_mode = opened.mode
    oriented = ImageOps.exif_transpose(opened)
    notes: list[str] = []
    if oriented.mode in ("RGBA", "LA") or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
        notes.append("alpha_composited_on_white")
        rgba.close()
        background.close()
    else:
        rgb = oriented.convert("RGB")
        if source_mode != "RGB":
            notes.append(f"converted_{source_mode.lower()}_to_rgb")
    if oriented is not opened:
        try:
            oriented.close()
        except Exception:
            pass
    try:
        opened.close()
    except Exception:
        pass
    return rgb, source_mode, image_format, tuple(notes)


def _failed_result(
    *,
    status: str,
    source_kind: str,
    tiny_threshold: int,
    resolved_path: str | None = None,
    notes: tuple[str, ...] = (),
) -> ImagePreprocessResult:
    return ImagePreprocessResult(
        image=None,
        status=status,
        quality_status="unavailable",
        source_kind=source_kind,
        resolved_path=resolved_path,
        original_mode=None,
        image_format=None,
        width=None,
        height=None,
        min_dimension=None,
        tiny_threshold=tiny_threshold,
        notes=notes,
    )


def preprocess_image(
    image_source: Any,
    *,
    image_root: str | Path = "data_image",
    tiny_threshold: int = DEFAULT_TINY_THRESHOLD,
) -> ImagePreprocessResult:
    """Resolve and convert one image to detached RGB without filtering its row.

    Accepted inputs:
      * dataset-relative path (optionally prefixed by data_image/);
      * PIL image object;
      * encoded image bytes;
      * Hugging Face image dictionary containing bytes and/or path.

    Paths are resolved below image_root. Absolute paths are accepted only
    when the resolved target is within that root. Traversal and symlink escapes
    are rejected. When both bytes and path appear in a Hugging Face record,
    in-memory bytes take precedence.

    Alpha/transparency is composited on white. Grayscale, palette and other
    decodable modes are converted to RGB. EXIF orientation is applied before
    dimensions are measured. Tiny means the shorter side is below 32 pixels by
    default; tiny decoded images are still returned and never filtered.
    """
    threshold = _validate_tiny_threshold(tiny_threshold)
    root = Path(image_root).expanduser().resolve()
    source_kind = "unknown"
    resolved_path: str | None = None
    payload = image_source

    if isinstance(image_source, Mapping):
        payload_bytes = image_source.get("bytes")
        payload_path = image_source.get("path")
        if payload_bytes is not None:
            payload = payload_bytes
            source_kind = "huggingface_bytes"
        elif not _missing(payload_path):
            payload = payload_path
            source_kind = "huggingface_path"
        else:
            return _failed_result(
                status="missing_image", source_kind="huggingface_record",
                tiny_threshold=threshold,
            )
    elif isinstance(image_source, (bytes, bytearray, memoryview)):
        source_kind = "bytes"
    else:
        try:
            from PIL import Image
            is_pil = isinstance(image_source, Image.Image)
        except ImportError:
            is_pil = False
        if is_pil:
            source_kind = "pil_image"
        elif isinstance(image_source, (str, Path)):
            source_kind = "path"
        elif image_source is None:
            return _failed_result(
                status="missing_image", source_kind="missing",
                tiny_threshold=threshold,
            )
        else:
            return _failed_result(
                status="unsupported_source", source_kind=type(image_source).__name__,
                tiny_threshold=threshold,
                notes=("unsupported_input_type",),
            )

    if isinstance(payload, (str, Path)):
        if _missing(payload):
            return _failed_result(
                status="missing_image", source_kind=source_kind,
                tiny_threshold=threshold,
            )
        raw_path = Path(payload).expanduser()
        if raw_path.is_absolute():
            candidate = raw_path.resolve()
        else:
            relative = _safe_relative_path(payload)
            if relative is None:
                return _failed_result(
                    status="unsafe_path", source_kind=source_kind,
                    tiny_threshold=threshold,
                )
            candidate = (root / Path(*relative.parts)).resolve()
        if candidate == root or root not in candidate.parents:
            return _failed_result(
                status="unsafe_path", source_kind=source_kind,
                tiny_threshold=threshold,
            )
        resolved_path = candidate.relative_to(root).as_posix()
        if not candidate.is_file():
            return _failed_result(
                status="missing_file", source_kind=source_kind,
                tiny_threshold=threshold, resolved_path=resolved_path,
            )
        payload = candidate

    try:
        rgb, original_mode, image_format, notes = _open_image(payload)
    except (OSError, ValueError, SyntaxError):
        return _failed_result(
            status="corrupt_or_unreadable", source_kind=source_kind,
            tiny_threshold=threshold, resolved_path=resolved_path,
            notes=("image_decode_failed",),
        )
    except TypeError:
        return _failed_result(
            status="unsupported_source", source_kind=source_kind,
            tiny_threshold=threshold, resolved_path=resolved_path,
            notes=("unsupported_image_payload",),
        )
    except Exception:
        return _failed_result(
            status="corrupt_or_unreadable", source_kind=source_kind,
            tiny_threshold=threshold, resolved_path=resolved_path,
            notes=("image_decode_failed",),
        )

    width, height = rgb.size
    if width < 1 or height < 1:
        rgb.close()
        return _failed_result(
            status="corrupt_or_unreadable", source_kind=source_kind,
            tiny_threshold=threshold, resolved_path=resolved_path,
            notes=("invalid_zero_dimension",),
        )
    min_dimension = min(width, height)
    quality_status = "tiny" if min_dimension < threshold else "usable_dimensions"
    return ImagePreprocessResult(
        image=rgb,
        status="decoded",
        quality_status=quality_status,
        source_kind=source_kind,
        resolved_path=resolved_path,
        original_mode=original_mode,
        image_format=image_format,
        width=width,
        height=height,
        min_dimension=min_dimension,
        tiny_threshold=threshold,
        notes=notes,
    )
