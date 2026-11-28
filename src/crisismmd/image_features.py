"""Image loading and RGB preprocessing (4A), plus model extractors added later."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

DEFAULT_TINY_THRESHOLD = 32
DEFAULT_CLIP_MODEL_NAME = "ViT-B-32-quickgelu"
DEFAULT_CLIP_PRETRAINED = "openai"
DEFAULT_CLIP_DIM = 512
DEFAULT_RESNET_WEIGHTS = "IMAGENET1K_V2"
DEFAULT_RESNET_DIM = 2048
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


class ImagePreflightError(RuntimeError):
    """Raised when a sample of images cannot be decoded, so extraction should not start."""


def preflight_image_sample(
    image_sources: Any,
    *,
    image_root: str | Path = "data_image",
    sample_size: int = 200,
    min_usable_fraction: float = 0.9,
    seed: int = 42,
) -> dict[str, Any]:
    """Decode a deterministic sample of images before a long extraction run.

    A wrong image_root or a failed image download otherwise turns every row into a
    zero vector after hours of GPU time. The sample is drawn with a fixed seed, so the
    same rows are checked on every run. Raises ImagePreflightError when fewer than
    min_usable_fraction of the sampled rows decode.
    """
    import random
    from collections import Counter

    sources = list(image_sources)
    if not sources:
        raise ImagePreflightError("No image sources were provided for the preflight check.")
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    if not 0.0 < min_usable_fraction <= 1.0:
        raise ValueError("min_usable_fraction must be in (0, 1]")
    count = min(int(sample_size), len(sources))
    indices = sorted(random.Random(seed).sample(range(len(sources)), count))
    statuses: Counter[str] = Counter()
    failed_examples: list[str] = []
    for index in indices:
        result = preprocess_image(sources[index], image_root=image_root)
        statuses[result.status] += 1
        if not result.is_usable and len(failed_examples) < 3:
            failed_examples.append(f"{sources[index]!r} -> {result.status}")
    usable = statuses.get("decoded", 0)
    fraction = usable / count
    summary = {
        "sampled": count, "usable": usable, "usable_fraction": fraction,
        "status_counts": dict(sorted(statuses.items())), "seed": seed,
        "image_root": str(image_root), "min_usable_fraction": min_usable_fraction,
    }
    if fraction < min_usable_fraction:
        raise ImagePreflightError(
            f"Only {usable}/{count} sampled images decoded ({fraction:.1%}); required "
            f"{min_usable_fraction:.0%}. image_root={str(image_root)!r}. "
            f"Status counts: {summary['status_counts']}. Examples: {failed_examples}. "
            "Check IMAGE_ROOT and that the image download finished before extracting."
        )
    return summary


def _image_sources_list(image_sources: Any) -> list[Any]:
    """Treat common scalar image payloads as one row; otherwise consume an iterable."""
    if (
        image_sources is None
        or isinstance(image_sources, (str, Path, bytes, bytearray, memoryview, Mapping))
        or (
            hasattr(image_sources, "mode")
            and hasattr(image_sources, "size")
            and hasattr(image_sources, "copy")
        )
    ):
        return [image_sources]
    try:
        return list(image_sources)
    except TypeError:
        return [image_sources]


def _detect_clip_device(preferred: str | None = None) -> str:
    """Select CUDA, Apple MPS or CPU unless the caller supplies a device."""
    if preferred is not None:
        if not isinstance(preferred, str) or not preferred.strip():
            raise ValueError("device must be a non-empty device string or None")
        return preferred.strip()
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for CLIP inference. Install requirements.txt and "
            "run neural extraction in the Colab environment."
        ) from exc
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _load_clip_encoder(
    model_name: str,
    pretrained: str,
    device: str,
):
    """Load an OpenCLIP image encoder and its validation transform."""
    try:
        import open_clip
    except ImportError as exc:
        raise RuntimeError(
            "open_clip_torch is not installed. Install requirements.txt in Colab."
        ) from exc
    try:
        model, _train_transform, validation_transform = (
            open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
            )
        )
        model = model.to(device)
        model.eval()
        return model, validation_transform
    except Exception as exc:
        raise RuntimeError(
            f"Could not load OpenCLIP model={model_name!r}, pretrained={pretrained!r} "
            f"on device={device!r}. Check the Colab model cache, internet access "
            "and available memory."
        ) from exc


def _clip_to_numpy(value: Any):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _normalise_feature_rows(matrix):
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(
        matrix,
        norms,
        out=np.zeros_like(matrix, dtype=np.float32),
        where=norms > 0,
    )


def extract_clip_embeddings(
    image_sources: Any,
    *,
    model: Any | None = None,
    preprocess: Any | None = None,
    model_name: str = DEFAULT_CLIP_MODEL_NAME,
    pretrained: str = DEFAULT_CLIP_PRETRAINED,
    batch_size: int = 32,
    device: str | None = None,
    normalize: bool = True,
    expected_dim: int = DEFAULT_CLIP_DIM,
    image_root: str | Path = "data_image",
    tiny_threshold: int = DEFAULT_TINY_THRESHOLD,
    return_metadata: bool = False,
):
    """Extract row-aligned, L2-normalised CLIP image embeddings.

    Inputs may be dataset paths, PIL images, encoded bytes, or Hugging Face
    image dictionaries. Every source is first passed through preprocess_image.
    Missing/unreadable/unsafe inputs retain their row as an all-zero vector and
    receive structured per-row status metadata; the shared valid-pair selection
    stage later applies D05 consistently across all configurations. Tiny but
    successfully decoded images are still encoded and flagged in metadata.

    Model loading is lazy: no CLIP weights or accelerator runtime are loaded if
    all rows are invalid. When a real model is requested, OpenCLIP supplies the
    image transform, model is set to eval mode, and inference runs in torch
    inference_mode. Tests may inject a fake model and preprocessing callable to
    exercise batching and the 512-d contract without downloading weights.

    Returns an (n_rows, expected_dim) float32 matrix. With return_metadata=True,
    also returns timing, row-status counts, and valid original row indices.
    """
    import time
    import numpy as np

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim < 1:
        raise ValueError("expected_dim must be a positive integer")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(pretrained, str) or not pretrained.strip():
        raise ValueError("pretrained must be a non-empty string")
    if model is not None and not callable(preprocess):
        raise ValueError(
            "When injecting a CLIP model for tests, also supply its preprocessing callable."
        )

    sources = _image_sources_list(image_sources)
    count = len(sources)
    output = np.zeros((count, expected_dim), dtype=np.float32)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    loaded_model = model
    image_transform = preprocess
    selected_device = (
        str(device) if device is not None
        else (str(getattr(model, "device", "injected")) if model is not None else None)
    )
    encoded_count = 0
    valid_row_indices: list[int] = []
    image_status_counts: dict[str, int] = {}
    quality_status_counts: dict[str, int] = {}
    encoded_batch_count = 0

    for offset in range(0, count, batch_size):
        batch_sources = sources[offset : offset + batch_size]
        batch_rows: list[int] = []
        batch_tensors: list[Any] = []
        decoded_images: list[Any] = []

        for local_index, source in enumerate(batch_sources):
            row_index = offset + local_index
            result = preprocess_image(
                source,
                image_root=image_root,
                tiny_threshold=tiny_threshold,
            )
            image_status_counts[result.status] = image_status_counts.get(result.status, 0) + 1
            quality_status_counts[result.quality_status] = (
                quality_status_counts.get(result.quality_status, 0) + 1
            )
            row = {
                "row_index": row_index,
                "image_status": result.status,
                "quality_status": result.quality_status,
                "feature_status": "not_encoded",
                "source_kind": result.source_kind,
                "resolved_path": result.resolved_path,
                "width": result.width,
                "height": result.height,
                "original_mode": result.original_mode,
                "image_format": result.image_format,
                "notes": list(result.notes),
            }
            rows.append(row)

            if not result.is_usable:
                continue
            if loaded_model is None:
                try:
                    selected_device = _detect_clip_device(device)
                    loaded_model, image_transform = _load_clip_encoder(
                        model_name, pretrained, selected_device
                    )
                except Exception:
                    try:
                        result.image.close()
                    except Exception:
                        pass
                    raise
            if image_transform is None:
                try:
                    result.image.close()
                except Exception:
                    pass
                raise RuntimeError("OpenCLIP did not provide an image preprocessing transform.")

            try:
                transformed = image_transform(result.image)
                if transformed is None:
                    raise ValueError("CLIP image transform returned None")
            except Exception:
                row["feature_status"] = "preprocess_failed"
                row["notes"].append("clip_transform_failed")
                try:
                    result.image.close()
                except Exception:
                    pass
                continue

            batch_rows.append(row_index)
            batch_tensors.append(transformed)
            decoded_images.append(result.image)

        if not batch_rows:
            continue

        try:
            if loaded_model is None:
                selected_device = _detect_clip_device(device)
                loaded_model, image_transform = _load_clip_encoder(
                    model_name, pretrained, selected_device
                )
            if loaded_model is None or not callable(getattr(loaded_model, "encode_image", None)):
                raise ValueError("CLIP model must expose a callable encode_image method.")

            if model is None:
                import torch

                image_batch = torch.stack(batch_tensors).to(selected_device)
                with torch.inference_mode():
                    raw_features = loaded_model.encode_image(image_batch)
            else:
                image_batch = np.stack(
                    [_clip_to_numpy(value) for value in batch_tensors], axis=0
                )
                raw_features = loaded_model.encode_image(image_batch)

            features = _clip_to_numpy(raw_features)
            if features.ndim != 2 or features.shape[0] != len(batch_rows):
                raise ValueError(
                    f"CLIP batch {offset // batch_size} returned shape {features.shape}; "
                    f"expected ({len(batch_rows)}, embedding_dim)."
                )
            try:
                features = np.asarray(features, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError("CLIP output is not numeric.") from exc
            if not np.isfinite(features).all():
                raise ValueError(
                    f"CLIP batch {offset // batch_size} contains NaN or infinite values."
                )
            if features.shape[1] != expected_dim:
                raise ValueError(
                    f"CLIP produced {features.shape[1]} dimensions; expected {expected_dim}."
                )
            if normalize:
                features = _normalise_feature_rows(features)

            output[batch_rows] = features
            for row_index in batch_rows:
                rows[row_index]["feature_status"] = "encoded"
                valid_row_indices.append(row_index)
            encoded_count += len(batch_rows)
            encoded_batch_count += 1
        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"CLIP image encoding failed for batch {offset // batch_size}. "
                "Check model/device memory and the OpenCLIP installation."
            ) from exc
        finally:
            for image in decoded_images:
                try:
                    image.close()
                except Exception:
                    pass

    total_time = time.perf_counter() - started
    metadata = {
        "model_name": model_name,
        "pretrained": pretrained,
        "device": selected_device or "not_loaded_no_valid_images",
        "row_count": count,
        "encoded_row_count": encoded_count,
        "invalid_row_count": count - encoded_count,
        "tiny_decoded_row_count": quality_status_counts.get("tiny", 0),
        "valid_row_indices": valid_row_indices,
        "image_status_counts": dict(sorted(image_status_counts.items())),
        "quality_status_counts": dict(sorted(quality_status_counts.items())),
        "rows": rows,
        "embedding_dim": expected_dim,
        "dtype": "float32",
        "l2_normalized": bool(normalize),
        "batch_size": batch_size,
        "encoded_batch_count": encoded_batch_count,
        "total_time_s": round(total_time, 6),
        "time_per_input_ms": round(total_time * 1000 / count, 6) if count else None,
        "time_per_encoded_image_ms": (
            round(total_time * 1000 / encoded_count, 6) if encoded_count else None
        ),
        "tiny_threshold_pixels": tiny_threshold,
    }
    return (output, metadata) if return_metadata else output


def _load_resnet50_encoder(
    weights_name: str,
    device: str,
):
    """Load the Torchvision ResNet-50 pooled feature extractor and its transform."""
    try:
        import torch
        from torchvision.models import ResNet50_Weights, resnet50
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Torchvision are required for ResNet-50 inference. "
            "Install requirements.txt and run neural extraction in Colab."
        ) from exc
    try:
        if not hasattr(ResNet50_Weights, weights_name):
            raise ValueError(f"Unknown ResNet-50 weights enum: {weights_name}")
        weights = getattr(ResNet50_Weights, weights_name)
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        model = model.to(device)
        model.eval()
        return model, weights.transforms()
    except Exception as exc:
        raise RuntimeError(
            f"Could not load Torchvision ResNet-50 with weights={weights_name!r} "
            f"on device={device!r}. Check the Colab model cache, Torch/Torchvision "
            "compatibility and available memory."
        ) from exc


def extract_resnet50_embeddings(
    image_sources: Any,
    *,
    model: Any | None = None,
    preprocess: Any | None = None,
    weights_name: str = DEFAULT_RESNET_WEIGHTS,
    batch_size: int = 32,
    device: str | None = None,
    normalize: bool = True,
    expected_dim: int = DEFAULT_RESNET_DIM,
    image_root: str | Path = "data_image",
    tiny_threshold: int = DEFAULT_TINY_THRESHOLD,
    return_metadata: bool = False,
):
    """Extract row-aligned 2048-d ImageNet ResNet-50 pooled features.

    The same 4A image resolver/RGB policy used by CLIP is applied. The default
    model is Torchvision ResNet-50 with the explicit IMAGENET1K_V2 weights;
    its classification head is replaced by Identity so forward() returns the
    2048-dimensional global-average-pooled representation. The corresponding
    weights.transforms() callable provides the expected resize/crop/normalise
    preprocessing.

    Invalid image rows remain in their original position as all-zero vectors
    and are described in per-row metadata. Tiny decoded images are retained
    and encoded, with their tiny status recorded; the common D05 row selection
    is performed downstream. Model weights/device runtime are loaded lazily
    only when at least one image decodes successfully.

    Tests may inject a fake callable model and preprocessing function. The
    result is an (n_rows, expected_dim) float32 matrix; optional metadata
    includes valid original row indices, status counts and timing information.
    """
    import time
    import numpy as np

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim < 1:
        raise ValueError("expected_dim must be a positive integer")
    if not isinstance(weights_name, str) or not weights_name.strip():
        raise ValueError("weights_name must be a non-empty string")
    if model is not None and not callable(preprocess):
        raise ValueError(
            "When injecting a ResNet model for tests, also supply its preprocessing callable."
        )

    sources = _image_sources_list(image_sources)
    count = len(sources)
    output = np.zeros((count, expected_dim), dtype=np.float32)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    loaded_model = model
    image_transform = preprocess
    selected_device = (
        str(device) if device is not None
        else (str(getattr(model, "device", "injected")) if model is not None else None)
    )
    encoded_count = 0
    valid_row_indices: list[int] = []
    image_status_counts: dict[str, int] = {}
    quality_status_counts: dict[str, int] = {}
    encoded_batch_count = 0

    for offset in range(0, count, batch_size):
        batch_sources = sources[offset : offset + batch_size]
        batch_rows: list[int] = []
        batch_tensors: list[Any] = []
        decoded_images: list[Any] = []

        for local_index, source in enumerate(batch_sources):
            row_index = offset + local_index
            result = preprocess_image(
                source,
                image_root=image_root,
                tiny_threshold=tiny_threshold,
            )
            image_status_counts[result.status] = image_status_counts.get(result.status, 0) + 1
            quality_status_counts[result.quality_status] = (
                quality_status_counts.get(result.quality_status, 0) + 1
            )
            row = {
                "row_index": row_index,
                "image_status": result.status,
                "quality_status": result.quality_status,
                "feature_status": "not_encoded",
                "source_kind": result.source_kind,
                "resolved_path": result.resolved_path,
                "width": result.width,
                "height": result.height,
                "original_mode": result.original_mode,
                "image_format": result.image_format,
                "notes": list(result.notes),
            }
            rows.append(row)

            if not result.is_usable:
                continue

            if loaded_model is None:
                try:
                    selected_device = _detect_clip_device(device)
                    loaded_model, image_transform = _load_resnet50_encoder(
                        weights_name, selected_device
                    )
                except Exception:
                    try:
                        result.image.close()
                    except Exception:
                        pass
                    raise
            if image_transform is None:
                try:
                    result.image.close()
                except Exception:
                    pass
                raise RuntimeError("Torchvision ResNet-50 did not provide inference transforms.")

            try:
                transformed = image_transform(result.image)
                if transformed is None:
                    raise ValueError("ResNet-50 image transform returned None")
            except Exception:
                row["feature_status"] = "preprocess_failed"
                row["notes"].append("resnet_transform_failed")
                try:
                    result.image.close()
                except Exception:
                    pass
                continue

            batch_rows.append(row_index)
            batch_tensors.append(transformed)
            decoded_images.append(result.image)

        if not batch_rows:
            continue

        try:
            if loaded_model is None:
                selected_device = _detect_clip_device(device)
                loaded_model, image_transform = _load_resnet50_encoder(
                    weights_name, selected_device
                )
            if not callable(loaded_model):
                raise ValueError("ResNet-50 model must be callable.")
            if model is None:
                import torch

                image_batch = torch.stack(batch_tensors).to(selected_device)
                with torch.inference_mode():
                    raw_features = loaded_model(image_batch)
            else:
                image_batch = np.stack(
                    [_clip_to_numpy(value) for value in batch_tensors], axis=0
                )
                raw_features = loaded_model(image_batch)

            features = _clip_to_numpy(raw_features)
            if features.ndim != 2 or features.shape[0] != len(batch_rows):
                raise ValueError(
                    f"ResNet-50 batch {offset // batch_size} returned shape {features.shape}; "
                    f"expected ({len(batch_rows)}, embedding_dim)."
                )
            try:
                features = np.asarray(features, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError("ResNet-50 output is not numeric.") from exc
            if not np.isfinite(features).all():
                raise ValueError(
                    f"ResNet-50 batch {offset // batch_size} contains NaN or infinite values."
                )
            if features.shape[1] != expected_dim:
                raise ValueError(
                    f"ResNet-50 produced {features.shape[1]} dimensions; "
                    f"expected {expected_dim}."
                )
            if normalize:
                features = _normalise_feature_rows(features)

            output[batch_rows] = features
            for row_index in batch_rows:
                rows[row_index]["feature_status"] = "encoded"
                valid_row_indices.append(row_index)
            encoded_count += len(batch_rows)
            encoded_batch_count += 1
        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"ResNet-50 image encoding failed for batch {offset // batch_size}. "
                "Check model/device memory and the Torchvision installation."
            ) from exc
        finally:
            for image in decoded_images:
                try:
                    image.close()
                except Exception:
                    pass

    total_time = time.perf_counter() - started
    metadata = {
        "model_name": "torchvision.resnet50",
        "weights": weights_name,
        "device": selected_device or "not_loaded_no_valid_images",
        "row_count": count,
        "encoded_row_count": encoded_count,
        "invalid_row_count": count - encoded_count,
        "tiny_decoded_row_count": quality_status_counts.get("tiny", 0),
        "valid_row_indices": valid_row_indices,
        "image_status_counts": dict(sorted(image_status_counts.items())),
        "quality_status_counts": dict(sorted(quality_status_counts.items())),
        "rows": rows,
        "embedding_dim": expected_dim,
        "dtype": "float32",
        "l2_normalized": bool(normalize),
        "batch_size": batch_size,
        "encoded_batch_count": encoded_batch_count,
        "total_time_s": round(total_time, 6),
        "time_per_input_ms": round(total_time * 1000 / count, 6) if count else None,
        "time_per_encoded_image_ms": (
            round(total_time * 1000 / encoded_count, 6) if encoded_count else None
        ),
        "tiny_threshold_pixels": tiny_threshold,
    }
    return (output, metadata) if return_metadata else output
