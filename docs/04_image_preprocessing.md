# Image preprocessing and quality contract (Checkpoint 4A)

## Scope

This checkpoint adds a deterministic, non-destructive image-loading and RGB
preprocessing boundary. It does not extract CLIP or ResNet features; those are
separate checkpoints 4B and 4C. The audit population is never silently filtered
at this stage. A missing, corrupt, unsafe, or tiny image produces a structured
status while preserving the input pair's position.

Implementation: `src/crisismmd/image_features.py`.

## Inputs and path handling

The public API is:

```python
from crisismmd.image_features import preprocess_image

result = preprocess_image(
    image_source,
    image_root="data_image",
    tiny_threshold=32,
)
```

Supported inputs are a dataset-relative path, an in-memory PIL image, encoded
image bytes, or a Hugging Face image dictionary containing `bytes` and/or
`path`. In Hugging Face dictionaries, bytes take precedence when present;
otherwise the path is resolved.

A leading `data_image/` component is removed when resolving under
`image_root`, so both `data_image/event/file.jpg` and `event/file.jpg`
are supported when the root already points to the local `data_image`
directory. Absolute paths are only accepted when they resolve inside
`image_root`. Traversal, Windows drive paths, and symlink escapes are rejected.
Missing inputs and missing files are distinct statuses.

## Image normalization

Every successfully decoded image is returned as a detached RGB PIL image:

- RGB is retained.
- Grayscale, palette and other modes are converted to RGB.
- RGBA, LA, and palette images with transparency are composited on a white
  background, avoiding implicit/dataset-dependent alpha handling.
- EXIF orientation is applied before width/height and tiny-image checks.
- The returned image is independent of the source file/stream and does not
  mutate an input PIL object.

The original mode, source format, width, height, shorter dimension, source kind,
resolved relative path and conversion notes are kept in the result metadata.

## Structured result and quality statuses

`preprocess_image` returns an `ImagePreprocessResult` with:

| Field | Meaning |
|---|---|
| `image` | Detached RGB PIL image, or `None` on decode/resolution failure |
| `status` | `decoded`, `missing_image`, `missing_file`, `unsafe_path`, `corrupt_or_unreadable`, or `unsupported_source` |
| `quality_status` | `usable_dimensions`, `tiny`, or `unavailable` |
| `source_kind` | `path`, `pil_image`, `bytes`, `huggingface_path`, or `huggingface_bytes` (or failure source descriptor) |
| `width`, `height`, `min_dimension` | Dimensions after EXIF orientation |
| `original_mode`, `image_format` | Source image mode and format when decoded |
| `resolved_path` | Path relative to `image_root`, when path-based |
| `tiny_threshold` | Applied threshold |
| `notes` | Deterministic conversion/failure notes |

An image is classified as tiny when its shorter side is below 32 pixels by
default (D28). The threshold can be overridden with a positive integer. Tiny
images are still returned as RGB images and are **not** dropped here. Whether
they are excluded from the final common image-valid population is decided later
by the shared feature/index construction logic, not by this preprocessing
function.

Example:

```python
result = preprocess_image(row["image_local_path"], image_root="data_image")
if result.status == "decoded":
    rgb = result.image
    print(result.quality_status, result.width, result.height)
else:
    print(result.status, result.notes)
```

## Tests and verification boundary

Run:

```bash
python -m pytest -q tests/test_image_preprocessing.py
python -m pytest -q tests
```

Synthetic tests cover RGB path resolution, prefixed and relative paths,
missing input/file, unsafe traversal and symlink escape, corrupt bytes, grayscale
and RGBA/palette conversion, in-memory PIL objects, raw bytes, Hugging Face
bytes/path records, tiny-image retention, custom thresholds, EXIF orientation,
unsupported inputs and detached output images.

These tests validate code behaviour on generated fixture images only. They do
not report real CrisisMMD image-quality counts, image retention rates or encoder
inference performance. Those require the real-data Colab run.
