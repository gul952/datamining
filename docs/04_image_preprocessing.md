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

## CLIP ViT-B/32 features (Checkpoint 4B)

Implementation: `extract_clip_embeddings` in `src/crisismmd/image_features.py`.

The configured primary encoder is OpenAI CLIP ViT-B/32, 512 dimensions, L2
normalised (D05). It is loaded through OpenCLIP as:

- model name: `ViT-B-32-quickgelu`
- pretrained tag: `openai`
- feature dimension: 512
- device: explicit override, otherwise CUDA, Apple MPS, then CPU
- inference: model evaluation mode and PyTorch `inference_mode`

**Activation compatibility:** the OpenAI checkpoint was trained with QuickGELU.
OpenCLIP's maintainers recommend the QuickGELU model definition for OpenAI
pretrained weights; D30 records this implementation choice. See the
[official OpenCLIP loading guidance](https://github.com/mlfoundations/open_clip#loading-models).

The public function accepts a sequence of supported image sources (or one scalar
source), applies the 4A RGB/EXIF/path-safety preprocessing, then batches only
images whose decode succeeded and whose OpenCLIP transform completed.
`extract_clip_embeddings(..., return_metadata=True)` returns the float32
matrix and a metadata dictionary. The matrix always has one row per input and
keeps original order. Missing, unsafe, corrupt, unsupported or transform-failed
rows receive an all-zero vector; their per-row metadata records the reason.
Valid row indices and status counts are included so checkpoint 4D can build one
shared valid-pair population across modalities/configurations. This extractor
does not silently drop rows. Successfully decoded tiny images are encoded and
remain flagged as `tiny` in metadata; the D05 common-row policy later decides
whether they are eligible.

The metadata records model/pretrained ID, device, total/valid/invalid/tiny row
counts, per-row path/mode/dimension/status details, image and quality status
counts, batch count, total elapsed seconds, time per input, time per encoded
image, output dimension, dtype, and normalisation setting. If every image is
invalid, the function returns the correctly shaped zero matrix without loading
PyTorch, OpenCLIP, or pretrained weights.

Example (real model loads only when there is at least one decodable image):

```python
from crisismmd.image_features import extract_clip_embeddings

vectors, metadata = extract_clip_embeddings(
    image_sources,
    image_root="data_image",
    batch_size=32,
    return_metadata=True,
)
assert vectors.shape == (len(image_sources), 512)
valid_pair_rows = metadata["valid_row_indices"]
```

### Tests and verification boundary

`tests/test_clip_features.py` uses a fake encoder and injected image transform
to verify 512-d contract enforcement (and reduced dimensions in fixtures),
float32 output, finiteness, L2 normalisation, batch sizes, row order, zero rows
for unreadable images, tiny-image status, lazy loading on all-invalid inputs,
transform/encoder errors, device/model-loader arguments and metadata. It does
not download or infer with OpenAI CLIP weights. Real checkpoint loading,
accelerator operation, full CrisisMMD extraction and throughput timing remain
Colab verification gates.

## ResNet-50 ImageNet ablation features (Checkpoint 4C)

Implementation: `extract_resnet50_embeddings` in
`src/crisismmd/image_features.py`.

The image ablation encoder uses Torchvision ResNet-50 with the explicit
`ResNet50_Weights.IMAGENET1K_V2` checkpoint (D31). The classification head is
replaced by `torch.nn.Identity`, so the model forward pass returns the
2048-dimensional pooled image representation rather than 1000 ImageNet class
logits. The output is float32 and L2-normalised by default.

The inference transform comes from the same weight enum's `weights.transforms()`
method. For IMAGENET1K_V2, Torchvision documents resize to 232 pixels, centre
crop to 224 pixels, scaling to [0, 1], and ImageNet channel normalisation with
mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225].
The model is explicitly put in evaluation mode and invoked under
`torch.inference_mode()`. The explicit V2 enum is used rather than the
`DEFAULT` alias so that an upstream default change cannot silently change the
feature extractor. See the [official Torchvision ResNet-50 weight and transform
documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50).

The public function mirrors CLIP's 4B interface:
`extract_resnet50_embeddings(image_sources, batch_size=32, image_root="data_image", return_metadata=True)`.
It applies the shared 4A RGB/EXIF/path-safety resolver, batches only images that
decode and transform successfully, and preserves one output row per input.
Missing/unsafe/corrupt/unsupported rows and transform failures receive an
all-zero feature row with status metadata. Tiny decoded images are retained and
encoded but flagged. The common D05 valid-pair selection remains downstream so
all configurations use the same pair population.

Metadata includes the weights enum, device, row and encoded counts, tiny count,
valid original row indices, per-row status/path/dimension/mode fields, status
counts, output dimension/dtype/normalisation, encoded batch count and timing.

Example:

```python
from crisismmd.image_features import extract_resnet50_embeddings

vectors, metadata = extract_resnet50_embeddings(
    image_sources,
    image_root="data_image",
    batch_size=32,
    return_metadata=True,
)
assert vectors.shape == (len(image_sources), 2048)
valid_pair_rows = metadata["valid_row_indices"]
```

### Tests and verification boundary

`tests/test_resnet_features.py` uses a fake callable model and injected
preprocessing to test row alignment, batch sizes, finite values, 2048-d output
contract, L2 norms, tiny-image handling, invalid-image zero rows, failures,
lazy loading, and the weight-loader's explicit V2 enum/head replacement.
A mocked Torch inference path verifies that the encoder is called within the
inference context without downloading model weights. This does not validate
actual ImageNet checkpoint loading or real CrisisMMD embeddings; those remain
Colab verification gates.

Run:

```bash
python -m pytest -q tests/test_resnet_features.py
python -m pytest -q tests
```
