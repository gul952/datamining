from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.image_features import (
    _load_clip_encoder,
    extract_clip_embeddings,
)


def to_array(image):
    return np.asarray(image, dtype=np.float32) / 255.0


class FakeClip:
    embedding_dim = 4
    device = "cpu"

    def __init__(self, *, fail=False, wrong_shape=False, non_finite=False):
        self.calls = []
        self.fail = fail
        self.wrong_shape = wrong_shape
        self.non_finite = non_finite

    def encode_image(self, batch):
        self.calls.append(np.asarray(batch).copy())
        if self.fail:
            raise RuntimeError("synthetic CLIP encoder failure")
        if self.wrong_shape:
            return np.ones((1, self.embedding_dim), dtype=np.float32)
        rows = []
        for sample in np.asarray(batch):
            rows.append(
                [
                    float(sample.mean()),
                    float(sample.max()),
                    float(sample.min()),
                    1.0,
                ]
            )
        result = np.asarray(rows, dtype=np.float32)
        if self.non_finite:
            result[0, 0] = np.inf
        return result


def image_array(value=(120, 80, 40), size=(40, 42)):
    return Image.new("RGB", size, value)


def test_clip_embeddings_preserve_rows_and_zero_fill_unreadable_images(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("RGB", (40, 42), (100, 80, 60)).save(root / "valid.png")
    (root / "corrupt.jpg").write_bytes(b"invalid image")
    model = FakeClip()

    matrix, metadata = extract_clip_embeddings(
        [
            "valid.png",
            "missing.png",
            "corrupt.jpg",
            "../escape.png",
        ],
        model=model,
        preprocess=to_array,
        expected_dim=4,
        batch_size=2,
        image_root=root,
        return_metadata=True,
    )
    assert matrix.shape == (4, 4)
    assert matrix.dtype == np.float32
    assert np.isclose(np.linalg.norm(matrix[0]), 1.0)
    assert np.array_equal(matrix[1:], np.zeros((3, 4), dtype=np.float32))
    assert metadata["valid_row_indices"] == [0]
    assert metadata["encoded_row_count"] == 1
    assert metadata["invalid_row_count"] == 3
    assert metadata["image_status_counts"] == {
        "corrupt_or_unreadable": 1,
        "decoded": 1,
        "missing_file": 1,
        "unsafe_path": 1,
    }
    assert metadata["rows"][0]["feature_status"] == "encoded"
    assert metadata["rows"][1]["feature_status"] == "not_encoded"


def test_clip_batches_only_successfully_preprocessed_rows():
    model = FakeClip()
    matrix, metadata = extract_clip_embeddings(
        [image_array(), None, image_array((200, 50, 10)), image_array(), None],
        model=model,
        preprocess=to_array,
        expected_dim=4,
        batch_size=2,
        return_metadata=True,
    )
    assert matrix.shape == (5, 4)
    assert [len(batch) for batch in model.calls] == [1, 2]
    assert metadata["valid_row_indices"] == [0, 2, 3]
    assert metadata["encoded_batch_count"] == 2
    assert np.array_equal(matrix[[1, 4]], np.zeros((2, 4), dtype=np.float32))


def test_single_pil_image_is_treated_as_one_input_row():
    model = FakeClip()
    matrix = extract_clip_embeddings(
        image_array(),
        model=model,
        preprocess=to_array,
        expected_dim=4,
    )
    assert matrix.shape == (1, 4)
    assert len(model.calls) == 1


def test_tiny_images_are_still_encoded_and_flagged():
    model = FakeClip()
    matrix, metadata = extract_clip_embeddings(
        [image_array(size=(20, 40))],
        model=model,
        preprocess=to_array,
        expected_dim=4,
        return_metadata=True,
    )
    assert matrix.shape == (1, 4)
    assert metadata["tiny_decoded_row_count"] == 1
    assert metadata["rows"][0]["quality_status"] == "tiny"
    assert metadata["rows"][0]["feature_status"] == "encoded"


def test_all_invalid_inputs_do_not_load_torch_or_clip_weights(monkeypatch):
    import crisismmd.image_features as image_features

    monkeypatch.setattr(
        image_features,
        "_detect_clip_device",
        lambda *_: pytest.fail("all-invalid input must not load CLIP or detect a device"),
    )
    matrix, metadata = extract_clip_embeddings(
        [None, "missing.png"],
        image_root="nonexistent-image-root",
        expected_dim=4,
        return_metadata=True,
    )
    assert matrix.shape == (2, 4)
    assert np.count_nonzero(matrix) == 0
    assert metadata["device"] == "not_loaded_no_valid_images"
    assert metadata["encoded_row_count"] == 0
    assert metadata["time_per_encoded_image_ms"] is None


def test_transform_failure_is_recorded_and_does_not_drop_row():
    model = FakeClip()

    def fail_transform(_image):
        raise ValueError("synthetic preprocess failure")

    matrix, metadata = extract_clip_embeddings(
        [image_array(), image_array()],
        model=model,
        preprocess=fail_transform,
        expected_dim=4,
        return_metadata=True,
    )
    assert matrix.shape == (2, 4)
    assert np.count_nonzero(matrix) == 0
    assert model.calls == []
    assert [row["feature_status"] for row in metadata["rows"]] == [
        "preprocess_failed",
        "preprocess_failed",
    ]


def test_normalization_can_be_disabled():
    model = FakeClip()
    matrix = extract_clip_embeddings(
        [image_array()],
        model=model,
        preprocess=to_array,
        expected_dim=4,
        normalize=False,
    )
    assert matrix.dtype == np.float32
    assert not np.isclose(np.linalg.norm(matrix[0]), 1.0)


def test_model_output_dimension_mismatch_fails_clearly():
    model = FakeClip()
    with pytest.raises(ValueError, match="produced 4 dimensions; expected 512"):
        extract_clip_embeddings(
            [image_array()],
            model=model,
            preprocess=to_array,
        )


def test_wrong_batch_shape_fails_clearly():
    model = FakeClip(wrong_shape=True)
    with pytest.raises(ValueError, match="returned shape"):
        extract_clip_embeddings(
            [image_array(), image_array()],
            model=model,
            preprocess=to_array,
            expected_dim=4,
        )


def test_non_finite_clip_output_fails_clearly():
    model = FakeClip(non_finite=True)
    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_clip_embeddings(
            [image_array()],
            model=model,
            preprocess=to_array,
            expected_dim=4,
        )


def test_clip_encode_errors_are_not_silently_converted_to_zero_rows():
    model = FakeClip(fail=True)
    with pytest.raises(RuntimeError, match="synthetic CLIP encoder failure"):
        extract_clip_embeddings(
            [image_array()],
            model=model,
            preprocess=to_array,
            expected_dim=4,
        )


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.2])
def test_invalid_clip_batch_size_is_rejected(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        extract_clip_embeddings(
            [None],
            batch_size=batch_size,
            expected_dim=4,
        )


@pytest.mark.parametrize("expected_dim", [0, -1, True, 1.5])
def test_invalid_clip_expected_dimension_is_rejected(expected_dim):
    with pytest.raises(ValueError, match="expected_dim"):
        extract_clip_embeddings(
            [None],
            expected_dim=expected_dim,
        )


def test_injected_model_requires_preprocess_callable():
    with pytest.raises(ValueError, match="preprocessing callable"):
        extract_clip_embeddings([image_array()], model=FakeClip(), expected_dim=4)


def test_openclip_loader_uses_configured_quickgelu_name_and_sets_eval(monkeypatch):
    class LoaderModel:
        def __init__(self):
            self.to_device = None
            self.evaluated = False

        def to(self, device):
            self.to_device = device
            return self

        def eval(self):
            self.evaluated = True
            return self

    fake_model = LoaderModel()
    fake_preprocess = lambda image: image
    calls = []

    def create_model_and_transforms(model_name, *, pretrained):
        calls.append((model_name, pretrained))
        return fake_model, object(), fake_preprocess

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=create_model_and_transforms
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)

    model, transform = _load_clip_encoder(
        "ViT-B-32-quickgelu",
        "openai",
        "cpu",
    )
    assert model is fake_model
    assert transform is fake_preprocess
    assert calls == [("ViT-B-32-quickgelu", "openai")]
    assert fake_model.to_device == "cpu"
    assert fake_model.evaluated


def test_invalid_model_settings_fail_fast():
    with pytest.raises(ValueError, match="model_name"):
        extract_clip_embeddings(
            [None], model_name="", model=FakeClip(), preprocess=to_array, expected_dim=4
        )
    with pytest.raises(ValueError, match="pretrained"):
        extract_clip_embeddings(
            [None], pretrained="", model=FakeClip(), preprocess=to_array, expected_dim=4
        )


def test_empty_input_returns_zero_row_matrix():
    matrix, metadata = extract_clip_embeddings(
        [],
        expected_dim=4,
        return_metadata=True,
    )
    assert matrix.shape == (0, 4)
    assert matrix.dtype == np.float32
    assert metadata["row_count"] == 0
    assert metadata["valid_row_indices"] == []
