from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crisismmd.image_features import (
    DEFAULT_RESNET_DIM,
    _load_resnet50_encoder,
    extract_resnet50_embeddings,
)


def to_array(image):
    return np.asarray(image, dtype=np.float32) / 255.0


class FakeResNet:
    device = "cpu"

    def __init__(self, *, fail=False, wrong_shape=False, non_finite=False):
        self.calls = []
        self.fail = fail
        self.wrong_shape = wrong_shape
        self.non_finite = non_finite

    def __call__(self, batch):
        self.calls.append(np.asarray(batch).copy())
        if self.fail:
            raise RuntimeError("synthetic ResNet failure")
        if self.wrong_shape:
            return np.ones((1, 5), dtype=np.float32)
        rows = []
        for sample in np.asarray(batch):
            rows.append(
                [
                    float(sample.mean()),
                    float(sample.max()),
                    float(sample.min()),
                    float(sample.std()),
                    1.0,
                ]
            )
        result = np.asarray(rows, dtype=np.float32)
        if self.non_finite:
            result[0, 0] = np.inf
        return result


def image_array(value=(120, 80, 40), size=(40, 42)):
    return Image.new("RGB", size, value)


def test_resnet_embeddings_preserve_rows_and_zero_fill_unreadable_images(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    Image.new("RGB", (40, 42), (100, 80, 60)).save(root / "valid.png")
    (root / "corrupt.jpg").write_bytes(b"invalid image")
    model = FakeResNet()

    matrix, metadata = extract_resnet50_embeddings(
        ["valid.png", "missing.png", "corrupt.jpg", "../escape.png"],
        model=model,
        preprocess=to_array,
        expected_dim=5,
        batch_size=2,
        image_root=root,
        return_metadata=True,
    )
    assert matrix.shape == (4, 5)
    assert matrix.dtype == np.float32
    assert np.isclose(np.linalg.norm(matrix[0]), 1.0)
    assert np.array_equal(matrix[1:], np.zeros((3, 5), dtype=np.float32))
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


def test_resnet_batches_only_successfully_preprocessed_rows():
    model = FakeResNet()
    matrix, metadata = extract_resnet50_embeddings(
        [image_array(), None, image_array((200, 50, 10)), image_array(), None],
        model=model,
        preprocess=to_array,
        expected_dim=5,
        batch_size=2,
        return_metadata=True,
    )
    assert matrix.shape == (5, 5)
    assert [len(batch) for batch in model.calls] == [1, 2]
    assert metadata["valid_row_indices"] == [0, 2, 3]
    assert metadata["encoded_batch_count"] == 2
    assert np.array_equal(matrix[[1, 4]], np.zeros((2, 5), dtype=np.float32))


def test_single_pil_image_is_treated_as_one_resnet_row():
    model = FakeResNet()
    matrix = extract_resnet50_embeddings(
        image_array(),
        model=model,
        preprocess=to_array,
        expected_dim=5,
    )
    assert matrix.shape == (1, 5)
    assert len(model.calls) == 1


def test_tiny_images_are_retained_for_resnet_and_flagged():
    model = FakeResNet()
    matrix, metadata = extract_resnet50_embeddings(
        [image_array(size=(20, 40))],
        model=model,
        preprocess=to_array,
        expected_dim=5,
        return_metadata=True,
    )
    assert matrix.shape == (1, 5)
    assert metadata["tiny_decoded_row_count"] == 1
    assert metadata["rows"][0]["quality_status"] == "tiny"
    assert metadata["rows"][0]["feature_status"] == "encoded"


def test_all_invalid_inputs_do_not_load_torch_or_resnet_weights(monkeypatch):
    import crisismmd.image_features as image_features

    monkeypatch.setattr(
        image_features,
        "_detect_clip_device",
        lambda *_: pytest.fail("all-invalid input must not load ResNet or detect a device"),
    )
    matrix, metadata = extract_resnet50_embeddings(
        [None, "missing.png"],
        image_root="nonexistent-image-root",
        expected_dim=5,
        return_metadata=True,
    )
    assert matrix.shape == (2, 5)
    assert np.count_nonzero(matrix) == 0
    assert metadata["device"] == "not_loaded_no_valid_images"
    assert metadata["encoded_row_count"] == 0
    assert metadata["time_per_encoded_image_ms"] is None


def test_transform_failure_is_recorded_and_does_not_drop_resnet_row():
    model = FakeResNet()

    def fail_transform(_image):
        raise ValueError("synthetic preprocess failure")

    matrix, metadata = extract_resnet50_embeddings(
        [image_array(), image_array()],
        model=model,
        preprocess=fail_transform,
        expected_dim=5,
        return_metadata=True,
    )
    assert matrix.shape == (2, 5)
    assert np.count_nonzero(matrix) == 0
    assert model.calls == []
    assert [row["feature_status"] for row in metadata["rows"]] == [
        "preprocess_failed",
        "preprocess_failed",
    ]


def test_resnet_normalization_can_be_disabled():
    model = FakeResNet()
    matrix = extract_resnet50_embeddings(
        [image_array()],
        model=model,
        preprocess=to_array,
        expected_dim=5,
        normalize=False,
    )
    assert matrix.dtype == np.float32
    assert not np.isclose(np.linalg.norm(matrix[0]), 1.0)


def test_resnet_default_dimension_is_2048():
    model = FakeResNet()
    assert DEFAULT_RESNET_DIM == 2048
    with pytest.raises(ValueError, match="produced 5 dimensions; expected 2048"):
        extract_resnet50_embeddings(
            [image_array()],
            model=model,
            preprocess=to_array,
        )


def test_wrong_resnet_batch_shape_fails_clearly():
    model = FakeResNet(wrong_shape=True)
    with pytest.raises(ValueError, match="returned shape"):
        extract_resnet50_embeddings(
            [image_array(), image_array()],
            model=model,
            preprocess=to_array,
            expected_dim=5,
        )


def test_non_finite_resnet_output_fails_clearly():
    model = FakeResNet(non_finite=True)
    with pytest.raises(ValueError, match="NaN or infinite"):
        extract_resnet50_embeddings(
            [image_array()],
            model=model,
            preprocess=to_array,
            expected_dim=5,
        )


def test_resnet_model_errors_are_not_silently_converted_to_zero_rows():
    model = FakeResNet(fail=True)
    with pytest.raises(RuntimeError, match="synthetic ResNet failure"):
        extract_resnet50_embeddings(
            [image_array()],
            model=model,
            preprocess=to_array,
            expected_dim=5,
        )


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.2])
def test_invalid_resnet_batch_size_is_rejected(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        extract_resnet50_embeddings([None], batch_size=batch_size, expected_dim=5)


@pytest.mark.parametrize("expected_dim", [0, -1, True, 1.5])
def test_invalid_resnet_expected_dimension_is_rejected(expected_dim):
    with pytest.raises(ValueError, match="expected_dim"):
        extract_resnet50_embeddings([None], expected_dim=expected_dim)


def test_injected_resnet_requires_preprocess_callable():
    with pytest.raises(ValueError, match="preprocessing callable"):
        extract_resnet50_embeddings([image_array()], model=FakeResNet(), expected_dim=5)


def test_resnet_loader_uses_explicit_v2_weights_and_identity_head(monkeypatch):
    class Identity:
        pass

    class FakeWeights:
        def transforms(self):
            return "v2_transform"

    class WeightEnum:
        IMAGENET1K_V2 = FakeWeights()

    class LoaderModel:
        def __init__(self):
            self.fc = object()
            self.to_device = None
            self.evaluated = False

        def to(self, device):
            self.to_device = device
            return self

        def eval(self):
            self.evaluated = True
            return self

    fake_model = LoaderModel()
    calls = []

    def resnet50(*, weights):
        calls.append(weights)
        return fake_model

    models_module = types.ModuleType("torchvision.models")
    models_module.ResNet50_Weights = WeightEnum
    models_module.resnet50 = resnet50
    torchvision_module = types.ModuleType("torchvision")
    torchvision_module.models = models_module
    fake_torch = types.SimpleNamespace(nn=types.SimpleNamespace(Identity=Identity))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchvision", torchvision_module)
    monkeypatch.setitem(sys.modules, "torchvision.models", models_module)

    model, transform = _load_resnet50_encoder("IMAGENET1K_V2", "cpu")
    assert model is fake_model
    assert isinstance(model.fc, Identity)
    assert model.to_device == "cpu"
    assert model.evaluated
    assert transform == "v2_transform"
    assert calls == [WeightEnum.IMAGENET1K_V2]


def test_lazy_loaded_resnet_path_uses_torch_inference_mode(monkeypatch):
    import crisismmd.image_features as image_features

    model = FakeResNet()
    calls = []
    monkeypatch.setattr(image_features, "_detect_clip_device", lambda _device=None: "cpu")

    def fake_loader(weights_name, device):
        calls.append((weights_name, device))
        return model, to_array

    monkeypatch.setattr(image_features, "_load_resnet50_encoder", fake_loader)

    class FakeTensor:
        def __init__(self, values):
            self.values = values

        def to(self, device):
            assert device == "cpu"
            return self.values

    fake_torch = types.SimpleNamespace(
        stack=lambda items: FakeTensor(np.stack(items, axis=0)),
        inference_mode=lambda: nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    matrix, metadata = extract_resnet50_embeddings(
        [image_array(), image_array((10, 20, 30))],
        expected_dim=5,
        batch_size=2,
        return_metadata=True,
    )
    assert matrix.shape == (2, 5)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)
    assert calls == [("IMAGENET1K_V2", "cpu")]
    assert metadata["device"] == "cpu"
    assert len(model.calls) == 1


def test_invalid_resnet_weights_setting_fails_fast():
    with pytest.raises(ValueError, match="weights_name"):
        extract_resnet50_embeddings(
            [None],
            model=FakeResNet(),
            preprocess=to_array,
            weights_name="",
            expected_dim=5,
        )


def test_empty_resnet_input_returns_zero_row_matrix():
    matrix, metadata = extract_resnet50_embeddings(
        [],
        expected_dim=5,
        return_metadata=True,
    )
    assert matrix.shape == (0, 5)
    assert matrix.dtype == np.float32
    assert metadata["row_count"] == 0
    assert metadata["valid_row_indices"] == []
