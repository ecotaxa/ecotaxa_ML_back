import pytest
import os
import sys
import pandas as pd

from config_fixture import HERE

from unittest.mock import MagicMock
from ML.Deep_features_extractor import DeepFeaturesExtractor
from FS.Vault import Vault
from FS.MachineLearningModels import SavedModels

THE_MODEL = "zooscan"


@pytest.fixture
def vault():
    return Vault(os.path.join(HERE, "data/vault"))


@pytest.fixture
def saved_models():
    config = MagicMock()
    config.models_dir.return_value = os.path.join(HERE, "data/models")
    return SavedModels(config)


@pytest.fixture
def deep_extractor(vault, saved_models):
    return DeepFeaturesExtractor(vault, saved_models, batch_size=16, workers=10)


@pytest.fixture
def test_images(vault: Vault):
    objects = {}
    objid = 100
    all_files = []
    for root, dirs, files in os.walk(vault.path):
        for f in files:
            if f.endswith(".png"):
                all_files.append(os.path.join(root, f))
    all_files.sort()
    for full_path in all_files:
        rel_path = os.path.relpath(full_path, vault.path)
        objects[objid] = rel_path
        objid += 1
    return objects


def test_deep_models_shape(saved_models, deep_extractor):
    for a_model in saved_models.list():
        input_shape, my_fe, pca = deep_extractor.load_model(a_model)
        print(input_shape)  # (224, 224, 3) for all models


def test_deep_features_extractor(saved_models, deep_extractor, test_images):
    assert THE_MODEL in saved_models.list()
    res = deep_extractor.run(test_images, THE_MODEL)
    # res.to_csv(os.path.join(TEST_DIR, "ref_deep_features.csv"))
    # Compare with expected
    expected = pd.read_csv(
        os.path.join(HERE, "data/ref_deep_features.csv"), index_col="id"
    )
    # Columns in CSV are strings "0", "1", etc.
    res.columns = res.columns.astype(str)
    tolerance = 0.001
    pd.testing.assert_frame_equal(res, expected, atol=tolerance, check_dtype=False)


def test_missing_image(saved_models, deep_extractor, test_images, monkeypatch):
    assert THE_MODEL in saved_models.list()
    errors = []
    monkeypatch.setattr(
        "ML.helpers.generator.logger.error",
        lambda msg, *args: errors.append(msg % args if args else msg),
    )
    missing_rel = "foo" + test_images[100]  # Use a valid key from test_images
    test_images[100] = missing_rel
    with pytest.raises(Exception):
        deep_extractor.run(test_images, THE_MODEL)
    assert any("IMAGE NOT FOUND:" in err and missing_rel in err for err in errors)


def test_generator_logs_unreadable_image(tmp_path, monkeypatch):
    from ML.helpers.generator import EcoTaxaGenerator

    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not an image")
    missing_img = tmp_path / "does_not_exist.png"

    errors = []
    monkeypatch.setattr(
        "ML.helpers.generator.logger.error",
        lambda msg, *args: errors.append(msg % args if args else msg),
    )

    gen = EcoTaxaGenerator(
        images_paths=[str(missing_img), str(bad_img)],
        input_shape=(224, 224, 3),
        batch_size=2,
    )
    gen[0]

    assert any("IMAGE NOT FOUND:" in err and str(missing_img) in err for err in errors)
    assert any(
        "IMAGE COULD NOT BE READ:" in err and str(bad_img) in err for err in errors
    )


def test_generator_keeps_labels_aligned_when_image_is_skipped(tmp_path):
    import cv2
    import numpy as np
    from ML.helpers.generator import EcoTaxaGenerator

    image = np.zeros((10, 10, 3), dtype=np.uint8)
    paths = []
    for i in range(3):
        path = tmp_path / ("img%d.png" % i)
        cv2.imwrite(str(path), image + i)
        paths.append(str(path))
    # Break the middle image so it is skipped
    paths[1] = str(tmp_path / "missing.png")

    gen = EcoTaxaGenerator(
        images_paths=paths,
        input_shape=(224, 224, 3),
        labels=["a", "b", "c"],
        classes=["a", "b", "c"],
        batch_size=3,
        on_error="skip",
    )
    images, labels, valid_indexes = gen.get_batch_with_indexes(0)

    assert valid_indexes == [0, 2]
    assert images.shape == (2, 224, 224, 3)
    # Labels must follow the loaded images, i.e. a and c, not a and b
    assert labels.tolist() == [[1, 0, 0], [0, 0, 1]]


def test_generator_raises_in_strict_mode(tmp_path):
    from ML.helpers.generator import EcoTaxaGenerator, ImageReadError

    gen = EcoTaxaGenerator(
        images_paths=[str(tmp_path / "missing.png")],
        input_shape=(224, 224, 3),
        batch_size=1,
        on_error="raise",
    )
    with pytest.raises(ImageReadError, match="IMAGE NOT FOUND"):
        gen[0]


def test_model_loading_is_cached(saved_models, deep_extractor):
    assert THE_MODEL in saved_models.list()
    first = deep_extractor.load_model(THE_MODEL)
    second = deep_extractor.load_model(THE_MODEL)
    assert first[1] is second[1]
    assert first[2] is second[2]


def test_model_cache_replaces_on_different_model(
    saved_models, deep_extractor, monkeypatch
):
    load_calls = []
    real_load = deep_extractor.model_dir.extractor_onnx_path

    def fake_extractor_path(name):
        load_calls.append(name)
        return real_load(THE_MODEL)

    real_reducer_path = saved_models.reducer_npz_path(THE_MODEL)
    monkeypatch.setattr(
        deep_extractor.model_dir, "extractor_onnx_path", fake_extractor_path
    )
    monkeypatch.setattr(
        deep_extractor.model_dir,
        "reducer_npz_path",
        lambda name: real_reducer_path,
    )

    first = deep_extractor.load_model(THE_MODEL)
    assert deep_extractor.load_model(THE_MODEL) is first
    assert load_calls == [THE_MODEL]

    second = deep_extractor.load_model("other_model")
    assert second is not first
    assert load_calls == [THE_MODEL, "other_model"]
    assert deep_extractor.load_model("other_model") is second
    assert load_calls == [THE_MODEL, "other_model"]


def test_warns_on_cpu_fallback(vault, saved_models, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "ML.Deep_features_extractor.logger.warning",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )

    fake_input = MagicMock()
    fake_input.shape = [None, 224, 224, 3]
    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [fake_input]

    monkeypatch.setattr(
        "ML.Deep_features_extractor.ort.InferenceSession",
        lambda *args, **kwargs: fake_session,
    )

    # 1. CUDA requested, but session only has CPUExecutionProvider -> warn
    fake_session.get_providers.return_value = ["CPUExecutionProvider"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    extractor = DeepFeaturesExtractor(vault, saved_models, batch_size=16, workers=10)
    extractor.load_model(THE_MODEL)
    assert len(warnings) == 1
    assert "CPUExecutionProvider" in warnings[0]

    # 2. CUDA requested and active -> no warning
    warnings.clear()
    fake_session.get_providers.return_value = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    extractor = DeepFeaturesExtractor(vault, saved_models, batch_size=16, workers=10)
    extractor.load_model(THE_MODEL)
    assert warnings == []

    # 3. CPU explicitly requested via CUDA_VISIBLE_DEVICES="" -> no warning
    warnings.clear()
    fake_session.get_providers.return_value = ["CPUExecutionProvider"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    extractor = DeepFeaturesExtractor(vault, saved_models, batch_size=16, workers=10)
    extractor.load_model(THE_MODEL)
    assert warnings == []


def test_predict_dataframe_prefetches_with_workers_and_preserves_order(
    vault, saved_models, monkeypatch
):
    import threading
    import time
    import numpy as np
    from DB.CNNFeatureVector import N_DEEP_FEATURES

    observed_threads = set()
    observed_max_workers = []

    from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor

    class TrackingExecutor(RealThreadPoolExecutor):
        def __init__(self, max_workers=None, *args, **kwargs):
            observed_max_workers.append(max_workers)
            super().__init__(max_workers=max_workers, *args, **kwargs)

    monkeypatch.setattr(
        "ML.Deep_features_extractor.ThreadPoolExecutor", TrackingExecutor
    )

    class FakeGenerator:
        def __init__(self, images_paths, batch_size, **kwargs):
            self.n = len(images_paths)
            self.batch_size = batch_size

        def __len__(self):
            return (self.n + self.batch_size - 1) // self.batch_size

        def __getitem__(self, idx):
            observed_threads.add(threading.get_ident())
            # Make earlier batches slightly slower so out-of-order completion is exercised
            time.sleep(0.02 if idx == 0 else 0.002)
            start = idx * self.batch_size
            count = min(self.batch_size, self.n - start)
            arr = np.full((count, 4, 4, 3), float(idx), dtype=np.float32)
            return arr, None

    monkeypatch.setattr(
        "ML.Deep_features_extractor.generator.EcoTaxaGenerator", FakeGenerator
    )

    fe_mock = MagicMock()
    fe_mock.get_inputs.return_value = [MagicMock(name="input")]
    fe_mock.get_inputs.return_value[0].name = "input"
    out_meta = MagicMock()
    out_meta.name = "output"
    out_meta.shape = [None, 2]
    fe_mock.get_outputs.return_value = [out_meta]
    # Echo the batch marker value into feature column 0 so order can be verified
    fe_mock.run.side_effect = lambda _out, feed: [
        feed["input"][:, 0, 0, :2].copy()
    ]

    pca_mock = MagicMock()
    pca_mock.n_features_in_ = 2
    pca_mock.transform.side_effect = lambda feats: np.pad(
        feats, ((0, 0), (0, N_DEEP_FEATURES - feats.shape[1]))
    )

    df = pd.DataFrame({"img_path": [f"img_{i}.png" for i in range(5)]}, index=range(5))
    extractor = DeepFeaturesExtractor(vault, saved_models, batch_size=1, workers=3)
    res = extractor.predict_dataframe(df, (4, 4, 3), (0, 0, 0, 0), fe_mock, pca_mock)

    assert observed_max_workers == [3]
    assert len(observed_threads) >= 2
    assert res.iloc[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_generator_read_image_returns_float32(tmp_path):
    import cv2
    import numpy as np
    from ML.helpers.generator import EcoTaxaGenerator

    img_path = tmp_path / "sample.png"
    raw = np.full((10, 12, 3), 255, dtype=np.uint8)
    raw[0, 0] = [0, 128, 255]
    cv2.imwrite(str(img_path), raw)

    gen = EcoTaxaGenerator(
        images_paths=[str(img_path)],
        input_shape=(224, 224, 3),
        batch_size=1,
    )
    img = gen._read_image(str(img_path))
    assert img is not None
    assert img.dtype == np.float32
    assert img.shape == (10, 12, 3)
    np.testing.assert_allclose(
        img[0, 0], np.array([0.0, 128.0 / 255.0, 1.0], dtype=np.float32), atol=1e-6
    )

    batch, _ = gen[0]
    assert batch.dtype == np.float32


def test_iter_prefetched_batches_narrows_opencv_threads(vault, saved_models):
    import cv2
    import numpy as np

    observed_threads = []

    class FakeBatches:
        def __len__(self):
            return 3

        def __getitem__(self, idx):
            observed_threads.append(cv2.getNumThreads())
            return np.zeros((1, 4, 4, 3), dtype=np.float32), None

    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(4)
    try:
        extractor = DeepFeaturesExtractor(vault, saved_models, batch_size=1, workers=3)
        batches = list(extractor._iter_prefetched_batches(FakeBatches()))
        assert len(batches) == 3
        assert observed_threads == [1, 1, 1]
        assert cv2.getNumThreads() == 4

        observed_threads.clear()
        single_worker = DeepFeaturesExtractor(
            vault, saved_models, batch_size=1, workers=1
        )
        list(single_worker._iter_prefetched_batches(FakeBatches()))
        assert observed_threads == [4, 4, 4]
        assert cv2.getNumThreads() == 4
    finally:
        cv2.setNumThreads(prev_threads)
