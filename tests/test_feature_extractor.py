import pytest
import os
import sys
import pandas as pd

from config_fixture import HERE

# We set this one in env. and anyway TF is not working without it
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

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
    expected = pd.read_csv(os.path.join(HERE, "data/ref_deep_features.csv"), index_col="id")
    # Columns in CSV are strings "0", "1", etc.
    res.columns = res.columns.astype(str)
    tolerance = 0.05 if sys.version_info[:2] == (3, 12) else 0.001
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
