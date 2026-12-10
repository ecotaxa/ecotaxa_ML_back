import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from API_operations.GPU_Prediction import GPUPredictForProject
from DB.CNNFeatureVector import N_DEEP_FEATURES
from ML.Deep_features_extractor import DeepFeaturesExtractor
from ML.Random_forest_classifier import OurRandomForestClassifier
from helpers.AppConfig import Config


@pytest.fixture(autouse=True)
def _reset_config_singleton():
    Config.reset()
    yield
    Config.reset()


def test_config_batch_size_and_workers_defaults(monkeypatch, tmp_path):
    empty_ini = tmp_path / "empty.ini"
    empty_ini.write_text("[default]\n[conf]\n")
    monkeypatch.setenv("APP_CONFIG", str(empty_ini))
    monkeypatch.delenv("BATCH_SIZE", raising=False)
    monkeypatch.delenv("WORKERS", raising=False)

    cfg = Config()
    assert cfg.get_batch_size() == 64
    assert cfg.get_workers() == 10


def test_config_batch_size_and_workers_from_ini_and_env(monkeypatch, tmp_path):
    ini_file = tmp_path / "custom.ini"
    ini_file.write_text("[default]\n[conf]\nBATCH_SIZE = 32\nWORKERS = 4\n")
    monkeypatch.setenv("APP_CONFIG", str(ini_file))
    monkeypatch.delenv("BATCH_SIZE", raising=False)
    monkeypatch.delenv("WORKERS", raising=False)

    cfg = Config()
    assert cfg.get_batch_size() == 32
    assert cfg.get_workers() == 4

    monkeypatch.setenv("BATCH_SIZE", "64")
    monkeypatch.setenv("WORKERS", "8")
    assert cfg.get_batch_size() == 64
    assert cfg.get_workers() == 8


def test_ml_classes_accept_batch_size_and_workers(monkeypatch):
    rf_custom = OurRandomForestClassifier(workers=3)
    assert rf_custom.cls.n_jobs == 3

    vault = MagicMock()
    vault.image_path.side_effect = lambda p: p
    model_dir = MagicMock()

    dfe_custom = DeepFeaturesExtractor(vault, model_dir, batch_size=32, workers=5)
    assert dfe_custom.batch_size == 32
    assert dfe_custom.workers == 5

    gen_mock = MagicMock()
    gen_mock.return_value.__len__.return_value = 1
    gen_mock.return_value.__getitem__.return_value = (
        np.zeros((1, 224, 224, 3), dtype=np.float32),
        None,
    )
    monkeypatch.setattr(
        "ML.Deep_features_extractor.generator.EcoTaxaGenerator", gen_mock
    )
    fe_mock = MagicMock()
    fe_mock.get_inputs.return_value = [MagicMock(name="input")]
    fe_mock.get_inputs.return_value[0].name = "input"
    out_meta = MagicMock()
    out_meta.name = "output"
    out_meta.shape = [None, 4]
    fe_mock.get_outputs.return_value = [out_meta]
    fe_mock.run.return_value = [np.zeros((1, 4), dtype=np.float32)]
    pca_mock = MagicMock()
    pca_mock.n_features_in_ = 4
    pca_mock.transform.return_value = np.zeros((1, N_DEEP_FEATURES))
    import pandas as pd

    df = pd.DataFrame({"img_path": ["a.png"]}, index=[1])
    dfe_custom.predict_dataframe(df, (224, 224, 3), (0, 0, 0, 0), fe_mock, pca_mock)

    gen_mock.assert_called_once()
    assert gen_mock.call_args.kwargs["batch_size"] == 32
    fe_mock.run.assert_called_once()


def test_gpu_prediction_uses_config_batch_size_and_workers(monkeypatch, tmp_path):
    ini_file = tmp_path / "pred.ini"
    ini_file.write_text("[default]\n[conf]\nBATCH_SIZE = 24\nWORKERS = 3\n")
    monkeypatch.setenv("APP_CONFIG", str(ini_file))
    monkeypatch.delenv("BATCH_SIZE", raising=False)
    monkeypatch.delenv("WORKERS", raising=False)

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.config = Config()
    job.vault = MagicMock()
    job.models_dir = MagicMock()
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()

    clf = job.build_classifier(np.array([[1.0, 2.0], [3.0, 4.0]]), [10, 20])
    assert clf.cls.n_jobs == 3

    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.find_missing",
        MagicMock(return_value={1: "img1.png"}),
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.save",
        MagicMock(return_value=1),
    )
    extractor_instance = MagicMock()
    extractor_cls = MagicMock(return_value=extractor_instance)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeaturesExtractor", extractor_cls
    )

    project = MagicMock()
    project.projid = 1
    job._ensure_deep_features_for(project, "zooscan")

    extractor_cls.assert_called_once_with(
        job.vault, job.models_dir, batch_size=24, workers=3
    )
    job.session = None
    job.ro_session = None
