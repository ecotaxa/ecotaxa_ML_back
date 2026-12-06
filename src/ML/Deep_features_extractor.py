# -*- coding: utf-8 -*-
# This file is part of Ecotaxa, see license.md in the application root directory for license informations.
# Copyright (C) 2015-2021  Picheral, Colin, Irisson (UPMC-CNRS)
#

#
# @see README.md
#
# This is step 3 of the whole process but the first step in EcoTaxa
#
# 50 CNN features are extracted from the images and stored into obj_cnn_features DB table.
#

import pickle
from io import StringIO
from typing import IO, Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd  # type: ignore

from DB.CNNFeatureVector import N_DEEP_FEATURES
from DB.Object import ObjectIDT
from FS.MachineLearningModels import SavedModels
from FS.Vault import Vault
from helpers.DynamicLogs import get_logger
from .Base_ML import MachineLearningBase
from .helpers import generator  # type: ignore # custom data generator

# Import the library, only after having tweaked it
from .helpers.tensorflow_cfg import configured_tf  # type: ignore

logger = get_logger(__name__)


class DeepFeaturesExtractor(MachineLearningBase):
    """
    Extract CNN features from a set of objects for which renew is necessary.
    """

    def __init__(
        self,
        vault: Vault,
        model_dir: SavedModels,
        batch_size: int,
        workers: int,
    ):
        """
        :param vault: the vault for finding images
        :param model_dir: directory to read stored models
        :param batch_size: size of images batches in GPU memory
        :param workers: number of parallel threads to prepare batches
        """
        super().__init__(vault, model_dir)
        self.batch_size = batch_size
        self.workers = workers
        # Loading a model is expensive; keep it around when several chunks of
        # the same project are processed by the same extractor instance.
        self._loaded_model: Optional[Tuple[str, Tuple[Any, Any, Any]]] = None

    def run(self, ids_and_images: Dict[ObjectIDT, str], model_name: str):

        input_shape, my_fe, pca = self.load_model(model_name)
        crop = self.read_crop(model_name)

        logger.info("Load data")

        # Prepare a df with input data
        df_data = [(obj, fil, None) for obj, fil in ids_and_images.items()]
        df = pd.DataFrame(df_data, columns=["id", "img_path", "label"])
        df.set_index(["id"], inplace=True, verify_integrity=True)

        logger.info("Extract features for %d images", len(df))

        if len(df) == 0:
            return pd.DataFrame(
                np.empty((0, N_DEEP_FEATURES), dtype=np.float32),
                index=df.index,
            )

        features_df = self.predict_dataframe(df, input_shape, crop, my_fe, pca)

        return features_df

    def predict_dataframe(self, in_df, input_shape, crop, my_fe, pca):
        """
        Predict what's in in_df and return the result dataframe.
        """
        # prepare data batches
        batches = generator.EcoTaxaGenerator(
            images_paths=self.full_img_paths(in_df.img_path.values),
            input_shape=input_shape,
            labels=None,
            classes=None,
            # NB: we don't need the labels here, we just run images through the network
            batch_size=self.batch_size,
            augment=False,
            shuffle=False,
            crop=crop,
            # A missing image would make the feature rows impossible to align
            # with in_df.index, so stop with a clear error instead.
            on_error="raise",
        )
        # extract features by going through the batches
        full_features = my_fe.predict(
            batches,
            max_queue_size=max(10, self.workers * 2),
            workers=self.workers,
            verbose=0,
        )
        expected_n_features = getattr(pca, "n_features_in_", None)
        if (
            expected_n_features is not None
            and full_features.shape[1] != expected_n_features
        ):
            raise ValueError(
                "Feature extractor produced %d features but the PCA was fitted on %d"
                % (full_features.shape[1], expected_n_features)
            )
        # and reduce their dimension
        reduced_features = np.asarray(pca.transform(full_features), dtype=np.float32)
        if reduced_features.shape[1] != N_DEEP_FEATURES:
            raise ValueError(
                "PCA produced %d features but the database expects %d"
                % (reduced_features.shape[1], N_DEEP_FEATURES)
            )
        # make a result dataframe
        reduced_features_df = pd.DataFrame(reduced_features, index=in_df.index)
        return reduced_features_df

    def load_model(self, model_name):
        """
        Load saved model and PCA params, for the given model.
        The result is cached, so repeated calls for the same model (e.g. when
        features are extracted chunk by chunk) do not reload it.
        """
        if self._loaded_model is not None and self._loaded_model[0] == model_name:
            return self._loaded_model[1]

        logger.info("Load feature extractor and dimensionality reducer")
        my_fe = configured_tf.keras.models.load_model(
            self.model_dir.extractor_path(model_name)
        )
        # get model input shape
        input_shape = my_fe.layers[0].input_shape
        # remove the None element at the start (which is where the batch size goes)
        input_shape = tuple(x for x in input_shape if x is not None)
        if len(input_shape) != 3:
            raise ValueError(
                "Model %r has an unexpected input shape %r (expected 3 dimensions)"
                % (model_name, input_shape)
            )
        with open(self.model_dir.reducer_pickle_path(model_name), "rb") as pca_file:
            pca = pickle.load(pca_file)
        # Pickles created by old scikit-learn versions lack attributes which
        # were added to PCA later. Fill in the constructor defaults so that
        # current scikit-learn can use the unpickled estimator.
        for attr, default in (
            ("n_oversamples", 10),
            ("power_iteration_normalizer", "auto"),
        ):
            if not hasattr(pca, attr):
                setattr(pca, attr, default)
        n_components = getattr(pca, "n_components_", None)
        if n_components is not None and n_components != N_DEEP_FEATURES:
            raise ValueError(
                "Model %r reduces features to %d dimensions but the database expects %d"
                % (model_name, n_components, N_DEEP_FEATURES)
            )
        loaded = (input_shape, my_fe, pca)
        self._loaded_model = (model_name, loaded)
        return loaded

    def test(self, csv_in: IO, model_name: str) -> StringIO:  # pragma: no cover
        """
        Try the model.
        """
        logger.info("TEST: Load feature extractor and dimensionality reducer")

        input_shape, my_fe, pca = self.load_model(model_name)

        logger.info("TEST: Load data and extract features")

        # read DataFrame with image ids, paths and labels
        # NB: those would be in the database in EcoTaxa
        df = pd.read_csv(csv_in, index_col="id")

        no_crop = (0, 0, 0, 0)
        reduced_features_df = self.predict_dataframe(
            df, input_shape, no_crop, my_fe, pca
        )

        logger.info("TEST: Dumping a few rows")

        ret = StringIO()
        reduced_features_df.to_csv(ret)

        return ret
