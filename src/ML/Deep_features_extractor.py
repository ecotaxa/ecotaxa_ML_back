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

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from typing import IO, Any, Dict, Optional, Tuple

import cv2 as cv
import numpy as np
import onnxruntime as ort
import pandas as pd  # type: ignore

from DB.CNNFeatureVector import N_DEEP_FEATURES
from DB.Object import ObjectIDT
from FS.MachineLearningModels import SavedModels
from FS.Vault import Vault
from helpers.DynamicLogs import get_logger
from .Base_ML import MachineLearningBase
from .helpers import generator  # type: ignore # custom data generator
from .np_pca import NumpyPCA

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
        input_name = my_fe.get_inputs()[0].name
        output_meta = my_fe.get_outputs()[0]
        output_name = output_meta.name
        batch_outputs = []
        for batch_images in self._iter_prefetched_batches(batches):
            (batch_features,) = my_fe.run([output_name], {input_name: batch_images})
            batch_outputs.append(batch_features)
        if batch_outputs:
            full_features = np.concatenate(batch_outputs, axis=0)
        else:
            full_features = np.empty((0, int(output_meta.shape[-1])), dtype=np.float32)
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

    def _iter_prefetched_batches(self, batches):
        """
        Prefetch batches in a bounded thread pool while preserving batch order.
        """
        num_batches = len(batches)
        if num_batches == 0:
            return
        max_workers = max(1, min(self.workers, num_batches))
        prefetch = min(num_batches, max_workers * 2)
        prev_cv_threads = None
        if max_workers > 1:
            prev_cv_threads = cv.getNumThreads()
            if prev_cv_threads != 1:
                cv.setNumThreads(1)
        try:
            yield from self._do_prefetch_batches(
                batches, max_workers, num_batches, prefetch
            )
        finally:
            if prev_cv_threads is not None and prev_cv_threads != 1:
                cv.setNumThreads(prev_cv_threads)

    @staticmethod
    def _do_prefetch_batches(
        batches, max_workers: int, num_batches: int, prefetch: int
    ):
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = deque(
                executor.submit(batches.__getitem__, i) for i in range(prefetch)
            )
            next_idx = prefetch
            try:
                for _ in range(num_batches):
                    batch_images, _ = futures.popleft().result()
                    if next_idx < num_batches:
                        futures.append(executor.submit(batches.__getitem__, next_idx))
                        next_idx += 1
                    yield batch_images
            except BaseException:
                executor.shutdown(wait=True, cancel_futures=True)
                raise

    def load_model(self, model_name):
        """
        Load saved ONNX model and NumpyPCA params, for the given model.
        The result is cached, so repeated calls for the same model (e.g. when
        features are extracted chunk by chunk) do not reload it.
        """
        if self._loaded_model is not None and self._loaded_model[0] == model_name:
            return self._loaded_model[1]

        logger.info("Load feature extractor and dimensionality reducer")
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 2
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        cuda_opts = {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
        }
        providers = (
            ["CPUExecutionProvider"]
            if os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            else [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        )
        my_fe = ort.InferenceSession(
            str(self.model_dir.extractor_onnx_path(model_name)),
            sess_options=sess_opts,
            providers=providers,
        )
        if (
            any(
                (p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider"
                for p in providers
            )
            and "CUDAExecutionProvider" not in my_fe.get_providers()
        ):
            logger.warning(
                "CUDAExecutionProvider unavailable, falling back to %s",
                my_fe.get_providers(),
            )
        # get model input shape, removing the batch dimension at index 0
        input_shape = tuple(int(x) for x in my_fe.get_inputs()[0].shape[1:])
        pca = NumpyPCA(self.model_dir.reducer_npz_path(model_name))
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
