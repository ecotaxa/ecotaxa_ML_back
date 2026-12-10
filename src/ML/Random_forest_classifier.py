# -*- coding: utf-8 -*-
# This file is part of Ecotaxa, see license.md in the application root directory for license informations.
# (c) 2021 Jean-Olivier Irisson, GNU General Public License v3
#

#
# @see README.md
#
from typing import List, Optional, Tuple, Union

import numpy as np  # type: ignore

from sklearnex import patch_sklearn

patch_sklearn()
from sklearn.ensemble import RandomForestClassifier  # type: ignore

from BO.Classification import ClassifIDListT


class OurRandomForestClassifier(object):
    """
    A random forest classifier, tuned for EcoTaxa
    """

    # Tuning
    N_ESTIMATORS = 300
    MIN_SAMPLES_LEAF = 5
    CLASS_WEIGHT = "balanced"

    def __init__(self, workers: int) -> None:
        # We can build the classifier right away, it's just allocation
        self.cls = RandomForestClassifier(
            n_estimators=self.N_ESTIMATORS,
            min_samples_leaf=self.MIN_SAMPLES_LEAF,
            n_jobs=workers,
            class_weight=self.CLASS_WEIGHT,
            verbose=True,
        )  # TODO: verbose sends logs we can't see :(

    def learn_from(
        self,
        training_samples: np.ndarray,
        target_values: Union[np.ndarray, ClassifIDListT],
    ):
        """
        Learn the classifier from given data.
        """
        self.cls.fit(training_samples, target_values)

    def predict(self, to_predict: np.ndarray) -> Tuple[ClassifIDListT, List[float]]:
        """
        Predict, i.e. return the most likely target value (classif_id) for the given objects.
        Input np array must have the same columns as in training samples during build.
        For each input line, the returned array contain the best guessed classification ID, and its score.
        """
        predict_result = self.cls.predict_proba(to_predict)
        max_proba = np.argmax(predict_result, axis=1)
        classif_ids = [int(self.cls.classes_[mc]) for mc in max_proba]
        scores = [r[mc] for mc, r in zip(max_proba, predict_result)]
        return classif_ids, scores

    def predict_all(
        self, to_predict: np.ndarray, max_preds: Optional[int] = None
    ) -> Tuple[List[ClassifIDListT], List[List[float]]]:
        """
        Predict, i.e. return target values (classif_id) for the given objects in descending score order.
        Input np array must have the same columns as in training samples during build.
        For each input line, the returned array contains guessed classification IDs, and their scores.
        If max_preds is given, only the top max_preds predictions per object are returned.
        """
        predict_result = self.cls.predict_proba(to_predict)
        n_objects, n_classes = predict_result.shape
        if n_objects == 0:
            return [], []
        if max_preds is not None and max_preds <= 0:
            return [[] for _ in range(n_objects)], [[] for _ in range(n_objects)]
        if max_preds is not None and max_preds < n_classes:
            # Partition only the top max_preds scores per row, then sort those columns descending
            part_idx = np.argpartition(predict_result, n_classes - max_preds, axis=1)[
                :, -max_preds:
            ]
            part_scores = np.take_along_axis(predict_result, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1, kind="stable")
            sorted_indexes = np.take_along_axis(part_idx, order, axis=1)
            top_scores = np.take_along_axis(part_scores, order, axis=1)
        else:
            sorted_indexes = np.argsort(-predict_result, axis=1, kind="stable")
            top_scores = np.take_along_axis(predict_result, sorted_indexes, axis=1)
        classif_ids = self.cls.classes_[sorted_indexes].tolist()
        scores = top_scores.tolist()
        return classif_ids, scores
