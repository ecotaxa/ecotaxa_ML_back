# -*- coding: utf-8 -*-
# This file is part of Ecotaxa, see license.md in the application root directory for license informations.
# Copyright (C) 2015-2021  Picheral, Colin, Irisson (UPMC-CNRS)
#
# Predict classification on a project. In details, launch a job which will:
# - If requested by the user and possible, compute DeepFeatures on the source projects
# - Use selected features on source projects to train a Random Forest classifier
# - Use the trained classifier on the target project.
#
from collections import Counter
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from psycopg.errors import UniqueViolation, DeadlockDetected
from sqlalchemy.exc import IntegrityError, OperationalError

from BO.Classification import ClassifIDListT
from BO.ObjectSet import DescribedObjectSet, EnumeratedObjectSet
from BO.Prediction import DeepFeatures
from BO.Project import ProjectBO
from BO.ProjectSet import LimitedInCategoriesProjectSet, FeatureConsistentProjectSet
from BO.Rights import RightsBO, Action
from BO.Training import TrainingBO, PredictionBO
from DB.Object import ObjectIDListT
from DB.Project import Project
from DB.helpers import Result
from DB.helpers.Direct import text
from DB.helpers.SQL import SelectClause
from ML.Deep_features_extractor import DeepFeaturesExtractor
from ML.Random_forest_classifier import OurRandomForestClassifier
from helpers.DynamicLogs import get_logger
from helpers.Timer import CodeTimer
from .ObjectManager import ObjectManager
from .Prediction import PredictForProject, PredictionReq

logger = get_logger(__name__)

# Remove job type for base class, so during run the flow ends here
PredictForProject.JOB_TYPE = ""


class GPUPredictForProject(PredictForProject):
    """
    Part of the prediction which needs special HW and libs.
    """

    JOB_TYPE = "Prediction"

    # Remove columns with absent values % exceeding the constant below
    MAX_NO_VAL = 0.25

    # Prohibit a learning set larger than below, it takes too many resources
    MAX_LEARNING_SET_SIZE = 350000

    def do_prediction(self) -> None:
        """
        The real job.
        """
        self.out_path = self.temp_for_jobs.base_dir_for(self.job_id)
        req = self.req
        logger.info("Input Param = %s", self.req.__dict__)

        user, tgt_prj = RightsBO.user_wants(
            self.session, self._get_owner_id(), Action.ANNOTATE, self.req.project_id
        )

        if not req.features and not req.use_scn:
            self.report_no_features()
            return

        scn_only_prediction = (
            req.use_scn
            and req.categories == [0]
            and (not self.filters or not any(self.filters.values()))
            and req.source_project_ids == [req.project_id]
        )  # Magic req sent by Web app

        if req.use_scn:
            self.update_progress(5, "Ensuring deep learning features are present")
            deep_features_progress = (5, 100) if scn_only_prediction else (5, 10)
            self.ensure_deep_features(tgt_prj, progress_range=deep_features_progress)

        if scn_only_prediction:
            logger.info("CNN-generation only prediction, exiting")
            self.update_progress(100, "Deep learning features ensured")
            self.set_job_result(errors=[], infos={"rowcount": 0})
            return

        self.update_progress(10, "Retrieving learning set data")
        (
            np_feature_vals,
            classif_ids,
            used_features,
            np_medians_per_feat,
        ) = self.build_learning_set(req)
        self.ro_session.rollback()
        ls_size = np_feature_vals.shape[0]
        if ls_size == 0:
            self.report_empty_ls()
            return
        if ls_size > self.MAX_LEARNING_SET_SIZE:
            self.report_ls_too_large(ls_size)
            return
        if np_feature_vals.shape[1] == 0:
            self.report_no_features()
            return

        self.update_progress(20, "Training the classifier")
        classifier = self.build_classifier(np_feature_vals, classif_ids)

        self.update_progress(25, "Retrieving objects to classify")
        target_result = self.select_target(tgt_prj, used_features)
        training = TrainingBO.create_one(
            self.session, user.id, f"Prediction in {tgt_prj.projid}"
        )
        nb_rows = self.classify(
            training,
            target_result,
            classifier,
            used_features,
            np_medians_per_feat,
            progress_range=(25, 100),
        )
        if nb_rows is None:
            return

        final_message = "New category set on %d objects." % nb_rows
        self.update_progress(100, final_message)
        done_infos = {"rowcount": nb_rows}
        self.set_job_result(errors=[], infos=done_infos)

    def report_ls_too_large(self, ls_size: int) -> None:
        logger.error(
            "Learning set too large: {} vs machine maximum of {}".format(
                ls_size, self.MAX_LEARNING_SET_SIZE
            )
        )
        logger.info(
            """
To correct the situation, you might:
In first step 'Choice of Learning Set data source', use fewer example projects.
In second step 'Choice of Learning Set categories and size', where the learning set size is displayed:
    - lower the number of objects per category (currently set at {}).
    - unselect some categories by clicking in '# source' column.""".format(
                self.req.learning_limit
            )
        )
        self.set_job_result(
            errors=["Learning set is too large"], infos={"status": "error"}
        )
        self.update_progress(100, "Done")

    def report_empty_ls(self) -> None:
        logger.error("Learning set is empty")
        self.set_job_result(errors=["Learning set is empty"], infos={"status": "error"})

    def report_no_features(self) -> None:
        logger.error("No usable features for prediction")
        self.set_job_result(
            errors=["No usable features for prediction"], infos={"status": "error"}
        )

    def build_learning_set(
        self, req: PredictionReq
    ) -> Tuple[Any, List[int], List[str], Dict[str, float]]:
        """
        Build the learning set from DB data & req instructions.
        :returns - A matrix in which each line contains the features for selected (validated) objects.
                 - The classification for each object, in a list, same order as the matrix lines of course.
                 - The object features AKA DB columns used for extraction, e.g. 'fre.feret' or 'fre.circ'.
                   The same list has to be used for objects to predict.
                 - Medians of existing values per feature, which was used for replacement of missing values
                   inside the matrix, and hence needs to be used in objects to predict as well.
        """
        learning_set = LimitedInCategoriesProjectSet(
            self.ro_session,
            req.source_project_ids,
            req.features,
            req.learning_limit,
            req.categories,
        )
        features = list(req.features)
        nb_features = len(features)
        # Read DB values all into memory.
        np_learning_set, obj_ids, classif_ids = learning_set.np_read_all()
        obj_count = len(obj_ids)
        logger.info("Learning set is %s lines * %s columns", obj_count, nb_features)
        if obj_count == 0:
            return (
                np.empty((0, nb_features), dtype=np.float32),
                classif_ids,
                [],
                {},
            )

        # Compute medians & variance per _present_ feature
        np_medians_per_feat, np_variances_per_feat = learning_set.np_stats(
            np_learning_set
        )
        logger.debug("Numpy medians: %s", np_medians_per_feat)
        logger.debug("Numpy variances: %s", np_variances_per_feat)

        # Absent i.e. NaN values
        np_nans = np.count_nonzero(np.isnan(np_learning_set), axis=0)
        np_nans_per_feat = {feat: nanc for feat, nanc in zip(features, np_nans)}
        logger.debug("Numpy NaNs: %s", np_nans_per_feat)

        to_del = {}
        # Remove columns with too many NaN
        for a_feat, nan_count in np_nans_per_feat.items():
            missing_ratio = nan_count / obj_count
            if missing_ratio > self.MAX_NO_VAL:
                to_del[a_feat] = "%.02f%% missing" % (missing_ratio * 100)
        # Remove columns with 0 variance, i.e. constant
        for a_feat, vari in np_variances_per_feat.items():
            if a_feat in to_del:
                continue
            if vari == 0:
                to_del[a_feat] = (
                    "Constant :%s" % np_learning_set[0, features.index(a_feat)]
                )
        # Replace NaNs with median
        replacements = {}
        for a_feat, nan_count in np_nans_per_feat.items():
            if (a_feat in to_del) or nan_count == 0:
                continue
            ndx = features.index(a_feat)
            med = np_medians_per_feat[a_feat]
            nb_repls = 0
            for line in range(obj_count):
                if np.isnan(np_learning_set[line, ndx]):
                    np_learning_set[line, ndx] = med
                    nb_repls += 1
            replacements[a_feat] = (nb_repls, med)
        logger.info("NaN replacements: %s", replacements)

        # Drop useless features
        to_del_ndx = [features.index(a_feat) for a_feat in to_del.keys()]
        clean_np_features = np.delete(np_learning_set, to_del_ndx, axis=1)
        logger.info("Dropped features: %s", to_del)
        used_features = [a_feat for a_feat in features if a_feat not in to_del]

        # In case, add deep features
        if self.req.use_scn:
            self.update_progress(15, "Retrieving deep features")
            logger.info("Adding 50 columns for deep features")
            np_deep_features = DeepFeatures.np_read_for_objects(
                self.ro_session, obj_ids
            )
            clean_np_features = np.concatenate(
                [clean_np_features, np_deep_features], axis=1
            )

        # Apply pre-mapping
        classif_ids = [
            req.pre_mapping.get(classif_id, classif_id) for classif_id in classif_ids
        ]
        logger.info(
            "Distribution of objects in learning set: %s",
            dict(Counter(classif_ids).most_common()),
        )

        return clean_np_features, classif_ids, used_features, np_medians_per_feat

    def build_classifier(
        self, features: np.ndarray, classif_ids: ClassifIDListT
    ) -> OurRandomForestClassifier:
        """
        Build the classifier model and train it with the data & target ids.
        """
        logger.info("Training the classifier")
        ret = OurRandomForestClassifier(workers=self.config.get_workers())
        ret.learn_from(features, classif_ids)
        logger.info("Done training the classifier")

        return ret

    def select_target(self, tgt_project: Project, features: List[str]) -> Result:
        """
        Return an opened cursor for looping over objects to classify.
        """
        # Prepare a where clause and parameters from filter
        user_id = self._get_owner_id()
        filters = self.filters
        filters["statusfilter"] = "UP"  # TODO: It overrides other filters
        object_set: DescribedObjectSet = DescribedObjectSet(
            self.ro_session, tgt_project, user_id, filters  # type: ignore
        )
        free_columns_mappings = object_set.mapping.object_mappings
        select_clause = SelectClause().add_expr("obh.objid").add_expr("NULL")
        ObjectManager.return_fields_to_selects(
            select_clause, features, free_columns_mappings
        )
        from_, where_clause, params = object_set.get_sql(select_clause)
        sql = (
            select_clause.get_sql()
            + " FROM "
            + from_.get_sql()
            + where_clause.get_sql()
        )
        logger.info("Execute SQL : %s" % sql)
        res: Result = self.ro_session.execute(text(sql), params)
        return res

    CHUNK_SIZE = 10000

    def classify(
        self,
        training: TrainingBO,
        tgt_res: Result,
        classifier: OurRandomForestClassifier,
        features: List[str],
        np_medians_per_feat: Dict[str, float],
        progress_range: Tuple[int, int] = (25, 100),
    ) -> Optional[int]:
        """
        Do the classification job itself, read lines from the DB, classify them and write-back the result.
        """
        # psycopg buffers SELECT results client-side, so rowcount is exact here.
        total_rows = tgt_res.rowcount  # type: ignore # case1
        assert total_rows >= 0, "Target selection rowcount is not available"
        logger.info(
            "Classifying %d objects for project %d", total_rows, self.req.project_id
        )
        done_count = 0
        nb_changes = 0
        while True:
            self.exit_if_killed()
            obj_ids: ObjectIDListT = []
            unused: ClassifIDListT = []
            np_chunk = FeatureConsistentProjectSet.np_read(
                tgt_res, self.CHUNK_SIZE, features, obj_ids, unused, np_medians_per_feat
            )
            if len(obj_ids) == 0:
                # Nothing left to classify: either the target set is empty, or the
                # previous chunk was exactly CHUNK_SIZE long.
                break
            if self.req.use_scn:
                np_deep_features_chunk = DeepFeatures.np_read_for_objects(
                    self.ro_session, obj_ids
                )
                np_chunk = np.concatenate([np_chunk, np_deep_features_chunk], axis=1)
            logger.info("Predicting one chunk of %d objects", len(obj_ids))
            list_classif_ids, list_scores = classifier.predict_all(
                np_chunk, PredictionBO.MAX_PREDICTIONS_PER_OBJECT
            )
            logger.info("Predicted %d objects, writing classifications", len(obj_ids))
            target_obj_set = EnumeratedObjectSet(self.session, obj_ids)
            try:
                nb_upd, all_changes = target_obj_set.classify_auto_mult(
                    training, list_classif_ids, list_scores
                )
                nb_changes += nb_upd
                logger.info(
                    "Changes :%s",
                    str({k: len(v) for k, v in all_changes.items()})[:1000],
                )
                training.advance()
                self.session.commit()
            except (IntegrityError, OperationalError) as e:
                if not isinstance(e.orig, (UniqueViolation, DeadlockDetected)):
                    raise
                logger.warning(
                    "Concurrent modification conflict during classification after %d changes: %s",
                    nb_changes,
                    e,
                )
                self.session.rollback()
                self.set_job_result(
                    errors=["Another prediction runs on same data"],
                    infos={"status": "error", "rowcount": nb_changes},
                )
                return None
            done_count += len(obj_ids)
            self._report_classification_progress(
                done_count, total_rows, progress_range
            )
            if len(obj_ids) < self.CHUNK_SIZE:
                break
        if nb_changes == 0:
            self.session.rollback()
            logger.info("Classify done with 0 changes, rolled back.")
            return 0
        self.exit_if_killed()
        # Full update of projects_taxo_stat, we don't do incremental like in the API call
        ProjectBO.update_taxo_stats(self.session, self.req.project_id)
        self.session.commit()
        logger.info("Classify done.")
        return nb_changes

    def _report_classification_progress(
        self,
        done_count: int,
        total_rows: int,
        progress_range: Tuple[int, int],
    ) -> None:
        """
        Log and persist classification progress.
        Called after every chunk, so that both the log file and the job row are
        updated regularly. This is what makes a stalled job visible.
        """
        start_pct, end_pct = progress_range
        ratio = done_count / total_rows
        progress = start_pct + int((end_pct - start_pct) * ratio)
        msg = "Classified %d/%d objects (%.1f%%)" % (
            done_count,
            total_rows,
            100.0 * ratio,
        )
        logger.info(msg)
        self.update_progress(progress, msg)

    def ensure_deep_features(
        self, tgt_project: Project, progress_range: Tuple[int, int] = (5, 10)
    ) -> None:
        """
        Ensure that deep features are present for all involved projects.
        As of 01/10/2021: SCN_zoocam_group1
                          SCN_flowcam_group1
                          SCN_zooscan_group1
                          SCN_uvp5ccelter_group1
        """
        model_name = tgt_project.cnn_network_id
        assert model_name, "Target project has no cnn_network_id"
        src_projects: List[Project] = []
        if self.req.source_project_ids:
            src_projects = (
                self.ro_session.query(Project)
                .filter(Project.projid.in_(self.req.source_project_ids))
                .all()
            )
            self.ro_session.rollback()
        projects = [tgt_project] + [
            p for p in src_projects if p.projid != tgt_project.projid
        ]
        start_pct, end_pct = progress_range
        num_projects = len(projects)
        for idx, a_project in enumerate(projects, start=1):
            self.exit_if_killed()
            logger.info(
                "Ensuring deep features for project %d (%d/%d)",
                a_project.projid,
                idx,
                num_projects,
            )
            proj_start = start_pct + (end_pct - start_pct) * (idx - 1) / num_projects
            proj_end = start_pct + (end_pct - start_pct) * idx / num_projects
            diag = self._ensure_deep_features_for(
                a_project, model_name, progress_range=(proj_start, proj_end)
            )
            logger.info(diag)

    DEEP_EXTRACT_CHUNK = 10000

    def _ensure_deep_features_for(
        self,
        project: Project,
        model_name: str,
        progress_range: Tuple[float, float] = (5, 10),
    ) -> str:
        """
        Ensure that deep features are present for given project.
        """
        proj_id = project.projid
        # Get data i.e objects ID and images from the project
        ids_and_images = DeepFeatures.find_missing(self.ro_session, project)
        self.ro_session.rollback()
        total = len(ids_and_images)
        if total == 0:
            return "All CNN present for %d" % proj_id
        logger.info("Extracting %d missing CNN features for project %d", total, proj_id)
        # Do reasonable chunks so we can see logs...
        nb_rows = 0
        done = 0
        extractor = DeepFeaturesExtractor(
            self.vault,
            self.models_dir,
            batch_size=self.config.get_batch_size(),
            workers=self.config.get_workers(),
        )
        while len(ids_and_images) > 0:
            self.exit_if_killed()
            chunk = {}
            for objid, img in ids_and_images.items():
                chunk[objid] = img
                if len(chunk) >= self.DEEP_EXTRACT_CHUNK:
                    break
            for objid in chunk.keys():
                del ids_and_images[objid]
            # Call feature extractor
            logger.info(
                "Extracting CNN features for %d objects (%d/%d done)",
                len(chunk),
                done,
                total,
            )
            features = extractor.run(chunk, model_name)
            # Save CNN
            with CodeTimer("Saving %d new CNN " % len(chunk), logger):
                nb_rows += DeepFeatures.save(self.session, features)
            self.session.commit()
            done += len(chunk)
            start_pct, end_pct = progress_range
            progress = int(start_pct + (end_pct - start_pct) * done / total)
            msg = "Project %d: done %d/%d CNN features (%.1f%%)" % (
                proj_id,
                done,
                total,
                100.0 * done / total,
            )
            logger.info(msg)
            self.update_progress(progress, msg)
        return "OK, %d CNN features computed and written for %d" % (nb_rows, proj_id)
