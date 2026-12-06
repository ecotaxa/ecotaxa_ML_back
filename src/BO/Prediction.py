# -*- coding: utf-8 -*-
# This file is part of Ecotaxa, see license.md in the application root directory for license informations.
# Copyright (C) 2015-2024  Picheral, Colin, Irisson (UPMC-CNRS), Amblard (LOVNOWER)
#

#
# A prediction is the output of an automatic classification process.
#    This is heavily based on machine learning algorithms.
#
# from enum import Enum
from typing import Any, List, Dict, ClassVar, Optional, Sequence, TypedDict, Tuple

import numpy as np
from sqlalchemy import text, and_  # , func
from sqlalchemy.sql.dml import ReturningInsert

# from API_models.prediction import PredictionReq
# from API_operations.Prediction import PredictForProject
# from BO.Job import JobBO
# from DB.Acquisition import Acquisition
from DB.CNNFeatureVector import (
    ObjectCNNFeatureVector,
    N_DEEP_FEATURES,
)
from DB.Image import Image

# from DB.Job import JobIDT, DBJobStateEnum
from DB.Object import ObjectIDT, ObjectHeader
from DB.Project import Project  # , ProjectIDT

# from DB.Sample import Sample
# from DB.User import UserIDT
from DB.helpers import Session, Result
from DB.helpers.Postgres import pg_insert, PgInsert

# from helpers import DateTime
from helpers.DynamicLogs import get_logger

logger = get_logger(__name__)


# class PredictionCause(str, Enum):
#     MISSING_CNN = "missing_cnn"  # It was found that some CNNs were missing
#     OBJECTS_ADDED = (
#         "objects_added"  # It's known that some objects were added without their CNNs
#     )
#     CNN_SETUP_CHANGED = "cnn_setup_changed"  # CNN setup changed for the project
#
#
# PREDICTION_REGEN_MSG = ", an empty Prediction now generates deep features"


class CNNFeatureBulk(TypedDict):
    objcnnid: ObjectIDT
    features: List[float]


class DeepFeatures(object):
    """
    ML predicting algorithm takes as input "features" which can be either input into EcoTaxa, and correspond
    to various measurements on the image and arbitrary data. @See ObjectFields.

    OTOH, it can also _generate_ features, using another class of machine learning algorithm: CNN
     @see https://en.wikipedia.org/wiki/Convolutional_neural_network
    These other features are stored in a dedicated DB table @see ObjectCNNFeatureVector.
    """

    SAVE_EVERY: ClassVar = 2000

    # Deletion belongs to Web app
    # @staticmethod
    # def delete_all(session: Session, proj_id: ProjectIDT) -> int:
    #     """
    #     Delete all CNN features from DB, for this project.
    #     """
    #     sub_qry = session.query(ObjectHeader.objid)
    #     sub_qry = sub_qry.join(
    #         Acquisition, Acquisition.acquisid == ObjectHeader.acquisid
    #     )
    #     sub_qry = sub_qry.join(
    #         Sample,
    #         and_(
    #             Sample.sampleid == Acquisition.acq_sample_id, Sample.projid == proj_id
    #         ),
    #     )
    #     sub_qry = sub_qry.where(
    #         and_(
    #             ObjectHeader.objid == ObjectCNNFeatureVector.objcnnid,
    #             ObjectHeader.objid.op("<@")(func.obj_in_prj(proj_id)),
    #             Acquisition.acquisid.op("<@")(func.acq_in_prj(proj_id)),
    #         )
    #     )
    #     nb_deleted = (
    #         session.query(ObjectCNNFeatureVector)
    #         .filter(sub_qry.exists())
    #         .delete(synchronize_session=False)
    #     )
    #     return nb_deleted

    @staticmethod
    def find_missing(
        session: Session, project: Project, fast: bool = False
    ) -> Dict[ObjectIDT, str]:
        """
        Find missing cnn features for this project.
        :param fast: If set, do a fast check that some are absent, not listing them all.
                    Note: It _still_ takes a few seconds for millions of objects
        """
        sql = """
            SELECT obh.objid, img.imgid, img.orig_file_name
            FROM obj_head obh
            JOIN acquisitions acq ON acq.acquisid = obh.acquisid AND acq.acquisid <@ acq_in_prj(:proj_id)
            JOIN samples sam ON sam.sampleid = acq.acq_sample_id AND sam.projid = :proj_id
            LEFT JOIN images img ON img.objid = obh.objid
            LEFT JOIN obj_cnn_features_vector cnn ON cnn.objcnnid = obh.objid
            WHERE obh.objid <@ obj_in_prj(:proj_id)
              AND cnn.objcnnid IS NULL
        """
        if not fast:
            sql += " ORDER BY obh.objid, img.imgrank"
        if fast:
            # We don't need the whole list to check that some are missing
            sql += " LIMIT 10"

        position = (
            1 if project.cnn_image_position is None else project.cnn_image_position
        )
        assert position >= 1, "cnn_image_position must be >= 1, got %d" % position

        res: Result = session.execute(text(sql), {"proj_id": project.projid})
        ret: Dict[ObjectIDT, str] = {}
        prev_objid: Optional[ObjectIDT] = None
        pos = 0
        for objid, imgid, orig_file_name in res:
            assert imgid is not None, "Object %d has no image in DB" % objid
            if objid != prev_objid:
                prev_objid = objid
                pos = 1
            else:
                pos += 1
            if pos == position:
                ret[objid] = Image.img_from_id_and_orig(imgid, orig_file_name)
        return ret

    @classmethod
    def _insert_bulk(cls, session: Session, bulks: Sequence[CNNFeatureBulk]) -> int:
        ins_qry: ReturningInsert[Tuple[int]] = (
            pg_insert(ObjectCNNFeatureVector.__table__)
            .values(bulks)
            .on_conflict_do_nothing(index_elements=["objcnnid"])
            .returning(ObjectCNNFeatureVector.objcnnid)
        )
        res: Result = session.execute(ins_qry)
        return len(res.all())

    @classmethod
    def save(cls, session: Session, features: Any) -> int:
        """
        Insert CNN features to DB, ignoring already-present objects.
        Features is an iterable dict-like, a pandas dataframe for the moment.
        """
        obj_ids = features.index.to_numpy()
        values = features.to_numpy(dtype=np.float32)
        if values.ndim != 2:
            raise ValueError(
                "CNN features must be a 2D array, got %d dimensions" % values.ndim
            )
        if values.shape[1] != N_DEEP_FEATURES:
            raise ValueError(
                "CNN features have %d columns but the database expects %d"
                % (values.shape[1], N_DEEP_FEATURES)
            )
        nb_rows = 0
        for start in range(0, len(obj_ids), cls.SAVE_EVERY):
            stop = start + cls.SAVE_EVERY
            bulks: List[CNNFeatureBulk] = [
                {"objcnnid": int(obj_id), "features": row.tolist()}
                for obj_id, row in zip(obj_ids[start:stop], values[start:stop])
            ]
            if bulks:
                nb_rows += cls._insert_bulk(session, bulks)
        return nb_rows

    @classmethod
    def read_for_objects(
        cls, session: Session, oid_lst: List[int]
    ) -> Result:  # TODO: Should be ObjectIDListT
        """
        Read CNN lines AKA features, in order, for given object_ids
        """
        sql = """
            SELECT features
            FROM obj_cnn_features_vector
            JOIN UNNEST(:oids) WITH ORDINALITY AS ordr (objid, seq) ON objcnnid = ordr.objid
            ORDER BY ordr.seq
        """
        res: Result = session.execute(text(sql), {"oids": oid_lst})
        return res

    @classmethod
    def np_read_for_objects(cls, session: Session, oid_lst: List[int]) -> np.ndarray:
        """
        Read CNN lines AKA features, in order, for given object_ids, into a NumPy array
        """
        assert len(oid_lst) > 0, "No object_id given, maybe all objects are validated?"
        res = cls.read_for_objects(session, oid_lst)
        ret = np.empty(
            shape=(len(oid_lst), N_DEEP_FEATURES), dtype=np.float32
        )  # type: np.ndarray
        ndx = 0
        for a_row in res:
            raw_feats = a_row[0]
            all_feats = (
                raw_feats.strip("[]").split(",")
                if type(raw_feats) == str
                else raw_feats
            )
            ret[ndx] = [float(x) for x in all_feats]
            ndx += 1
        assert ndx == len(
            oid_lst
        ), "Not enough CNN features in DB: expected %d read %d" % (len(oid_lst), ndx)
        return ret

    # Web app only
    # @classmethod
    # def kill_existing_predictions(cls, session: Session, proj_id: ProjectIDT) -> int:
    #     """
    #     Mark any active (Pending, Starting, Running, or Asking) Prediction job targeting `proj_id`
    #     as killed (Error / KILLED_MESSAGE).
    #     Returns the number of killed jobs.
    #     """
    #     now = DateTime.now_time()
    #     killed = 0
    #     for a_job in JobBO.find_jobs(
    #         session, job_type=PredictForProject.JOB_TYPE, proj_id=proj_id
    #     ):
    #         a_job.state = DBJobStateEnum.Error
    #         a_job.progress_msg = JobBO.KILLED_MESSAGE
    #         a_job.updated_on = now
    #         killed += 1
    #     return killed
    #
    # @classmethod
    # def enqueue_prediction(
    #     cls,
    #     session: Session,
    #     proj_id: ProjectIDT,
    #     user_id: UserIDT,
    #     cause: PredictionCause,
    # ) -> Optional[JobIDT]:
    #     """
    #     Add a pending Prediction job for `proj_id` (with use_scn=True and others params).
    #     """
    #     if cause == PredictionCause.MISSING_CNN and JobBO.find_jobs(
    #         session, job_type=PredictForProject.JOB_TYPE, proj_id=proj_id
    #     ):
    #         return None
    #
    #     req = PredictionReq(
    #         project_id=proj_id,
    #         source_project_ids=[proj_id],
    #         learning_limit=None,
    #         features=[],
    #         categories=[0],
    #         use_scn=True,
    #         pre_mapping={},
    #     )
    #     args = {
    #         "req": req.dict(),
    #         "filters": {},
    #     }
    #     new_job = JobBO.create_job(user_id, "Prediction", args)
    #     session.add(new_job)
    #     session.flush([new_job])
    #     return new_job.id
    #
    # @classmethod
    # def enqueue_prediction_to_generate(
    #     cls,
    #     session: Session,
    #     proj_id: ProjectIDT,
    #     user_id: UserIDT,
    #     cause: PredictionCause,
    # ) -> Optional[JobIDT]:
    #     """
    #     If `cause` is `PredictionCause.CNN_SETUP_CHANGED`, kill any active Prediction
    #     jobs targeting `proj_id` and delete all existing CNN features for `proj_id`.
    #     Then, if the project has a CNN network configured and at least one object is
    #     missing CNN features, enqueue a pending Prediction job.
    #     """
    #     if cause == PredictionCause.CNN_SETUP_CHANGED:
    #         cls.kill_existing_predictions(session, proj_id)
    #         # Delete CNN features, which depend on the CNN network and image position
    #         cls.delete_all(session, proj_id)
    #     project = session.get(Project, proj_id)
    #     if project is None or not project.cnn_network_id:
    #         return None
    #     if not cls.find_missing(session, project, fast=True):
    #         return None
    #     return cls.enqueue_prediction(session, proj_id, user_id, cause=cause)
