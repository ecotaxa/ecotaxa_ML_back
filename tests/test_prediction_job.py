import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from psycopg2.errors import DeadlockDetected, UniqueViolation
from sqlalchemy.exc import IntegrityError, OperationalError

from API_models.filters import ProjectFiltersDict
from API_models.prediction import PredictionReq
from API_operations.helpers.Service import Service
from BO.Job import JobBO
from DB.Job import Job, DBJobStateEnum
from helpers import DateTime

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
from API_operations.GPU_Prediction import GPUPredictForProject


def create_DB_job(session, job_type: str, user_id: int, args: dict) -> int:
    """
    Create a job directly in the DB.
    """
    job = Job()
    job.state = DBJobStateEnum.Pending
    job.progress_msg = JobBO.PENDING_MESSAGE
    job.creation_date = job.updated_on = DateTime.now_time()
    job.type = job_type
    job.owner_id = user_id
    job.params = json.dumps(args)
    job.inside = job.reply = json.dumps({})
    job.messages = json.dumps([])
    session.add(job)
    session.flush([job])
    job_id = job.id
    session.commit()
    return job_id


def test_prediction_job(database):
    features = ["obj.depth_min", "obj.depth_max", "fre.area"]
    req: PredictionReq = PredictionReq(
        project_id=1, source_project_ids=[2, 3], features=features
    )
    filters: ProjectFiltersDict = {}
    job = GPUPredictForProject(req, filters)
    with Service() as sce:
        job.job_id = create_DB_job(sce.session, job.JOB_TYPE, 1, job.init_args({}))
    job.do_background()


class _FakeResult:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.rowcount = len(rows)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.rows)


def test_classify_exact_chunk_size_does_not_predict_empty_chunk(monkeypatch):
    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.CHUNK_SIZE = 3  # 10K in original bug
    job.req = SimpleNamespace(use_scn=False, project_id=1)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()

    tgt_res = _FakeResult([(1, None, 1.0), (2, None, 2.0), (3, None, 3.0)])
    classifier = MagicMock()
    classifier.predict_all.return_value = ([1, 1, 1], [1.0, 1.0, 1.0])

    target_obj_set = MagicMock()
    target_obj_set.classify_auto_mult.return_value = (3, {})
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.EnumeratedObjectSet",
        MagicMock(return_value=target_obj_set),
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats", MagicMock()
    )

    nb_changes = job.classify(MagicMock(), tgt_res, classifier, ["fre.area"], {})

    assert nb_changes == 3
    classifier.predict_all.assert_called_once()
    target_obj_set.classify_auto_mult.assert_called_once()


def test_prediction_req_normalizes_pre_mapping_keys_and_values():
    req = PredictionReq(
        project_id=1,
        source_project_ids=[2],
        features=["fre.area"],
        pre_mapping={"30815": "1001", 85069: 1002, "bad": "x"},
    )

    assert req.pre_mapping[30815] == 1001
    assert req.pre_mapping[85069] == 1002
    assert "bad" not in req.pre_mapping


@pytest.mark.parametrize("orig_exc", [UniqueViolation(), DeadlockDetected()])
def test_classify_conflict_rolls_back_and_sets_job_error(monkeypatch, orig_exc):
    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.CHUNK_SIZE = 2
    job.req = SimpleNamespace(use_scn=False, project_id=1)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()
    job.set_job_result = MagicMock()

    tgt_res = _FakeResult([(1, None, 1.0), (2, None, 2.0), (3, None, 3.0)])
    classifier = MagicMock()
    classifier.predict_all.return_value = ([1, 1], [1.0, 1.0])

    err_cls = (
        IntegrityError if isinstance(orig_exc, UniqueViolation) else OperationalError
    )
    db_err = err_cls("stmt", {}, orig_exc)

    target_obj_set = MagicMock()
    target_obj_set.classify_auto_mult.side_effect = [
        (2, {}),
        db_err,
    ]
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.EnumeratedObjectSet",
        MagicMock(return_value=target_obj_set),
    )
    update_stats_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats",
        update_stats_mock,
    )

    ret = job.classify(MagicMock(), tgt_res, classifier, ["fre.area"], {})

    assert ret is None
    job.session.commit.assert_called_once()
    job.session.rollback.assert_called_once()
    update_stats_mock.assert_not_called()
    job.set_job_result.assert_called_once()
    kwargs = job.set_job_result.call_args.kwargs
    assert kwargs["errors"] == ["Another prediction runs on same data"]
    assert kwargs["infos"] == {"status": "error", "rowcount": 2}


def test_classify_reraises_non_conflict_db_error(monkeypatch):
    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.CHUNK_SIZE = 2
    job.req = SimpleNamespace(use_scn=False, project_id=1)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()
    job.set_job_result = MagicMock()

    tgt_res = _FakeResult([(1, None, 1.0)])
    classifier = MagicMock()
    classifier.predict_all.return_value = ([1], [1.0])

    target_obj_set = MagicMock()
    target_obj_set.classify_auto_mult.side_effect = OperationalError(
        "stmt", {}, RuntimeError("connection lost")
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.EnumeratedObjectSet",
        MagicMock(return_value=target_obj_set),
    )

    with pytest.raises(OperationalError):
        job.classify(MagicMock(), tgt_res, classifier, ["fre.area"], {})

    job.set_job_result.assert_not_called()


def test_ensure_deep_features_passes_project_orm_objects(monkeypatch):
    from DB.Project import Project

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.req = SimpleNamespace(source_project_ids=[2, 3])
    src_prj_2 = Project(projid=2, title="Src 2", instrument_id="Zooscan")
    src_prj_3 = Project(projid=3, title="Src 3", instrument_id="Zooscan")
    tgt_prj = Project(
        projid=1,
        title="Target",
        instrument_id="Zooscan",
        cnn_network_id="SCN_zooscan_group1",
    )

    qry = MagicMock()
    qry.filter.return_value.all.return_value = [src_prj_2, src_prj_3]
    job.ro_session = MagicMock()
    job.ro_session.query.return_value = qry

    called_with = []

    def fake_ensure_for(project, model_name, progress_range=(5, 10)):
        called_with.append((project, model_name))
        return f"OK for {project.projid}"

    monkeypatch.setattr(job, "_ensure_deep_features_for", fake_ensure_for)

    job.ensure_deep_features(tgt_prj)

    assert called_with == [
        (tgt_prj, "SCN_zooscan_group1"),
        (src_prj_2, "SCN_zooscan_group1"),
        (src_prj_3, "SCN_zooscan_group1"),
    ]
    job.ro_session.query.assert_called_once_with(Project)
    job.ro_session.rollback.assert_called_once()


def test_ensure_deep_features_for_accepts_project_orm_object(monkeypatch):
    from DB.Project import Project

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.vault = MagicMock()
    job.models_dir = MagicMock()

    prj = Project(projid=42, title="Test", instrument_id="Zooscan")
    find_missing_mock = MagicMock(return_value={})
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.find_missing",
        find_missing_mock,
    )

    diag = job._ensure_deep_features_for(prj, "SCN_zooscan_group1")

    assert diag == "All CNN present for 42"
    find_missing_mock.assert_called_once_with(job.ro_session, prj)
    job.ro_session.rollback.assert_called_once()


def _make_prediction_job(req: PredictionReq) -> GPUPredictForProject:
    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 123
    job.req = req
    job.temp_for_jobs = MagicMock()
    job.temp_for_jobs.base_dir_for.return_value = "/tmp/job_123"
    job.session = MagicMock()
    job.ro_session = MagicMock()
    job._get_owner_id = MagicMock(return_value=1)
    job.update_progress = MagicMock()
    job.set_job_result = MagicMock()
    return job


def test_do_prediction_with_zero_features_and_no_scn_reports_error(monkeypatch):
    req = PredictionReq(project_id=1, source_project_ids=[2], features=[], use_scn=False)
    job = _make_prediction_job(req)

    user = SimpleNamespace(id=1)
    tgt_prj = SimpleNamespace(projid=1)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(user, tgt_prj)),
    )
    build_ls_mock = MagicMock()
    monkeypatch.setattr(job, "build_learning_set", build_ls_mock)
    create_training_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.TrainingBO.create_one",
        create_training_mock,
    )
    build_cls_mock = MagicMock()
    monkeypatch.setattr(job, "build_classifier", build_cls_mock)

    job.do_prediction()

    build_ls_mock.assert_not_called()
    create_training_mock.assert_not_called()
    build_cls_mock.assert_not_called()
    job.set_job_result.assert_called_once_with(
        errors=["No usable features for prediction"], infos={"status": "error"}
    )


def test_do_prediction_when_all_features_dropped_reports_error(monkeypatch):
    req = PredictionReq(
        project_id=1, source_project_ids=[2], features=["fre.area"], use_scn=False
    )
    job = _make_prediction_job(req)

    user = SimpleNamespace(id=1)
    tgt_prj = SimpleNamespace(projid=1)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(user, tgt_prj)),
    )
    monkeypatch.setattr(
        job,
        "build_learning_set",
        MagicMock(return_value=(np.empty((5, 0)), [1, 2, 1, 2, 1], [], {})),
    )
    create_training_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.TrainingBO.create_one",
        create_training_mock,
    )
    build_cls_mock = MagicMock()
    monkeypatch.setattr(job, "build_classifier", build_cls_mock)

    job.do_prediction()

    create_training_mock.assert_not_called()
    build_cls_mock.assert_not_called()
    job.set_job_result.assert_called_once_with(
        errors=["No usable features for prediction"], infos={"status": "error"}
    )


def test_do_prediction_with_zero_user_features_and_scn_succeeds(monkeypatch):
    req = PredictionReq(project_id=1, source_project_ids=[2], features=[], use_scn=True)
    job = _make_prediction_job(req)

    user = SimpleNamespace(id=1)
    tgt_prj = SimpleNamespace(projid=1)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(user, tgt_prj)),
    )
    ensure_deep_mock = MagicMock()
    monkeypatch.setattr(job, "ensure_deep_features", ensure_deep_mock)
    monkeypatch.setattr(
        job,
        "build_learning_set",
        MagicMock(return_value=(np.ones((5, 50)), [1, 2, 1, 2, 1], [], {})),
    )
    training = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.TrainingBO.create_one",
        MagicMock(return_value=training),
    )
    classifier = MagicMock()
    build_cls_mock = MagicMock(return_value=classifier)
    monkeypatch.setattr(job, "build_classifier", build_cls_mock)
    monkeypatch.setattr(job, "select_target", MagicMock(return_value="target_res"))
    monkeypatch.setattr(job, "classify", MagicMock(return_value=4))

    job.do_prediction()

    ensure_deep_mock.assert_called_once_with(tgt_prj, progress_range=(5, 10))
    build_cls_mock.assert_called_once()
    job.set_job_result.assert_called_once_with(errors=[], infos={"rowcount": 4})


def test_classify_with_zero_objects_rolls_back_and_does_not_commit(monkeypatch):
    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.CHUNK_SIZE = 2
    job.req = SimpleNamespace(use_scn=False, project_id=1)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()

    tgt_res = _FakeResult([])
    classifier = MagicMock()
    update_stats_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats",
        update_stats_mock,
    )

    nb_changes = job.classify(MagicMock(), tgt_res, classifier, ["fre.area"], {})

    assert nb_changes == 0
    classifier.predict_all.assert_not_called()
    update_stats_mock.assert_not_called()
    job.session.commit.assert_not_called()
    job.session.rollback.assert_called_once()


def test_do_prediction_with_zero_target_objects_creates_training_after_progress_and_rolls_back(
    monkeypatch,
):
    req = PredictionReq(
        project_id=1, source_project_ids=[2], features=["fre.area"], use_scn=False
    )
    job = _make_prediction_job(req)
    job.CHUNK_SIZE = 10

    events = []
    job.update_progress.side_effect = lambda pct, msg: events.append(
        ("progress", pct)
    )
    job.session.rollback.side_effect = lambda: events.append(("rollback",))

    def fake_create_one(*args, **kwargs):
        events.append(("create_training",))
        return MagicMock()

    monkeypatch.setattr(
        "API_operations.GPU_Prediction.TrainingBO.create_one", fake_create_one
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(SimpleNamespace(id=1), SimpleNamespace(projid=1))),
    )
    monkeypatch.setattr(
        job,
        "build_learning_set",
        MagicMock(return_value=(np.ones((5, 1)), [1, 2, 1, 2, 1], ["fre.area"], {})),
    )
    monkeypatch.setattr(job, "build_classifier", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(job, "select_target", MagicMock(return_value=_FakeResult([])))
    update_stats_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats",
        update_stats_mock,
    )

    job.do_prediction()

    assert events == [
        ("progress", 10),
        ("progress", 20),
        ("progress", 25),
        ("create_training",),
        ("rollback",),
        ("progress", 100),
    ]
    job.session.commit.assert_not_called()
    update_stats_mock.assert_not_called()
    job.set_job_result.assert_called_once_with(errors=[], infos={"rowcount": 0})


def test_is_killed_and_exit_if_killed(monkeypatch):
    from API_operations.helpers.JobService import JobKilled

    info_mock = MagicMock()
    monkeypatch.setattr("API_operations.helpers.JobService.logger.info", info_mock)

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.session = MagicMock()

    # Running job -> not killed
    job.session.query.return_value.filter.return_value.first.return_value = (
        DBJobStateEnum.Running,
        "Running",
    )
    assert job.is_killed() is False
    job.exit_if_killed()

    # Error job with another message -> not killed
    job.session.query.return_value.filter.return_value.first.return_value = (
        DBJobStateEnum.Error,
        "Some error",
    )
    assert job.is_killed() is False
    job.exit_if_killed()

    # Error job with KILLED_MESSAGE -> killed
    job.session.query.return_value.filter.return_value.first.return_value = (
        DBJobStateEnum.Error,
        JobBO.KILLED_MESSAGE,
    )
    assert job.is_killed() is True
    with pytest.raises(JobKilled):
        job.exit_if_killed()
    info_mock.assert_called_once_with("Job detected kill, exiting")


def test_classify_exits_when_killed_between_chunks(monkeypatch):
    from API_operations.helpers.JobService import JobKilled

    info_mock = MagicMock()
    monkeypatch.setattr("API_operations.helpers.JobService.logger.info", info_mock)

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.CHUNK_SIZE = 2
    job.req = SimpleNamespace(use_scn=False, project_id=1)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()

    # First chunk check: not killed; second chunk check: killed
    job.session.query.return_value.filter.return_value.first.side_effect = [
        (DBJobStateEnum.Running, "Running"),
        (DBJobStateEnum.Error, JobBO.KILLED_MESSAGE),
    ]

    tgt_res = _FakeResult([(1, None, 1.0), (2, None, 2.0), (3, None, 3.0)])
    classifier = MagicMock()
    classifier.predict_all.return_value = ([1, 1], [1.0, 1.0])

    target_obj_set = MagicMock()
    target_obj_set.classify_auto_mult.return_value = (2, {})
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.EnumeratedObjectSet",
        MagicMock(return_value=target_obj_set),
    )
    update_stats_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats",
        update_stats_mock,
    )

    with pytest.raises(JobKilled):
        job.classify(MagicMock(), tgt_res, classifier, ["fre.area"], {})

    info_mock.assert_called_once_with("Job detected kill, exiting")
    classifier.predict_all.assert_called_once()
    update_stats_mock.assert_not_called()


def test_ensure_deep_features_for_exits_when_killed_between_chunks(monkeypatch):
    from API_operations.helpers.JobService import JobKilled
    from DB.Project import Project

    info_mock = MagicMock()
    monkeypatch.setattr("API_operations.helpers.JobService.logger.info", info_mock)

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.DEEP_EXTRACT_CHUNK = 2
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()
    job.vault = MagicMock()
    job.models_dir = MagicMock()
    job.config = MagicMock()
    job.config.get_batch_size.return_value = 32
    job.config.get_workers.return_value = 1

    job.session.query.return_value.filter.return_value.first.side_effect = [
        (DBJobStateEnum.Running, "Running"),
        (DBJobStateEnum.Error, JobBO.KILLED_MESSAGE),
    ]

    prj = Project(projid=42, title="Test", instrument_id="Zooscan")
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.find_missing",
        MagicMock(return_value={1: "a.png", 2: "b.png", 3: "c.png"}),
    )
    extractor_instance = MagicMock()
    extractor_instance.run.return_value = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeaturesExtractor",
        MagicMock(return_value=extractor_instance),
    )
    save_mock = MagicMock(return_value=2)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.save",
        save_mock,
    )

    with pytest.raises(JobKilled):
        job._ensure_deep_features_for(prj, "SCN_zooscan_group1")

    info_mock.assert_called_once_with("Job detected kill, exiting")
    extractor_instance.run.assert_called_once()
    save_mock.assert_called_once()


def test_update_progress_exits_when_killed_without_overwriting_message(monkeypatch):
    from API_operations.helpers.JobService import JobKilled

    info_mock = MagicMock()
    monkeypatch.setattr("API_operations.helpers.JobService.logger.info", info_mock)

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.session = MagicMock()

    job_bo = MagicMock()
    job_bo.state = DBJobStateEnum.Error
    job_bo.progress_msg = JobBO.KILLED_MESSAGE
    job_bo.__enter__ = MagicMock(return_value=job_bo)
    job_bo.__exit__ = MagicMock(return_value=False)

    monkeypatch.setattr(
        "API_operations.helpers.JobService.JobBO.get_for_update",
        MagicMock(return_value=job_bo),
    )

    with pytest.raises(JobKilled):
        job.update_progress(50, "Classified 100 rows")

    info_mock.assert_called_once_with("Job detected kill, exiting")
    assert job_bo.progress_msg == JobBO.KILLED_MESSAGE


def test_run_in_background_handles_job_killed_cleanly(monkeypatch):
    from API_operations.helpers.JobService import JobKilled

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.session = MagicMock()
    job.do_background = MagicMock(side_effect=JobKilled())
    get_for_update_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.helpers.JobService.JobBO.get_for_update",
        get_for_update_mock,
    )

    job.run_in_background()

    job.session.rollback.assert_called_once()
    get_for_update_mock.assert_not_called()


def test_ensure_deep_features_logs_progress(monkeypatch):
    from DB.Project import Project

    logged = []
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.logger.info",
        lambda msg, *args: logged.append(msg % args if args else msg),
    )

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.DEEP_EXTRACT_CHUNK = 2
    job.req = SimpleNamespace(source_project_ids=[2])
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()
    job.vault = MagicMock()
    job.models_dir = MagicMock()
    job.config = MagicMock()
    job.config.get_batch_size.return_value = 32
    job.config.get_workers.return_value = 1

    tgt_prj = Project(
        projid=1,
        title="Target",
        instrument_id="Zooscan",
        cnn_network_id="SCN_zooscan_group1",
    )
    src_prj = Project(projid=2, title="Source", instrument_id="Zooscan")
    job.ro_session.query.return_value.filter.return_value.all.return_value = [src_prj]

    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.find_missing",
        MagicMock(
            side_effect=[
                {10: "a.png", 11: "b.png", 12: "c.png"},
                {},
            ]
        ),
    )
    extractor_instance = MagicMock()
    extractor_instance.run.return_value = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeaturesExtractor",
        MagicMock(return_value=extractor_instance),
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.save",
        MagicMock(side_effect=[2, 1]),
    )

    job.ensure_deep_features(tgt_prj)

    assert "Ensuring deep features for project 1 (1/2)" in logged
    assert "Extracting 3 missing CNN features for project 1" in logged
    assert "Project 1: done 2/3 CNN features (66.7%)" in logged
    assert "Project 1: done 3/3 CNN features (100.0%)" in logged
    assert "OK, 3 CNN features computed and written for 1" in logged
    assert "Ensuring deep features for project 2 (2/2)" in logged
    assert "All CNN present for 2" in logged
    job.update_progress.assert_any_call(
        6, "Project 1: done 2/3 CNN features (66.7%)"
    )
    job.update_progress.assert_any_call(
        7, "Project 1: done 3/3 CNN features (100.0%)"
    )
    assert job.update_progress.call_count == 2


def test_classify_logs_progress(monkeypatch):
    logged = []
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.logger.info",
        lambda msg, *args: logged.append(msg % args if args else msg),
    )

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.CHUNK_SIZE = 2
    job.req = SimpleNamespace(use_scn=False, project_id=7)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()

    tgt_res = _FakeResult([(1, None, 1.0), (2, None, 2.0), (3, None, 3.0)])
    classifier = MagicMock()
    classifier.predict_all.side_effect = [
        ([1, 1], [1.0, 1.0]),
        ([1], [1.0]),
    ]

    target_obj_set = MagicMock()
    target_obj_set.classify_auto_mult.side_effect = [(2, {}), (1, {})]
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.EnumeratedObjectSet",
        MagicMock(return_value=target_obj_set),
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats", MagicMock()
    )

    nb_changes = job.classify(MagicMock(), tgt_res, classifier, ["fre.area"], {})

    assert nb_changes == 3
    assert "Classifying 3 objects for project 7" in logged
    assert "Classified 2/3 objects (66.7%)" in logged
    assert "Classified 3/3 objects (100.0%)" in logged
    assert "Classify done." in logged


def test_np_read_empty_returns_2d_array():
    from BO.ProjectSet import FeatureConsistentProjectSet

    obj_ids = []
    classif_ids = []
    arr_0 = FeatureConsistentProjectSet.np_read(iter([]), 0, [], obj_ids, classif_ids, {})
    assert arr_0.shape == (0, 0)

    arr_2 = FeatureConsistentProjectSet.np_read(
        iter([]), 0, ["fre.area", "obj.depth_min"], obj_ids, classif_ids, {}
    )
    assert arr_2.shape == (0, 2)


def test_build_learning_set_empty_with_no_features_and_scn(monkeypatch):
    req = PredictionReq(project_id=1, source_project_ids=[2], features=[], use_scn=True)
    job = _make_prediction_job(req)

    fake_ls = MagicMock()
    fake_ls.np_read_all.return_value = (np.array([], dtype=np.float32), [], [])
    fake_ls.np_stats.return_value = ({}, {})
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.LimitedInCategoriesProjectSet",
        MagicMock(return_value=fake_ls),
    )

    clean_np, classif_ids, used_features, medians = job.build_learning_set(req)

    assert clean_np.shape == (0, 0)
    assert classif_ids == []
    assert used_features == []
    assert medians == {}


def test_build_learning_set_empty_with_features(monkeypatch):
    req = PredictionReq(
        project_id=1, source_project_ids=[2], features=["fre.area"], use_scn=False
    )
    job = _make_prediction_job(req)

    fake_ls = MagicMock()
    fake_ls.np_read_all.return_value = (np.empty((0, 1), dtype=np.float32), [], [])
    fake_ls.np_stats.return_value = ({"fre.area": np.nan}, {"fre.area": np.nan})
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.LimitedInCategoriesProjectSet",
        MagicMock(return_value=fake_ls),
    )

    clean_np, classif_ids, used_features, medians = job.build_learning_set(req)

    assert clean_np.shape[0] == 0
    assert classif_ids == []
    assert used_features == []
    assert medians == {}


def test_do_prediction_empty_learning_set_reports_error(monkeypatch):
    req = PredictionReq(project_id=1, source_project_ids=[2], features=[], use_scn=True)
    job = _make_prediction_job(req)

    user = SimpleNamespace(id=1)
    tgt_prj = SimpleNamespace(projid=1)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(user, tgt_prj)),
    )
    monkeypatch.setattr(job, "ensure_deep_features", MagicMock())
    monkeypatch.setattr(
        job,
        "build_learning_set",
        MagicMock(return_value=(np.empty((0, 0), dtype=np.float32), [], [], {})),
    )
    create_training_mock = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.TrainingBO.create_one",
        create_training_mock,
    )
    build_cls_mock = MagicMock()
    monkeypatch.setattr(job, "build_classifier", build_cls_mock)

    job.do_prediction()

    create_training_mock.assert_not_called()
    build_cls_mock.assert_not_called()
    job.set_job_result.assert_called_once_with(
        errors=["Learning set is empty"], infos={"status": "error"}
    )


@pytest.mark.parametrize("filters", [{}, {"taxo": None, "statusfilter": ""}])
def test_do_prediction_cnn_only_exits_before_classification(monkeypatch, filters):
    req = PredictionReq(
        project_id=1,
        source_project_ids=[1],
        features=[],
        categories=[0],
        use_scn=True,
    )
    job = _make_prediction_job(req)
    job.filters = filters

    user = SimpleNamespace(id=1)
    tgt_prj = SimpleNamespace(projid=1)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(user, tgt_prj)),
    )
    ensure_deep_mock = MagicMock()
    monkeypatch.setattr(job, "ensure_deep_features", ensure_deep_mock)
    build_ls_mock = MagicMock()
    monkeypatch.setattr(job, "build_learning_set", build_ls_mock)
    build_cls_mock = MagicMock()
    monkeypatch.setattr(job, "build_classifier", build_cls_mock)
    classify_mock = MagicMock()
    monkeypatch.setattr(job, "classify", classify_mock)

    job.do_prediction()

    ensure_deep_mock.assert_called_once_with(tgt_prj, progress_range=(5, 100))
    build_ls_mock.assert_not_called()
    build_cls_mock.assert_not_called()
    classify_mock.assert_not_called()
    job.update_progress.assert_any_call(100, "Deep learning features ensured")
    job.set_job_result.assert_called_once_with(errors=[], infos={"rowcount": 0})


@pytest.mark.parametrize(
    "source_project_ids,categories,filters",
    [
        ([1], [0], {"taxo": "123"}),
        ([2], [0], {}),
        ([1], [123], {}),
    ],
)
def test_do_prediction_non_cnn_only_proceeds_to_classification(
    monkeypatch, source_project_ids, categories, filters
):
    req = PredictionReq(
        project_id=1,
        source_project_ids=source_project_ids,
        features=[],
        categories=categories,
        use_scn=True,
    )
    job = _make_prediction_job(req)
    job.filters = filters

    user = SimpleNamespace(id=1)
    tgt_prj = SimpleNamespace(projid=1)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.RightsBO.user_wants",
        MagicMock(return_value=(user, tgt_prj)),
    )
    ensure_deep_mock = MagicMock()
    monkeypatch.setattr(job, "ensure_deep_features", ensure_deep_mock)
    build_ls_mock = MagicMock(
        return_value=(np.ones((5, 50)), [1, 2, 1, 2, 1], [], {})
    )
    monkeypatch.setattr(job, "build_learning_set", build_ls_mock)
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.TrainingBO.create_one",
        MagicMock(return_value=MagicMock()),
    )
    build_cls_mock = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(job, "build_classifier", build_cls_mock)
    monkeypatch.setattr(job, "select_target", MagicMock(return_value="target_res"))
    classify_mock = MagicMock(return_value=2)
    monkeypatch.setattr(job, "classify", classify_mock)

    job.do_prediction()

    ensure_deep_mock.assert_called_once_with(tgt_prj, progress_range=(5, 10))
    build_ls_mock.assert_called_once_with(req)
    build_cls_mock.assert_called_once()
    classify_mock.assert_called_once()
    job.set_job_result.assert_called_once_with(errors=[], infos={"rowcount": 2})


def test_ensure_deep_features_custom_progress_range(monkeypatch):
    from DB.Project import Project

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.DEEP_EXTRACT_CHUNK = 2
    job.req = SimpleNamespace(source_project_ids=[])
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()
    job.vault = MagicMock()
    job.models_dir = MagicMock()
    job.config = MagicMock()
    job.config.get_batch_size.return_value = 32
    job.config.get_workers.return_value = 1

    tgt_prj = Project(
        projid=1,
        title="Target",
        instrument_id="Zooscan",
        cnn_network_id="SCN_zooscan_group1",
    )

    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.find_missing",
        MagicMock(return_value={10: "a.png", 11: "b.png", 12: "c.png"}),
    )
    extractor_instance = MagicMock()
    extractor_instance.run.return_value = MagicMock()
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeaturesExtractor",
        MagicMock(return_value=extractor_instance),
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.DeepFeatures.save",
        MagicMock(side_effect=[2, 1]),
    )

    job.ensure_deep_features(tgt_prj, progress_range=(5, 100))

    job.update_progress.assert_any_call(
        68, "Project 1: done 2/3 CNN features (66.7%)"
    )
    job.update_progress.assert_any_call(
        100, "Project 1: done 3/3 CNN features (100.0%)"
    )


def test_classify_custom_progress_range(monkeypatch):
    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.CHUNK_SIZE = 2
    job.req = SimpleNamespace(use_scn=False, project_id=7)
    job.ro_session = MagicMock()
    job.session = MagicMock()
    job.update_progress = MagicMock()

    tgt_res = _FakeResult([(1, None, 1.0), (2, None, 2.0), (3, None, 3.0)])
    classifier = MagicMock()
    classifier.predict_all.side_effect = [
        ([1, 1], [1.0, 1.0]),
        ([1], [1.0]),
    ]

    target_obj_set = MagicMock()
    target_obj_set.classify_auto_mult.side_effect = [(2, {}), (1, {})]
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.EnumeratedObjectSet",
        MagicMock(return_value=target_obj_set),
    )
    monkeypatch.setattr(
        "API_operations.GPU_Prediction.ProjectBO.update_taxo_stats", MagicMock()
    )

    nb_changes = job.classify(
        MagicMock(),
        tgt_res,
        classifier,
        ["fre.area"],
        {},
        progress_range=(50, 90),
    )

    assert nb_changes == 3
    # Progress is reported for every chunk, including the final partial one.
    job.update_progress.assert_any_call(
        76, "Classified 2/3 objects (66.7%)"
    )
    job.update_progress.assert_any_call(
        90, "Classified 3/3 objects (100.0%)"
    )
    assert job.update_progress.call_count == 2


def test_run_in_background_logs_error_even_when_db_unavailable(tmp_path, monkeypatch):
    from FS.TempDirForTasks import TempDirForTasks

    job = GPUPredictForProject.__new__(GPUPredictForProject)
    job.job_id = 42
    job.temp_for_jobs = TempDirForTasks(str(tmp_path))
    job.session = MagicMock()
    job.do_background = MagicMock(
        side_effect=OperationalError(
            "SELECT 1", {}, Exception("remaining connection slots are reserved")
        )
    )
    monkeypatch.setattr(
        "API_operations.helpers.JobService.JobBO.get_for_update",
        MagicMock(
            side_effect=OperationalError(
                "SELECT 1", {}, Exception("too many clients already")
            )
        ),
    )

    with pytest.raises(OperationalError):
        job.run_in_background()

    log_content = (tmp_path / "task000042" / "TaskLogBack.txt").read_text()
    assert "Unexpected termination of #42" in log_content
    assert "remaining connection slots are reserved" in log_content
    assert "Failed to update job #42 status in DB after error" in log_content
    assert "too many clients already" in log_content
