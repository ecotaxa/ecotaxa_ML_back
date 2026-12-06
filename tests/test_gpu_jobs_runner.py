from os import EX_TEMPFAIL
from unittest.mock import MagicMock

import pytest

import ml_jobs_runner
from BG_operations.JobsManager import JobsManager
from DB.Job import DBJobStateEnum
from DB.helpers.Connection import DatabaseConnectionException


@pytest.fixture
def common_mocks(monkeypatch):
    mock_config = MagicMock()
    monkeypatch.setattr("ml_jobs_runner.Config", MagicMock(return_value=mock_config))

    mock_connection = MagicMock()
    monkeypatch.setattr("ml_jobs_runner.Connection", mock_connection)

    mock_gpu_predict = MagicMock()
    mock_gpu_predict.JOB_TYPE = "Prediction"
    monkeypatch.setattr("ml_jobs_runner.GPUPredictForProject", mock_gpu_predict)

    mock_manager_cls = MagicMock(spec=JobsManager)
    monkeypatch.setattr("ml_jobs_runner.JobsManager", mock_manager_cls)

    mock_manager_instance = mock_manager_cls.return_value.__enter__.return_value

    mock_print = MagicMock()
    monkeypatch.setattr("builtins.print", mock_print)

    mock_sleep = MagicMock()
    monkeypatch.setattr("ml_jobs_runner.time.sleep", mock_sleep)

    return {
        "config": mock_config,
        "gpu_predict": mock_gpu_predict,
        "manager_cls": mock_manager_cls,
        "manager_instance": mock_manager_instance,
        "print": mock_print,
        "sleep": mock_sleep,
    }


def test_main_one_shot_with_job(monkeypatch, common_mocks):
    # Setup environment
    monkeypatch.setenv("ONE_SHOT", "1")

    mock_manager_cls = common_mocks["manager_cls"]
    mock_manager_instance = common_mocks["manager_instance"]
    mock_gpu_predict = common_mocks["gpu_predict"]

    mock_runner = MagicMock()
    mock_runner.final_state = DBJobStateEnum.Finished

    # Simulate that a job was run (the_runners is populated)
    def side_effect_run_one():
        mock_manager_cls.the_runners = [mock_runner]

    mock_manager_instance.run_one.side_effect = side_effect_run_one
    mock_manager_cls.the_runners = []

    # Execute
    ret = ml_jobs_runner.main()

    # Verify
    assert ret == 0
    mock_manager_instance.run_one.assert_called_once()
    assert mock_manager_cls.INCLUDE == [mock_gpu_predict.JOB_TYPE]
    mock_manager_cls.wait_runners.assert_called_once()
    assert mock_manager_cls.call_count == 1


@pytest.mark.parametrize(
    "job_state",
    [DBJobStateEnum.Error, DBJobStateEnum.Running, None],
)
def test_main_one_shot_with_job_failed_state(monkeypatch, common_mocks, job_state):
    monkeypatch.setenv("ONE_SHOT", "1")

    mock_manager_cls = common_mocks["manager_cls"]
    mock_manager_instance = common_mocks["manager_instance"]

    mock_runner = MagicMock()
    mock_runner.final_state = job_state

    def side_effect_run_one():
        mock_manager_cls.the_runners = [mock_runner]

    mock_manager_instance.run_one.side_effect = side_effect_run_one
    mock_manager_cls.the_runners = []

    ret = ml_jobs_runner.main()

    assert ret == 1
    mock_manager_cls.wait_runners.assert_called_once()
    assert mock_manager_cls.call_count == 1


def test_main_one_shot_no_job(monkeypatch, common_mocks):
    # Setup environment
    monkeypatch.setenv("ONE_SHOT", "1")

    mock_manager_cls = common_mocks["manager_cls"]
    mock_manager_instance = common_mocks["manager_instance"]
    mock_print = common_mocks["print"]

    mock_manager_cls.the_runners = []

    # Simulate no job found
    mock_manager_instance.run_one.side_effect = None

    # Execute
    ret = ml_jobs_runner.main()

    # Verify
    assert ret == 0
    mock_manager_instance.run_one.assert_called_once()
    mock_print.assert_called_with("WARNING: Nothing to do in one shot mode")


def test_main_loop_until_job(monkeypatch, common_mocks):
    # Setup environment
    monkeypatch.delenv("ONE_SHOT", raising=False)

    mock_manager_cls = common_mocks["manager_cls"]
    mock_manager_instance = common_mocks["manager_instance"]
    mock_sleep = common_mocks["sleep"]

    # Simulate no job for 2 iterations, then a job
    mock_manager_cls.the_runners = []
    mock_runner = MagicMock()
    mock_runner.final_state = DBJobStateEnum.Finished

    def side_effect_run_one():
        if mock_manager_instance.run_one.call_count >= 3:
            mock_manager_cls.the_runners = [mock_runner]

    mock_manager_instance.run_one.side_effect = side_effect_run_one

    # Execute
    ret = ml_jobs_runner.main()

    # Verify
    assert ret == 0
    assert mock_manager_instance.run_one.call_count == 3
    assert mock_sleep.call_count == 3
    mock_sleep.assert_called_with(10)
    mock_manager_cls.wait_runners.assert_called_once()


def test_base_job_runner_common_run_finished(monkeypatch):
    from BG_operations.JobsManager import BaseJobRunner

    runner = BaseJobRunner.__new__(BaseJobRunner)
    runner.db_job = MagicMock(id=42)
    runner.sce_class = MagicMock()
    runner.final_state = None

    mock_sce = MagicMock()
    mock_sce.__enter__.return_value = mock_sce
    mock_sce.final_state = DBJobStateEnum.Finished
    mock_db_job = MagicMock(state=DBJobStateEnum.Starting)
    mock_sce.session.get.return_value = mock_db_job
    monkeypatch.setattr(
        "BG_operations.JobsManager.JobsManager.instantiate",
        MagicMock(return_value=mock_sce),
    )
    monkeypatch.setattr("BG_operations.JobsManager.LogsSwitcher", MagicMock())

    res = runner.common_run("Thread test")

    assert res == 0
    assert mock_db_job.state == DBJobStateEnum.Running
    mock_sce.session.commit.assert_called_once()
    assert runner.final_state == DBJobStateEnum.Finished


def test_base_job_runner_common_run_db_exhausted_in_background(monkeypatch):
    from sqlalchemy.exc import OperationalError
    from BG_operations.JobsManager import BaseJobRunner

    runner = BaseJobRunner.__new__(BaseJobRunner)
    runner.db_job = MagicMock(id=42)
    runner.sce_class = MagicMock()
    runner.final_state = None

    mock_sce = MagicMock()
    mock_sce.__enter__.return_value = mock_sce
    mock_sce.session.get.return_value = MagicMock(state=DBJobStateEnum.Starting)
    mock_sce.run_in_background.side_effect = OperationalError(
        "SELECT 1", {}, Exception("too many clients already")
    )
    monkeypatch.setattr(
        "BG_operations.JobsManager.JobsManager.instantiate",
        MagicMock(return_value=mock_sce),
    )
    monkeypatch.setattr("BG_operations.JobsManager.LogsSwitcher", MagicMock())

    with pytest.raises(OperationalError):
        runner.common_run("Thread test")

    assert runner.final_state == DBJobStateEnum.Error


def test_base_job_runner_common_run_db_exhausted_on_instantiate(monkeypatch):
    from BG_operations.JobsManager import BaseJobRunner

    runner = BaseJobRunner.__new__(BaseJobRunner)
    runner.db_job = MagicMock(id=42)
    runner.sce_class = MagicMock()
    runner.final_state = None
    runner.tech_error = MagicMock()

    monkeypatch.setattr(
        "BG_operations.JobsManager.JobsManager.instantiate",
        MagicMock(side_effect=DatabaseConnectionException("Failed to get a DB connection")),
    )

    res = runner.common_run("Thread test")

    assert res == EX_TEMPFAIL
    assert runner.final_state == DBJobStateEnum.Error
    runner.tech_error.assert_not_called()


def test_base_job_runner_common_run_error_on_instantiate(monkeypatch):
    from sqlalchemy.exc import OperationalError
    from BG_operations.JobsManager import BaseJobRunner

    runner = BaseJobRunner.__new__(BaseJobRunner)
    runner.db_job = MagicMock(id=42)
    runner.sce_class = MagicMock()
    runner.final_state = None
    runner.tech_error = MagicMock(
        side_effect=OperationalError(
            "SELECT 1", {}, Exception("too many clients already")
        )
    )

    monkeypatch.setattr(
        "BG_operations.JobsManager.JobsManager.instantiate",
        MagicMock(
            side_effect=OperationalError(
                "SELECT 1", {}, Exception("remaining connection slots are reserved")
            )
        ),
    )

    with pytest.raises(OperationalError):
        runner.common_run("Thread test")

    assert runner.final_state == DBJobStateEnum.Error
