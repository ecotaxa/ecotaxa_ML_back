# -*- coding: utf-8 -*-
# This file is part of Ecotaxa, see license.md in the application root directory for license informations.
# Copyright (C) 2021  Picheral, Colin, Irisson (UPMC-CNRS)
#
# A job runner dedicated to (even if only sometimes) GPU-needing operations
#
import os
import sys

from BG_operations import JobScheduler
from helpers.AppConfig import Config

# We set this one in env. and anyway TF is not working without it
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import time

from API_operations.GPU_Prediction import GPUPredictForProject
from BG_operations.JobScheduler import JobScheduler as JobSchedulerClass
from DB.Job import DBJobStateEnum
from DB.helpers.Connection import Connection


def main() -> int:
    Config().validate()
    Connection.APP_NAME = "ecotaxa_gpu_back"
    JobSchedulerClass.INCLUDE = [GPUPredictForProject.JOB_TYPE]
    # As soon as something is running, exit and free all resources
    # after waiting for the thread, i.e. job, to finish.
    while JobSchedulerClass.the_runner is None:
        with JobSchedulerClass() as sce:
            sce._run_one()

        if os.environ.get("ONE_SHOT"):
            if JobSchedulerClass.the_runner is None:
                print("WARNING: Nothing to do in one shot mode")
            break

        time.sleep(10)

    if JobSchedulerClass.the_runner is not None:
        runner = JobSchedulerClass.the_runner
        runner.join()
        if runner.final_state != DBJobStateEnum.Finished:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
