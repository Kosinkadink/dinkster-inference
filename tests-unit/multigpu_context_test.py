from contextvars import ContextVar
import threading

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference import memory_reservations


def test_device_worker_uses_each_submissions_context_after_failure():
    job = ContextVar("job", default=None)
    device = torch.device("cpu")
    pool = MultiGPUThreadPool([device])

    def fail():
        original = job.get()
        job.set("stale")
        raise ValueError(original)

    try:
        token = job.set("cancelled")
        pool.submit(device, fail)
        job.set("next")
        pool.submit(device, job.get)
        job.reset(token)
        pool.submit(device, job.get)
        _, error = pool.get_result(device)
        assert isinstance(error, ValueError) and error.args == ("cancelled",)
        assert pool.get_result(device) == ("next", None)
        assert pool.get_result(device) == (None, None)
    finally:
        pool.shutdown()


def test_queued_worker_keeps_callers_job_until_completion():
    device = torch.device("cpu")
    pool = MultiGPUThreadPool([device])
    proceed = threading.Event()
    try:
        pool.submit(device, proceed.wait, 10)
        with memory_reservations.job() as job:
            pool.submit(device, memory_reservations.current)
        assert job.active()
        proceed.set()
        assert pool.get_result(device) == (True, None)
        assert pool.get_result(device) == (job, None)
        assert not job.active()
    finally:
        proceed.set()
        pool.shutdown()
