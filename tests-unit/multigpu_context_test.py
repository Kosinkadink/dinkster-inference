from contextvars import ContextVar

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.multigpu import MultiGPUThreadPool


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
