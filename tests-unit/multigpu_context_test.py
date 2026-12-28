from contextvars import ContextVar

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.sample import prepare_noise


def test_indexed_noise_preserves_other_jobs_random_streams():
    latent = torch.empty(3, 4, 6, 7)
    before = torch.get_rng_state()
    noise = prepare_noise(latent, 123, [2, 0, 2])
    assert torch.equal(torch.get_rng_state(), before)
    generator = torch.Generator().manual_seed(123)
    draws = [torch.randn(4, 6, 7, generator=generator) for _ in range(3)]
    assert torch.equal(noise, torch.stack([draws[2], draws[0], draws[2]]))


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
