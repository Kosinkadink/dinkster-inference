from contextvars import ContextVar

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.k_diffusion.sampling import default_noise_sampler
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


def test_stochastic_noise_wraps_and_isolates_interleaved_draws():
    latent = torch.empty(2, 4, 5, 7)
    before = torch.get_rng_state()
    first = default_noise_sampler(latent, 2**64 - 1)
    second = default_noise_sampler(latent, 123)
    expected_first = torch.Generator().manual_seed(0)
    expected_second = torch.Generator().manual_seed(124)
    for _ in range(2):
        assert torch.equal(first(1, 0), torch.randn(latent.shape, generator=expected_first))
        default_noise_sampler(latent)(1, 0)
        assert torch.equal(second(1, 0), torch.randn(latent.shape, generator=expected_second))
    assert torch.equal(torch.get_rng_state(), before)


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
