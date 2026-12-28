import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.k_diffusion import sampling

SIGMAS = torch.tensor([4.0, 2.0, 1.0, 0.0])


class Model:
    """The sampler's model as a sampling call builds it: it carries the initial noise."""

    def __init__(self, noise):
        self.noise = noise

    def __call__(self, x, sigma, **extra_args):
        return x * 0.5


def euler_with_churn(x, draw):
    gamma = 2 ** 0.5 - 1
    for sigma, sigma_next in zip(SIGMAS[:-1], SIGMAS[1:]):
        sigma_hat = sigma * (gamma + 1)
        x = x + draw(x) * (sigma_hat ** 2 - sigma ** 2) ** 0.5
        x = x + (x - x * 0.5) / sigma_hat * (sigma_next - sigma_hat)
    return x


@pytest.mark.parametrize("kept", [torch.float32, torch.float16, torch.bfloat16])
def test_churn_keeps_its_serial_seeded_values_without_touching_the_global_stream(kept):
    # Serially the churn draws used to continue the stream that produced the initial noise,
    # which is drawn in float32, kept in the latent's dtype and sampled in float32.
    stream = torch.Generator().manual_seed(123)
    noise = torch.randn(2, 4, 8, 8, generator=stream).to(kept).to(torch.float32)
    expected = euler_with_churn(noise * 4.0, lambda x: torch.randn(x.shape, generator=stream))

    torch.manual_seed(7)
    before = torch.get_rng_state()
    actual = sampling.sample_euler(Model(noise), noise * 4.0, SIGMAS, extra_args={"seed": 123}, s_churn=3.0, disable=True)

    assert torch.equal(actual, expected)
    assert torch.equal(torch.get_rng_state(), before)


def test_step_noise_of_interleaved_calls_and_unplaced_initial_noise_stay_separate():
    first_noise = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(1))
    # Initial noise that is not the first draw of its seed, as with a batch index.
    other_stream = torch.Generator().manual_seed(2)
    torch.randn(1, 4, 8, 8, generator=other_stream)
    other_noise = torch.randn(1, 4, 8, 8, generator=other_stream)

    def draws(order):
        samplers = {1: sampling.step_noise_sampler(Model(first_noise), 1), 2: sampling.step_noise_sampler(Model(other_noise), 2)}
        out = {1: [], 2: []}
        for seed in order:
            out[seed].append(samplers[seed](first_noise))
        return out

    serial, interleaved = draws([1, 1, 1, 2, 2, 2]), draws([1, 2, 2, 1, 2, 1])
    for seed in (1, 2):
        assert all(torch.equal(a, b) for a, b in zip(serial[seed], interleaved[seed]))
    assert not any(torch.equal(draw, other_noise) for draw in serial[2])
