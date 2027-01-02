import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import sample, samplers, sampling_seed
from dinkster_inference.k_diffusion import sampling
from dinkster_inference.model_patcher import ModelPatcher
from dinkster_inference.sampling_cancel import use_cancellation

SIGMAS = torch.tensor([4.0, 2.0, 1.0, 0.0])
GAMMA = 2 ** 0.5 - 1


class LatentFormat:
    latent_channels = 4
    latent_dimensions = 2


class SamplingSpace:
    sigma_max = 4.0
    sigma_min = 0.0

    def timestep(self, sigma):
        return sigma

    def noise_scaling(self, sigma, noise, latent, max_denoise):
        return latent + sigma.reshape((-1,) + (1,) * (noise.ndim - 1)) * noise

    def inverse_noise_scaling(self, sigma, samples):
        return samples


class CurrentPatcher:
    def prepare_state(self, *args):
        pass

    def prepare_hook_patches_current_keyframe(self, *args):
        pass

    def get_free_memory(self, *args):
        return 1e30

    def apply_hooks(self, *args, **kwargs):
        return {}


class Model(torch.nn.Module):
    """A model that predicts half its input, with what sampling asks of a model."""

    def __init__(self):
        super().__init__()
        self.current_patcher = CurrentPatcher()
        self.latent_format = LatentFormat()
        self.model_sampling = SamplingSpace()
        self.seeds = []

    def get_dtype(self):
        return torch.float32

    def get_writable_model(self, *args):
        return None

    def memory_required(self, *args, **kwargs):
        return 0

    def scale_latent_inpaint(self, *, latent_image, **kwargs):
        return latent_image

    def process_latent_in(self, samples):
        return samples

    def process_latent_out(self, samples):
        return samples

    def extra_conds(self, **kwargs):
        return {}

    def extra_conds_shapes(self, **kwargs):
        return {}

    def apply_model(self, samples, sigma, **kwargs):
        self.seeds.append(kwargs["transformer_options"].get("sample_seed"))
        return samples * 0.5


def euler_with_churn(x, draw):
    for sigma, sigma_next in zip(SIGMAS[:-1], SIGMAS[1:]):
        sigma_hat = sigma * (GAMMA + 1)
        x = x + draw(x) * (sigma_hat ** 2 - sigma ** 2) ** 0.5
        x = x + (x - x * 0.5) / sigma_hat * (sigma_next - sigma_hat)
    return x


def sampled(noise, latent, seed, noise_generator, model=None):
    patcher = ModelPatcher(model or Model(), torch.device("cpu"), torch.device("cpu"))
    sampler = samplers.ksampler("euler", {"s_churn": 3.0})
    conditioning = [[torch.zeros(1, 1, 1), {}]]
    return sample.sample_custom(patcher, noise, 1.0, sampler, SIGMAS, conditioning, conditioning, latent,
                                disable_pbar=True, seed=seed, noise_generator=noise_generator)


def test_cancellation_without_progress_releases_the_model_for_retry():
    latent = torch.zeros(1, 4, 8, 8)
    noise = sample.prepare_noise(latent, 123)
    model = Model()
    with pytest.raises(InterruptedError, match="sampling cancelled"), use_cancellation(lambda: bool(model.seeds)):
        sampled(noise, latent, 123, None, model)
    assert model.seeds == [123]
    retry = sampled(noise, latent, 123, None, model)
    assert torch.equal(retry, sampled(noise, latent, 123, None))


@pytest.mark.parametrize("noise_inds", [None, [2, 0]])
def test_churn_continues_the_stream_of_the_initial_noise_through_a_sampling_call(noise_inds):
    # The churn draws used to come from the global stream that preparing the noise had seeded
    # and drawn from: with a batch index that is three draws of one latent each, of which two are kept.
    latent = torch.zeros(2, 4, 8, 8)
    stream = torch.Generator().manual_seed(123)
    if noise_inds is None:
        noise = torch.randn(2, 4, 8, 8, generator=stream)
    else:
        draws = [torch.randn(1, 4, 8, 8, generator=stream) for _ in range(3)]
        noise = torch.cat((draws[2], draws[0]))
    expected = euler_with_churn(noise * 4.0, lambda x: torch.randn(x.shape, generator=stream))

    torch.manual_seed(7)
    before = torch.get_rng_state()
    generator = sampling_seed.generator(123)
    prepared = sample.prepare_noise(latent, 123, noise_inds, generator=generator)
    actual = sampled(prepared, latent, 123, generator)

    assert torch.equal(prepared, noise)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    assert torch.equal(torch.get_rng_state(), before)


def test_churn_without_the_noise_stream_repeats_from_its_seed_and_leaves_the_global_stream():
    latent = torch.zeros(2, 4, 8, 8)
    noise = sample.prepare_noise(latent, 123)
    torch.manual_seed(7)
    before = torch.get_rng_state()

    first, second = sampled(noise, latent, 123, None), sampled(noise, latent, 123, None)

    assert torch.equal(first, second)
    assert not torch.equal(first, sampled(noise, latent, 124, None))
    assert torch.equal(torch.get_rng_state(), before)


def test_step_noise_of_interleaved_calls_stays_separate():
    x = torch.zeros(1, 4, 8, 8)

    def draws(order):
        streams = {seed: sampling_seed.generator(seed) for seed in (1, 2)}
        models = {seed: type("ModelK", (), {"noise_generator": streams[seed]})() for seed in (1, 2)}
        step_noise = {seed: sampling.step_noise_sampler(models[seed], seed) for seed in (1, 2)}
        out = {1: [], 2: []}
        for seed in order:
            out[seed].append(step_noise[seed](x))
        return out

    serial, interleaved = draws([1, 1, 1, 2, 2, 2]), draws([1, 2, 2, 1, 2, 1])
    for seed in (1, 2):
        assert all(torch.equal(a, b) for a, b in zip(serial[seed], interleaved[seed]))


def test_a_sampler_that_passes_its_arguments_to_the_model_is_not_handed_the_noise_stream():
    class OneCall(samplers.Sampler):
        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            return model_wrap(noise, sigmas[:1].expand(noise.shape[0]), **extra_args)

    latent = torch.zeros(2, 4, 8, 8)
    generator = sampling_seed.generator(123)
    noise = sample.prepare_noise(latent, 123, generator=generator)
    patcher = ModelPatcher(Model(), torch.device("cpu"), torch.device("cpu"))
    conditioning = [[torch.zeros(1, 1, 1), {}]]
    out = sample.sample_custom(patcher, noise, 1.0, OneCall(), SIGMAS, conditioning, conditioning, latent,
                               disable_pbar=True, seed=123, noise_generator=generator)
    torch.testing.assert_close(out, noise * 0.5)


def test_model_calls_see_the_seed_of_their_sampling_call_beside_its_sigmas():
    latent = torch.zeros(2, 4, 8, 8)
    for seed in (0, 2 ** 64 - 1):
        model = Model()
        sampled(sample.prepare_noise(latent, seed), latent, seed, None, model)
        assert model.seeds == [seed] * 3


def test_guider_reuse_after_callback_failure_does_not_reuse_the_failed_noise_stream():
    latent = torch.zeros(2, 4, 8, 8)
    model = Model()
    patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    guider = samplers.CFGGuider(patcher)
    conditioning = [[torch.zeros(1, 1, 1), {}]]
    guider.set_conds(conditioning, conditioning)
    sampler = samplers.ksampler("euler", {"s_churn": 3.0})
    failed_stream = sampling_seed.generator(123)
    noise = sample.prepare_noise(latent, 123, generator=failed_stream)
    before = torch.get_rng_state()

    def fail(*args):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        guider.sample(noise, latent, sampler, SIGMAS, callback=fail, disable_pbar=True,
                      seed=123, noise_generator=failed_stream)

    # Without a carried generator, this call must use its seed-offset stream,
    # not the generator the failed call left after drawing its first churn.
    retry_noise = sample.prepare_noise(latent, 456)
    stream = torch.Generator().manual_seed(458)
    expected = euler_with_churn(retry_noise * 4.0, lambda x: torch.randn(x.shape, generator=stream))
    actual = guider.sample(retry_noise, latent, sampler, SIGMAS, disable_pbar=True, seed=456)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    assert model.seeds == [123, 456, 456, 456]
    assert torch.equal(torch.get_rng_state(), before)
