from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from torch import nn

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import sd
from dinkster_inference.ldm.audio.vae_sa3 import SA3AudioVAE, SoftNormBottleneck
from dinkster_inference.ldm.lightricks.vae import causal_video_autoencoder as ltx
from dinkster_inference.ldm.lightricks.vae.na_diffusion_decoder import CausalDiffusionVAE


def seeded(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


class NoiseDecoder(nn.Module):
    comfy_has_chunked_io = True
    comfy_decode_rng = "random"

    def decode_output_shape(self, shape):
        return shape

    def decode(self, x, output_buffer=None, generator=None):
        out = x + torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
        if output_buffer is not None:
            output_buffer.copy_(out)
        return out

    def decode_tiled(self, x, generator=None, **kwargs):
        return self.decode(x, generator=generator)


def wrapper(monkeypatch, model, dims, owned=False):
    vae = sd.VAE(sd={"pixel_space_vae": torch.tensor(1.)}, device=torch.device("cpu"), dtype=torch.float32)
    vae.first_stage_model = model
    vae.latent_dim = dims
    vae.handles_tiling = owned
    vae.output_channels = 1
    vae.upscale_ratio = (lambda n: n, 1, 1) if dims == 3 else 1
    vae.upscale_index_formula = None
    vae.process_output = lambda x: x
    vae.memory_used_decode = lambda shape, dtype: torch.Size(shape).numel()
    monkeypatch.setattr(vae.patcher, "get_free_memory", lambda device: 1)
    monkeypatch.setattr(sd.model_management, "load_models_gpu", lambda *a, **kw: None)
    monkeypatch.setattr(sd.model_management, "soft_empty_cache", lambda: None)
    if dims == 3:
        vae.spacial_compression_decode = lambda: 64
    return vae


@pytest.mark.parametrize("dims,owned,chunked", [(1, False, True), (2, False, True), (3, False, True), (2, True, True), (3, True, True), (2, False, False)])
def test_seeded_oom_retry_matches_fresh_tiling(monkeypatch, dims, owned, chunked):
    model = NoiseDecoder()
    model.comfy_has_chunked_io = chunked
    vae = wrapper(monkeypatch, model, dims, owned)
    shape = {1: (2, 1, 301), 2: (2, 1, 67, 73), 3: (2, 1, 5, 7, 9)}[dims]
    samples = torch.linspace(-1, 1, torch.Size(shape).numel()).reshape(shape)
    tile_args = {}
    if dims == 3 and not owned:
        tile_args = dict(tile_x=8, tile_y=8, overlap=2, tile_t=5, overlap_t=1)
    if owned:
        tile = 256 // vae.spacial_compression_decode()
        tile_args = dict(tile_x=tile, tile_y=tile, overlap=tile // 4)
    reference_generator = seeded(91)
    global_state = torch.random.get_rng_state()
    expected = vae.decode_tiled(samples, **tile_args, vae_options={"generator": reference_generator})
    decode = model.decode
    calls = 0

    def fail_second_batch(x, **kwargs):
        nonlocal calls
        calls += 1
        out = decode(x, **kwargs)
        if calls == 2:
            monkeypatch.setattr(model, "decode", decode)
            raise torch.OutOfMemoryError("after noise and one completed batch")
        return out

    monkeypatch.setattr(model, "decode", fail_second_batch)
    generator = seeded(91)
    actual = vae.decode(samples, vae_options={"generator": generator})
    assert calls == 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(generator.get_state(), reference_generator.get_state())
    assert torch.equal(torch.random.get_rng_state(), global_state)


def test_unseeded_decode_and_retry_keep_global_rng_untouched(monkeypatch):
    model = NoiseDecoder()
    vae = wrapper(monkeypatch, model, 2)
    samples = torch.linspace(-1, 1, 2 * 67 * 73).reshape(2, 1, 67, 73)
    global_state = torch.random.get_rng_state()
    decode = model.decode
    streams = []

    def fail(x, **kwargs):
        generator = kwargs["generator"]
        streams.append((generator, generator.get_state()))
        decode(x, **kwargs)
        monkeypatch.setattr(model, "decode", decode)
        raise torch.OutOfMemoryError("after private noise")

    monkeypatch.setattr(model, "decode", fail)
    actual = vae.decode(samples)
    generator, entry_state = streams[0]
    reference = torch.Generator().set_state(entry_state)
    expected = vae.decode_tiled(samples, vae_options={"generator": reference})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(generator.get_state(), reference.get_state())
    barrier = Barrier(2)

    def concurrent(_):
        barrier.wait(timeout=10)
        return vae.decode(samples)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(concurrent, range(2))
    assert not torch.equal(first, second)
    assert torch.equal(global_state, torch.random.get_rng_state())


def test_sa3_seeded_noise_is_execution_local():
    model = SA3AudioVAE.__new__(SA3AudioVAE)
    nn.Module.__init__(model)
    model.bottleneck = SoftNormBottleneck(dim=2, noise_augment_dim=1, noise_regularize=True, auto_scale=True)
    with torch.no_grad():
        model.bottleneck.running_std.fill_(2)
        model.bottleneck.noise_scaling_factor.fill_(0.3)
    model.decoder = nn.Identity()
    model.pretransform = nn.Identity()
    model._pretransform_decode = lambda x: x
    x = torch.arange(26, dtype=torch.float32).reshape(1, 2, 13) / 13
    state = torch.random.get_rng_state()

    def decode(seed):
        return model.decode(x, generator=seeded(seed) if seed is not None else None)

    expected = [decode(7), decode(42)]
    barrier = Barrier(2)

    def concurrent(seed):
        barrier.wait(timeout=10)
        return decode(seed)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(concurrent, [7, 42]))
        unseeded = list(pool.map(concurrent, [None, None]))
    for actual, reference in zip(results, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert not torch.equal(results[0], results[1])
    assert not torch.equal(unseeded[0], unseeded[1])
    g = seeded(7)
    regularized = 2 * x + torch.randn(x.shape, generator=g) * 2e-3
    augmented = torch.randn((1, 1, 13), generator=g) * 0.3
    torch.testing.assert_close(results[0], torch.cat([regularized, augmented], dim=1), rtol=0, atol=0)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("chunk_bytes", [2**30, 1])
def test_ltx_decode_routes_seed_through_input_and_spatial_noise(monkeypatch, chunk_bytes):
    monkeypatch.setattr(ltx, "get_max_chunk_size", lambda device: chunk_bytes)
    model = ltx.VideoVAE(config=dict(
        dims=3, latent_channels=128, encoder_base_channels=4, decoder_base_channels=4,
        encoder_blocks=[], decoder_blocks=[("res_x", {"num_layers": 1, "inject_noise": True}),
                                          ("res_x_y", {"multiplier": 1, "inject_noise": True})],
        norm_layer="pixel_norm", timestep_conditioning=True, spatial_padding_mode="zeros",
    )).eval()
    g = seeded(321)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=g) * 0.05)
        model.per_channel_statistics.get_buffer("std-of-means").fill_(1)
        model.per_channel_statistics.get_buffer("mean-of-means").zero_()
    x = torch.linspace(-0.7, 0.9, 128 * 2 * 3 * 5).reshape(1, 128, 2, 3, 5)
    state = torch.random.get_rng_state()
    with torch.inference_mode():
        a = model.decode(x, generator=seeded(8))
        b = model.decode(x, generator=seeded(8))
        c = model.decode(x, generator=seeded(9))
        unseeded_a = model.decode(x)
        unseeded_b = model.decode(x)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not torch.equal(a, c)
    assert not torch.equal(unseeded_a, unseeded_b)
    assert torch.equal(state, torch.random.get_rng_state())


def test_causal_diffusion_preserves_seed_zero_default():
    class DiffusionNoise(nn.Module):
        def forward(self, x, generator):
            return torch.randn(x.shape, generator=generator)

    model = CausalDiffusionVAE.__new__(CausalDiffusionVAE)
    nn.Module.__init__(model)
    model.per_channel_statistics = ltx.processor()
    model.decoder = DiffusionNoise()
    with torch.no_grad():
        model.per_channel_statistics.get_buffer("std-of-means").fill_(1)
        model.per_channel_statistics.get_buffer("mean-of-means").zero_()
    x = torch.ones(1, 128, 1, 2, 3)
    state = torch.random.get_rng_state()
    vae = sd.VAE(no_init=True)
    vae.first_stage_model = model
    vae.device = torch.device("cpu")
    assert vae.decode_options() == {}
    torch.testing.assert_close(model.decode(x, **vae.decode_options()), torch.randn(x.shape, generator=seeded(0)), rtol=0, atol=0)
    torch.testing.assert_close(model.decode(x, **vae.decode_options(seed=67)), torch.randn(x.shape, generator=seeded(67)), rtol=0, atol=0)
    assert torch.equal(state, torch.random.get_rng_state())
