"""Decoders without a seed draw fresh noise per decode and leave the process-wide stream alone."""

from types import SimpleNamespace

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.ldm.audio.vae_sa3 import SoftNormBottleneck
from dinkster_inference.ldm.lightricks.vae.causal_video_autoencoder import ResnetBlock3D, VideoVAE


def twice_without_touching_the_global_stream(run):
    torch.manual_seed(5)
    before = torch.get_rng_state()
    first, second = run(), run()
    assert torch.equal(torch.get_rng_state(), before)
    return first, second


def test_ltx_decode_noise_is_fresh_per_decode():
    latent = torch.full((1, 4, 2, 8, 8), 2.0)
    decoded = []
    vae = VideoVAE.__new__(VideoVAE)
    torch.nn.Module.__init__(vae)
    vae.timestep_conditioning = True
    vae.decode_noise_scale = 0.25
    vae.decode_timestep = 0.05
    vae.per_channel_statistics = SimpleNamespace(un_normalize=lambda x: x)
    vae.decoder = lambda x, timestep, output_buffer: decoded.append(x) or x

    first, second = twice_without_touching_the_global_stream(lambda: vae.decode(latent))

    assert not torch.equal(first, second)
    for mixed in (first, second):
        # 0.25 parts unit noise on 0.75 parts of the latent.
        noise = (mixed - 0.75 * 2.0) / 0.25
        assert abs(float(noise.mean())) < 0.25 and 0.8 < float(noise.std()) < 1.2
    assert torch.equal(latent, torch.full((1, 4, 2, 8, 8), 2.0))


def test_ltx_injected_noise_is_one_fresh_spatial_field_per_draw():
    hidden = torch.zeros(2, 3, 4, 16, 16)
    scale = torch.tensor([1.0, 2.0, -1.0]).reshape(3, 1, 1)
    block = ResnetBlock3D.__new__(ResnetBlock3D)

    first, second = twice_without_touching_the_global_stream(
        lambda: block._feed_spatial_noise(hidden, scale)
    )

    assert not torch.equal(first, second)
    for noised in (first, second):
        field = noised[0, 0, 0]
        assert 0.8 < float(field.std()) < 1.2
        # Every sample, channel and frame carries the same field, scaled per channel.
        assert torch.equal(noised, (field * scale)[None, :, None].expand_as(noised))


def test_stable_audio_bottleneck_noise_is_fresh_per_decode():
    bottleneck = SoftNormBottleneck(dim=4, noise_augment_dim=2, noise_regularize=True)
    with torch.no_grad():
        bottleneck.noise_scaling_factor.fill_(3.0)
    latent = torch.linspace(-1, 1, 4 * 256).reshape(1, 4, 256)

    first, second = twice_without_touching_the_global_stream(
        lambda: bottleneck.decode(latent).detach()
    )

    assert first.shape == (1, 6, 256)
    assert not torch.equal(first[:, :4], second[:, :4])
    assert not torch.equal(first[:, 4:], second[:, 4:])
    for decoded in (first, second):
        # Regularizing noise is a thousandth of each channel's spread; the added channels
        # are unit noise times their scale.
        assert float((decoded[:, :4] - latent).abs().max()) < 0.01
        assert 2.4 < float(decoded[:, 4:].std()) < 3.6
