"""Replica scheduling preserves the shared tiler's numeric and lifetime contract."""

from copy import deepcopy

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True
args.use_pytorch_cross_attention = True
args.disable_xformers = True

from dinkster_inference import utils
from dinkster_inference.ldm.minimax.vae import ViT3DDecoder
from dinkster_inference.multigpu import MultiGPUThreadPool


@pytest.fixture
def pool():
    workers = MultiGPUThreadPool([torch.device("cpu", 0), torch.device("cpu", 1)])
    try:
        yield workers
    finally:
        workers.shutdown()


@pytest.mark.parametrize("shape", [(1, 4, 1, 2, 3), (2, 4, 8, 5, 7)])
def test_real_cpu_decoder_replicas_preserve_serial_tiles_and_frame_order(shape, pool):
    decoder = ViT3DDecoder(
        patch_size=2,
        patch_size_t=4,
        in_channels=4,
        out_channels=3,
        num_layers=2,
        heads=2,
        dim_head=16,
    )
    rng = torch.Generator().manual_seed(2374)
    with torch.no_grad():
        for name, parameter in decoder.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=rng) * 0.07)
            if "norm" in name and name.endswith("weight"):
                parameter.add_(1)
    replica = deepcopy(decoder)
    samples = torch.randn(shape, generator=rng)
    settings = dict(
        tile=(5, 3, 4), overlap=(2, 1, 2), upscale_amount=(4, 2, 2), out_channels=3
    )
    calls = [0, 0]

    def callback(model, index):
        @torch.inference_mode()
        def decode(tile):
            calls[index] += 1
            return model(tile)

        return decode

    workers = dict(zip(pool.devices, (callback(decoder, 0), callback(replica, 1))))
    with torch.inference_mode():
        expected = utils.tiled_scale_multidim(samples, decoder, **settings)
        actual = utils.tiled_scale_multidim(
            samples, decoder, tile_workers=workers, tile_pool=pool, **settings
        )
        full = decoder(samples)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == full.shape
    assert torch.isfinite(actual).all()
    if shape[2] == 1:
        torch.testing.assert_close(actual, full, rtol=0, atol=0)
        assert calls == [1, 0]
    else:
        assert all(calls)
        # Attention sees different context in tiles. Equality to full decode is
        # not the contract; replica execution must preserve the serial result.
        assert (actual - full).abs().max() > 1e-4


def test_shared_2d_tiles_equal_full_pointwise_decoder_at_seams_and_boundaries(pool):
    decoder = torch.nn.Conv2d(2, 3, 1)
    with torch.no_grad():
        decoder.weight.copy_(
            torch.tensor([[0.2, -0.7], [1.3, 0.4], [-0.6, 0.9]]).reshape(3, 2, 1, 1)
        )
        decoder.bias.copy_(torch.tensor([0.1, -0.3, 0.7]))
    samples = (
        torch.arange(2 * 2 * 9 * 13, dtype=torch.float32).reshape(2, 2, 9, 13) / 100
    )
    workers = dict(zip(pool.devices, [
        torch.inference_mode()(replica) for replica in (decoder, deepcopy(decoder))
    ]))

    class CancelAssembly:
        def update(self, count):
            raise RuntimeError("assembly cancelled")

    with torch.inference_mode():
        full = decoder(samples)
        with pytest.raises(RuntimeError, match="assembly cancelled"):
            utils.tiled_scale(
                samples + 10, decoder, tile_x=6, tile_y=5, overlap=2,
                upscale_amount=1, out_channels=3, tile_workers=workers,
                tile_pool=pool, pbar=CancelAssembly(),
            )
        # Reuse must not consume results left by the cancelled assembly.
        tiled = utils.tiled_scale(
            samples,
            decoder,
            tile_x=6,
            tile_y=5,
            overlap=2,
            upscale_amount=1,
            out_channels=3,
            tile_workers=workers,
            tile_pool=pool,
        )
    torch.testing.assert_close(tiled, full, rtol=1e-6, atol=1e-6)
