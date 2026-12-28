"""Replica scheduling preserves the shared tiler's numeric and lifetime contract."""

from contextlib import closing
from contextvars import ContextVar
from copy import deepcopy
from threading import Event, Lock, Thread

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True
args.use_pytorch_cross_attention = True
args.disable_xformers = True

from dinkster_inference import utils
from dinkster_inference.ldm.minimax.vae import ViT3DDecoder
from dinkster_inference.tile_execution import ordered_tiles


@pytest.mark.parametrize("shape", [(1, 4, 1, 2, 3), (2, 4, 8, 5, 7)])
def test_real_cpu_decoder_replicas_preserve_serial_tiles_and_frame_order(shape):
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

    workers = (callback(decoder, 0), callback(replica, 1))
    with torch.inference_mode():
        expected = utils.tiled_scale_multidim(samples, decoder, **settings)
        actual = utils.tiled_scale_multidim(
            samples, decoder, tile_workers=workers, **settings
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


def test_shared_2d_tiles_equal_full_pointwise_decoder_at_seams_and_boundaries():
    decoder = torch.nn.Conv2d(2, 3, 1)
    with torch.no_grad():
        decoder.weight.copy_(
            torch.tensor([[0.2, -0.7], [1.3, 0.4], [-0.6, 0.9]]).reshape(3, 2, 1, 1)
        )
        decoder.bias.copy_(torch.tensor([0.1, -0.3, 0.7]))
    samples = (
        torch.arange(2 * 2 * 9 * 13, dtype=torch.float32).reshape(2, 2, 9, 13) / 100
    )
    workers = [
        torch.inference_mode()(replica) for replica in (decoder, deepcopy(decoder))
    ]
    with torch.inference_mode():
        full = decoder(samples)
        tiled = utils.tiled_scale(
            samples,
            decoder,
            tile_x=6,
            tile_y=5,
            overlap=2,
            upscale_amount=1,
            out_channels=3,
            tile_workers=workers,
        )
    torch.testing.assert_close(tiled, full, rtol=1e-6, atol=1e-6)


def test_ordered_tiles_bounds_dispatch_and_joins_on_close_and_error():
    execution = ContextVar("tile_execution_context", default=None)
    identity = object()
    token = execution.set(identity)
    second_done = Event()
    release = Event()
    lock = Lock()
    started = []
    completed = []
    consumed = []

    def inputs():
        for value in range(100):
            consumed.append(value)
            yield value

    def first(value):
        assert execution.get() is identity
        assert second_done.wait(5)
        with lock:
            started.append(value)
            completed.append(value)
        return value * 3

    def second(value):
        assert execution.get() is identity
        with lock:
            started.append(value)
        second_done.set()
        assert release.wait(5)
        with lock:
            completed.append(value)
        return value * 3

    stream = ordered_tiles(inputs(), (first, second))
    assert next(stream) == 0
    assert sorted(started) == [0, 1]
    assert consumed == [0, 1]
    closing_started = Event()
    closed = Event()

    def close_stream():
        closing_started.set()
        stream.close()
        closed.set()

    closer = Thread(target=close_stream)
    closer.start()
    try:
        assert closing_started.wait(5)
        assert not closed.wait(0.05)
    finally:
        release.set()
        closer.join(5)
    assert closed.is_set()
    assert sorted(completed) == [0, 1]
    assert list(ordered_tiles(range(7), (first, second))) == [
        value * 3 for value in range(7)
    ]
    execution.reset(token)

    running = Event()
    finished = Event()

    def fail(value):
        assert running.wait(5)
        raise RuntimeError("decode failed")

    def finish(value):
        running.set()
        finished.set()
        return value

    with pytest.raises(RuntimeError, match="decode failed"):
        with closing(ordered_tiles(range(5), (fail, finish))) as stream:
            list(stream)
    assert finished.is_set()
