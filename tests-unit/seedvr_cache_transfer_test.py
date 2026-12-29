"""An offloaded SeedVR tail comes back into blocks its copy stream has waited for."""

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

import dinkster_inference.ldm.seedvr.vae as vae_mod  # noqa: E402
from dinkster_inference.quant_ops import TensorWiseINT8Layout  # noqa: E402


class _Stream:
    def __init__(self, log):
        self.log = log

    def wait_stream(self, other):
        self.log.append("wait")

    def wait_event(self, event):
        pass


class _Event:
    def record(self, stream):
        pass


@pytest.mark.parametrize("packed", [True, False])
def test_every_block_of_a_returning_tail_exists_before_its_copy_stream_waits(monkeypatch, packed):
    # A block taken on the compute stream may still be in use by work queued there. The copy
    # stream waits for that stream once, so every block the copies write must be taken first.
    log, blocks = [], {}
    management = vae_mod.dinkster_inference.model_management
    empty_like = torch.empty_like

    def allocate(*args, **kwargs):
        block = empty_like(*args, **kwargs)
        blocks[id(block)] = block
        log.append("allocate")
        return block

    def copy(source, dtype, device, non_blocking=False, stream=None, r=None):
        assert id(r) in blocks and isinstance(stream, _Stream)
        log.append("copy")
        return r.copy_(source)

    monkeypatch.setattr(torch, "empty_like", allocate)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(management, "get_data_stream", lambda device: _Stream(log))
    monkeypatch.setattr(management, "current_stream", lambda device: _Stream([]))
    monkeypatch.setattr(management, "cast_to", copy)

    torch.manual_seed(0)
    tail = torch.randn(1, 8, 2, 4, 4)
    host = tail.permute(0, 2, 3, 4, 1)
    params = None
    if packed:
        host, params = TensorWiseINT8Layout.quantize(host.reshape(-1, 8), is_weight=True, per_channel=True,
                                                     convrot=True, convrot_groupsize=4)
        expected = TensorWiseINT8Layout.dequantize(host, params).view(1, 2, 4, 4, 8).permute(0, 4, 1, 2, 3)
    else:
        expected = tail
    cache = vae_mod.CausalMemoryCache(offload=True)
    cache._device = torch.device("cpu")
    cache.packed["conv"] = (host, params, tail.shape)

    restored = cache.get("conv")

    copies = 2 if packed else 1
    assert log[:log.index("copy") + copies] == ["allocate"] * copies + ["wait"] + ["copy"] * copies
    assert torch.equal(restored, expected)
    assert cache.packed["conv"][0] is host and cache.packed["conv"][1] is params
