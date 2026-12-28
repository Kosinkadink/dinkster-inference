"""A MiniMax-H3 forward split by rows over devices, through the replacement of its blocks.

The devices are the CPU under two names and the model is a stand-in with the blocks'
call; `sequence_exchange_test.py` covers the exchange the ranks attend through.
"""

import threading
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from dinkster_inference.ldm.minimax import sequence_split
from dinkster_inference.ldm.modules.sequence_split import SequenceRun
from dinkster_inference.multigpu import MultiGPUThreadPool

A, B = torch.device("cpu"), torch.device("cpu", 0)
HEADS = 2


def whole(q, k, v, scale=None):
    """Attention on [B, H, S, D]."""
    weights = (q @ k.transpose(-1, -2) * (q.shape[-1] ** -0.5 if scale is None else scale)).softmax(-1)
    return weights @ v


def model_attention(q, k, v, heads, **kwargs):
    """What the model passes its override: unlike `whole`, it adds one."""
    return whole(q, k, v) + 1


class Block(torch.nn.Module):
    """A block's call: the rows attend over each other through the override."""

    def forward(self, rows, t_emb, segments, rope, transformer_options):
        q = rows[None]
        out = transformer_options["optimized_attention_override"](model_attention, q, q, q, HEADS)
        return rows + out[0] + t_emb


def run(split, rows, t_emb, blocks=2):
    """The rows after `blocks` blocks, as the model's loop calls the replacements."""
    models = {device: SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace(
        blocks=[Block() for _ in range(blocks)]))) for device in (A, B)}
    pool = MultiGPUThreadPool([A, B])
    done = []

    def loop():
        try:
            options = {sequence_split.RUN: SequenceRun(split, models, pool)}
            img = rows.clone()
            for index, block in enumerate(models[A].model.diffusion_model.blocks):
                def original(args, block=block):
                    return {"img": block(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                         args["transformer_options"])}

                img = split.block({"img": img, "t_emb": t_emb, "rope_freqs": torch.zeros(1, rows.shape[0], 2),
                                   "mod_segments": [], "transformer_options": {**options, "block_index": index}},
                                  {"original_block": original})["img"]
            done.append(img)
        except BaseException as error:
            done.append(error)

    # On a thread of its own: a split that never ends fails the test and does not hang it.
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    thread.join(20)
    assert not thread.is_alive(), "the split forward did not end"
    pool.shutdown()
    return done[0]


def test_ulysses_runs_the_whole_attention_it_was_given_and_ring_takes_none():
    rows, t_emb = torch.randn(7, 8, generator=torch.Generator().manual_seed(0)), torch.ones(8)
    expected = rows
    for _ in range(2):
        q = expected[None].view(1, 7, HEADS, 4).transpose(1, 2)
        expected = expected + whole(q, q, q).transpose(1, 2).reshape(7, 8) + t_emb

    calls = []

    def attend(q, k, v, scale=None):
        calls.append(tuple(q.shape))
        return whole(q, k, v, scale)

    out = run(sequence_split.SequenceSplit("ulysses", None, None, attend), rows, t_emb)
    assert torch.allclose(out, expected, atol=1e-6)
    # Two ranks and two blocks: each rank attends once a block, for its one head over all 7 rows.
    assert sorted(calls) == [(1, 1, 7, 4)] * 4
    # Without one, a rank runs what the model passes.
    assert not torch.allclose(run(sequence_split.SequenceSplit("ulysses", None, None), rows, t_emb), expected, atol=1e-6)

    with pytest.raises(sequence_split.SplitRefused, match="takes no whole attention"):
        sequence_split.split_sequence(None, "ring", partial=whole, attend=attend)


def test_a_first_rank_that_cannot_take_its_share_ends_the_forward_for_its_peers():
    class Short:
        """A value the first device has no memory for."""

        def to(self, device):
            if device == A:
                raise MemoryError("the first device is out of memory")
            return torch.ones(8)

    error = run(sequence_split.SequenceSplit("ulysses", None, None), torch.randn(7, 8), Short())
    assert isinstance(error, MemoryError)
