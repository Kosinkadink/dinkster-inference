"""A MiniMax-H3 block modulates each segment of its tokens by the segment's rows of the
timestep tables, which a checkpoint may hold in another dtype than the token stream."""

import pytest
import torch
from torch import nn

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from dinkster_inference.ldm.minimax.model import DiTBlock

HIDDEN = 32


@pytest.mark.parametrize("rows", ["a row a segment", "a row a token"])
def test_block_modulates_segments_bit_for_bit(rows):
    torch.manual_seed(2374)
    block = DiTBlock(HIDDEN, 2, HIDDEN // 2, 48, 16, 1e-6, 1e-6, adaln_dtype=torch.float32, dtype=torch.float64,
                     device="cpu", operations=nn).requires_grad_(False)
    x = torch.randn(40, HIDDEN, dtype=torch.float64)
    t_emb = torch.randn(2, 16)
    middle = 3 if rows == "a row a segment" else torch.randint(0, 2, (25,)) * 3
    segments = [(0, 5, 1), (5, 30, middle), (30, 40, 5)]

    def attention(h, rope_freqs=None, transformer_options=None):
        return h * 0.37

    def modulated(h, shift, scale):
        return torch.cat([h[a:b] * (1.0 + scale[row].to(h.dtype)) + shift[row].to(h.dtype) for a, b, row in segments])

    def gated(x, gate, other):
        return torch.cat([torch.addcmul(x[a:b], other[a:b], gate[row].to(x.dtype)) for a, b, row in segments])

    with torch.inference_mode():
        out = block(x.clone(), t_emb, segments, None, attention=attention)
        tables = block.adaln_proj.linear(nn.functional.silu(t_emb)).view(6, 6 * HIDDEN).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = tables
        assert shift_msa.dtype == torch.float32
        attended = gated(x, gate_msa, attention(modulated(block.norm1(x), shift_msa, scale_msa)))
        expected = gated(attended, gate_mlp, block.mlp(modulated(block.norm2(attended), shift_mlp, scale_mlp)))
    assert out.dtype == torch.float64 and torch.equal(out, expected)
