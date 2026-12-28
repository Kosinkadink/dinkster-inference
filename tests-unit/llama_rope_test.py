"""Shared RoPE preserves FP32 phases and position-axis selection."""

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.text_encoders.llama import precompute_freqs_cis


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("layout", ["ordinary", "multimodal", "interleaved"])
def test_rope_fp32_phases_with_strided_positions_and_autocast(autocast, layout):
    positions = torch.tensor([[1, 99, 7, 99, 31], [5, 99, 11, 99, 37], [13, 99, 17, 99, 41]])[:, ::2]
    theta, scales = [1000000.0, 10000.0], [8.0, 1.0]
    dims = None if layout == "ordinary" else [2, 3, 3]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = precompute_freqs_cis(16, positions, theta, scales, dims, device="cpu",
                                      interleaved_mrope=layout == "interleaved")
    for (cos, sin, neg_sin), base, scale in zip(actual, theta, scales):
        inv = 1.0 / (base ** (torch.arange(0, 16, 2).float() / 16)) / scale
        phases = torch.stack([torch.outer(row.float(), inv) for row in positions])
        if layout != "ordinary":
            axes = ([0, 0, 1, 1, 1, 2, 2, 2] if layout == "multimodal"
                    else [0, 1, 2, 0, 1, 2, 0, 1])
            phases = torch.stack([phases[axis, :, i] for i, axis in enumerate(axes)], dim=-1)[None]
        else:
            phases = phases[:, None]
        expected_cos = torch.cat((phases, phases), dim=-1).cos()
        for value, expected in ((cos, expected_cos), (sin, phases.sin()), (neg_sin, -phases.sin())):
            assert value.dtype == torch.float32
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
