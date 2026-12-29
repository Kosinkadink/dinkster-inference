"""Ordinary Flux fits a per-module cast budget without changing opt-in routes."""

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_management, model_prefetch, ops
from dinkster_inference.ldm.flux.model import Flux


@pytest.mark.parametrize("route,bulk", [
    ({}, False),
    ({"block_streaming": False, "diffusion_graph_group_size": 0}, False),
    ({"block_streaming": True}, True),
    ({"diffusion_graph_group_size": 2}, True),
    ({"flux_sequence_split": {}}, True),
])
@pytest.mark.parametrize("patched", [False, True])
def test_flux_demand_budget_preserves_outputs_and_explicit_routes(monkeypatch, route, bulk, patched):
    torch.manual_seed(2374)
    model = Flux(
        in_channels=4, out_channels=4, vec_in_dim=8, context_in_dim=12,
        hidden_size=24, mlp_ratio=2, num_heads=1, depth=2,
        depth_single_blocks=2, axes_dim=[8, 8, 8], theta=10000,
        patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[],
        dtype=torch.float32, operations=ops.manual_cast,
    )
    model.load_state_dict({k: torch.randn_like(v) * 0.02 for k, v in model.state_dict().items()})
    inputs = (torch.randn(1, 4, 4, 6), torch.tensor([0.7]), torch.randn(1, 2, 12))
    control = ({"input": [None, torch.full((1, 6, 24), 0.13)],
                "output": [None, torch.full((1, 6, 24), -0.07)]} if patched else None)
    y = torch.randn(1, 8)
    calls = []

    def replacement(inputs, original):
        calls.append(inputs["transformer_options"]["block_index"])
        out = original["original_block"](inputs)
        out["img"] = out["img"] + 0.25
        return out

    options = {"patches_replace": {"dit": {("double_block", 1): replacement}}} if patched else {}
    expected = model(*inputs, y=y, control=control, transformer_options=options)
    # Model a transport whose budget fits any one operation, but not a block.
    budget = max(sum(p.numel() * p.element_size() for p in m.parameters(recurse=False))
                 for m in model.modules())
    cast = ops.cast_bias_weight

    def demand(module, *args, **kwargs):
        assert sum(p.numel() * p.element_size() for p in module.parameters(recurse=False)) <= budget
        return cast(module, *args, **kwargs)

    limited = True

    def transport(groups, device, transformer_options):
        if limited and transformer_options.get("prefetch_dynamic_vbars"):
            for group in groups:
                size = sum(p.numel() * p.element_size() for root in group for p in root.parameters())
                if size > budget:
                    raise MemoryError("block transfer exceeds per-module budget")
        return None

    monkeypatch.setattr(ops, "cast_bias_weight", demand)
    monkeypatch.setattr(model_prefetch, "make_prefetch_queue", transport)
    dynamic = {**options, **route, "prefetch_dynamic_vbars": True}
    if bulk:
        with pytest.raises(MemoryError, match="block transfer"):
            model(*inputs, y=y, control=control, transformer_options=dynamic)
        limited = False
    actual = model(*inputs, y=y, control=control, transformer_options=dynamic)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == ([1, 1] if patched else [])
    assert not model_prefetch.PREFETCH_QUEUES
    assert not model_management.PREFETCHED_CASTS
