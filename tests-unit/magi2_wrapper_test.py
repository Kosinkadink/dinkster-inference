from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_patcher, supported_models
from dinkster_inference.ldm.magi2 import model as magi2


@pytest.fixture
def wrapper(monkeypatch):
    transformer = magi2.Magi2Transformer
    monkeypatch.setattr(magi2, "Magi2Transformer", lambda **kwargs: transformer(
        device="meta", dtype=torch.bfloat16, operations=torch.nn,
    ))
    config = supported_models.MAGI2({"image_model": "magi2"})
    config.set_inference_dtype(torch.bfloat16, None)
    return config.get_model({}, device=torch.device("meta"))


@pytest.mark.parametrize("dynamic", [True, False, None])
@pytest.mark.parametrize("streaming", [None, True])
def test_wrapper_derives_prefetch_without_mutating_options(wrapper, monkeypatch, dynamic, streaming):
    wrapper.current_patcher = None if dynamic is None else SimpleNamespace(is_dynamic=lambda: dynamic)
    source = torch.nn.Module()
    source.register_buffer("W_gate_up", torch.empty(4096, 4096, 512, device="meta"))
    options = {"magi2_source": source, "prefetch_dynamic_vbars": dynamic is not True}
    if streaming is not None:
        options["block_streaming"] = streaming
    original = options.copy()

    def forward(x, text, coords, modality, time_features, *, source, transformer_options):
        assert source is original["magi2_source"]
        assert transformer_options is not options
        assert transformer_options["prefetch_dynamic_vbars"] is (dynamic is True)
        assert transformer_options.get("block_streaming") is streaming
        assert x.dtype == text.dtype == time_features.dtype == torch.float32
        return x + time_features

    monkeypatch.setattr(wrapper.diffusion_model, "forward", forward)
    x, features = torch.tensor([[1.00390625, -2.5]]), torch.tensor([[0.125, 7.0]])
    result = wrapper.apply_model(x, torch.tensor([0.2]), None, x, None, options,
                                 coords=x, modality=torch.tensor([0]), time_features=features)
    torch.testing.assert_close(result, x + features, rtol=0, atol=0)
    assert options == original
    assert source not in set(wrapper.modules())


def test_ordinary_dense_residency_and_prefetch_traversal_exclude_expert_banks(wrapper):
    patcher = model_patcher.ModelPatcher(wrapper, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    blocks, tail = wrapper.get_dynamic_vram__units()
    assert blocks == list(wrapper.diffusion_model.block.layers)
    assert tail == [wrapper.diffusion_model.post_adapter]
    dense = wrapper.diffusion_model.state_dict()
    assert len(dense) == 784
    assert sum(t.numel() * t.element_size() for t in dense.values()) == 37373183488
    forbidden = {f"block.layers.{layer}.mlp.moe_mlp.{bank}"
                 for layer in range(2, 38) for bank in ("W_gate_up", "W_down")}
    assert not forbidden.intersection(dense)
    # Exercise the ordinary patcher's real loading traversal and the recursive
    # module walk used by prefetch, without allocating any release payloads.
    for dynamic in (False, True):
        loading = patcher._load_list(for_dynamic=dynamic)
        names = {name for entry in loading for name in entry[-1]}
        assert names and not {"W_gate_up", "W_down"}.intersection(names)
    visited = {module for root in blocks + tail for module in root.modules()}
    assert visited
    assert all(not hasattr(module, bank) for module in visited for bank in ("W_gate_up", "W_down"))


def test_wrapper_requires_scoped_source(wrapper):
    with pytest.raises(ValueError, match="per-call magi2_source"):
        wrapper.apply_model(torch.zeros(1, 64), None)
