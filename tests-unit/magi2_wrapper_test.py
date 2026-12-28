import math
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management, model_patcher, sd, supported_models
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


@torch.inference_mode()
def test_native_wrapper_reaches_aligned_scoped_projections(monkeypatch):
    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            dims = magi2.Dimensions(routed=4, heads=2, experts=256, top_k=2, intermediate=2)
            self.moe = magi2.RoutedExperts(2, dims, device=device, operations=operations)

        def forward(self, x, text, coords, modality, time_features, *, source, transformer_options):
            assert transformer_options["prefetch_dynamic_vbars"] is True
            assert "block_streaming" not in transformer_options
            return self.moe(x, source)

    class Source:
        live = False

        @contextmanager
        def acquire(self, layer, start, stop, *, device, dtype):
            assert layer == 2 and (start, stop) in ((0, 16), (256, 272))
            assert not self.live
            self.live = True

            def gate_up(values, local_id):
                assert self.live and local_id in (3, 11)
                assert values.device == device and values.dtype == dtype
                return torch.stack((values[:, 0], torch.zeros_like(values[:, 0]),
                                    values[:, 1], torch.zeros_like(values[:, 0])), dim=-1)

            def down(values, local_id):
                assert self.live and local_id in (3, 11)
                assert values.device == device and values.dtype == dtype
                return torch.stack((values[:, 0] * (start + local_id + 1), torch.zeros_like(values[:, 0])), dim=-1)

            try:
                yield gate_up, down
            finally:
                self.live = False

    monkeypatch.setattr(magi2, "Magi2Transformer", Transformer)
    config = supported_models.MAGI2({"image_model": "magi2"})
    config.set_inference_dtype(torch.bfloat16, None)
    model = config.get_model({}, device=torch.device("cpu"))
    model.current_patcher = SimpleNamespace(is_dynamic=lambda: True)
    model.diffusion_model.moe.router.weight.zero_()
    model.diffusion_model.moe.router.expert_bias.fill_(-10)
    model.diffusion_model.moe.router.expert_bias[[3, 11, 259, 267]] = torch.tensor([1., 2., 3., 4.])
    model.diffusion_model.moe.router.weight[[11, 267], 0] = math.log(3)
    source = Source()
    options = {"magi2_source": source, "prefetch_dynamic_vbars": False}
    original = options.copy()
    x = torch.tensor([[1., 2., 1., -2.]], dtype=torch.bfloat16)
    actual = model.apply_model(x, None, c_crossattn=x, transformer_options=options,
                               coords=x, modality=torch.tensor([0]), time_features=x)
    expected = []
    for first, second, up in ((4, 12, 2), (260, 268, -2)):
        hidden = torch.tensor((1 + up) / (1 + math.exp(-1.702)), dtype=torch.bfloat16)
        expected.extend([5.16 * (0.4 * float(hidden * first) + 0.6 * float(hidden * second)), 0.])
    torch.testing.assert_close(actual, torch.tensor([expected], dtype=torch.bfloat16))
    assert options == original and not source.live
    assert not hasattr(model, "magi2_source")
    assert not any("W_gate_up" in name or "W_down" in name for name, _ in model.named_parameters())


@pytest.mark.parametrize("aimdo", [False, True])
@pytest.mark.parametrize("invalid", [None, "missing_dense", "missing_bank", "extra", "shape", "precision", "bank_precision"])
def test_native_state_dict_loading_validates_before_model_allocation(monkeypatch, aimdo, invalid):
    monkeypatch.setattr(memory_management, "aimdo_enabled", aimdo)

    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            if invalid and operations is not torch.nn:
                pytest.fail("Invalid checkpoint reached execution model construction")
            self.dtype = dtype
            self.adapter = torch.nn.Parameter(torch.empty(2, device=device, dtype=torch.float32))
            self.projection = operations.Linear(1, 1, bias=False, device=device, dtype=dtype)

    monkeypatch.setattr(magi2, "Magi2Transformer", Transformer)
    monkeypatch.setattr(sd.model_detection, "model_config_from_unet",
                        lambda *args, **kwargs: supported_models.MAGI2({"image_model": "magi2"}))
    state = {
        "adapter": torch.tensor([1.00390625, -3.125], dtype=torch.float32),
        "projection.weight": torch.tensor([[2.5]], dtype=torch.bfloat16),
    }
    for layer in range(2, 38):
        for bank, shape in (("W_gate_up", (4096, 4096, 512)), ("W_down", (4096, 512, 2048))):
            # Meta banks cannot be copied, cast to CPU, or expanded for loading.
            state[f"block.layers.{layer}.mlp.moe_mlp.{bank}"] = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    if invalid == "missing_dense":
        state.pop("projection.weight")
    elif invalid == "missing_bank":
        state.pop("block.layers.37.mlp.moe_mlp.W_down")
    elif invalid == "extra":
        state["unexpected"] = torch.ones(1)
    elif invalid == "shape":
        state["projection.weight"] = torch.ones(2, 1, dtype=torch.bfloat16)
    elif invalid == "precision":
        state["adapter"] = state["adapter"].to(torch.bfloat16)
    elif invalid == "bank_precision":
        state["block.layers.37.mlp.moe_mlp.W_down"] = torch.empty(4096, 512, 2048, device="meta", dtype=torch.float32)
    if invalid:
        with pytest.raises(ValueError, match="MAGI-2"):
            sd.load_diffusion_model_state_dict(state, disable_dynamic=True)
        return
    original = state.copy()
    patcher = sd.load_diffusion_model_state_dict(state, disable_dynamic=True)
    dense = patcher.model.diffusion_model.state_dict()
    assert set(dense) == {"adapter", "projection.weight"}
    assert dense["adapter"].dtype == torch.float32
    assert dense["projection.weight"].dtype == torch.bfloat16
    for key in dense:
        torch.testing.assert_close(dense[key], original[key], rtol=0, atol=0)
        assert dense[key].data_ptr() == original[key].data_ptr()
    assert state.keys() == original.keys()
    assert all(state[key] is original[key] for key in original)
    assert not patcher.attachments
    assert not any("W_gate_up" in name or "W_down" in name for name, _ in patcher.model.named_buffers())
