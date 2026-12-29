import json
import math
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management, model_patcher, ops, sd, supported_models
from dinkster_inference.expert_tiles import ExpertTileSource, ExpertTiles
from dinkster_inference.ldm.magi2 import model as magi2
from dinkster_inference.quant_ops import QuantizedTensor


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


def test_native_loader_registers_loaded_tiles_as_independent_units(wrapper):
    state = wrapper.diffusion_model.state_dict()
    for layer in range(2, 38):
        for bank, shape in (("W_gate_up", (4096, 4096, 512)), ("W_down", (4096, 512, 2048))):
            state[f"block.layers.{layer}.mlp.moe_mlp.{bank}"] = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    operations = ops.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True)
    banks = [ExpertTiles(4096, inputs, outputs, tile_size=16, operations=operations, device="meta")
             for inputs, outputs in ((512, 4096), (2048, 512))]
    for bank in banks:
        for tile in bank.tiles:
            tile.weight = torch.nn.Parameter(torch.empty(tile.num_experts, tile.out_features, tile.in_features,
                                                        device="meta", dtype=torch.bfloat16))
    # Shared banks are legal; native ownership must not duplicate their units.
    layers = {layer: tuple(banks) for layer in range(2, 38)}
    weights = [tile.weight for bank in banks for tile in bank.tiles]
    roots = [tile for bank in banks for tile in bank.tiles]
    patcher = sd.load_diffusion_model_state_dict(state, {"magi2_expert_tiles": layers}, disable_dynamic=True)
    model = patcher.model
    dense_blocks, tail = model.diffusion_model.get_dynamic_vram__units()
    units, final = model.get_dynamic_vram__units()
    assert units == dense_blocks + roots and final == tail
    assert list(model.expert_tiles["2"]) == banks
    assert all(tile.weight is weight for tile, weight in zip(roots, weights))
    assert not set(roots).intersection(module for block in dense_blocks for module in block.modules())
    for dynamic in (False, True):
        discovered = [entry[-2] for entry in patcher._load_list(for_dynamic=dynamic)]
        assert all(discovered.count(tile) == 1 for tile in roots)
    assert not patcher.attachments and not hasattr(model, "magi2_source")
    assert not any("expert_tiles" in key for key in model.diffusion_model.state_dict())
    with pytest.raises(ValueError, match="layers 2 through 37"):
        sd.load_diffusion_model_state_dict(state, {"magi2_expert_tiles": {2: tuple(banks)}})
    banks[0].tiles[0].weight = None
    with pytest.raises(ValueError, match="unloaded MAGI-2 expert tiles"):
        sd.load_diffusion_model_state_dict(state, {"magi2_expert_tiles": layers})


def test_wrapper_requires_scoped_source(wrapper):
    with pytest.raises(ValueError, match="per-call magi2_source"):
        wrapper.apply_model(torch.zeros(1, 64), None)


@torch.inference_mode()
@pytest.mark.parametrize("format", [None, "int8_tensorwise", "nvfp4"])
def test_native_wrapper_reaches_aligned_scoped_projections(monkeypatch, format):
    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            dims = magi2.Dimensions(routed=32, heads=2, experts=256, top_k=2, intermediate=16)
            self.moe = magi2.RoutedExperts(2, dims, device=device, operations=operations)

        def get_dynamic_vram__units(self):
            return [self.moe], []

        def forward(self, x, text, coords, modality, time_features, *, source, transformer_options):
            assert transformer_options["prefetch_dynamic_vbars"] is True
            assert "block_streaming" not in transformer_options
            return self.moe(x, source)

    monkeypatch.setattr(magi2, "Magi2Transformer", Transformer)
    config = supported_models.MAGI2({"image_model": "magi2"})
    config.set_inference_dtype(torch.bfloat16, None)
    model = config.get_model({}, device=torch.device("cpu"))
    model.current_patcher = SimpleNamespace(is_dynamic=lambda: True)
    model.diffusion_model.moe.router.weight.zero_()
    model.diffusion_model.moe.router.expert_bias.fill_(-10)
    model.diffusion_model.moe.router.expert_bias[[3, 11, 259, 267]] = torch.tensor([1., 2., 3., 4.])
    model.diffusion_model.moe.router.weight[[11, 267], 0] = math.log(3)
    operations = ops.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True)
    banks = [ExpertTiles(512, 16, rows, tile_size=16, operations=operations, device="cpu") for rows in (32, 16)]
    for projection, bank in enumerate(banks):
        for index, tile in enumerate(bank.tiles):
            codes = torch.zeros(16, tile.out_features, 16, dtype=torch.int8)
            codes[:, 0, 0] = 1
            scales = torch.ones(16, tile.out_features, 1)
            if projection == 0:
                codes[:, 16, 1] = 1
            else:
                scales *= torch.arange(index * 16 + 1, index * 16 + 17)[:, None, None]
            state = {"weight": codes.to(torch.bfloat16) * scales.to(torch.bfloat16)}
            if format == "int8_tensorwise":
                state = {"weight": codes, "weight_scale": scales,
                         "comfy_quant": torch.tensor(list(json.dumps({"format": "int8_tensorwise"}).encode()), dtype=torch.uint8)}
            elif format == "nvfp4":
                quantized = [QuantizedTensor.from_float(weight, "TensorCoreNVFP4Layout") for weight in state["weight"]]
                state = {"weight": torch.stack([weight._qdata for weight in quantized]),
                         "weight_scale": torch.stack([weight._params.block_scale for weight in quantized]),
                         "weight_scale_2": torch.stack([weight._params.scale for weight in quantized]),
                         "comfy_quant": torch.tensor(list(json.dumps({"format": format}).encode()), dtype=torch.uint8)}
            tile.load_state_dict(state)
    source = ExpertTileSource({2: tuple(banks)})
    model.expert_tiles["2"] = torch.nn.ModuleList(banks)
    units, _ = model.get_dynamic_vram__units()
    roots = [tile for bank in banks for tile in bank.tiles]
    assert units == [model.diffusion_model.moe] + roots
    assert not set(roots).intersection(model.diffusion_model.modules())
    weights = [tile.weight for bank in banks for tile in bank.tiles]
    expand = QuantizedTensor.dequantize

    def selected_expert_only(tensor, *args, **kwargs):
        assert tensor._params.orig_shape in ((32, 16), (16, 16))
        return expand(tensor, *args, **kwargs)

    monkeypatch.setattr(QuantizedTensor, "dequantize", selected_expert_only)
    options = {"magi2_source": object(), "prefetch_dynamic_vbars": False}
    original = options.copy()
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    x[0, [0, 1, 16, 17]] = torch.tensor([1., 2., 1., -2.], dtype=torch.bfloat16)
    with monkeypatch.context() as guard:
        guard.setattr(model.diffusion_model, "forward", lambda *args, **kwargs: pytest.fail("source override reached dispatch"))
        with pytest.raises(ValueError, match="registered expert tiles"):
            model.apply_model(x, None, c_crossattn=x, transformer_options=options,
                              coords=x, modality=torch.tensor([0]), time_features=x)
    assert options == original
    actual = model.apply_model(x, None, c_crossattn=x, transformer_options={"magi2_source": None},
                               coords=x, modality=torch.tensor([0]), time_features=x)
    expected = []
    for first, second, up in ((4, 12, 2), (260, 268, -2)):
        hidden = torch.tensor((1 + up) / (1 + math.exp(-1.702)), dtype=torch.bfloat16)
        expected.extend([5.16 * (0.4 * float(hidden * first) + 0.6 * float(hidden * second))] + [0.] * 15)
    torch.testing.assert_close(actual, torch.tensor([expected], dtype=torch.bfloat16))
    assert options == original
    assert all(tile.weight is weight for bank, offset in zip(banks, (0, 32))
               for tile, weight in zip(bank.tiles, weights[offset:offset + 32]))
    if format is not None:
        assert all(isinstance(weight, QuantizedTensor) for weight in weights)
    with source.acquire(2, 256, 272, device=x.device, dtype=x.dtype) as (gate_up, down):
        pass
    for expired in (gate_up, down):
        with pytest.raises(RuntimeError, match="outside its context"):
            expired(x[:, :16], 3)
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
    # Repeated experts keep the fixture bounded while retaining the released
    # geometry. Loading must preserve these views rather than materialize them.
    for name, rows, columns in (("W_gate_up", 4096, 512), ("W_down", 512, 2048)):
        state[f"block.layers.2.mlp.moe_mlp.{name}"] = torch.zeros(
            1, rows, columns, dtype=torch.bfloat16).expand(4096, -1, -1)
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
    for bank, name in zip(patcher.model.expert_tiles["2"], ("W_gate_up", "W_down")):
        weight = original[f"block.layers.2.mlp.moe_mlp.{name}"]
        assert len(bank.tiles) == 256
        for tile in bank.tiles:
            assert tile.weight.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
            assert tile.weight.stride() == weight.stride()
            assert tile.weight.shape == (16, *weight.shape[1:])
    assert not patcher.attachments
    assert not any("W_gate_up" in name or "W_down" in name for name, _ in patcher.model.named_buffers())


@torch.inference_mode()
@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_ordinary_load_retains_banks_for_forward_without_caller_state(monkeypatch, prefix):
    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            dims = magi2.Dimensions(routed=512, heads=1, experts=4096, top_k=2, intermediate=2048)
            self.moe = magi2.RoutedExperts(2, dims, device=device, operations=operations)

        def get_dynamic_vram__units(self):
            return [self.moe], []

        def forward(self, x, text, coords, modality, time_features, *, source, transformer_options):
            return self.moe(x, source)

    monkeypatch.setattr(magi2, "Magi2Transformer", Transformer)
    monkeypatch.setattr(sd.model_detection, "model_config_from_unet",
                        lambda *args, **kwargs: supported_models.MAGI2({"image_model": "magi2"}))
    state = {"moe.router.weight": torch.zeros(4096, 512),
             "moe.router.expert_bias": torch.full((4096,), -10.)}
    state["moe.router.weight"][267, 0] = math.log(3)
    state["moe.router.expert_bias"][[259, 267]] = torch.tensor([1., 2.])
    for layer in range(2, 38):
        for name, shape in (("W_gate_up", (4096, 4096, 512)), ("W_down", (4096, 512, 2048))):
            state[f"block.layers.{layer}.mlp.moe_mlp.{name}"] = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    gate = torch.zeros(4096, 512, dtype=torch.bfloat16)
    gate[0, 0], gate[2048, 1] = 1, 1
    down = torch.zeros(512, 2048, dtype=torch.bfloat16)
    down[0, 0], down[1, 0] = 3, -2
    state["block.layers.2.mlp.moe_mlp.W_gate_up"] = gate.unsqueeze(0).expand(4096, -1, -1)
    state["block.layers.2.mlp.moe_mlp.W_down"] = down.unsqueeze(0).expand(4096, -1, -1)
    pointers = [weight.untyped_storage().data_ptr() for weight in (gate, down)]
    state = {prefix + key: value for key, value in state.items()}
    patcher = sd.load_diffusion_model_state_dict(state, disable_dynamic=True)
    if prefix:
        assert not state
    else:
        assert len(state) == 74
    del state, gate, down
    for bank, pointer in zip(patcher.model.expert_tiles["2"], pointers):
        assert all(tile.weight.untyped_storage().data_ptr() == pointer for tile in bank.tiles)
    x = torch.zeros(1, 512, dtype=torch.bfloat16)
    x[0, :2] = torch.tensor([1., 2.])
    actual = patcher.model.apply_model(x, None, c_crossattn=x, coords=x,
                                       modality=torch.tensor([0]), time_features=x)
    hidden = torch.tensor(3 / (1 + math.exp(-1.702)), dtype=torch.bfloat16)
    expected = torch.zeros_like(x)
    expected[0, 0] = 5.16 * float(hidden * 3)
    expected[0, 1] = 5.16 * float(hidden * -2)
    torch.testing.assert_close(actual, expected)
    patcher.unpatch_model(device_to=None)


def test_nvfp4_projection_rounds_scaled_weight_once():
    from comfy_kitchen.float_utils import to_blocked

    bank = ExpertTiles(2, 16, 16, tile_size=2, device="cpu",
                       operations=ops.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True))
    scales = torch.stack([torch.full((16, 1), value, dtype=torch.float8_e4m3fn) for value in (1.5, 0.75)])
    outer = torch.tensor([0.031337, 0.1234567])
    bank.tiles[0].load_state_dict({
        # CK high-nibble-first: 6 -> 4, 2 -> 1, alternating along K.
        "weight": torch.full((2, 16, 8), 0x62, dtype=torch.uint8),
        "weight_scale": torch.stack([to_blocked(scale) for scale in scales]),
        "weight_scale_2": outer,
        "comfy_quant": torch.tensor(list(b'{"format":"nvfp4"}'), dtype=torch.uint8),
    })
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    x[0, 0], x[1, 1] = 1, 1
    for expert, block_scale in enumerate((1.5, 0.75)):
        values = (torch.tensor([4.0, 1.0]) * block_scale * outer[expert]).to(torch.bfloat16)
        expected = values[:, None].expand(2, 16)
        torch.testing.assert_close(bank.expert_linear(x, expert), expected, rtol=0, atol=0)
