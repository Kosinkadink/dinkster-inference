import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import lora, model_base, ops, sd, utils
from dinkster_inference.model_patcher import ModelPatcher
from dinkster_inference.weight_adapter.bypass import BypassForwardHook


@pytest.mark.parametrize("component", ["weight", "bias", "packed", "scale"])
def test_checkpoint_peer_keeps_tracked_loader_storage_under_inference_mode(tmp_path, component):
    cpu = torch.device("cpu")
    checkpoint = {"weight": torch.arange(1, 9, dtype=torch.float32).reshape(2, 4),
                  "bias": torch.tensor([0.5, -1.25])}
    if component in ("packed", "scale"):
        checkpoint.update(
            weight=checkpoint["weight"].to(torch.float8_e4m3fn), weight_scale=torch.tensor(0.75),
            comfy_quant=torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8))
    path = str(tmp_path / "weights.safetensors")
    save_file(checkpoint, path)
    loaded = []

    def factory():
        layer = ops.mixed_precision_ops({}, compute_dtype=torch.float32).Linear(4, 2, dtype=torch.float32, device=cpu)
        layer.load_state_dict(utils.load_torch_file(path))
        loaded.append((layer, tuple(id(p) for p in layer.parameters())))
        return ModelPatcher(layer, cpu, cpu)

    primary = factory()
    primary.cached_patcher_init = (factory, ())
    with torch.inference_mode():
        peer = primary.deepclone_multigpu(cpu)
        assert torch.is_inference_mode_enabled()
        assert peer.model is loaded[-1][0]
        assert tuple(id(p) for p in peer.model.parameters()) == loaded[-1][1]
        for patcher in (primary, peer):
            for name, expected in checkpoint.items():
                actual = patcher.model.state_dict()[name]
                assert actual.dtype == expected.dtype
                assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
            weight = patcher.model.weight
            tensor = (weight._qdata if component == "packed" else weight._params.scale if component == "scale"
                      else getattr(patcher.model, component))
            pointer, version = tensor.data_ptr(), tensor._version
            assert not tensor.is_inference()
            assert (tensor.data_ptr(), tensor._version) == (pointer, version)
            tensor.copy_(torch.zeros_like(tensor))
            assert tensor.data_ptr() == pointer and tensor._version > version


@pytest.mark.parametrize("activation", ["direct", "normal", "context", "exit_only"])
def test_direct_clone_activates_after_source_ejection(activation):
    cpu = torch.device("cpu")
    model = torch.nn.Module()
    model.model_config = SimpleNamespace(unet_config={})
    model.diffusion_model = torch.nn.Sequential(*(torch.nn.Linear(1, 1, bias=False) for _ in range(2)))
    for layer, weight in zip(model.diffusion_model, (2.0, 3.0)):
        layer.weight = torch.nn.Parameter(torch.tensor([[weight]]))
    base = ModelPatcher(model, cpu, cpu)
    source = base
    for index, delta in ((0, 4.0), (1, -1.0)):
        weights = {f"diffusion_model.{index}.lora_up.weight": torch.tensor([[delta]]),
                   f"diffusion_model.{index}.lora_down.weight": torch.ones(1, 1)}
        source, _ = sd.load_bypass_lora_for_models(source, None, weights, 1.0, 0.0)
    original_forwards = [layer.forward for layer in model.diffusion_model]
    original_weights = [layer.weight.detach().clone() for layer in model.diffusion_model]
    x = torch.ones(1, 1)
    source.patch_model(cpu)
    clone = source.clone()
    try:
        for _ in range(3):
            source.patch_model(cpu)
            unused = source.clone()
            unused.detach(unpatch_all=False)
            assert model.diffusion_model(x).item() == 12.0
            if activation == "context":
                # An unactivated clone's context must not adopt source activation.
                with clone.use_ejected():
                    assert model.diffusion_model(x).item() == 12.0
                assert model.diffusion_model(x).item() == 12.0
            source.eject_model()
            assert model.diffusion_model(x).item() == 6.0
            if activation == "normal":
                clone.patch_model(cpu)
            elif activation == "exit_only":
                with clone.use_ejected(skip_and_inject_on_exit_only=True):
                    clone.patch_model(cpu)
                    assert model.diffusion_model(x).item() == 6.0
            else:
                clone.inject_model()
            assert model.diffusion_model(x).item() == 12.0
            # The activated clone owns its suspension and restoration, including
            # when the context body raises rather than returning normally.
            with pytest.raises(RuntimeError, match="context body"):
                with clone.use_ejected():
                    assert model.diffusion_model(x).item() == 6.0
                    raise RuntimeError("context body failed")
            assert model.diffusion_model(x).item() == 12.0
            clone.eject_model()
            with clone.use_ejected():
                assert model.diffusion_model(x).item() == 6.0
            assert model.diffusion_model(x).item() == 6.0
            for layer, forward, weight in zip(model.diffusion_model, original_forwards, original_weights):
                assert layer.forward == forward
                assert not layer.comfy_force_forward
                torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
    finally:
        clone.unpatch_model()
        source.unpatch_model()


@pytest.mark.parametrize("layout", ["single_file", "two_files", "slices"])
@pytest.mark.parametrize("active_source", [False, True])
def test_failed_bypass_injection_restores_only_its_own_wrappers(monkeypatch, layout, active_source):
    cpu = torch.device("cpu")

    def raw(name, up):
        return {name + ".lora_up.weight": up, name + ".lora_down.weight": torch.ones(1, 1)}

    if layout == "slices":
        class TinyQwen(model_base.QwenImage):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.model_config = SimpleNamespace(unet_config={})
                self.diffusion_model = torch.nn.Module()
                self.diffusion_model.block = torch.nn.Module()
                self.diffusion_model.block.img_mlp = torch.nn.Module()
                self.diffusion_model.block.img_mlp.gate_up = ops.manual_cast.Linear(1, 4, bias=False)
                self.diffusion_model.block.img_mlp.gate_up.weight = torch.nn.Parameter(torch.tensor([[2.0], [3.0], [5.0], [7.0]]))

        model = TinyQwen()
        layers = [model.diffusion_model.block.img_mlp.gate_up]
        forward = layers[0]
        source_weights = raw("diffusion_model.block.img_mlp.gate_up", torch.full((4, 1), 3.0))
        first = raw("block.img_mlp.gate_layer", torch.tensor([[4.0], [-2.0]]))
        second = raw("block.img_mlp.proj", torch.tensor([[-1.0], [8.0]]))
        expected_weights = [layers[0].weight.detach() + torch.tensor([[4.0], [-2.0], [-1.0], [8.0]])]
    else:
        model = torch.nn.Module()
        model.model_config = SimpleNamespace(unet_config={})
        model.diffusion_model = torch.nn.Sequential(*(torch.nn.Linear(1, 1, bias=False) for _ in range(2)))
        layers = list(model.diffusion_model)
        for layer, weight in zip(layers, (2.0, 3.0)):
            layer.weight = torch.nn.Parameter(torch.tensor([[weight]]))
        forward = model.diffusion_model
        source_weights = raw("diffusion_model.0", torch.tensor([[3.0]]))
        first = raw("diffusion_model.0", torch.tensor([[4.0]]))
        second = raw("diffusion_model.1", torch.tensor([[-1.0]]))
        expected_weights = [torch.tensor([[6.0]]), torch.tensor([[2.0]])]

    base = ModelPatcher(model, cpu, cpu)
    source, _ = sd.load_bypass_lora_for_models(base, None, source_weights, 1.0, 0.0)
    target = source if active_source else base
    if layout == "two_files":
        for weights in (first, second):
            target, _ = sd.load_bypass_lora_for_models(target, None, weights, 1.0, 0.0)
    else:
        target, _ = sd.load_bypass_lora_for_models(target, None, {**first, **second}, 1.0, 0.0)
    x = torch.tensor([[2.0]])
    if active_source:
        source.patch_model(cpu)
        expected_weights[0] = expected_weights[0] + 3.0
    before = forward(x).detach().clone()
    forwards = [layer.forward for layer in layers]
    flags = [getattr(layer, "comfy_force_forward", False) for layer in layers]
    weights = [layer.weight.detach().clone() for layer in layers]
    expected = x
    for weight in expected_weights:
        expected = torch.nn.functional.linear(expected, weight)
    move = BypassForwardHook._move_adapter_weights_to_device
    error = MemoryError("second adapter transfer failed")
    calls = 0

    def fail_second(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error
        return move(self, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(BypassForwardHook, "_move_adapter_weights_to_device", fail_second)
            with pytest.raises(MemoryError) as caught:
                target.patch_model(cpu)
            assert caught.value is error
        # Check rollback before any retry or explicit cleanup can hide the leak.
        torch.testing.assert_close(forward(x), before, rtol=0, atol=0)
        assert not target.is_injected
        target.unpatch_model()
        for layer, original, flag, weight in zip(layers, forwards, flags, weights):
            assert layer.forward == original
            assert getattr(layer, "comfy_force_forward", False) == flag
            torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
        target.patch_model(cpu)
        torch.testing.assert_close(forward(x), expected, rtol=0, atol=0)
        target.unpatch_model()
        torch.testing.assert_close(forward(x), before, rtol=0, atol=0)
        for layer, original, flag in zip(layers, forwards, flags):
            assert layer.forward == original
            assert getattr(layer, "comfy_force_forward", False) == flag
        if active_source:
            assert source.is_injected
    finally:
        target.unpatch_model()
        if active_source:
            source.unpatch_model()


def test_bypass_loader_stacks_and_restores_clones():
    cpu = torch.device("cpu")

    def patcher(prefix, weights):
        model = torch.nn.Module()
        layers = torch.nn.Sequential(*(torch.nn.Linear(1, 1, bias=False) for _ in weights))
        for layer, weight in zip(layers, weights):
            layer.weight = torch.nn.Parameter(torch.tensor([[weight]], dtype=torch.float32))
        model.add_module(prefix, layers)
        model.model_config = SimpleNamespace(unet_config={})
        return ModelPatcher(model, cpu, cpu)

    def lora(layer, model_delta, clip_delta):
        result = {}
        for key, delta in ((f"diffusion_model.{layer}", model_delta), (f"text_encoders.encoder.{layer}", clip_delta)):
            result[key + ".lora_up.weight"] = torch.tensor([[delta]], dtype=torch.float32)
            result[key + ".lora_down.weight"] = torch.ones(1, 1)
        return result

    model = patcher("diffusion_model", [2.0, 3.0])
    clip = sd.CLIP(no_init=True)
    clip.patcher = patcher("encoder", [4.0, 5.0])
    clip.cond_stage_model = clip.patcher.model
    clip.tokenizer = None
    clip.tokenizer_metadata = {}
    clip.layer_idx = None
    clip.tokenizer_options = {}
    clip.use_clip_schedule = False
    clip.apply_hooks_to_conds = None
    a = lora(0, 8.0, 4.0)
    model_a, clip_a = sd.load_bypass_lora_for_models(model, clip, a, 0.5, -0.5)

    # Same layer and different layer, with independent MODEL/CLIP strengths.
    cases = [(model_a, clip_a, 18.0, 10.0)]
    model_a.patch_model(cpu)
    clip_a.patcher.patch_model(cpu)
    try:
        for layer, prefix, model_expected, clip_expected in (
            (0, "", 15.0, 25.0),
            (1, "", 12.0, 16.0),
            (0, "diffusion_model.", 15.0, 10.0),
            (0, "text_encoders.", 18.0, 25.0),
            (0, "unmatched.", 18.0, 10.0),
        ):
            weights = {key: value for key, value in lora(layer, 4.0, 2.0).items() if key.startswith(prefix)}
            stacked = sd.load_bypass_lora_for_models(model_a, clip_a, weights, -0.25, 1.5)
            # Releasing an unused clone must not remove the active source's wrappers.
            stacked[0].detach(unpatch_all=False)
            assert model_a.model.diffusion_model(torch.ones(1, 1)).item() == 18.0
            stacked[1].patcher.detach(unpatch_all=False)
            assert clip_a.cond_stage_model.encoder(torch.ones(1, 1)).item() == 10.0
            cases.append((*stacked, model_expected, clip_expected))
    finally:
        clip_a.patcher.unpatch_model()
        model_a.unpatch_model()
    for model_case, clip_case, model_expected, clip_expected in cases[1:]:
        for current, prefix, expected, base in (
            (model_case, "diffusion_model", model_expected, 6.0),
            (clip_case.patcher, "encoder", clip_expected, 20.0),
        ):
            current.inject_model()
            try:
                assert getattr(current.model, prefix)(torch.ones(1, 1)).item() == expected
            finally:
                current.eject_model()
            assert getattr(current.model, prefix)(torch.ones(1, 1)).item() == base
    third = sd.load_bypass_lora_for_models(cases[1][0], cases[1][1], a, 0.25, -0.25)
    cases.append((*third, 21.0, 20.0))
    mixed = lora(1, 4.0, 2.0)
    mixed["diffusion_model.0.diff"] = torch.tensor([[2.0]])
    mixed["text_encoders.encoder.0.diff"] = torch.tensor([[2.0]])
    mixed_stack = sd.load_bypass_lora_for_models(model_a, clip_a, mixed, -0.25, 1.5)
    cases.append((*mixed_stack, 11.0, 40.0))
    zero = sd.load_bypass_lora_for_models(model_a, clip_a, a, 0.0, 0.0)
    cases.extend([(*zero, 18.0, 10.0), (model, clip, 6.0, 20.0), (model_a, clip_a, 18.0, 10.0)])

    # An external group wraps the same layer with two items before the loader's group.
    other, _ = sd.load_bypass_lora_for_models(model, None, lora(0, 4.0, 0.0), -0.25, 0.0)
    grouped = model.clone()
    grouped.set_injections("external", [*model_a.get_injections("bypass_lora"), *other.get_injections("bypass_lora")])
    grouped, _ = sd.load_bypass_lora_for_models(grouped, None, lora(0, 2.0, 0.0), 1.0, 0.0)
    cases.append((grouped, clip, 21.0, 20.0))

    for model_case, clip_case, model_expected, clip_expected in cases:
        for current, prefix, expected, base in (
            (model_case, "diffusion_model", model_expected, 6.0),
            (clip_case.patcher, "encoder", clip_expected, 20.0),
        ):
            layers = getattr(current.model, prefix)
            original_forwards = [layer.forward for layer in layers]
            original_weights = [layer.weight.detach().clone() for layer in layers]
            for _ in range(2):
                current.patch_model(cpu)
                try:
                    assert layers(torch.ones(1, 1)).item() == expected
                finally:
                    current.unpatch_model()
                assert layers(torch.ones(1, 1)).item() == base
                for layer, forward, weight in zip(layers, original_forwards, original_weights):
                    assert layer.forward == forward
                    assert not getattr(layer, "comfy_force_forward", False)
                    torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)

    # Float32 addition makes wrapper order observable: (2**24 - 2**24) + 1 != (2**24 + 1) - 2**24.
    ordered = patcher("diffusion_model", [float(2**24)])
    subtract = lora(0, -float(2**24), 0.0)
    add = lora(0, 1.0, 0.0)
    for first, second, expected in ((subtract, add, 1.0), (add, subtract, 0.0)):
        first_model, _ = sd.load_bypass_lora_for_models(ordered, None, first, 1.0, 0.0)
        stacked, _ = sd.load_bypass_lora_for_models(first_model, None, second, 1.0, 0.0)
        for _ in range(2):
            stacked.patch_model(cpu)
            try:
                assert stacked.model.diffusion_model(torch.ones(1, 1)).item() == expected
            finally:
                stacked.unpatch_model()
            assert ordered.model.diffusion_model(torch.ones(1, 1)).item() == float(2**24)


def test_qwen_bypass_output_slices_preserve_rows_order_and_cleanup(monkeypatch):
    cpu = torch.device("cpu")

    class TinyQwen(model_base.QwenImage):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.model_config = SimpleNamespace(unet_config={})
            self.diffusion_model = torch.nn.Module()
            self.diffusion_model.block = torch.nn.Module()
            self.diffusion_model.block.img_mlp = torch.nn.Module()
            self.diffusion_model.block.img_mlp.gate_up = ops.manual_cast.Linear(2, 4, bias=False)
            self.diffusion_model.block.img_mlp.gate_up.weight = torch.nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(4, 2))

    def raw(name, up, down):
        return {name + ".lora_up.weight": up, name + ".lora_down.weight": down}

    x = torch.tensor([[2.0, -1.0], [-0.5, 3.0]])
    up = torch.tensor([[1.0], [-2.0]])
    down = torch.tensor([[3.0, -4.0]])
    for halves in (("gate_layer",), ("proj",), ("gate_layer", "proj")):
        model = TinyQwen()
        layer = model.diffusion_model.block.img_mlp.gate_up
        base = layer.weight.detach().clone()
        original_forward = layer.forward
        pointer, version = layer.weight.data_ptr(), layer.weight._version
        patcher = ModelPatcher(model, cpu, cpu)
        weights = {}
        expected_weight = base.clone()
        for half in halves:
            start = 0 if half == "gate_layer" else 2
            weights.update(raw("block.img_mlp." + half, up, down))
            expected_weight[start:start + 2] += -0.5 * (up @ down)
        patched, _ = sd.load_bypass_lora_for_models(patcher, None, weights, -0.5, 0.0)
        for _ in range(2):
            patched.patch_model(cpu)
            try:
                torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, expected_weight), rtol=0, atol=0)
                if len(halves) == 1:
                    untouched = slice(2, 4) if halves[0] == "gate_layer" else slice(0, 2)
                    torch.testing.assert_close(layer(x)[..., untouched], torch.nn.functional.linear(x, base)[..., untouched], rtol=0, atol=0)
            finally:
                patched.unpatch_model()
            torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, base), rtol=0, atol=0)
            assert layer.forward == original_forward
            assert not layer.comfy_force_forward
            assert (layer.weight.data_ptr(), layer.weight._version) == (pointer, version)
            torch.testing.assert_close(layer.weight, base, rtol=0, atol=0)

    # Cancellation-sized deltas make full/sliced wrapper order observable in float32.
    for half, start in (("gate_layer", 0), ("proj", 2)):
        for full_first, expected in ((True, 0.0), (False, 1.0)):
            model = TinyQwen()
            layer = model.diffusion_model.block.img_mlp.gate_up
            layer.weight = torch.nn.Parameter(torch.tensor([[float(2**24), 0.0]]).repeat(4, 1))
            full = raw("diffusion_model.block.img_mlp.gate_up", torch.ones(4, 1), torch.tensor([[1.0, 0.0]]))
            sliced = raw("block.img_mlp." + half, torch.full((2, 1), -float(2**24)), torch.tensor([[1.0, 0.0]]))
            patcher = ModelPatcher(model, cpu, cpu)
            for weights in (full, sliced) if full_first else (sliced, full):
                patcher, _ = sd.load_bypass_lora_for_models(patcher, None, weights, 1.0, 0.0)
            for _ in range(2):
                patcher.patch_model(cpu)
                try:
                    output = layer(torch.tensor([[1.0, 0.0]]))
                    torch.testing.assert_close(output[..., start:start + 2], torch.full((1, 2), expected), rtol=0, atol=0)
                    other = slice(2, 4) if start == 0 else slice(0, 2)
                    torch.testing.assert_close(output[..., other], torch.full((1, 2), float(2**24)), rtol=0, atol=0)
                finally:
                    patcher.unpatch_model()
                assert layer(torch.tensor([[1.0, 0.0]])).tolist() == [[float(2**24)] * 4]

    model = TinyQwen()
    layer = model.diffusion_model.block.img_mlp.gate_up
    patcher = ModelPatcher(model, cpu, cpu)
    full = raw("diffusion_model.block.img_mlp.gate_up", torch.ones(4, 1), down)
    source, _ = sd.load_bypass_lora_for_models(patcher, None, full, 0.5, 0.0)
    source.patch_model(cpu)
    before = layer(x).detach().clone()
    pointer, version = layer.weight.data_ptr(), layer.weight._version
    original_mapping = lora.model_lora_keys_unet
    both = {**raw("block.img_mlp.gate_layer", up, down), **raw("block.img_mlp.proj", up, down)}
    try:
        for offset, function, reason in (
            ((1, 0, 2), None, "output"),
            ((0, -1, 2), None, "slice"),
            ((0, 3, 2), None, "slice"),
            ((0, 2, 2), lambda weight: weight.T, "transform"),
        ):
            def mapping(model, key_map):
                mapped = original_mapping(model, key_map)
                key = mapped["block.img_mlp.proj"][0]
                mapped["block.img_mlp.proj"] = (key, offset, function)
                return mapped

            with monkeypatch.context() as scoped:
                scoped.setattr(lora, "model_lora_keys_unet", mapping)
                with pytest.raises(ValueError, match=reason):
                    sd.load_bypass_lora_for_models(source, None, both, 1.0, 0.0)
            torch.testing.assert_close(layer(x), before, rtol=0, atol=0)
            assert source.is_injected
            assert (layer.weight.data_ptr(), layer.weight._version) == (pointer, version)
        with pytest.raises(ValueError, match="plain"):
            sd.load_bypass_lora_for_models(source, None, {**both, "block.img_mlp.proj.dora_scale": torch.ones(2)}, 1.0, 0.0)
        torch.testing.assert_close(layer(x), before, rtol=0, atol=0)
    finally:
        source.unpatch_model()
