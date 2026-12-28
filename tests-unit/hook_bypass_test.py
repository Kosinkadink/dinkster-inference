"""Weight hooks on the dynamic patcher: same result as patched weights, without touching the weights."""
import copy
from unittest import mock

import pytest
import torch

from dinkster_inference.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import dinkster_inference.hook_bypass
import dinkster_inference.hooks
import dinkster_inference.model_patcher
import dinkster_inference.ops
from dinkster_inference.weight_adapter.lora import LoRAAdapter

CPU = torch.device("cpu")


def network():
    torch.manual_seed(7)
    ops = dinkster_inference.ops.manual_cast
    model = torch.nn.Sequential(ops.Linear(12, 20), torch.nn.GELU(), ops.Linear(20, 6))
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    model.model_loaded_weight_memory = 0
    return model


def lora(out_features, in_features, rank=3, alpha=1.5, dora_scale=None):
    up, down = torch.randn(out_features, rank), torch.randn(rank, in_features)
    return LoRAAdapter(set(), (up, down, alpha, None, dora_scale, None))


def dynamic_patcher(model, monkeypatch):
    monkeypatch.setattr(dinkster_inference.model_patcher.comfy_aimdo.host_buffer, "HostBuffer", mock.MagicMock())
    # CPU construction reroutes to ModelPatcher, so build the dynamic patcher directly.
    patcher = object.__new__(dinkster_inference.model_patcher.ModelPatcherDynamic)
    dinkster_inference.model_patcher.ModelPatcher.__init__(patcher, model, CPU, CPU)
    dinkster_inference.model_patcher.ModelPatcherDynamic.__init__(patcher, model, CPU, CPU)
    return patcher


def hook_group(patcher, patches, strength_patch, keyframe_strength):
    hook = dinkster_inference.hooks.WeightHook()
    hook.hook_keyframe.add(dinkster_inference.hooks.HookKeyframe(strength=keyframe_strength))
    patcher.add_hook_patches(hook, patches, strength_patch=strength_patch)
    group = dinkster_inference.hooks.HookGroup()
    group.add(hook)
    return group, hook


def test_hooks_match_patched_weights_and_leave_the_model_as_it_was(monkeypatch):
    model = network()
    patches = {"0.weight": lora(20, 12), "2.weight": lora(6, 20, rank=2, alpha=0.5)}
    x = torch.randn(4, 12)
    unhooked = model(x)
    weights = {k: v.clone() for k, v in model.state_dict().items()}

    reference_model = copy.deepcopy(model)
    reference = dinkster_inference.model_patcher.ModelPatcher(reference_model, CPU, CPU)
    # Without the keyframe machinery nothing drops cached patched weights when the strength changes.
    reference.set_hook_mode(dinkster_inference.hooks.EnumHookMode.MinVram)
    reference_group, reference_hook = hook_group(reference, patches, 0.8, 1.0)

    patcher = dynamic_patcher(model, monkeypatch)
    group, hook = hook_group(patcher, patches, 0.8, 1.0)

    for keyframe_strength in (1.0, 0.35, -0.6):
        for h in (hook, reference_hook):
            h.hook_keyframe.keyframes[0].strength = keyframe_strength
        reference.patch_hooks(None)
        reference.apply_hooks(reference_group)
        patcher.patch_hooks(None)
        patcher.apply_hooks(group)
        hooked = model(x)
        torch.testing.assert_close(hooked, reference_model(x), rtol=1e-5, atol=1e-5)
        assert (hooked - unhooked).abs().max() > 0.05
        assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())

    hook.hook_keyframe.keyframes[0].strength = 0.0
    patcher.patch_hooks(None)
    patcher.apply_hooks(group)
    assert torch.equal(model(x), unhooked)

    patcher.apply_hooks(group)
    hook.hook_keyframe.keyframes[0].strength = 1.0
    patcher.patch_hooks(None)
    patcher.apply_hooks(group)
    assert not torch.equal(model(x), unhooked)
    # Another conditioning without hooks runs the unhooked model in between.
    patcher.apply_hooks(None)
    assert torch.equal(model(x), unhooked)
    patcher.apply_hooks(group)
    patcher.clean_hooks()
    assert torch.equal(model(x), unhooked)
    assert patcher.current_hooks is None
    assert not model.dynamic_hook_adapters.device_weights
    for layer in (model[0], model[2]):
        assert "forward" not in layer.__dict__ and layer.comfy_force_forward is False


def test_only_plain_linear_loras_run_as_adapters(monkeypatch):
    model = network()
    model.conv = dinkster_inference.ops.manual_cast.Conv2d(4, 4, 1)
    patcher = dynamic_patcher(model, monkeypatch)

    def supported(key, patch, strength_model=1.0, offset=None):
        return dinkster_inference.hook_bypass.patch_reason(model, key, (1.0, patch, strength_model, offset, None)) is None

    assert supported("0.weight", lora(20, 12))
    assert not supported("0.weight", lora(20, 12, dora_scale=torch.ones(20, 1)))
    assert not supported("0.weight", ("diff", (torch.zeros(20, 12),)))
    assert not supported("0.weight", lora(20, 12), strength_model=0.5)
    assert not supported("0.weight", lora(20, 12), offset=(0, 0, 10))
    assert not supported("0.weight", lora(12, 20))
    assert not supported("0.bias", lora(20, 12))
    assert not supported("conv.weight", lora(4, 4))

    group, _ = hook_group(patcher, {"0.weight": ("diff", (torch.ones(20, 12),))}, 1.0, 1.0)
    with pytest.raises(RuntimeError, match="cannot run without patching weights"):
        patcher.apply_hooks(group)
    assert "forward" not in model[0].__dict__
