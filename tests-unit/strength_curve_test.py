"""A strength curve gives a hook the multiplier of each model call's sigma, also on bypass adapters."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

# The curve's module is imported first: it must load without the hooks module loaded before it.
from dinkster_inference.strength_curve import StrengthCurve
from dinkster_inference import hooks, model_patcher, ops
from dinkster_inference.weight_adapter.lora import LoRAAdapter

MODEL = SimpleNamespace(model_sampling=SimpleNamespace(percent_to_sigma=lambda percent: 1.0 - percent))
# Percent to sigma is 1 - percent in these tests: the points below start at sigma 1.0, 0.8 and 0.5.
POINTS = [(0.0, 2.0), (0.2, 3.0), (0.5, 7.0)]


def test_strength_curve_gives_a_model_call_the_multiplier_of_its_sigma_where_keyframes_keep_their_place():
    options = {"sample_sigmas": torch.tensor([1.0, 0.0])}

    def strengths(keyframes, sigmas):
        group = hooks.create_hook_lora({}, -0.5, 0.0)
        group.set_keyframes_on_hooks(keyframes)
        hook = group.hooks[0]
        hook.initialize_timesteps(MODEL)
        return [(hook.hook_keyframe.prepare_current_keyframe(torch.tensor(sigma), options), hook.strength_model) for sigma in sigmas]

    # down, back up to a higher sigma, and that sigma again: the signed base times the multiplier of each sigma
    sigmas = [1.0, 0.4, 0.9, 0.9]
    assert strengths(StrengthCurve(POINTS), sigmas) == [(False, -1.0), (True, -3.5), (True, -1.0), (False, -1.0)]
    keyframes = hooks.HookKeyframeGroup()
    for percent, multiplier in POINTS:
        keyframes.add(hooks.HookKeyframe(multiplier, percent, guarantee_steps=0))
    assert [strength for _, strength in strengths(keyframes, sigmas)] == [-1.0, -3.5, -3.5, -3.5]
    # the first point holds from percent 0, and of two points at one percent the last given applies
    late = StrengthCurve([(0.5, 4.0), (0.25, 0.5), (0.5, 6.0)])
    assert strengths(late, [1.0, 0.75, 0.5]) == [(False, -0.25), (False, -0.25), (True, -3.0)]
    # a zero first point is off from percent 0, the start included, and off again on a return above the next point
    assert strengths(StrengthCurve([(0.0, 0.0), (0.5, 4.0)]), [1.0, 0.75, 0.5, 0.75]) == [(False, 0.0), (False, 0.0), (True, -2.0), (True, 0.0)]
    # a curve of zeros is off at every sigma from that of percent 0 down
    zeros = [(0.0, 0.0), (0.5, 0.0)]
    assert strengths(StrengthCurve(zeros), [1.0, 0.5, 0.75, 0.0]) == [(False, 0.0)] * 4
    # above the sigma of percent 0 the first point's multiplier holds, also on a return there: a curve that starts at zero stays off
    assert strengths(StrengthCurve(zeros), [1.25, 1.0, 1.25]) == [(False, 0.0)] * 3
    delayed = StrengthCurve([(0.3, 0.0), (0.55, 1.0)])
    assert strengths(delayed, [1.25, 1.0, 0.6, 1.1, 0.3]) == [(False, 0.0)] * 4 + [(True, -0.5)]
    # of two points at the first percent the last given holds there, and a curve without points stays at 1
    assert strengths(StrengthCurve([(0.25, 3.0), (0.25, 0.5), (0.5, 6.0)]), [1.25, 0.5, 1.25]) == [(False, -0.25), (True, -3.0), (True, -0.25)]
    assert strengths(StrengthCurve([]), [1.25, 1.0]) == [(False, -0.5)] * 2
    with pytest.raises(ValueError):
        StrengthCurve([(0.0, float("nan"))])


def test_bypass_adapters_follow_a_strength_curve_to_a_higher_sigma_on_the_matrices_already_converted(monkeypatch):
    torch.manual_seed(7)
    model = torch.nn.Sequential(ops.manual_cast.Linear(12, 6))
    # manual_cast skips initialization because it normally loads checkpoint weights.
    torch.nn.Linear.reset_parameters(model[0])
    model.model_loaded_weight_memory = 0
    monkeypatch.setattr(model_patcher.dinkster_aimdo.host_buffer, "HostBuffer", mock.MagicMock())
    # CPU construction reroutes to ModelPatcher, so build the dynamic patcher directly.
    patcher = object.__new__(model_patcher.ModelPatcherDynamic)
    model_patcher.ModelPatcher.__init__(patcher, model, torch.device("cpu"), torch.device("cpu"))
    model_patcher.ModelPatcherDynamic.__init__(patcher, model, torch.device("cpu"), torch.device("cpu"))
    up, down, x = torch.randn(6, 3), torch.randn(3, 12), torch.randn(4, 12)
    unhooked = model(x)
    hook = hooks.WeightHook()
    patcher.add_hook_patches(hook, {"0.weight": LoRAAdapter(set(), (up, down, 1.5, None, None, None))}, strength_patch=-0.5)
    group = hooks.HookGroup()
    group.add(hook)
    group.set_keyframes_on_hooks(StrengthCurve(POINTS))
    hook.initialize_timesteps(MODEL)
    options = {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])}}
    converted = []
    # the call in the middle is above the sigma of percent 0, where the first point's multiplier holds
    for sigma, multiplier in ((1.0, 2.0), (0.4, 7.0), (1.2, 2.0), (0.9, 2.0), (0.9, 2.0)):
        patcher.prepare_hook_patches_current_keyframe(torch.tensor([sigma]), group, options)
        patcher.apply_hooks(group)
        torch.testing.assert_close(model(x), unhooked + (-0.5 * multiplier * 1.5 / 3) * (x @ down.T @ up.T), rtol=1e-5, atol=1e-5)
        converted.append({key: id(entry[2]) for key, entry in model.dynamic_hook_adapters.device_weights.items()})
    assert len(converted[0]) == 2 and all(one == converted[0] for one in converted)
    patcher.clean_hooks()
    assert torch.equal(model(x), unhooked)
