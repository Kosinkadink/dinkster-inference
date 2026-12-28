from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.controlnet import ControlBase, ControlKeyframe, ControlNet, StrengthType, T2IAdapter


class ResidualModel(torch.nn.Module):
    dtype = torch.float32
    unshuffle_amount = 1

    def forward(self, hint, **kwargs):
        # An asymmetric CPU convolution makes residual composition observable.
        kernel = hint.new_tensor([[[[2.0, -1.0], [0.0, 3.0]]]])
        residual = torch.nn.functional.conv2d(hint, kernel)
        return {'input': [residual, None], 'middle': [residual + 1],
                'output': [residual, residual]}


@pytest.mark.parametrize('adapter', [False, True])
def test_scheduled_residual_composition_and_lifecycle(adapter):
    hint = torch.tensor([[[[1., 2.], [3., 4.]]], [[[5., 6.], [7., 8.]]]])
    if adapter:
        control = T2IAdapter(ResidualModel(), 1, 1, 'nearest-exact', device=torch.device('cpu'))
    else:
        control = ControlNet(compression_ratio=1)
        control.control_model = ResidualModel()
        control.control_model_wrapped = None
    control.set_cond_hint(hint, strength=2, timestep_percent_range=(0.1, 0.9))
    weights = {'input': [3, 7], 'output': [0.5, 4]}
    control.set_keyframes([
        ControlKeyframe(0.75, strength=0),
        ControlKeyframe(0.25, strength=0.5, weights=weights),
        ControlKeyframe(0.5, strength=1.5),
        ControlKeyframe(0.9, strength=1, inherit_missing=False),
    ])
    weights['output'][0] = 999  # Callers cannot mutate an installed schedule.
    sampling = SimpleNamespace(timestep=lambda t: t * 7 + 3, calculate_input=lambda t, x: x)
    model = SimpleNamespace(model_sampling=sampling)
    control.pre_run(model, lambda percent: 100 * (1 - percent))
    noisy = torch.zeros_like(hint)
    cond = {'c_crossattn': torch.zeros(1, 1, 1)}

    def run(t):
        return control.get_control(noisy, torch.tensor([t]), cond, 1, {})

    # Exact starts, either side, repeated and backwards evaluations.
    for t, strength, weighted in (
        (90., 2., False), (75.01, 2., False), (75., 1., True),
        (50.01, 1., True), (50., 3., True), (25.01, 3., True),
        (25., 0., True), (10., 2., False), (50., 3., True),
        (50., 3., True), (90., 2., False),
    ):
        out = run(t)
        # The two convolution results are 12 and 28, derived by hand.
        residual = torch.tensor([12., 28.]).reshape(2, 1, 1, 1)
        torch.testing.assert_close(out['input'][0], residual * strength * (3 if weighted else 1), rtol=0, atol=0)
        assert out['input'][1] is None
        torch.testing.assert_close(out['middle'][0], (residual + 1) * strength, rtol=0, atol=0)
        torch.testing.assert_close(out['output'][0], residual * strength * (0.5 if weighted else 1), rtol=0, atol=0)
        torch.testing.assert_close(out['output'][1], residual * strength * (4 if weighted else 1), rtol=0, atol=0)
    assert run(90.01) is None
    assert run(9.99) is None

    previous = T2IAdapter(ResidualModel(), 1, 1, 'nearest-exact', device=torch.device('cpu'))
    previous.set_cond_hint(hint, strength=0.25)
    control.set_previous_controlnet(previous)
    control.pre_run(model, lambda percent: 100 * (1 - percent))
    # Zero scheduled strength leaves the previous control unchanged.
    torch.testing.assert_close(run(25.)['output'][0], torch.tensor([3., 7.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    torch.testing.assert_close(run(50.)['output'][0], torch.tensor([21., 49.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    torch.testing.assert_close(run(95.)['middle'][0], torch.tensor([3.25, 7.25]).reshape(2, 1, 1, 1), rtol=0, atol=0)

    copied = control.copy()
    with pytest.raises(RuntimeError, match='pre_run'):
        copied.control_merge({'output': [torch.ones(1), torch.ones(1)], 'input': [None, None]}, None, None, torch.tensor([50.]))
    copied.pre_run(model, lambda percent: 200 * (1 - percent))
    copied_output = copied.get_control(noisy, torch.tensor([100.]), cond, 1, {})
    torch.testing.assert_close(copied_output['output'][0], torch.tensor([18., 42.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    control.cleanup()
    with pytest.raises(RuntimeError, match='pre_run'):
        control.control_merge({}, None, None, torch.tensor([50.]))
    control.pre_run(model, lambda percent: 200 * (1 - percent))
    torch.testing.assert_close(run(100.)['output'][0], torch.tensor([21., 49.]).reshape(2, 1, 1, 1), rtol=0, atol=0)


@pytest.mark.parametrize('strength_type, expected', [
    (StrengthType.CONSTANT, [4., 4.]), (StrengthType.LINEAR_UP, [8., 8.]),
])
def test_unscheduled_shared_residuals_remain_unchanged(strength_type, expected):
    control = ControlBase()
    control.strength = 2
    control.strength_type = strength_type
    shared = torch.tensor([2.])
    out = control.control_merge({'output': [shared, shared]}, None, torch.float64)
    assert [x.item() for x in out['output']] == expected
    assert all(x.dtype == torch.float64 for x in out['output'])
    control.set_keyframes([ControlKeyframe(0, strength=0.5, weights={'output': (1, 3)})])
    control.pre_run(None, lambda p: 1 - p)
    shared = torch.tensor([2.])
    previous = {'input': [], 'middle': [], 'output': [torch.tensor([7.]), torch.tensor([11.])]}
    out = control.control_merge({'output': [shared, shared]}, previous, torch.float64, torch.tensor([1.]))
    assert [x.item() for x in out['output']] == ([9., 17.] if strength_type == StrengthType.CONSTANT else [11., 17.])
    assert shared.item() == 2
    assert [x.item() for x in previous['output']] == [7., 11.]


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_keyframe_defaults_duplicates_and_invalid_weights(dtype):
    control = ControlBase().set_keyframes([
        ControlKeyframe(0.5, strength=3), ControlKeyframe(0.5, strength=4),
    ])
    control.pre_run(None, lambda p: 10 * (1 - p))
    for t, expected in ((5.1, 2), (5, 8), (0, 8)):
        out = control.control_merge({'middle': [torch.tensor([2.])]}, None, None, torch.tensor([t], dtype=dtype))
        assert out['middle'][0].item() == expected
    control.set_keyframes([ControlKeyframe(0.9, strength=3)])
    control.pre_run(None, lambda p: 100 * (1 - p))
    boundary = torch.tensor([100 * (1 - 0.9)], dtype=dtype)
    before = torch.nextafter(boundary, torch.full_like(boundary, float('inf')))
    after = torch.nextafter(boundary, torch.full_like(boundary, -float('inf')))
    for timestep, expected in ((before, 2), (boundary, 6), (after, 6), (before, 2), (boundary, 6)):
        out = control.control_merge({'middle': [torch.tensor([2.])]}, None, None, timestep)
        assert out['middle'][0].item() == expected
    control.set_keyframes([ControlKeyframe(0, weights={'middle': (1, 2)})])
    control.pre_run(None, lambda p: 1 - p)
    residual = torch.tensor([2.])
    with pytest.raises(ValueError, match='middle require 1 values, got 2'):
        control.control_merge({'middle': [residual]}, None, None, torch.tensor([1.]))
    assert residual.item() == 2
    for kwargs in ({'start_percent': -0.1}, {'start_percent': float('nan')},
                   {'start_percent': 0, 'weights': {'wrong': (1,)}},
                   {'start_percent': 0, 'weights': {'output': (float('inf'),)}}):
        with pytest.raises(ValueError):
            ControlKeyframe(**kwargs)
