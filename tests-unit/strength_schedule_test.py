from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.hooks import HookKeyframe, HookKeyframeGroup

from dinkster_inference.strength_schedule import (
    StrengthValue, compile_schedule, evaluate_schedule, original_frame_values,
)


def test_explicit_hook_policy_holds_partial_starts_and_job_isolation():
    schedule = compile_schedule((10, 8, 5, 2), tuple(StrengthValue(v) for v in (2, 3, 7, 11)),
                                guarantees=(1, 2, 0, 1))
    state = None
    # The first frame is active even before its start. A skipped boundary with
    # a guarantee must run before later frames. Repeats consume no held steps.
    for sigma, expected, steps in ((12, 2, 1), (4, 3, 1), (4, 3, 1),
                                    (3, 3, 2), (1, 11, 1)):
        result = evaluate_schedule(schedule, sigma, policy='hooks', state=state, max_sigma=12)
        state = result.state
        assert result.value.strength == expected
        assert state.used_steps == steps
    # A partial-start job skips guarantees of frames preceding that job.
    partial = evaluate_schedule(schedule, 4, policy='hooks', max_sigma=4)
    assert partial.value.strength == 7
    independent = evaluate_schedule(schedule, 12, policy='hooks', max_sigma=12)
    assert independent.value.strength == 2 and independent.state.used_steps == 1
    with pytest.raises(FrozenInstanceError):
        state.used_steps = 100
    assert evaluate_schedule(schedule, 12, policy='control').value.strength == 1
    assert evaluate_schedule(schedule, 4, policy='control').value.strength == 7
    assert evaluate_schedule(schedule, 8, policy='control').value.strength == 3
    equal = compile_schedule((10, 8, 5), (StrengthValue(2), StrengthValue(2), StrengthValue(7)))
    first = evaluate_schedule(equal, 10, policy='hooks', max_sigma=10)
    same = evaluate_schedule(equal, 8, policy='hooks', state=first.state, max_sigma=10)
    assert same.value.strength == 2 and not same.changed
    different = evaluate_schedule(equal, 5, policy='hooks', state=same.state, max_sigma=10)
    assert different.value.strength == 7 and different.changed
    partial_equal = evaluate_schedule(equal, 8, policy='hooks', max_sigma=8)
    assert partial_equal.value.strength == 2 and not partial_equal.changed
    for maximum, sigmas in ((12, (12, 4, 4, 3, 1)), (4, (4, 4, 3, 1)),
                             (10, (10, 8, 8, 7, 4, 1))):
        hooks = HookKeyframeGroup()
        for strength, start, guarantee in zip((2, 3, 7, 11), (0, 0.2, 0.5, 0.8), (1, 2, 0, 1)):
            hooks.add(HookKeyframe(strength, start, guarantee))
        hooks.initialize_timesteps(SimpleNamespace(model_sampling=SimpleNamespace(percent_to_sigma=lambda p: 10 * (1 - p))))
        state = None
        for sigma in sigmas:
            changed = hooks.prepare_current_keyframe(sigma, {'sample_sigmas': torch.tensor([maximum, 0.])})
            result = evaluate_schedule(schedule, sigma, policy='hooks', state=state, max_sigma=maximum)
            assert result.value.strength == hooks.strength
            assert result.changed == changed
            state = result.state


def test_original_frame_lookup_is_independent_of_denoising_and_window_order():
    values = (2, 3, 5, 7, 11)
    for indices, expected in (((4, 1, 4), (11, 3, 11)), ((1, 0, 3), (3, 2, 7)),
                               ((4, 1, 4), (11, 3, 11))):
        assert original_frame_values(values, indices) == expected
    for indices in ((-1,), (5,)):
        with pytest.raises(ValueError, match='Original frame'):
            original_frame_values(values, indices)
