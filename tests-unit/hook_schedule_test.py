from types import SimpleNamespace

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.hooks import HookKeyframe, HookKeyframeGroup


def test_hook_schedule_reset_replays_same_sigma_without_consuming_reuses():
    schedule = HookKeyframeGroup()
    for strength, start, hold in ((0.25, 0.25, 2), (0.75, 0.5, 2), (-0.5, 0.75, 1)):
        schedule.add(HookKeyframe(strength, start_percent=start, guarantee_steps=hold))
    schedule.initialize_timesteps(SimpleNamespace(
        model_sampling=SimpleNamespace(percent_to_sigma=lambda percent: 10 * (1 - percent))
    ))
    full = {"sample_sigmas": torch.tensor([10.0, 9.0, 5.0, 4.0, 2.5, 0.0])}
    for sigma, expected in ((10.0, 0.25), (9.0, 0.25), (5.0, 0.75), (4.0, 0.75), (2.5, -0.5)):
        for _ in range(4):
            schedule.prepare_current_keyframe(sigma, full)
            assert schedule.strength == expected

    # A partial run exempts holds for frames that began before its first sigma.
    partial = {"sample_sigmas": torch.tensor([4.0, 2.5, 0.0])}
    for _ in range(2):
        schedule.reset()
        schedule.prepare_current_keyframe(2.5, partial)
        assert schedule.strength == -0.5

    # A full-range run still honors the first frame's hold, including repeated calls.
    schedule.reset()
    for sigma, expected in ((2.5, 0.25), (1.0, 0.25), (0.5, 0.75)):
        for _ in range(4):
            schedule.prepare_current_keyframe(sigma, full)
            assert schedule.strength == expected
