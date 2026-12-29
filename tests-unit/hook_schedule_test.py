from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import hooks, model_patcher, samplers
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


@pytest.mark.parametrize("model_carried", [False, True])
def test_sampling_jobs_do_not_share_hook_hold_state(model_carried):
    schedule = HookKeyframeGroup()
    for strength, start, hold in ((0.25, 0.25, 2), (0.75, 0.5, 2), (-0.5, 0.75, 1)):
        schedule.add(HookKeyframe(strength, start_percent=start, guarantee_steps=hold))
    groups = []
    for _ in range(2):
        hook = hooks.WeightHook()
        hook.need_weight_init = False
        hook.weights = {}
        hook.hook_keyframe = schedule
        group = hooks.HookGroup()
        group.add(hook)
        groups.append(group)
    latent = torch.zeros(1, 1, 1, 1)

    class Guider(samplers.CFGGuider):
        def outer_sample(self, noise, latent_image, sampler, sigmas, *args, **kwargs):
            job_groups = [c["hooks"] for conds in self.conds.values() for c in conds]
            for group in job_groups:
                for hook in group.hooks:
                    hook.initialize_timesteps(self.model_patcher.model)
            options = {"transformer_options": {"sample_sigmas": sigmas}}

            def evaluate(sigma, expected, selected=None):
                # Reusing CFG groups or windows at one sigma must not consume holds.
                for _ in range(3):
                    for group in job_groups if selected is None else selected:
                        self.model_patcher.prepare_hook_patches_current_keyframe(torch.tensor([sigma]), group, options)
                        assert group.hooks[0].strength == expected

            if self is first:
                evaluate(10.0, 0.25)
                second.sample(latent, latent, None, torch.tensor([4.0, 2.5, 0.0]))
                # Alternating overlapping groups must consume one shared hold history.
                evaluate(9.0, 0.25, job_groups[1:2])
                evaluate(5.0, 0.75, job_groups[:1])
            else:
                evaluate(4.0, 0.75)
                evaluate(2.5, -0.5)
            return latent_image

    guiders = []
    for _ in range(2):
        model = torch.nn.Linear(1, 1)
        model.model_sampling = SimpleNamespace(percent_to_sigma=lambda percent: 10 * (1 - percent))
        patcher = model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
        guider = Guider(patcher)
        if model_carried:
            patcher.set_attachments("model_hooks", groups[0])
            guider.set_conds([[None, {}], [None, {"hooks": groups[1]}]], [[None, {}]])
        else:
            guider.set_conds([[None, {"hooks": group}] for group in groups], [[None, {"hooks": groups[0]}]])
        guiders.append(guider)
    first, second = guiders
    first.sample(latent, latent, None, torch.tensor([10.0, 9.0, 5.0, 0.0]))
    assert schedule.strength == 0.25


@pytest.mark.parametrize('sigma_dtype', [None, torch.float32, torch.float64])
def test_hook_schedule_preserves_comparison_precision_and_scalar_change(sigma_dtype):
    schedule = HookKeyframeGroup()
    for strength, start, hold in ((0.25, 1.00000001, 2), (0.25, 0.75, 1), (-0.5, 0.50000001, 1)):
        keyframe = HookKeyframe(strength, start_percent=1 - start, guarantee_steps=hold)
        keyframe.start_t = start
        schedule.add(keyframe)
    options = {'sample_sigmas': torch.tensor([1., 0.5, 0.], dtype=torch.float32)}
    # A float32 maximum retains the first hold even for float64 eligibility.
    held = schedule.clone()
    held.keyframes[1].strength = 0.75
    value = 0.5 if sigma_dtype is None else torch.tensor(0.5, dtype=sigma_dtype)
    assert not held.prepare_current_keyframe(value, options)
    assert held.strength == 0.25
    for sigma, strength, changed in ((0.7, 0.25, False), (0.6, 0.25, False),
                                     (0.55, 0.25, False), (0.5, -0.5, True)):
        value = sigma if sigma_dtype is None else torch.tensor(sigma, dtype=sigma_dtype)
        assert schedule.prepare_current_keyframe(value, options) == changed
        assert schedule.strength == strength
    # Eligibility must still honor the current sigma's own precision.
    schedule.reset()
    options = {'sample_sigmas': torch.tensor([0.6, 0.], dtype=torch.float32)}
    value = 0.50000002 if sigma_dtype is None else torch.tensor(0.50000002, dtype=sigma_dtype)
    assert schedule.prepare_current_keyframe(value, options) == (sigma_dtype == torch.float32)
    assert schedule.strength == (-0.5 if sigma_dtype == torch.float32 else 0.25)
