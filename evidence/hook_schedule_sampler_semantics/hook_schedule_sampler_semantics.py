"""Which keyframe a hook schedule selects at every model call of real samplers (CPU).

Records the sigma each sampler passes to the model, then feeds that sequence to
HookKeyframeGroup.prepare_current_keyframe exactly as the patcher does (t[0] of
the call, sample_sigmas of the job). Prints JSON.
"""
import json
import sys
import types

import torch

assert torch.cuda.device_count() == 0, "hide the GPU for this check"

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

import dinkster_inference.hooks as hooks
import dinkster_inference.k_diffusion.sampling as kd
import dinkster_inference.model_sampling as model_sampling


def recorder():
    calls = []

    def model(x, sigma, **kwargs):
        calls.append(sigma[0].clone())
        return torch.zeros_like(x)

    # samplers that branch on the model's sampling type read it through this chain
    eps = types.SimpleNamespace(model_sampling=model_sampling.ModelSamplingDiscrete())
    model.inner_model = types.SimpleNamespace(inner_model=eps, model_patcher=None)
    return model, calls


def trace(name, sigmas, **kwargs):
    model, calls = recorder()
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8) * sigmas[0]
    getattr(kd, f"sample_{name}")(model, x, sigmas, disable=True, **kwargs)
    return calls


def group(keyframes):
    result = hooks.HookKeyframeGroup()
    for start_t, strength, guarantee in keyframes:
        keyframe = hooks.HookKeyframe(strength=strength, start_percent=0.0, guarantee_steps=guarantee)
        keyframe.start_t = start_t
        result.keyframes.append(keyframe)
    result._set_first_as_current()
    return result


def selected(calls, keyframes, sample_sigmas):
    schedule = group(keyframes)
    options = {"sample_sigmas": sample_sigmas}
    out = []
    for sigma in calls:
        changed = schedule.prepare_current_keyframe(sigma, options)
        out.append((schedule.keyframes.index(schedule._current_keyframe), bool(changed)))
    return out


def step_of(sigma, sigmas):
    """Index of the sampler step whose interval [sigmas[i], sigmas[i + 1]) holds this call."""
    for i in range(len(sigmas) - 1):
        if sigma >= sigmas[i]:
            return i
        if sigmas[i] > sigma > sigmas[i + 1]:
            return i + 0.5
    return len(sigmas) - 1


def main():
    sigmas = kd.get_sigmas_karras(6, 0.03, 14.6)
    mid = lambda i: float((sigmas[i] + sigmas[i + 1]) / 2)
    # first keyframe at 0% of a discrete model, B starts inside step 1, C inside step 2
    keyframes = [(999999999.9, 1.0, 1), (mid(1), 0.5, 2), (mid(2), 0.25, 1)]
    report = {"sigmas": [round(float(s), 6) for s in sigmas],
              "keyframe_starts": [k[0] for k in keyframes], "guarantees": [k[2] for k in keyframes], "samplers": {}}

    runs = {"euler": {}, "euler_churn": {"s_churn": 3.0}, "heun": {}, "dpm_2": {}, "dpmpp_2m": {},
            "dpmpp_2s_ancestral": {}, "dpmpp_sde": {}, "dpmpp_3m_sde": {}, "res_multistep": {}, "lcm": {}}
    for label, kwargs in runs.items():
        name = "euler" if label == "euler_churn" else label
        try:
            calls = trace(name, sigmas, **kwargs)
        except Exception as error:  # report samplers the stand-in model cannot drive
            report["samplers"][label] = {"error": f"{type(error).__name__}: {error}"}
            continue
        picks = selected(calls, keyframes, sigmas)
        distinct = sum(1 for i, s in enumerate(calls) if i == 0 or float(s) != float(calls[i - 1]))
        report["samplers"][label] = {
            "model_calls": len(calls),
            "calls_that_advance_the_hold": distinct,
            "calls_above_job_max_sigma": sum(1 for s in calls if s > sigmas.max()),
            "steps_holding_B": sorted({step_of(s, sigmas) for s, (index, _) in zip(calls, picks) if index == 1}),
            "per_call": [[step_of(s, sigmas), round(float(s), 6), index, changed] for s, (index, changed) in zip(calls, picks)],
        }

    # the same schedule, uninterrupted against resumed at step 2 (a fresh job on sigmas[2:])
    full_calls = trace("euler", sigmas)
    full = selected(full_calls, keyframes, sigmas)
    resumed = selected(trace("euler", sigmas[2:]), keyframes, sigmas[2:])
    report["split_at_step_2"] = {"uninterrupted_steps_2_on": [index for index, _ in full[2:]],
                                 "resumed": [index for index, _ in resumed]}
    # two keyframes starting inside one step: uninterrupted against resumed at the next step
    close = [(999999999.9, 1.0, 1), (mid(1) + 0.01, 0.5, 1), (mid(1), 0.25, 1)]
    report["two_starts_in_one_step"] = {
        "uninterrupted_steps_2_on": [index for index, _ in selected(full_calls, close, sigmas)[2:]],
        "resumed_at_step_2": [index for index, _ in selected(trace("euler", sigmas[2:]), close, sigmas[2:])]}

    # a keyframe that starts exactly at the job's first sigma keeps its guarantee, an earlier one loses it
    for label, first in (("first_keyframe_at_job_start", float(sigmas[0])), ("first_keyframe_before_job_start", 999999999.9)):
        pair = [(first, 1.0, 1), (float(sigmas[0]), 0.5, 1)]
        report[label] = [index for index, _ in selected(full_calls, pair, sigmas)]

    # a sigma seen again after another one advances the hold; an immediate repeat does not
    a, b = sigmas[2], sigmas[3]
    report["repeats"] = {"A_A_B": [i for i, _ in selected([a, a, b], keyframes, sigmas)],
                         "A_B_A_B": [i for i, _ in selected([a, b, a, b], keyframes, sigmas)]}
    # rising sigmas (reversed schedule): every start at or above the first sigma is already eligible
    report["rising_sigmas"] = [i for i, _ in selected(list(sigmas.flip(0)[1:]), keyframes, sigmas)]
    # equal strengths on both sides of a transition
    same = [(999999999.9, 1.0, 1), (mid(1), 1.0, 1), (mid(2), 0.5, 1)]
    report["same_strength_transition_changed"] = [[index, changed] for index, changed in selected(full_calls, same, sigmas)]
    json.dump(report, sys.stdout, indent=1)


main()
