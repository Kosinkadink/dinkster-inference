"""The shared strength evaluator's hooks policy against HookKeyframeGroup on real sampler sigma sequences (CPU).

Both are given the sigma of every model call a sampler makes. HookKeyframeGroup is called the
way the patcher calls it; the evaluator the way its docstring asks: schedule compiled in the
call sigma's dtype, host sigma, the job's largest sigma, state carried by the caller. Prints JSON.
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
from dinkster_inference.strength_schedule import StrengthValue, compile_schedule, evaluate_schedule


def trace(name, sigmas, **kwargs):
    calls = []

    def model(x, sigma, **extra):
        calls.append(sigma[0].clone())
        return torch.zeros_like(x)

    eps = types.SimpleNamespace(model_sampling=model_sampling.ModelSamplingDiscrete())
    model.inner_model = types.SimpleNamespace(inner_model=eps, model_patcher=None)
    torch.manual_seed(0)
    getattr(kd, f"sample_{name}")(model, torch.randn(1, 4, 8, 8) * sigmas[0], sigmas, disable=True, **kwargs)
    return calls


def by_keyframe_group(calls, keyframes, sample_sigmas):
    group = hooks.HookKeyframeGroup()
    for start_t, strength, guarantee in keyframes:
        keyframe = hooks.HookKeyframe(strength=strength, start_percent=0.0, guarantee_steps=guarantee)
        keyframe.start_t = start_t
        group.keyframes.append(keyframe)
    group._set_first_as_current()
    out = []
    for sigma in calls:
        changed = bool(group.prepare_current_keyframe(sigma, {"sample_sigmas": sample_sigmas}))
        out.append((group.keyframes.index(group._current_keyframe), group.strength, changed))
    return out


def by_evaluator(calls, keyframes, sample_sigmas):
    schedule = compile_schedule([k[0] for k in keyframes], [StrengthValue(k[1]) for k in keyframes],
                                guarantees=[k[2] for k in keyframes], dtype=calls[0].dtype)
    # --mutate drops the suppression of guarantees before the job start, to show the comparison can fail
    max_sigma = float("inf") if "--mutate" in sys.argv else float(sample_sigmas.max())
    state, out = None, []
    for sigma in calls:
        result = evaluate_schedule(schedule, float(sigma), policy="hooks", state=state, max_sigma=max_sigma)
        state = result.state
        out.append((state.index, result.value.strength, bool(result.changed)))
    return out


def main():
    sigmas = kd.get_sigmas_karras(6, 0.03, 14.6)
    mid = lambda i: float((sigmas[i] + sigmas[i + 1]) / 2)
    first = 999999999.9
    schedules = {
        "three_keyframes_guarantee_2": [(first, 1.0, 1), (mid(1), 0.5, 2), (mid(2), 0.25, 1)],
        "two_starts_in_one_step": [(first, 1.0, 1), (mid(1) + 0.01, 0.5, 1), (mid(1), 0.25, 1)],
        "no_guarantees": [(first, 1.0, 0), (mid(0), 0.7, 0), (mid(0) - 0.01, 0.5, 0), (mid(3), 0.2, 0)],
        "start_at_job_start": [(float(sigmas[0]), 1.0, 1), (float(sigmas[0]), 0.5, 1), (mid(2), 0.25, 3)],
        "start_on_a_step_sigma": [(first, 1.0, 1), (float(sigmas[2]), 0.5, 1), (float(sigmas[4]), 0.25, 2)],
        # in float64 just above a float32 step sigma: equal to it once compared in float32
        "start_a_hair_above_a_step_sigma": [(first, 1.0, 1), (float(sigmas[2]) + 1e-9, 0.5, 2), (mid(3), 0.25, 1)],
        "equal_strengths": [(first, 1.0, 1), (mid(1), 1.0, 1), (mid(2), 0.5, 1), (mid(3), 0.5, 2)],
        "long_guarantees": [(first, 1.0, 4), (mid(0), 0.5, 5), (mid(1), 0.25, 1)],
    }
    a, b = sigmas[2], sigmas[3]
    sequences = {
        "euler": (trace("euler", sigmas), sigmas),
        "euler_churn": (trace("euler", sigmas, s_churn=3.0), sigmas),
        "heun": (trace("heun", sigmas), sigmas),
        "dpm_2": (trace("dpm_2", sigmas), sigmas),
        "dpmpp_2m": (trace("dpmpp_2m", sigmas), sigmas),
        "dpmpp_2s_ancestral": (trace("dpmpp_2s_ancestral", sigmas), sigmas),
        "euler_resumed_at_step_2": (trace("euler", sigmas[2:]), sigmas[2:]),
        "heun_resumed_at_step_3": (trace("heun", sigmas[3:]), sigmas[3:]),
        "rising": (list(sigmas.flip(0)[1:]), sigmas),
        "back_and_forth": ([a, b, a, b, a, a, b], sigmas),
    }
    report = {"cases": 0, "model_calls": 0, "selection_mismatches": [], "changed_mismatches": []}
    for sequence_name, (calls, sample_sigmas) in sequences.items():
        for schedule_name, keyframes in schedules.items():
            reference = by_keyframe_group(calls, keyframes, sample_sigmas)
            candidate = by_evaluator(calls, keyframes, sample_sigmas)
            report["cases"] += 1
            report["model_calls"] += len(calls)
            for i, (expected, actual) in enumerate(zip(reference, candidate)):
                if expected[:2] != actual[:2]:
                    report["selection_mismatches"].append([sequence_name, schedule_name, i, float(calls[i]), expected[:2], actual[:2]])
                elif expected[2] != actual[2]:
                    before = reference[i - 1][1] if i else keyframes[0][1]
                    report["changed_mismatches"].append([sequence_name, schedule_name, i, {"keyframe_group": expected[2], "evaluator": actual[2], "strength_before": before, "strength_now": expected[1]}])
    report["changed_mismatches_with_a_strength_change"] = sum(1 for m in report["changed_mismatches"] if m[3]["strength_before"] != m[3]["strength_now"])
    json.dump(report, sys.stdout, indent=1)


main()
