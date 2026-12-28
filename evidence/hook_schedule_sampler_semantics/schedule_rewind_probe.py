"""Where a step curve read statelessly and the same curve read through hook state differ (CPU).

A curve with no minimum uses is read two ways at the sigma of every model call: the shared
evaluator's `control` policy, a pure function of sigma, and its `hooks` policy, which keeps
a cursor. The unmodified HookKeyframeGroup is read beside them. First on a hand-made
sequence whose sigma rises, then on the sigmas real samplers pass to the model.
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
import dinkster_inference.samplers as samplers
import dinkster_inference.strength_schedule as strength_schedule


def stateless(starts, values, calls):
    schedule = strength_schedule.compile_schedule(starts, [strength_schedule.StrengthValue(v) for v in values])
    return [strength_schedule.evaluate_schedule(schedule, float(s), policy="control").value.strength for s in calls]


def with_state(starts, values, calls, max_sigma):
    schedule = strength_schedule.compile_schedule(starts, [strength_schedule.StrengthValue(v) for v in values])
    state, out = None, []
    for s in calls:
        evaluation = strength_schedule.evaluate_schedule(schedule, float(s), policy="hooks", state=state, max_sigma=max_sigma)
        state = evaluation.state
        out.append(evaluation.value.strength)
    return out


def keyframe_group(starts, values, calls, sample_sigmas):
    group = hooks.HookKeyframeGroup()
    for start, value in zip(starts, values):
        keyframe = hooks.HookKeyframe(strength=value, start_percent=0.0, guarantee_steps=0)
        keyframe.start_t = start
        group.keyframes.append(keyframe)
    group._set_first_as_current()
    out = []
    for s in calls:
        group.prepare_current_keyframe(torch.as_tensor(float(s)), {"sample_sigmas": sample_sigmas})
        out.append(group.strength)
    return out


def trace(name, sigmas):
    calls = []

    def model(x, sigma, **kwargs):
        calls.append(float(sigma[0]))
        return torch.zeros_like(x)

    eps = types.SimpleNamespace(model_sampling=model_sampling.ModelSamplingDiscrete())
    patcher = types.SimpleNamespace(get_model_object=lambda name: getattr(eps, name))
    model.inner_model = types.SimpleNamespace(inner_model=eps, model_patcher=patcher)
    torch.manual_seed(0)
    getattr(kd, f"sample_{name}")(model, torch.randn(1, 4, 8, 8) * sigmas[0], sigmas, disable=True)
    return calls


report = {"evaluator": strength_schedule.__file__}
# The sequence of the evaluator owner's probe: the sigma falls past two starts and rises above them again.
starts, values, calls = [10.0, 8.0, 5.0], [2.0, 3.0, 7.0], [10.0, 4.0, 9.0]
report["rising_sequence"] = {"starts": starts, "values": values, "call_sigmas": calls,
                             "stateless": stateless(starts, values, calls),
                             "evaluator_hook_state": with_state(starts, values, calls, 10.0),
                             "HookKeyframeGroup": keyframe_group(starts, values, calls, torch.tensor([10.0, 4.0, 0.0]))}

# Real samplers: a curve point at percent 0 (the first sigma) and one in the middle of every step interval after
# the first, so every later value is entered between two step sigmas.
sigmas = kd.get_sigmas_karras(8, 0.03, 14.6)
starts = [float(sigmas[0])] + [float((sigmas[i] + sigmas[i + 1]) / 2) for i in range(1, len(sigmas) - 2)]
values = [float(i + 1) for i in range(len(starts))]
report["sampler_sigmas"] = [round(float(s), 6) for s in sigmas]
report["curve_starts"] = [round(s, 6) for s in starts]
report["samplers"], report["not_driven"] = {}, {}
for name in samplers.KSAMPLER_NAMES:
    if not hasattr(kd, f"sample_{name}"):
        report["not_driven"][name] = "no k_diffusion function of that name"
        continue
    try:
        calls = trace(name, sigmas)
    except Exception as error:  # samplers the stand-in model cannot drive
        report["not_driven"][name] = f"{type(error).__name__}: {str(error)[:80]}"
        continue
    lowest, rises = float("inf"), 0
    for s in calls:
        rises += s > lowest
        lowest = min(lowest, s)
    pure = stateless(starts, values, calls)
    state = with_state(starts, values, calls, float(sigmas.max()))
    group = keyframe_group(starts, values, calls, sigmas)
    differing = [i for i, (a, b) in enumerate(zip(pure, state)) if a != b]
    report["samplers"][name] = {"model_calls": len(calls), "calls_above_a_sigma_already_passed": int(rises),
                                "calls_where_stateless_and_hook_state_differ": len(differing),
                                "evaluator_hook_state_equals_HookKeyframeGroup": state == group,
                                "first_difference": None if not differing else {
                                    "call": differing[0], "sigma": round(calls[differing[0]], 6),
                                    "previous_sigma": round(calls[differing[0] - 1], 6),
                                    "stateless": pure[differing[0]], "hook_state": state[differing[0]]}}
json.dump(report, sys.stdout, indent=1)
