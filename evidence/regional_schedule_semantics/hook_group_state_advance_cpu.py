"""HookKeyframeGroup of the checkout on PYTHONPATH against the unmodified keyframe loop, on real sampler sigma sequences (CPU).

The reference is the HookKeyframeGroup of another hooks.py, given by path: the loop ComfyUI
has, which keeps its own cursor and counts the uses of the current keyframe. Both groups get
the sigma of every model call a sampler makes, the way the patcher calls them.

Three things are checked at every call:
- the selected keyframe and its strength are the reference's, so the cursor and the count of
  held uses advance as the unmodified loop's do, also across a transition between equal strengths;
- the candidate reports a change exactly when the strength differs from the previous call's;
- where the two disagree on a change, the strength did not change.

--mutate rolls the candidate's schedule state back after every call that reported no change,
to show the first check fails when state advances only with a reported change. Prints JSON.

Usage: hook_group_state_advance_cpu.py <reference hooks.py> [--mutate]
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "set CUDA_VISIBLE_DEVICES=-1"

import torch

assert torch.cuda.device_count() == 0, "hide the GPU for this check"

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

import dinkster_inference.hooks as hooks
import dinkster_inference.k_diffusion.sampling as kd
import dinkster_inference.model_sampling as model_sampling

MUTATE = "--mutate" in sys.argv
spec = importlib.util.spec_from_file_location("reference_hooks", sys.argv[1])
reference_hooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference_hooks)
assert not hasattr(reference_hooks.HookKeyframeGroup(), "_schedule_state"), "the reference must be the unmodified loop"
assert hasattr(hooks.HookKeyframeGroup(), "_schedule_state"), "the candidate must evaluate through the shared schedule"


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


def run(module, calls, keyframes, sample_sigmas, mutate=False):
    group = module.HookKeyframeGroup()
    for start_t, strength, guarantee in keyframes:
        keyframe = module.HookKeyframe(strength=strength, start_percent=0.0, guarantee_steps=guarantee)
        keyframe.start_t = start_t
        group.keyframes.append(keyframe)
    group._set_first_as_current()
    out = []
    for sigma in calls:
        before = (copy.deepcopy(group._schedule_state), group._current_keyframe) if mutate else None
        changed = bool(group.prepare_current_keyframe(sigma, {"sample_sigmas": sample_sigmas}))
        if mutate and not changed:
            group._schedule_state, group._current_keyframe = before
        out.append((group.keyframes.index(group._current_keyframe), group.strength, changed))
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
        "start_a_hair_above_a_step_sigma": [(first, 1.0, 1), (float(sigmas[2]) + 1e-9, 0.5, 2), (mid(3), 0.25, 1)],
        "equal_strengths": [(first, 1.0, 1), (mid(1), 1.0, 1), (mid(2), 0.5, 1), (mid(3), 0.5, 2)],
        "long_guarantees": [(first, 1.0, 4), (mid(0), 0.5, 5), (mid(1), 0.25, 1)],
        # The equal-strength keyframe has to be held for three uses before the real change may start.
        "equal_strength_hold_postpones_a_change": [(first, 1.0, 1), (mid(0), 1.0, 3), (mid(0) - 0.01, 0.5, 1)],
        "equal_strengths_only": [(first, 0.7, 1), (mid(1), 0.7, 2), (mid(3), 0.7, 1)],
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
    head = subprocess.run(["git", "-C", str(Path(hooks.__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {"candidate_head": head, "mutated": MUTATE, "cases": 0, "model_calls": 0, "selection_mismatches": [],
              "changes_reported_without_a_strength_change": [], "strength_changes_not_reported": [],
              "keyframe_advanced_without_a_reported_change": 0, "changes_reported_by_candidate": 0, "changes_reported_by_reference": 0,
              "disagreements_on_changed": 0, "disagreements_on_changed_with_a_strength_change": 0, "per_schedule": {}}
    for schedule_name, keyframes in schedules.items():
        row = report["per_schedule"].setdefault(schedule_name, {"calls": 0, "keyframe_advances": 0, "advanced_without_a_reported_change": 0,
                                                              "changes_reported_by_candidate": 0, "changes_reported_by_reference": 0})
        for sequence_name, (calls, sample_sigmas) in sequences.items():
            reference = run(reference_hooks, calls, keyframes, sample_sigmas)
            candidate = run(hooks, calls, keyframes, sample_sigmas, mutate=MUTATE)
            report["cases"] += 1
            report["model_calls"] += len(calls)
            row["calls"] += len(calls)
            for i, (expected, actual) in enumerate(zip(reference, candidate)):
                where = [sequence_name, schedule_name, i, float(calls[i])]
                index_before, strength_before = (candidate[i - 1][:2] if i else (0, keyframes[0][1]))
                if expected[:2] != actual[:2]:
                    report["selection_mismatches"].append(where + [list(expected[:2]), list(actual[:2])])
                scalar_changed = actual[1] != strength_before
                if actual[2] and not scalar_changed:
                    report["changes_reported_without_a_strength_change"].append(where)
                if scalar_changed and not actual[2]:
                    report["strength_changes_not_reported"].append(where)
                advanced = actual[0] != index_before
                row["keyframe_advances"] += advanced
                if advanced and not actual[2]:
                    report["keyframe_advanced_without_a_reported_change"] += 1
                    row["advanced_without_a_reported_change"] += 1
                report["changes_reported_by_candidate"] += actual[2]
                report["changes_reported_by_reference"] += expected[2]
                row["changes_reported_by_candidate"] += actual[2]
                row["changes_reported_by_reference"] += expected[2]
                if expected[2] != actual[2]:
                    report["disagreements_on_changed"] += 1
                    reference_before = reference[i - 1][1] if i else keyframes[0][1]
                    report["disagreements_on_changed_with_a_strength_change"] += expected[1] != reference_before
    report["ok"] = bool(not report["selection_mismatches"] and not report["changes_reported_without_a_strength_change"]
                        and not report["strength_changes_not_reported"] and report["keyframe_advanced_without_a_reported_change"] > 0
                        and report["disagreements_on_changed_with_a_strength_change"] == 0)
    for key in ("selection_mismatches", "changes_reported_without_a_strength_change", "strength_changes_not_reported"):
        report[key + "_count"] = len(report[key])
        report[key] = report[key][:12]
    json.dump(report, sys.stdout, indent=1)
    return 0 if report["ok"] else 1


sys.exit(main())
