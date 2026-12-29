"""Scheduled weight hooks when the sampler puts both conditionings in one model call.

CPU only. A small model whose conditionings can be concatenated runs on the dynamic
patcher through the sampler's own conditioning batching, keyframe preparation and hook
application. Each case is compared with plain weight math: at every step and for each
conditioning the LoRA is merged into a copy of the weights at the strength the schedule
gives, and the copy is evaluated at batch size one.

Usage: python hooks_batched_cpu.py <output folder>
"""
import json
import os
import sys
from unittest import mock

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "set CUDA_VISIBLE_DEVICES=-1"
assert os.environ.get("DINKSTER_ACCELERATOR") == "cpu", "set DINKSTER_ACCELERATOR=cpu"

import torch

assert torch.cuda.device_count() == 0, "a CUDA device is visible"

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

import dinkster_inference.conds
import dinkster_inference.model_patcher
import dinkster_inference.model_sampling
import dinkster_inference.ops
from dinkster_inference import hooks, sampler_helpers, samplers
from dinkster_inference.weight_adapter.lora import LoRAAdapter

CPU = torch.device("cpu")
STEPS = 8
CFG = 2.0
CHANNELS, HIDDEN, CONTEXT, TOKENS, WORDS = 12, 20, 10, 5, 4
LAYERS = {"embed": (HIDDEN, CHANNELS), "context": (HIDDEN, CONTEXT), "out": (CHANNELS, HIDDEN)}
STRENGTH_MODEL = 0.8

# (start percent, strength). No keyframe starts on a step boundary and at most one starts
# between two steps, so the strength of a step does not depend on how ties or guaranteed
# steps are resolved.
SCHEDULES = {
    "S1": [(0.0, 1.0), (0.3, 0.35), (0.7, -0.6)],
    "S2": [(0.0, 0.0), (0.45, 0.9), (0.8, 0.25)],
    # The second keyframe starts with the strength the first one had: a transition that changes nothing.
    "S3": [(0.0, 1.0), (0.3, 1.0), (0.7, -0.6)],
}
GUARANTEE_STEPS = {"S1": 1, "S2": 0, "S3": 1}
# Keyframe transitions that change the strength, which are the ones that must rebuild hook weights.
STRENGTH_CHANGES = {"shared-group": 2, "shared-group-equal-strength-transition": 1}


def strength_at(schedule, step):
    """Strength of a step from the schedule table alone: the last keyframe already started."""
    percent = step / STEPS
    started = [strength for start, strength in SCHEDULES[schedule] if start <= percent]
    return started[-1]


for _name, _table in SCHEDULES.items():
    _boundaries = [step / STEPS for step in range(STEPS)]
    assert all(start not in _boundaries[1:] for start, _ in _table)
    for _a, _b in zip(_boundaries, _boundaries[1:] + [1.0]):
        assert sum(1 for start, _ in _table if _a < start <= _b) <= 1


def network_math(linear, x, sigma, context):
    hidden = linear("embed", x.movedim(1, -1)) + linear("context", context).mean(1, keepdim=True)
    hidden = torch.tanh(hidden) * (1.0 + sigma.reshape(-1, 1, 1))
    velocity = linear("out", hidden).movedim(-1, 1)
    return x - velocity * sigma.reshape(-1, 1, 1)


class Model(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        ops = dinkster_inference.ops.manual_cast
        for name, (out_features, in_features) in LAYERS.items():
            setattr(self, name, ops.Linear(in_features, out_features, dtype=dtype))
        self.model_sampling = dinkster_inference.model_sampling.ModelSamplingDiscreteFlow()
        self.current_patcher = None
        self.calls = []

    def memory_required(self, *args, **kwargs):
        return 0

    def extra_conds(self, **kwargs):
        return {"c_crossattn": dinkster_inference.conds.CONDCrossAttn(kwargs["cross_attn"])}

    def apply_model(self, x, timestep, c_crossattn=None, transformer_options={}, **kwargs):
        multipliers = {}
        for module, adapters in applied_adapters(self):
            name = next(n for n in LAYERS if getattr(self, n) is module)
            multipliers[name] = [float(entry[1].multiplier) for entry in adapters]
        self.calls.append({
            "batch": x.shape[0],
            "cond_or_uncond": list(transformer_options["cond_or_uncond"]),
            "sigma": float(timestep[0]),
            "multipliers": multipliers,
        })
        return network_math(lambda name, value: getattr(self, name)(value), x, timestep, c_crossattn)


def tensors(dtype):
    generator = torch.Generator().manual_seed(2374)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator, dtype=torch.float64) * scale).to(dtype)

    state = {}
    for name, (out_features, in_features) in LAYERS.items():
        state[f"{name}.weight"] = randn(out_features, in_features, scale=0.3)
        state[f"{name}.bias"] = randn(out_features, scale=0.3)
    loras = {}
    for lora_name, ranks in (("A", (3, 2, 2)), ("B", (2, 3, 1))):
        loras[lora_name] = {}
        for (name, (out_features, in_features)), rank in zip(LAYERS.items(), ranks):
            loras[lora_name][f"{name}.weight"] = (
                randn(out_features, rank, scale=0.4), randn(rank, in_features, scale=0.4), 1.5)
    return {
        "state": state,
        "loras": loras,
        "x": randn(1, CHANNELS, TOKENS),
        "positive": randn(1, WORDS, CONTEXT),
        "negative": randn(1, WORDS, CONTEXT),
        "sigmas": torch.linspace(1.0, 0.0, STEPS + 1, dtype=torch.float64).to(dtype),
    }


def weight_hook(data, lora_name, schedule):
    hook = hooks.WeightHook(strength_model=STRENGTH_MODEL)
    hook.need_weight_init = False
    hook.weights = {key: LoRAAdapter(set(), (up, down, alpha, None, None, None))
                    for key, (up, down, alpha) in data["loras"][lora_name].items()}
    keyframes = hooks.HookKeyframeGroup()
    for start, strength in SCHEDULES[schedule]:
        keyframes.add(hooks.HookKeyframe(strength, start_percent=start, guarantee_steps=GUARANTEE_STEPS[schedule]))
    hook.hook_keyframe = keyframes
    return hook


def group_of(*members):
    group = hooks.HookGroup()
    for member in members:
        group.add(member)
    return group


def keyframes_of(schedule):
    keyframes = hooks.HookKeyframeGroup()
    for start, strength in SCHEDULES[schedule]:
        keyframes.add(hooks.HookKeyframe(strength, start_percent=start, guarantee_steps=GUARANTEE_STEPS[schedule]))
    return keyframes


# Each case returns the hook groups of the two conditionings and, for the reference,
# the (LoRA, schedule) pairs each conditioning runs with.
def case_shared(data):
    group = group_of(weight_hook(data, "A", "S1"))
    return (group, group), {"positive": [("A", "S1")], "negative": [("A", "S1")]}


def case_equal_strength_transition(data):
    group = group_of(weight_hook(data, "A", "S3"))
    return (group, group), {"positive": [("A", "S3")], "negative": [("A", "S3")]}


def case_shared_two_loras(data):
    group = group_of(weight_hook(data, "A", "S1"), weight_hook(data, "B", "S2"))
    plan = [("A", "S1"), ("B", "S2")]
    return (group, group), {"positive": plan, "negative": plan}


def case_cloned_group(data):
    group = group_of(weight_hook(data, "A", "S1"))
    return (group, group.clone()), {"positive": [("A", "S1")], "negative": [("A", "S1")]}


def case_separate_hooks(data):
    return ((group_of(weight_hook(data, "A", "S1")), group_of(weight_hook(data, "A", "S2"))),
            {"positive": [("A", "S1")], "negative": [("A", "S2")]})


def case_cloned_hook_rescheduled(data):
    # One hook, cloned, with other keyframes set on the clone: both share the registration.
    positive = group_of(weight_hook(data, "A", "S1"))
    negative = positive.clone()
    negative.set_keyframes_on_hooks(keyframes_of("S2"))
    return (positive, negative), {"positive": [("A", "S1")], "negative": [("A", "S2")]}


def case_positive_only(data):
    return (group_of(weight_hook(data, "A", "S1")), None), {"positive": [("A", "S1")], "negative": []}


CASES = {
    "shared-group": (case_shared, True),
    "shared-group-equal-strength-transition": (case_equal_strength_transition, True),
    "shared-group-two-loras": (case_shared_two_loras, True),
    "cloned-group-same-schedule": (case_cloned_group, False),
    "separate-hooks-two-schedules": (case_separate_hooks, False),
    "cloned-hook-two-schedules": (case_cloned_hook_rescheduled, False),
    "positive-only": (case_positive_only, False),
}


def reference(data, plan):
    x = data["x"]
    sigmas = data["sigmas"]
    steps = []
    for step in range(STEPS):
        outputs = {}
        for name in ("positive", "negative"):
            weights = {key: value.clone() for key, value in data["state"].items()}
            for lora_name, schedule in plan[name]:
                strength = STRENGTH_MODEL * strength_at(schedule, step)
                for key, (up, down, alpha) in data["loras"][lora_name].items():
                    weights[key] += (strength * alpha / down.shape[0]) * (up @ down)

            def linear(layer, value):
                return torch.nn.functional.linear(value, weights[f"{layer}.weight"], weights[f"{layer}.bias"])

            outputs[name] = network_math(linear, x, sigmas[step:step + 1], data[name])
        denoised = outputs["negative"] + (outputs["positive"] - outputs["negative"]) * CFG
        steps.append(denoised)
        x = denoised + (x - denoised) * (sigmas[step + 1] / sigmas[step])
    return steps, x


def frozen_schedule(self, t, hook_group, model_options):
    """Mutation: keyframes never advance."""


def applied_adapters(model):
    """The (module, adapters) pairs the adapter dispatch would run now.

    Older heads keep them as a list on the model's HookAdapters; newer ones keep a selection
    per module that the dispatch looks up. An adapter is the second item of its entry on both.
    """
    state = model.dynamic_hook_adapters
    if hasattr(state, "applied"):
        return [(applied.module, applied.adapters) for applied in state.applied]
    selected = [state.selected(getattr(model, name)) for name in LAYERS]
    return [(one.module, one.adapters) for one in selected if one is not None]


def leaking_patch_hooks(original):
    def patch_hooks(self, hooks):
        """Mutation: adapters already running stay when another group is applied."""
        if hooks is not None and applied_adapters(self.model):
            self.current_hooks = hooks
            return
        original(self, hooks)
    return patch_hooks


def candidate(data, dtype, groups, mutation=None):
    dynamic = dinkster_inference.model_patcher.ModelPatcherDynamic
    # The allocator package is comfy_aimdo on older heads and dinkster_aimdo on newer ones.
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    patches = [mock.patch.object(aimdo.host_buffer, "HostBuffer", mock.MagicMock())]
    if mutation == "frozen-schedule":
        patches.append(mock.patch.object(dynamic, "prepare_hook_patches_current_keyframe", frozen_schedule))
    elif mutation == "leak-between-groups":
        patches.append(mock.patch.object(dynamic, "patch_hooks", leaking_patch_hooks(dynamic.patch_hooks)))
    changes_reported = []
    prepare = hooks.HookKeyframeGroup.prepare_current_keyframe

    def counted_prepare(self, curr_t, transformer_options):
        changed = prepare(self, curr_t, transformer_options)
        if changed:
            changes_reported.append(float(curr_t))
        return changed

    if mutation != "frozen-schedule":
        patches.append(mock.patch.object(hooks.HookKeyframeGroup, "prepare_current_keyframe", counted_prepare))
    for patch in patches:
        patch.start()
    try:
        model = Model(dtype)
        model.load_state_dict(data["state"], strict=False)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        # CPU construction reroutes to ModelPatcher, so build the dynamic patcher directly.
        patcher = object.__new__(dynamic)
        dinkster_inference.model_patcher.ModelPatcher.__init__(patcher, model, CPU, CPU)
        dynamic.__init__(patcher, model, CPU, CPU)

        def conditioning(name, group):
            return [[data[name], {} if group is None else {"hooks": group}]]

        guider = samplers.CFGGuider(patcher)
        guider.set_conds(conditioning("positive", groups[0]), conditioning("negative", groups[1]))
        assert guider.model_patcher is patcher, "the guider left the dynamic patcher"
        conds = {key: [cond.copy() for cond in value] for key, value in guider.original_conds.items()}
        samplers.preprocess_conds_hooks(conds)
        model_options = dinkster_inference.model_patcher.create_model_options_clone(guider.model_options)
        sampler_helpers.prepare_model_patcher(patcher, conds, model_options)
        samplers.filter_registered_hooks_on_conds(conds, model_options)
        hook_groups = samplers.get_total_hook_groups_in_conds(conds)
        patcher.pre_run()
        x = data["x"]
        sigmas = data["sigmas"]
        conds = samplers.process_conds(model, x, conds, CPU)
        model_options["transformer_options"]["sample_sigmas"] = sigmas
        steps = []
        try:
            for step in range(STEPS):
                denoised = samplers.sampling_function(
                    model, x, sigmas[step:step + 1], conds["negative"], conds["positive"], CFG, model_options)
                steps.append(denoised)
                x = denoised + (x - denoised) * (sigmas[step + 1] / sigmas[step])
        finally:
            patcher.cleanup()
            patcher.restore_hook_patches()
        after = model.state_dict()
        restored = (
            all(torch.equal(after[key], value) for key, value in before.items())
            and all("forward" not in getattr(model, name).__dict__ for name in LAYERS)
            and not model.dynamic_hook_adapters.device_weights
            and not applied_adapters(model)
            and patcher.current_hooks is None
        )
        return {"steps": steps, "final": x, "calls": model.calls, "restored": restored, "hook_groups": hook_groups,
                "changes_reported": changes_reported}
    finally:
        for patch in reversed(patches):
            patch.stop()


def expected_calls(plan, batched):
    """What each model call should look like, from the case description alone."""
    calls = []
    for step in range(STEPS):
        def multipliers(name):
            values = [STRENGTH_MODEL * strength_at(schedule, step) for _, schedule in plan[name]]
            return [value for value in values if value != 0.0]
        if batched:
            calls.append({"batch": 2, "conds": [0, 1], "multipliers": multipliers("positive")})
        else:
            calls.append({"batch": 1, "conds": [0], "multipliers": multipliers("positive")})
            calls.append({"batch": 1, "conds": [1], "multipliers": multipliers("negative")})
    return calls


def calls_match(actual, expected):
    """Calls of one step may come in either order; everything else must agree."""
    if len(actual) != len(expected):
        return False
    per_step = len(expected) // STEPS
    for step in range(STEPS):
        got = sorted(actual[step * per_step:(step + 1) * per_step], key=lambda call: call["cond_or_uncond"])
        want = sorted(expected[step * per_step:(step + 1) * per_step], key=lambda call: call["conds"])
        for g, w in zip(got, want):
            if g["batch"] != w["batch"] or sorted(g["cond_or_uncond"]) != w["conds"]:
                return False
            for name in LAYERS:
                values = g["multipliers"].get(name, [])
                if len(values) != len(w["multipliers"]):
                    return False
                if any(abs(a - b) > 1e-12 for a, b in zip(values, w["multipliers"])):
                    return False
    return True


def differences(run, steps, final):
    """Largest absolute difference of each step's prediction, then of the final latent."""
    return [float((a - b).abs().max()) for a, b in zip(run["steps"] + [run["final"]], steps + [final])]


def difference(run, steps, final):
    return max(differences(run, steps, final))


def main(folder):
    os.makedirs(folder, exist_ok=True)
    results = {"torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "steps": STEPS, "cfg": CFG,
               "schedules": SCHEDULES, "strength_model": STRENGTH_MODEL, "dtypes": {}}
    lines = []
    failed = False
    for dtype, tolerance in ((torch.float32, 1e-4), (torch.float64, 1e-11)):
        data = tensors(dtype)
        rows = {}
        runs = {}
        unhooked_steps, unhooked_final = reference(data, {"positive": [], "negative": []})
        for name, (build, batched) in CASES.items():
            groups, plan = build(data)
            ref_steps, ref_final = reference(data, plan)
            run = candidate(data, dtype, groups)
            runs[name] = run
            row = {
                "batched_expected": batched,
                "hook_groups": run["hook_groups"],
                "model_calls": len(run["calls"]),
                "batch_sizes": sorted({call["batch"] for call in run["calls"]}),
                "calls_as_expected": calls_match(run["calls"], expected_calls(plan, batched)),
                "max_abs_difference": difference(run, ref_steps, ref_final),
                "difference_per_step_then_final": differences(run, ref_steps, ref_final),
                "reference_scale": max(float(step.abs().max()) for step in ref_steps),
                "lora_effect": max(float((a - b).abs().max()) for a, b in zip(ref_steps + [ref_final], unhooked_steps + [unhooked_final])),
                "restored": run["restored"],
                "keyframe_changes_reported_at_sigma": run["changes_reported"],
                "mutations": {},
            }
            row["pass"] = row["calls_as_expected"] and row["max_abs_difference"] <= tolerance and row["restored"]
            if name in STRENGTH_CHANGES:
                row["keyframe_changes_expected"] = STRENGTH_CHANGES[name]
                row["pass"] = row["pass"] and len(run["changes_reported"]) == STRENGTH_CHANGES[name]
            for mutation in ("frozen-schedule", "leak-between-groups"):
                groups_m, _ = build(data)
                mutated = candidate(data, dtype, groups_m, mutation)
                row["mutations"][mutation] = {
                    "max_abs_difference": difference(mutated, ref_steps, ref_final),
                    "calls_as_expected": calls_match(mutated["calls"], expected_calls(plan, batched)),
                }
                row["mutations"][mutation]["detected"] = (
                    row["mutations"][mutation]["max_abs_difference"] > tolerance
                    or not row["mutations"][mutation]["calls_as_expected"])
            rows[name] = row
            failed = failed or not row["pass"]
        # A reference that gives the LoRA to the positive conditioning only must not match the batched call.
        only_steps, only_final = reference(data, {"positive": [("A", "S1")], "negative": []})
        positive_only_reference = difference(runs["shared-group"], only_steps, only_final)
        batched_against_separate = difference(
            runs["shared-group"], runs["cloned-group-same-schedule"]["steps"], runs["cloned-group-same-schedule"]["final"])
        # Every case has a schedule that changes; only cases with two differing groups can leak.
        expect_detected = {
            "frozen-schedule": set(CASES),
            "leak-between-groups": {"separate-hooks-two-schedules", "cloned-hook-two-schedules"},
        }
        two_steps, two_final = reference(data, {"positive": [("A", "S1")], "negative": [("A", "S2")]})
        controls = {
            # How much the second schedule on the negative conditioning moves the final latent.
            "negative_schedule_effect_on_final": float((two_final - only_final).abs().max()),
            "positive_only_reference_against_batched": positive_only_reference,
            "positive_only_reference_rejected": positive_only_reference > tolerance,
            "batched_against_separate_calls": batched_against_separate,
            "mutations_detected_where_expected": all(
                rows[name]["mutations"][mutation]["detected"] == (name in expect_detected[mutation])
                for mutation in expect_detected for name in CASES),
        }
        failed = failed or not controls["positive_only_reference_rejected"] or not controls["mutations_detected_where_expected"]
        failed = failed or batched_against_separate > tolerance
        results["dtypes"][str(dtype)] = {"tolerance": tolerance, "cases": rows, "controls": controls}
        lines.append(f"{dtype} tolerance {tolerance:g}")
        for name, row in rows.items():
            lines.append(
                f"  {name}: {'PASS' if row['pass'] else 'FAIL'} calls {row['model_calls']} batch {row['batch_sizes']}"
                f" groups {row['hook_groups']} structure {row['calls_as_expected']} diff {row['max_abs_difference']:.3e}"
                f" lora effect {row['lora_effect']:.3e} restored {row['restored']}"
                + "".join(f" | {m}: {'detected' if v['detected'] else 'not detected'} {v['max_abs_difference']:.3e}"
                          for m, v in row["mutations"].items()))
        for name, expected in STRENGTH_CHANGES.items():
            lines.append(f"  {name}: keyframe changes reported {len(rows[name]['keyframe_changes_reported_at_sigma'])} expected {expected}")
        lines.append(f"  positive-only reference against batched call: {positive_only_reference:.3e}"
                     f" rejected {controls['positive_only_reference_rejected']}")
        lines.append(f"  batched call against separate calls, same schedule: {batched_against_separate:.3e}")
        lines.append(f"  second schedule on the negative moves the final latent by: {controls['negative_schedule_effect_on_final']:.3e}")
        lines.append(f"  mutations detected exactly where expected: {controls['mutations_detected_where_expected']}")
    results["pass"] = not failed
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    with torch.no_grad():
        sys.exit(main(sys.argv[1]))
