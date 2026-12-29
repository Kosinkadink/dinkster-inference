"""Strength curves with a delayed first point or no points, through the two callers of a curve, on CPU.

A curve of (percent, multiplier) points reaches a LoRA hook two ways:
- a model row: the hook group a caller such as Apply LoRA attaches to the model as `model_hooks`,
  with `StrengthCurve(points)` on the hook. CFGGuider puts that stack in front of each
  conditioning's own hooks;
- a region: `regional_conditioning.regions_over_base` with the region's own hook group, whose
  keyframes come from `regional_conditioning.curve_keyframes(points)`.

Every case samples a small video latent with CFGGuider.sample and the euler sampler, on the
patcher a CPU caller is given (hooks patch weights) and on the dynamic patcher built directly
(hooks run as bypass adapters, whose multipliers are read at every model call).

What a model call should get is worked out here from the points alone: the first point's
multiplier from percent 0, each point from its percent on, the last through the end, and 1
when there are no points. Reference: plain float64 weight math with every LoRA merged at its
signed strength times that multiplier at every step, model rows on every prediction and a
region's own LoRAs on the region's prediction, blended with the region weights.

Usage: python curve_endpoint_holds_cpu.py <output folder> [--mutations]
"""
import json
import os
import sys
from unittest import mock

import regional_ordinary_cpu as fixture
import torch

import dinkster_inference.model_patcher
from dinkster_inference import hooks, regional_conditioning, samplers
from dinkster_inference.strength_curve import StrengthCurve

STEPS, CFG, TOLERANCE = fixture.STEPS, fixture.CFG, fixture.TOLERANCE
Region, left, right = fixture.Region, fixture.left, fixture.right

# No point starts on a step boundary of the 8 steps.
DELAYED_ZERO = [(0.3, 0.0), (0.55, 1.0)]
DELAYED_NONUNIT = [(0.3, 0.5), (0.8, 2.0)]
EMPTY = []
# The same curves with the hold written out, and no schedule at all.
SAME_AS = {"delayed zero first point": [(0.0, 0.0), (0.55, 1.0)], "delayed non-unit first point": [(0.0, 0.5), (0.8, 2.0)], "empty curve": None}
CURVES = {"delayed zero first point": DELAYED_ZERO, "delayed non-unit first point": DELAYED_NONUNIT, "empty curve": EMPTY}


def held(points, step, before_first=None):
    """The multiplier at a step. `before_first` replaces the hold of the first point, for the reading that is not wanted."""
    if not points:
        return 1.0
    ordered = sorted(points)
    percent = step / STEPS
    value = ordered[0][1] if before_first is None else before_first
    for start, multiplier in ordered:
        if start <= percent:
            value = multiplier
    return value


# name -> (model rows as (LoRA, signed strength, points or None), regions)
CASES = {}
for label, points in CURVES.items():
    CASES[f"region: {label}"] = ([], [Region([("A", 0.8, points)], mask=left())])
    CASES[f"model row: {label}"] = ([("A", 0.8, points)], [])
CASES.update({
    "model row delayed non-unit with a region delayed zero": (
        [("B", -0.5, DELAYED_NONUNIT)], [Region([("A", 0.8, DELAYED_ZERO)], mask=left())]),
    "model row delayed zero with a region delayed non-unit": (
        [("B", -0.5, DELAYED_ZERO)], [Region([("A", 0.8, DELAYED_NONUNIT)], mask=left())]),
    "model row empty with a region delayed zero": (
        [("B", -0.5, EMPTY)], [Region([("A", 0.8, DELAYED_ZERO)], mask=left())]),
    "model row delayed zero with a region empty": (
        [("B", -0.5, DELAYED_ZERO)], [Region([("A", 0.8, EMPTY)], mask=left())]),
    "model row delayed zero with two regions of the same LoRA, delayed zero and delayed non-unit": (
        [("B", -0.5, DELAYED_ZERO)], [Region([("A", 0.8, DELAYED_ZERO)], mask=left()), Region([("A", 0.6, DELAYED_NONUNIT)], mask=right(0.5))]),
})
# a case and the case that must give the same bits: the hold written out, or no schedule
IDENTICAL = {}
for label, points in SAME_AS.items():
    IDENTICAL[f"region: {label}"] = ([], [Region([("A", 0.8, points)], mask=left())])
    IDENTICAL[f"model row: {label}"] = ([("A", 0.8, points)], [])


def model_hook(data, lora_name, strength, points):
    hook = fixture.weight_hook(data, lora_name, strength)
    if points is not None:
        # an empty schedule is a curve of one point, as a caller that always builds a curve gives it
        hook.hook_keyframe = StrengthCurve(points or [(0.0, 1.0)])
    return hook


def reference(data, model_rows, regions, before_first=None):
    weights0 = {key: value.double() for key, value in data["state"].items()}
    sigmas = data["sigmas"].double()
    x = data["noise"].double()

    def predict(context, strengths, sigma):
        weights = {key: value.clone() for key, value in weights0.items()}
        for lora_name, strength in strengths:
            for key, (up, down, alpha) in data["loras"][lora_name].items():
                weights[key] += (strength * alpha / down.shape[0]) * (up.double() @ down.double())
        return fixture.network_math(lambda layer, value: torch.nn.functional.linear(value, weights[f"{layer}.weight"], weights[f"{layer}.bias"]),
                                    x, sigma, data[context].double())

    def strengths(rows, step):
        return [(name, strength * (1.0 if points is None else held(points, step, before_first))) for name, strength, points in rows]

    for step in range(STEPS):
        sigma = sigmas[step:step + 1]
        shared = strengths(model_rows, step)
        region_weights = [region.weight() for region in regions]
        base = torch.relu(1.0 - sum(region_weights)) if regions else torch.ones(fixture.FRAMES, fixture.HEIGHT, fixture.WIDTH, dtype=torch.float64)
        blended = base * predict("positive", shared, sigma)
        for region, weight in zip(regions, region_weights):
            blended = blended + weight * predict(region.prompt or "positive", shared + strengths(region.loras, step), sigma)
        cond = blended / (base + sum(region_weights))
        uncond = predict("negative", shared, sigma)
        denoised = uncond + (cond - uncond) * CFG
        x = x + (x - denoised) / sigma * (sigmas[step + 1] - sigma)
    return x


def expected_adapters(model_rows, regions):
    """Per step, the adapter multiplier lists the model calls run: model rows first, then a region's own, zero strengths left out."""
    out = []
    for step in range(STEPS):
        def strengths(rows):
            return [strength * (1.0 if points is None else held(points, step)) for _, strength, points in rows]
        shared = strengths(model_rows)
        lists = [shared] + [shared + strengths(region.loras) for region in regions]
        out.append(sorted({tuple(value for value in one if value != 0.0) for one in lists}))
    return out


def run(data, model_rows, regions, dynamic):
    patcher = fixture.make_patcher(data, dynamic)
    model = patcher.model
    before = {key: value.clone() for key, value in model.state_dict().items()}
    if model_rows:
        patcher.set_attachments("model_hooks", fixture.group_of(*(model_hook(data, *row) for row in model_rows)))
    base = [[data["positive"], {}]]
    positive = regional_conditioning.regions_over_base(base, [region.declared(data, {}) for region in regions]) if regions else base
    guider = samplers.CFGGuider(patcher)
    guider.set_conds(positive, [[data["negative"], {}]])
    guider.set_cfg(CFG)
    model.calls = []
    output = guider.sample(data["noise"].clone(), torch.zeros_like(data["noise"]), samplers.ksampler("euler"), data["sigmas"], disable_pbar=True, seed=7)
    after = model.state_dict()
    restored = all(torch.equal(after[key], value) for key, value in before.items())
    if dynamic:
        restored = restored and all(model.dynamic_hook_adapters.selected(getattr(model, name)) is None for name in fixture.LAYERS)
    return {"output": output, "calls": model.calls, "restored": bool(restored), "dynamic_kept": guider.model_patcher is patcher}


def check(data, name, dynamic, rows):
    model_rows, regions = CASES[name]
    target = reference(data, model_rows, regions)
    one_before = reference(data, model_rows, regions, before_first=1.0)
    result = run(data, model_rows, regions, dynamic)
    steps = fixture.per_step(result["calls"])
    row = {
        "case": name,
        "model_row_multipliers_per_step": [[held(points, step) for step in range(STEPS)] for _, _, points in model_rows],
        "region_multipliers_per_step": [[held(points, step) for step in range(STEPS)] for region in regions for _, _, points in region.loras],
        "max_abs_difference_from_reference": float((result["output"].double() - target).abs().max()),
        "reference_with_1_before_the_first_point_differs_by": float((target - one_before).abs().max()),
        "steps_with_model_calls": len(steps),
        "restored": result["restored"],
    }
    ok = row["max_abs_difference_from_reference"] <= TOLERANCE and len(steps) == STEPS and result["restored"]
    if dynamic:
        seen = [sorted({tuple(call["adapters"].get("embed", [])) for call in calls}) for calls in steps]
        wanted = expected_adapters(model_rows, regions)
        row["adapter_multipliers_as_expected_at_every_step"] = len(seen) == len(wanted) and all(
            len(a) == len(b) and all(len(x) == len(y) and all(abs(p - q) <= 1e-12 for p, q in zip(x, y)) for x, y in zip(a, b)) for a, b in zip(seen, wanted))
        row["adapter_multipliers_first_step"] = [list(one) for one in seen[0]]
        row["adapter_multipliers_last_step"] = [list(one) for one in seen[-1]]
        row["same_adapters_on_every_layer"] = all(call["adapters"].get(layer, []) == call["adapters"].get("embed", [])
                                                  for calls in steps for call in calls for layer in fixture.LAYERS)
        row["dynamic_patcher_kept"] = result["dynamic_kept"]
        ok = ok and row["adapter_multipliers_as_expected_at_every_step"] and row["same_adapters_on_every_layer"] and result["dynamic_kept"]
    if name in IDENTICAL:
        other = run(data, *IDENTICAL[name], dynamic)
        row["bit_identical_to_the_hold_written_out_or_to_no_schedule"] = bool(torch.equal(result["output"], other["output"]))
        ok = ok and row["bit_identical_to_the_hold_written_out_or_to_no_schedule"]
    row["pass"] = bool(ok)
    rows.append(row)


def guarded(data, dynamic):
    rows = []
    try:
        for name in CASES:
            check(data, name, dynamic, rows)
    except Exception as error:
        rows.append({"case": f"raised after {len(rows)} checks", "error": f"{type(error).__name__}: {str(error)[:200]}", "pass": False})
    return rows


def one_before_first(points):
    """Mutation: curve_keyframes with multiplier 1 before a delayed first point."""
    points = sorted((float(percent), float(multiplier)) for percent, multiplier in points)
    if not points or points[0][0] > 0.0:
        points.insert(0, (0.0, 1.0))
    keyframes = hooks.HookKeyframeGroup()
    for percent, multiplier in points:
        keyframes.add(hooks.HookKeyframe(strength=multiplier, start_percent=percent, guarantee_steps=0))
    return keyframes


def not_extended(points):
    """Mutation: a StrengthCurve whose first point is not held from percent 0."""
    curve = ORIGINAL_CURVE(points)
    for keyframe, (percent, _) in zip(curve.keyframes, sorted(points, key=lambda point: point[0])):
        keyframe.start_percent = percent
    return curve


def not_attached(self, key, attachment):
    """Mutation: the model row stack never reaches the model."""
    if key != "model_hooks":
        ORIGINAL_SET_ATTACHMENTS(self, key, attachment)


ORIGINAL_CURVE = StrengthCurve
ORIGINAL_SET_ATTACHMENTS = dinkster_inference.model_patcher.ModelPatcher.set_attachments
MUTATIONS = {
    "curve_keyframes gives 1 before a delayed first point": (regional_conditioning, "curve_keyframes", one_before_first),
    "the curve's first point is not held from percent 0": (sys.modules[__name__], "StrengthCurve", not_extended),
    "the model row stack is not attached": (dinkster_inference.model_patcher.ModelPatcher, "set_attachments", not_attached),
}


def main(folder, mutations):
    os.makedirs(folder, exist_ok=True)
    data = fixture.tensors()
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    checkout = os.path.dirname(os.path.dirname(os.path.abspath(samplers.__file__)))
    head = fixture.subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    results = {"head": head, "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "steps": STEPS, "cfg": CFG, "tolerance": TOLERANCE,
               "curves": CURVES, "supports_model_hooks": bool(getattr(samplers.CFGGuider, "supports_model_hooks", False)), "patchers": {}}
    lines = [f"dinkster-inference {head}, torch {torch.__version__}, CUDA devices visible {torch.cuda.device_count()}, "
             f"CFGGuider.supports_model_hooks {results['supports_model_hooks']}"]
    failed = False
    with mock.patch.object(aimdo.host_buffer, "HostBuffer", mock.MagicMock()):
        for label, dynamic in (("ordinary patcher (hooks patch weights)", False), ("dynamic patcher (hooks run as bypass adapters)", True)):
            rows = guarded(data, dynamic)
            results["patchers"][label] = rows
            lines.append(f"== {label}")
            for row in rows:
                failed = failed or not row["pass"]
                detail = "; ".join(f"{key}={value}" for key, value in row.items() if key not in ("case", "pass"))
                lines.append(f"{'PASS' if row['pass'] else 'FAIL'} {row['case']}: {detail}")
            if mutations:
                results.setdefault("mutations", {})[label] = {}
                for name, (owner, attribute, replacement) in MUTATIONS.items():
                    with mock.patch.object(owner, attribute, replacement):
                        mutated = guarded(data, dynamic)
                    broken = [row["case"] for row in mutated if not row["pass"]]
                    results["mutations"][label][name] = broken
                    failed = failed or not broken
                    lines.append(f"MUTATION {name}: {len(broken)} of {len(mutated)} checks fail" + ("" if broken else " (NOT DETECTED)"))
                    for case in broken:
                        lines.append(f"    {case}")
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii", newline="\n") as handle:
        json.dump(results, handle, indent=1)
        handle.write("\n")
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    with torch.no_grad():
        sys.exit(main(sys.argv[1], "--mutations" in sys.argv))
