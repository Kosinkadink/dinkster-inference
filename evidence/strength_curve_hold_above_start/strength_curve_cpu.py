"""A LoRA hook with a strength curve through real sampler calls, on CPU.

Every case puts one LoRA hook on both conditionings and samples with CFGGuider.sample, on the
patcher a CPU caller is given (hooks patch weights) and on the dynamic patcher built directly
(hooks run as bypass adapters). The hook's schedule is either a StrengthCurve, read at the
sigma of every model call, or the same points as imported hook keyframes, which keep their
cursor: the old behavior, run as the control.

What a model call should get is worked out here from the points alone:
- curve: the multiplier of the last point whose start sigma is at or above the call's sigma,
  with the first point held from percent 0;
- keyframes without guaranteed steps: the multiplier the curve gives at the lowest sigma of
  any call so far, because the cursor never moves back.

Reference: the library's sampler function driven by float64 weight math in which the LoRA is
merged at the signed base strength times that multiplier at every call. On the dynamic patcher
the multiplier of the adapters is also read at every model call, and conversions of the LoRA's
matrices are counted.

With --outputs-only the old-behavior cases alone are run and their outputs saved, so two
checkouts can be compared bit for bit.

With --hold-above-start the curve is expected to keep the first point's multiplier above the
sigma of percent 0, where it was 1 before, and four more cases call the model there.

Usage: python strength_curve_cpu.py <output folder> [--mutations] [--outputs-only] [--hold-above-start]
       python strength_curve_cpu.py --compare <folder> <folder>
"""
import json
import os
import sys

if len(sys.argv) > 1 and sys.argv[1] == "--compare":
    import torch

    one, other = (torch.load(os.path.join(folder, "old_behavior_outputs.pt")) for folder in sys.argv[2:4])
    same = sorted(one) == sorted(other) and all(torch.equal(one[key], other[key]) for key in one)
    print(f"{len(one)} outputs of {sys.argv[2]} and {len(other)} of {sys.argv[3]}: " + ("bit-identical" if same else "DIFFERENT"))
    sys.exit(0 if same else 1)

from unittest import mock

import regional_ordinary_cpu as fixture
import torch

import dinkster_inference.model_management
import dinkster_inference.model_patcher
from dinkster_inference import hooks, samplers
from dinkster_inference.k_diffusion import sampling as k_sampling

try:
    from dinkster_inference.strength_curve import StrengthCurve
except ImportError:  # a checkout before the curve: only the old behavior can run
    StrengthCurve = None

CFG = fixture.CFG
TOLERANCE = 5e-5
EIGHT = torch.linspace(1.0, 0.0, 9, dtype=torch.float64).float()
# A point in the middle of every interval of the 8 steps, so every return to a higher sigma crosses one.
MID_STEPS = [(0.0, 1.0)] + [((step + 0.5) / 8, value) for step, value in enumerate((0.35, 0.9, -0.4, 0.6, 0.15, 1.2, 0.5, 0.8))]

# name -> (sampler, sigmas, signed base strength, points)
CASES = {
    "the 10, 4, 9 case: points at sigma 1.0, 0.8, 0.5, calls at 1.0, 0.4, 0.9": (
        "euler", torch.tensor([1.0, 0.4, 0.9, 0.0]), 0.1, [(0.0, 2.0), (0.2, 3.0), (0.5, 7.0)]),
    "repeated sigma: calls at 1.0, 0.6, 0.6, 0.3": (
        "euler", torch.tensor([1.0, 0.6, 0.6, 0.3, 0.0]), 0.8, [(0.0, 1.0), (0.2, 0.35), (0.55, -0.6)]),
    "heunpp2, 8 steps, a point in every step interval": (
        "heunpp2", EIGHT, 0.8, MID_STEPS),
    "signed base: heunpp2, 8 steps, base -0.8": (
        "heunpp2", EIGHT, -0.8, MID_STEPS),
    "first point after percent 0: heunpp2, 8 steps": (
        "heunpp2", EIGHT, 0.8, [(0.31, 0.35), (0.69, 1.0)]),
    "zero first point: heunpp2, 8 steps, off until 31 percent and again from 69": (
        "heunpp2", EIGHT, 0.8, [(0.0, 0.0), (0.31, 0.9), (0.69, 0.0), (0.81, -0.5)]),
    "all-zero schedule: heunpp2, 8 steps": (
        "heunpp2", EIGHT, 0.8, [(0.0, 0.0), (0.31, 0.0), (0.69, 0.0)]),
    "overshoot: zero first point, calls at 1.25, 1.0, 0.6, 1.1, 0.3 with percent 0 at sigma 1.0": (
        "euler", torch.tensor([1.25, 1.0, 0.6, 1.1, 0.3, 0.0]), 0.8, [(0.0, 0.0), (0.5, 0.7)]),
    "overshoot: all-zero schedule, calls at 1.25, 1.0, 0.6, 1.1, 0.3": (
        "euler", torch.tensor([1.25, 1.0, 0.6, 1.1, 0.3, 0.0]), 0.8, [(0.0, 0.0), (0.5, 0.0)]),
    "multipliers outside 0 to 1: heunpp2, 8 steps": (
        "heunpp2", EIGHT, 0.8, [(0.0, 1.6), (0.31, -1.3), (0.69, 2.5)]),
}
HOLD_ABOVE_START = "--hold-above-start" in sys.argv
OVERSHOOT = torch.tensor([1.25, 1.0, 0.6, 1.1, 0.3, 0.0])
# with --hold-above-start, more calls above the sigma of percent 0; the last two are for the curve alone
HOLD_CASES = {
    "overshoot: delayed zero first point, calls at 1.25, 1.0, 0.6, 1.1, 0.3": ("euler", OVERSHOOT, 0.8, [(0.3, 0.0), (0.55, 1.0)]),
    "overshoot: signed base -0.8 with a delayed non-unit first point": ("euler", OVERSHOOT, -0.8, [(0.3, 0.5), (0.65, 2.0)]),
    "overshoot: two points at the first percent, the last given holds": ("euler", OVERSHOOT, 0.8, [(0.25, 3.0), (0.25, 0.5), (0.65, 1.5)]),
    "overshoot: no points": ("euler", OVERSHOOT, 0.8, []),
}
CURVE_ONLY = list(HOLD_CASES)[2:]
if HOLD_ABOVE_START:
    CASES.update(HOLD_CASES)


def curve_at(points, sigma):
    """The curve's multiplier at a sigma, with percent to sigma as 1 - percent and the first point held from percent 0."""
    ordered = sorted(points, key=lambda point: point[0])
    # --hold-above-start: above the sigma of percent 0 the last point given at the first percent, not 1
    value = [multiplier for percent, multiplier in ordered if percent == ordered[0][0]][-1] if HOLD_ABOVE_START and ordered else 1.0
    for percent, multiplier in ordered:
        if sigma <= (1.0 if percent == ordered[0][0] else 1.0 - percent):
            value = multiplier
    return value


def expected_multipliers(points, sigmas, kind):
    # imported keyframes start on their first point, also above the sigma of percent 0
    out, lowest = [], 1.0
    for sigma in sigmas:
        lowest = min(lowest, sigma)
        out.append(curve_at(points, sigma if kind == "curve" else lowest))
    return out


def schedule(points, kind):
    if kind == "curve":
        return StrengthCurve(points)
    keyframes = hooks.HookKeyframeGroup()
    for percent, multiplier in points:
        keyframes.add(hooks.HookKeyframe(multiplier, percent, guarantee_steps=0))
    return keyframes


def reference(data, sampler, sigmas, base, points, kind):
    """The library's sampler function on float64 weight math. Returns the output and the sigma of every model call."""
    weights0 = {key: value.double() for key, value in data["state"].items()}
    calls, lowest = [], [1.0]

    def predict(x, sigma, context, strength):
        weights = {key: value.clone() for key, value in weights0.items()}
        for key, (up, down, alpha) in data["loras"]["A"].items():
            weights[key] += (strength * alpha / down.shape[0]) * (up.double() @ down.double())
        return fixture.network_math(lambda layer, value: torch.nn.functional.linear(value, weights[f"{layer}.weight"], weights[f"{layer}.bias"]),
                                    x, sigma, data[context].double())

    def model(x, sigma, **kwargs):
        value = float(sigma[0])
        calls.append(value)
        lowest[0] = min(lowest[0], value)
        strength = base * curve_at(points, value if kind == "curve" else lowest[0])
        cond, uncond = predict(x, sigma, "positive", strength), predict(x, sigma, "negative", strength)
        return uncond + (cond - uncond) * CFG

    function = getattr(k_sampling, f"sample_{sampler}")
    return function(model, data["noise"].double() * sigmas[0].double(), sigmas.double(), extra_args={}, disable=True), calls


def run(data, sampler, sigmas, base, points, kind, dynamic):
    patcher = fixture.make_patcher(data, dynamic)
    model = patcher.model
    before = {key: value.clone() for key, value in model.state_dict().items()}
    group = fixture.group_of(fixture.weight_hook(data, "A", base))
    group.set_keyframes_on_hooks(schedule(points, kind))
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[data["positive"], {"hooks": group}]], [[data["negative"], {"hooks": group}]])
    guider.set_cfg(CFG)
    matrices = [matrix for up, down, _ in data["loras"]["A"].values() for matrix in (up, down)]
    conversions = []
    cast_to = dinkster_inference.model_management.cast_to

    def counted(weight, *a, **k):
        if any(weight is matrix for matrix in matrices):
            conversions.append(1)
        return cast_to(weight, *a, **k)

    with mock.patch.object(dinkster_inference.model_management, "cast_to", counted):
        output = guider.sample(data["noise"].clone(), torch.zeros_like(data["noise"]), samplers.ksampler(sampler), sigmas, disable_pbar=True, seed=7)
    after = model.state_dict()
    restored = all(torch.equal(after[key], value) for key, value in before.items())
    if dynamic:
        restored = restored and all(model.dynamic_hook_adapters.selected(getattr(model, name)) is None for name in fixture.LAYERS)
    return {"output": output, "calls": model.calls, "restored": bool(restored), "conversions": len(conversions),
            "dynamic_kept": guider.model_patcher is patcher}


def check(data, name, kind, dynamic, rows, outputs):
    sampler, sigmas, base, points = CASES[name]
    target, call_sigmas = reference(data, sampler, sigmas, base, points, kind)
    result = run(data, sampler, sigmas, base, points, kind, dynamic)
    label = f"{'curve' if kind == 'curve' else 'imported keyframes (old behavior)'}: {name}"
    outputs[f"{'dynamic' if dynamic else 'ordinary'} | {label}"] = result["output"]
    # both conditionings carry the one hook group, so every sampler call is one model call
    sigmas_seen = [call["sigma"] for call in result["calls"]]
    multipliers = expected_multipliers(points, call_sigmas, kind)
    other_kind = "keyframes" if kind == "curve" else "curve"
    other = expected_multipliers(points, call_sigmas, other_kind)
    other_target, _ = reference(data, sampler, sigmas, base, points, other_kind)
    row = {
        "case": label,
        "multipliers_first_calls": [round(multiplier, 6) for multiplier in multipliers[:6]],
        "calls_off": sum(1 for multiplier in multipliers if base * multiplier == 0.0),
        "calls_above_the_sigma_of_percent_0": sum(1 for sigma in call_sigmas if sigma > 1.0),
        "max_abs_difference_from_reference": float((result["output"].double() - target).abs().max()),
        "model_calls": len(sigmas_seen),
        "calls_at_the_reference_sigmas": [round(sigma, 6) for sigma in sigmas_seen] == [round(sigma, 6) for sigma in call_sigmas],
        "calls_above_an_earlier_sigma": sum(1 for index, sigma in enumerate(call_sigmas) if sigma > min(call_sigmas[:index + 1])),
        "calls_repeating_the_sigma_before": sum(1 for a, b in zip(call_sigmas, call_sigmas[1:]) if a == b),
        "calls_where_the_two_readings_differ": sum(1 for a, b in zip(multipliers, other) if a != b),
        "max_abs_difference_between_the_references_of_the_two_readings": float((target - other_target).abs().max()),
        "restored": result["restored"],
    }
    ok = row["max_abs_difference_from_reference"] <= TOLERANCE and row["calls_at_the_reference_sigmas"] and result["restored"]
    if dynamic:
        wanted = [[base * multiplier] if base * multiplier != 0.0 else [] for multiplier in multipliers]
        seen = [call["adapters"].get("embed", []) for call in result["calls"]]
        row["adapter_multiplier_is_base_times_multiplier_at_every_call"] = len(seen) == len(wanted) and all(
            len(a) == len(b) and all(abs(x - y) <= 1e-12 for x, y in zip(a, b)) for a, b in zip(seen, wanted))
        row["adapter_multipliers_first_calls"] = [round(one[0], 6) if one else 0.0 for one in seen[:6]]
        row["conversions_of_the_six_lora_matrices"] = result["conversions"]
        row["dynamic_patcher_kept"] = result["dynamic_kept"]
        # a hook that is off at every call never has its matrices converted
        conversions = 6 if any(base * multiplier != 0.0 for multiplier in multipliers) else 0
        ok = ok and row["adapter_multiplier_is_base_times_multiplier_at_every_call"] and result["conversions"] == conversions and result["dynamic_kept"]
    row["pass"] = bool(ok)
    rows.append(row)


def all_checks(data, dynamic, rows, outputs, kinds):
    for kind in kinds:
        for name in CASES:
            if kind == "curve" or name not in CURVE_ONLY:
                check(data, name, kind, dynamic, rows, outputs)


def guarded(data, dynamic, outputs, kinds):
    rows = []
    try:
        all_checks(data, dynamic, rows, outputs, kinds)
    except Exception as error:
        rows.append({"case": f"raised after {len(rows)} checks", "error": f"{type(error).__name__}: {str(error)[:200]}", "pass": False})
    return rows


def told_nothing(self, curr_t, transformer_options):
    """Mutation: the multiplier is selected but no change is told, as the control policy reports."""
    ORIGINAL_PREPARE(self, curr_t, transformer_options)
    return False


def one_above_start(self, curr_t, transformer_options):
    """Mutation: multiplier 1 above the sigma of percent 0, as a control reads it."""
    before = self.strength
    ORIGINAL_PREPARE(self, curr_t, transformer_options)
    if not self.is_empty() and float(curr_t) > float(self.keyframes[0].start_t):
        self._current_keyframe = None
    return self.strength != before


def not_extended(points):
    """Mutation: a curve that gives 1 before a first point that comes after percent 0."""
    points = list(points)
    if points and min(percent for percent, _ in points) > 0.0:
        points.insert(0, (0.0, 1.0))
    return ORIGINAL_CURVE(points)


if StrengthCurve is not None:
    ORIGINAL_PREPARE = StrengthCurve.prepare_current_keyframe
    ORIGINAL_CURVE = StrengthCurve
    MUTATIONS = {
        "no change is told": (StrengthCurve, "prepare_current_keyframe", told_nothing),
        "the cursor of imported keyframes is kept": (StrengthCurve, "prepare_current_keyframe", hooks.HookKeyframeGroup.prepare_current_keyframe),
        "the first point is not held from percent 0": (sys.modules[__name__], "StrengthCurve", not_extended),
    }
    if HOLD_ABOVE_START:
        MUTATIONS["multiplier 1 above the sigma of percent 0"] = (StrengthCurve, "prepare_current_keyframe", one_above_start)


def main(folder, mutations, outputs_only):
    os.makedirs(folder, exist_ok=True)
    data = fixture.tensors()
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    checkout = os.path.dirname(os.path.dirname(os.path.abspath(samplers.__file__)))
    head = fixture.subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    kinds = ["keyframes"] if outputs_only or StrengthCurve is None else ["curve", "keyframes"]
    results = {"head": head, "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "cfg": CFG, "tolerance": TOLERANCE,
               "cases": {name: {"sampler": sampler, "sigmas": [round(float(sigma), 6) for sigma in sigmas], "base": base, "points": points}
                         for name, (sampler, sigmas, base, points) in CASES.items()}, "patchers": {}}
    lines = [f"dinkster-inference {head}, torch {torch.__version__}, CUDA devices visible {torch.cuda.device_count()}"]
    failed = False
    old = {}
    with mock.patch.object(aimdo.host_buffer, "HostBuffer", mock.MagicMock()):
        for label, dynamic in (("ordinary patcher (hooks patch weights)", False), ("dynamic patcher (hooks run as bypass adapters)", True)):
            outputs = {}
            rows = guarded(data, dynamic, outputs, kinds)
            old.update({key: value for key, value in outputs.items() if "imported keyframes" in key})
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
                        mutated = guarded(data, dynamic, {}, ["curve"])
                    broken = [row["case"] for row in mutated if not row["pass"]]
                    results["mutations"][label][name] = broken
                    failed = failed or not broken
                    lines.append(f"MUTATION {name}: {len(broken)} of {len(mutated)} curve checks fail" + ("" if broken else " (NOT DETECTED)"))
                    for case in broken:
                        lines.append(f"    {case}")
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    torch.save(old, os.path.join(folder, "old_behavior_outputs.pt"))
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    with torch.no_grad():
        sys.exit(main(sys.argv[1], "--mutations" in sys.argv, "--outputs-only" in sys.argv))
