"""Regions with LoRA hooks through the ordinary sampling call, on CPU.

Every case builds its positive conditioning with regional_conditioning.regions_over_base and
samples a small video latent with CFGGuider.sample and the euler sampler: the call the sampler
nodes make, with the sampler's own conditioning preparation, hook registration, keyframes,
context windows and cleanup. Nothing of the library is stubbed for the ordinary patcher. The
dynamic patcher, which a CPU caller is not given, is built directly with its host buffer
mocked, so the same cases also run with hooks as bypass adapters.

The model is three linear layers applied to every latent element on its own, so a context
window predicts for its frames what the whole latent predicts for them, and a windowed
sampling has the reference of the whole latent. Windows are the handler's defaults: a window
that does not start the latent is given the frame before it.

Reference: plain weight math in float64. At every step each region's LoRAs are merged into a
copy of the weights at the strength of that step, each copy predicts the whole latent, and the
predictions are blended with the weights worked out from the case description: a region's
weight is its strength times its mask times its frame weights, the base takes what the
regions leave, and weights above full coverage are normalized.

Usage: python regional_ordinary_cpu.py <output folder> [--mutations]
"""
import json
import os
import subprocess
import sys
import traceback
from unittest import mock

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "set CUDA_VISIBLE_DEVICES=-1"
assert os.environ.get("DINKSTER_ACCELERATOR") == "cpu", "set DINKSTER_ACCELERATOR=cpu"

import torch

assert torch.cuda.device_count() == 0, "a CUDA device is visible"

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

import dinkster_inference.conds
import dinkster_inference.latent_formats
import dinkster_inference.model_patcher
import dinkster_inference.model_sampling
import dinkster_inference.ops
from dinkster_inference import context_windows, hooks, regional_conditioning, samplers
from dinkster_inference.weight_adapter.lora import LoRAAdapter

CPU = torch.device("cpu")
STEPS = 8
CFG = 2.0
CHANNELS, HIDDEN, CONTEXT, WORDS = 6, 16, 10, 4
FRAMES, HEIGHT, WIDTH = 6, 4, 6
RATIO = 4  # source frames per latent frame after the first
SOURCE_FRAMES = 1 + RATIO * (FRAMES - 1)
LAYERS = {"embed": (HIDDEN, CHANNELS), "context": (HIDDEN, CONTEXT), "out": (CHANNELS, HIDDEN)}
TOLERANCE = 2e-5  # float32 sampling against the float64 reference
WINDOWS = {"overlapping": [[0, 1, 2, 3], [2, 3, 4, 5]], "strided": [[0, 2, 4], [1, 3, 5]]}


def network_math(linear, x, sigma, context):
    hidden = linear("embed", x.movedim(1, -1)) + linear("context", context).mean(1).reshape(x.shape[0], 1, 1, 1, HIDDEN)
    hidden = torch.tanh(hidden) * (1.0 + sigma.reshape(-1, 1, 1, 1, 1))
    velocity = linear("out", hidden).movedim(-1, 1)
    return x - velocity * sigma.reshape(-1, 1, 1, 1, 1)


class Sampling(dinkster_inference.model_sampling.ModelSamplingDiscreteFlow, dinkster_inference.model_sampling.CONST):
    pass


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ops = dinkster_inference.ops.manual_cast
        for name, (out_features, in_features) in LAYERS.items():
            setattr(self, name, ops.Linear(in_features, out_features, dtype=torch.float32))
        self.model_sampling = Sampling()
        self.latent_format = dinkster_inference.latent_formats.LatentFormat()
        self.current_patcher = None
        self.latent_shapes = None
        self.calls = []

    def get_dtype(self):
        return torch.float32

    def get_writable_model(self, *a):
        return None

    def memory_required(self, *a, **k):
        return 0

    def process_latent_in(self, latent):
        return latent

    def process_latent_out(self, latent):
        return latent

    def extra_conds(self, **kwargs):
        return {"c_crossattn": dinkster_inference.conds.CONDCrossAttn(kwargs["cross_attn"])}

    def extra_conds_shapes(self, **kwargs):
        return {}

    def resize_cond_for_context_window(self, cond_key, cond_value, window, x_in, device, retain_index_list=[]):
        return None

    def latent_frame_starts(self, latent_frames):
        return [0] + [1 + RATIO * k for k in range(latent_frames)]

    def apply_model(self, x, timestep, c_crossattn=None, transformer_options={}, **kwargs):
        adapters = None
        state = getattr(self, "dynamic_hook_adapters", None)
        if state is not None:
            # per layer, the multipliers of the adapters the dispatch runs now, in the order it runs them
            selected = {name: state.selected(getattr(self, name)) for name in LAYERS}
            adapters = {name: [float(entry[1].multiplier) for entry in one.adapters] for name, one in selected.items() if one is not None}
        self.calls.append({"batch": x.shape[0], "frames": x.shape[2], "sigma": float(timestep[0]), "adapters": adapters})
        return network_math(lambda name, value: getattr(self, name)(value), x, timestep, c_crossattn)


def tensors():
    generator = torch.Generator().manual_seed(2374)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator, dtype=torch.float64) * scale).float()

    state = {}
    for name, (out_features, in_features) in LAYERS.items():
        state[f"{name}.weight"] = randn(out_features, in_features, scale=0.3)
        state[f"{name}.bias"] = randn(out_features, scale=0.3)
    loras = {}
    for lora_name, ranks in (("A", (3, 2, 2)), ("B", (2, 3, 1))):
        loras[lora_name] = {}
        for (name, (out_features, in_features)), rank in zip(LAYERS.items(), ranks):
            loras[lora_name][f"{name}.weight"] = (randn(out_features, rank, scale=0.4), randn(rank, in_features, scale=0.4), 1.5)
    return {
        "state": state,
        "loras": loras,
        "noise": randn(1, CHANNELS, FRAMES, HEIGHT, WIDTH),
        "positive": randn(1, WORDS, CONTEXT),
        "other": randn(1, WORDS, CONTEXT),
        "negative": randn(1, WORDS, CONTEXT),
        "sigmas": torch.linspace(1.0, 0.0, STEPS + 1, dtype=torch.float64).float(),
    }


# A strength curve as (start percent, multiplier). No point starts on a step boundary.
OFF_THEN_ON = [(0.0, 0.0), (0.45, 1.0)]


def curve_at(points, step):
    percent = step / STEPS
    return [multiplier for start, multiplier in points if start <= percent][-1]


def weight_hook(data, lora_name, strength, curve=None):
    hook = hooks.WeightHook(strength_model=strength)
    hook.need_weight_init = False
    hook.weights = {key: LoRAAdapter(set(), (up, down, alpha, None, None, None)) for key, (up, down, alpha) in data["loras"][lora_name].items()}
    if curve is not None:
        hook.hook_keyframe = regional_conditioning.curve_keyframes(curve)
    return hook


def group_of(*members):
    group = hooks.HookGroup()
    for member in members:
        group.add(member)
    return group


def left(share=1.0):
    mask = torch.zeros(HEIGHT, WIDTH)
    mask[:, :WIDTH // 2] = share
    return mask


def right(share=1.0):
    mask = torch.zeros(HEIGHT, WIDTH)
    mask[:, WIDTH // 2:] = share
    return mask


def top(share=1.0):
    mask = torch.zeros(HEIGHT, WIDTH)
    mask[:HEIGHT // 2] = share
    return mask


def latent_weight(mask=None, frames=None, strength=1.0):
    """A region's weight on every element of the latent, [frames, height, width], from its description."""
    weight = torch.full((FRAMES, HEIGHT, WIDTH), float(strength), dtype=torch.float64)
    if mask is not None:
        weight = weight * mask.double()
    if frames is not None:
        frames = torch.tensor(frames, dtype=torch.float64)
        if len(frames) == SOURCE_FRAMES:
            # every latent frame after the first takes the mean of the source frames it spans
            frames = torch.stack([frames[0]] + [frames[1 + RATIO * k:1 + RATIO * (k + 1)].mean() for k in range(FRAMES - 1)])
        weight = weight * frames.reshape(FRAMES, 1, 1)
    return weight


RAMP = [0.0, 0.25, 0.5, 0.75, 1.0, 1.0]
SOURCE_RAMP = [frame / (SOURCE_FRAMES - 1) for frame in range(SOURCE_FRAMES)]


class Region:
    """One region as the caller declares it and as the reference reads it."""

    def __init__(self, loras=(), mask=None, frames=None, strength=1.0, prompt=None, group=None):
        self.loras, self.mask, self.frames, self.strength, self.prompt, self.group = loras, mask, frames, strength, prompt, group

    def declared(self, data, groups):
        region = {}
        if self.mask is not None:
            region["mask"] = self.mask
        if self.frames is not None:
            region["frame_strengths"] = self.frames
        if self.strength != 1.0:
            region["strength"] = self.strength
        if self.prompt is not None:
            region["conditioning"] = [[data[self.prompt], {}]]
        if self.loras:
            if self.group is not None and self.group in groups:
                region["hooks"] = groups[self.group]
            else:
                region["hooks"] = group_of(*(weight_hook(data, name, strength, curve) for name, strength, curve in self.loras))
                if self.group is not None:
                    groups[self.group] = region["hooks"]
        return region

    def weight(self):
        return latent_weight(self.mask, self.frames, self.strength)

    def strengths(self, step):
        return [(name, strength * (1.0 if curve is None else curve_at(curve, step))) for name, strength, curve in self.loras]


A, B = ("A", 0.8, None), ("B", -0.5, None)

# name -> (regions, evaluations of the positive conditioning per step or None, adapter lists per step or None)
CASES = {
    # regional strengths
    "strengths: two masked regions with a LoRA each, one at region strength 0.6": (
        [Region([A], mask=left()), Region([B], mask=right(), strength=0.6)], [3] * STEPS, None),
    "strengths: fractional masks that overlap above full coverage": (
        [Region([A], mask=left(0.75) + top(0.5)), Region([B], mask=top(0.5), prompt="other")], [3] * STEPS, None),
    "strengths: one weight per latent frame": (
        [Region([A], frames=RAMP)], [2] * STEPS, None),
    "strengths: one weight per source frame, with a mask": (
        [Region([A], frames=SOURCE_RAMP, mask=left()), Region([B], mask=right(0.5))], [3] * STEPS, None),
    "strengths: a LoRA whose strength curve is off, then on": (
        [Region([("A", 0.8, OFF_THEN_ON)], mask=left())], [1] * 4 + [2] * 4, None),
    # no-op
    "no-op: a region whose LoRA is at strength 0": (
        [Region([("A", 0.0, None)], mask=left())], [1] * STEPS, None),
    "no-op: a region whose frame weights are all 0": (
        [Region([A], frames=[0.0] * FRAMES)], [1] * STEPS, None),
    "no-op: a region at region strength 0": (
        [Region([A], mask=left(), strength=0.0)], [1] * STEPS, None),
    # repeated adapters and their order
    "order: stacks A,B and B,A in two regions": (
        [Region([A, B], mask=left()), Region([B, A], mask=right())], [2] * STEPS, [[0.8, -0.5], [-0.5, 0.8]]),
    "order: stacks B,A and A,B in two regions": (
        [Region([B, A], mask=left()), Region([A, B], mask=right())], [2] * STEPS, [[-0.5, 0.8], [0.8, -0.5]]),
    "order: one LoRA twice in a stack": (
        [Region([A, ("A", 0.3, None)], mask=left())], [2] * STEPS, [[0.8, 0.3]]),
    "order: one hook group on two regions": (
        [Region([A, B], mask=left(), group="shared"), Region([A, B], mask=right(0.5), group="shared")], [2] * STEPS, [[0.8, -0.5]]),
}
WINDOWED = ["strengths: one weight per latent frame", "strengths: one weight per source frame, with a mask",
            "strengths: a LoRA whose strength curve is off, then on", "order: stacks A,B and B,A in two regions"]
NO_OPS = [name for name in CASES if name.startswith("no-op")]


def reference(data, regions):
    weights0 = {key: value.double() for key, value in data["state"].items()}
    sigmas = data["sigmas"].double()
    x = data["noise"].double()

    def predict(context, strengths, sigma):
        weights = {key: value.clone() for key, value in weights0.items()}
        for lora_name, strength in strengths:
            for key, (up, down, alpha) in data["loras"][lora_name].items():
                weights[key] += (strength * alpha / down.shape[0]) * (up.double() @ down.double())
        return network_math(lambda layer, value: torch.nn.functional.linear(value, weights[f"{layer}.weight"], weights[f"{layer}.bias"]),
                            x, sigma, data[context].double())

    for step in range(STEPS):
        sigma = sigmas[step:step + 1]
        region_weights = [region.weight() for region in regions]
        base = torch.relu(1.0 - sum(region_weights)) if regions else torch.ones(FRAMES, HEIGHT, WIDTH, dtype=torch.float64)
        blended = base * predict("positive", [], sigma)
        for region, weight in zip(regions, region_weights):
            blended = blended + weight * predict(region.prompt or "positive", region.strengths(step), sigma)
        cond = blended / (base + sum(region_weights))
        uncond = predict("negative", [], sigma)
        denoised = uncond + (cond - uncond) * CFG
        x = x + (x - denoised) / sigma * (sigmas[step + 1] - sigma)
    return x


def window_handler(index_lists):
    return context_windows.IndexListContextHandler(
        context_windows.ContextSchedule("test", lambda *a: index_lists),
        context_windows.ContextFuseMethod(context_windows.ContextFuseMethods.FLAT, context_windows.create_weights_flat),
        context_length=len(index_lists[0]), context_overlap=0, dim=2)


def make_patcher(data, dynamic):
    model = Model()
    model.load_state_dict(data["state"], strict=False)
    if not dynamic:
        return dinkster_inference.model_patcher.ModelPatcher(model, CPU, CPU)
    kind = dinkster_inference.model_patcher.ModelPatcherDynamic
    # CPU construction reroutes to ModelPatcher, so build the dynamic patcher directly.
    patcher = object.__new__(kind)
    dinkster_inference.model_patcher.ModelPatcher.__init__(patcher, model, CPU, CPU)
    kind.__init__(patcher, model, CPU, CPU)
    return patcher


def run(data, regions, dynamic, windows=None, samplings=1):
    """Sample with the ordinary call. Returns the outputs, the model calls of each sampling, and whether the model was left as found."""
    patcher = make_patcher(data, dynamic)
    model = patcher.model
    before = {key: value.clone() for key, value in model.state_dict().items()}
    if windows is not None:
        patcher.model_options["context_handler"] = window_handler(WINDOWS[windows])
    base = [[data["positive"], {}]]
    groups = {}
    positive = regional_conditioning.regions_over_base(base, [region.declared(data, groups) for region in regions]) if regions else base
    guider = samplers.CFGGuider(patcher)
    guider.set_conds(positive, [[data["negative"], {}]])
    guider.set_cfg(CFG)
    used_dynamic = guider.model_patcher is patcher if dynamic else None
    outputs, calls = [], []
    for _ in range(samplings):
        model.calls = []
        outputs.append(guider.sample(data["noise"].clone(), torch.zeros_like(data["noise"]), samplers.ksampler("euler"), data["sigmas"],
                                     disable_pbar=True, seed=7))
        calls.append(model.calls)
    after = model.state_dict()
    restored = all(torch.equal(after[key], value) for key, value in before.items()) and all("forward" not in getattr(model, name).__dict__ for name in LAYERS)
    if dynamic:
        state = model.dynamic_hook_adapters
        restored = restored and all(state.selected(getattr(model, name)) is None for name in LAYERS)
    return {"outputs": outputs, "calls": calls, "restored": bool(restored), "dynamic_kept": used_dynamic}


def per_step(calls):
    """Model calls grouped by the step they belong to, by their sigma."""
    steps = {}
    for call in calls:
        steps.setdefault(round(call["sigma"], 6), []).append(call)
    return [steps[key] for key in sorted(steps, reverse=True)]


def check_case(data, name, dynamic, baseline, rows):
    regions, evaluations, adapters = CASES[name]
    target = reference(data, regions)
    plain = reference(data, [])
    result = run(data, regions, dynamic)
    output = result["outputs"][0].double()
    steps = per_step(result["calls"][0])
    row = {
        "case": name,
        "max_abs_difference_from_reference": float((output - target).abs().max()),
        "effect_of_the_regions": float((target - plain).abs().max()),
        "restored": result["restored"],
        "steps_with_model_calls": len(steps),
        # the negative is one evaluation of every step; the rest belong to the positive conditioning
        "positive_evaluations_per_step": [sum(call["batch"] for call in calls) - 1 for calls in steps],
        "positive_evaluations_expected": evaluations,
    }
    ok = row["max_abs_difference_from_reference"] <= TOLERANCE and row["restored"] and len(steps) == STEPS
    ok = ok and row["positive_evaluations_per_step"] == evaluations
    if dynamic:
        row["dynamic_patcher_kept"] = result["dynamic_kept"]
        ok = ok and result["dynamic_kept"]
        if adapters is not None:
            # calls without adapters are the base and the negative, which may share one call or not
            seen = [sorted(one for one in (call["adapters"].get("embed", []) for call in calls) if one) for calls in steps]
            row["adapter_multipliers_in_run_order_per_call"] = seen[0]
            row["adapter_order_as_declared_every_step"] = all(one == sorted(adapters) for one in seen)
            row["same_adapters_on_every_layer"] = all(call["adapters"].get(layer, []) == call["adapters"].get("embed", [])
                                                      for calls in steps for call in calls for layer in LAYERS)
            ok = ok and row["adapter_order_as_declared_every_step"] and row["same_adapters_on_every_layer"]
    if name in NO_OPS:
        row["bit_identical_to_sampling_without_regions"] = bool(torch.equal(result["outputs"][0], baseline))
        ok = ok and row["bit_identical_to_sampling_without_regions"]
    row["pass"] = bool(ok)
    rows.append(row)
    return result["outputs"][0]


def check_windows(data, name, windows, dynamic, whole, rows):
    regions, _, _ = CASES[name]
    target = reference(data, regions)
    result = run(data, regions, dynamic, windows=windows)
    output = result["outputs"][0]
    lengths = sorted({call["frames"] for call in result["calls"][0]})
    # a window that does not start the latent is given the frame before it, whose prediction is discarded
    expected = sorted({len(indices) + (1 if indices[0] > 0 else 0) for indices in WINDOWS[windows]})
    row = {
        "case": f"window slices, {windows}: {name}",
        "max_abs_difference_from_reference": float((output.double() - target).abs().max()),
        "max_abs_difference_from_whole_latent": float((output - whole).abs().max()),
        "frames_per_model_call": lengths,
        "frames_per_model_call_expected": expected,
        "model_calls": len(result["calls"][0]),
        "restored": result["restored"],
    }
    row["pass"] = bool(row["max_abs_difference_from_reference"] <= TOLERANCE and lengths == expected and result["restored"])
    rows.append(row)


def check_repeat(data, dynamic, rows):
    name = "order: stacks A,B and B,A in two regions"
    result = run(data, CASES[name][0], dynamic, samplings=2)
    first, second = result["outputs"]
    calls = [[(call["batch"], call["frames"], call["sigma"], json.dumps(call["adapters"])) for call in one] for one in result["calls"]]
    row = {
        "case": f"repeated sampling from one guider and conditioning: {name}",
        "second_sampling_bit_identical_to_first": bool(torch.equal(first, second)),
        "second_sampling_makes_the_same_model_calls": calls[0] == calls[1],
        "max_abs_difference_from_reference": float((second.double() - reference(data, CASES[name][0])).abs().max()),
        "restored": result["restored"],
    }
    row["pass"] = bool(row["second_sampling_bit_identical_to_first"] and row["second_sampling_makes_the_same_model_calls"]
                       and row["max_abs_difference_from_reference"] <= TOLERANCE and result["restored"])
    rows.append(row)


def check_swapped_order(data, outputs, rows):
    one, other = outputs["order: stacks A,B and B,A in two regions"], outputs["order: stacks B,A and A,B in two regions"]
    rows.append({
        "case": "information: the two regions' stack orders exchanged",
        "max_abs_difference_between_the_two_orders": float((one - other).abs().max()),
        "bit_identical": bool(torch.equal(one, other)),
        "pass": True,
    })


def all_checks(data, dynamic, rows):
    baseline = run(data, [], dynamic)["outputs"][0]
    rows.append({"case": "sampling without regions", "max_abs_difference_from_reference": float((baseline.double() - reference(data, [])).abs().max()),
                 "pass": bool((baseline.double() - reference(data, [])).abs().max() <= TOLERANCE)})
    outputs = {}
    for name in CASES:
        outputs[name] = check_case(data, name, dynamic, baseline, rows)
    for name in WINDOWED:
        for windows in WINDOWS:
            check_windows(data, name, windows, dynamic, outputs[name], rows)
    check_repeat(data, dynamic, rows)
    check_swapped_order(data, outputs, rows)


def keep_unweighted(hooked_to_run):
    """Mutation: evaluations without weight are run."""


def share_nothing(hooked_to_run):
    """Mutation: no evaluation serves another."""
    return regional_conditioning.SharedEvaluations()


def whole_masks_in_windows(cond, window, device=None):
    """Mutation: a region keeps the whole latent's mask inside a window."""


def reversed_frames(mask, strengths):
    """Mutation: frame weights are applied from the last frame."""
    return ORIGINAL_FRAMES(mask, tuple(reversed(tuple(strengths))))


def reversed_stack(*members):
    """Mutation of the harness: stacks are declared in the other order than the reference reads."""
    group = hooks.HookGroup()
    for member in reversed(members):
        group.add(member)
    return group


ORIGINAL_FRAMES = regional_conditioning._with_frame_strengths
MUTATIONS = {
    "evaluations without weight are run": (regional_conditioning, "drop_unweighted", keep_unweighted),
    "no evaluation serves another": (regional_conditioning, "share_evaluations", share_nothing),
    "a region keeps the whole latent's mask inside a window": (regional_conditioning, "window_masks", whole_masks_in_windows),
    "frame weights are applied from the last frame": (regional_conditioning, "_with_frame_strengths", reversed_frames),
}
# The ordinary patcher merges a stack into the weights, where only its sum shows; the order of a
# stack is observable where its adapters run one after another.
DYNAMIC_MUTATIONS = {
    "stacks are declared in the other order": (sys.modules[__name__], "group_of", reversed_stack),
}


def guarded(data, dynamic):
    rows = []
    try:
        all_checks(data, dynamic, rows)
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        rows.append({"case": f"raised after {len(rows)} checks", "error": f"{type(error).__name__}: {str(error)[:200]}",
                     "at": f"{os.path.basename(frame.filename)}:{frame.lineno}", "pass": False})
    return rows


def main(folder, mutations):
    os.makedirs(folder, exist_ok=True)
    data = tensors()
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    checkout = os.path.dirname(os.path.dirname(os.path.abspath(samplers.__file__)))
    head = subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    results = {"head": head, "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "steps": STEPS, "cfg": CFG, "tolerance": TOLERANCE,
               "latent": [1, CHANNELS, FRAMES, HEIGHT, WIDTH], "source_frames": SOURCE_FRAMES, "windows": WINDOWS, "patchers": {}}
    lines = [f"dinkster-inference {head}, torch {torch.__version__}, CUDA devices visible {torch.cuda.device_count()}"]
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
                for name, (owner, attribute, replacement) in {**MUTATIONS, **(DYNAMIC_MUTATIONS if dynamic else {})}.items():
                    with mock.patch.object(owner, attribute, replacement):
                        mutated = guarded(data, dynamic)
                    broken = [row["case"] for row in mutated if not row["pass"]]
                    results["mutations"][label][name] = broken
                    failed = failed or not broken
                    lines.append(f"MUTATION {name}: {len(broken)} checks fail" + ("" if broken else " (NOT DETECTED)"))
                    for case in broken:
                        lines.append(f"    {case}")
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    with torch.no_grad():
        sys.exit(main(sys.argv[1], "--mutations" in sys.argv))
