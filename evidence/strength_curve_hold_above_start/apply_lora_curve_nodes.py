"""The Apply LoRA node's model schedule through real sampler calls, on CPU.

Every case writes LoRA files, runs ApplyLora.execute on a small flow model and samples its
MODEL output with CFGGuider.sample and a real sampler, on the patcher a CPU caller is given
(hooks patch weights) and on the dynamic patcher (hooks run as bypass adapters). The library
gives a CPU caller the ordinary patcher whenever a dynamic one is constructed or cloned; for
the dynamic runs that one choice is switched off here, and nothing else is.

What reaches the model is measured at every model call:
- ordinary patcher: the layer weights at the call, solved for the strength of each LoRA;
- dynamic patcher: the multipliers of the adapters the dispatch runs at the call.

Two readings of a row's (position, multiplier) points are worked out here from the points alone:
- curve: the multiplier of the last point whose start sigma is at or above the call's sigma,
  the first point held from position 0, and 1 above the sigma of position 0;
- cursor: the multiplier the curve gives at the lowest sigma of any call so far, starting on
  the first point. This is what keyframes without guaranteed steps do.
A row without points keeps its strength. A row whose multipliers are all zero is dropped by
the node, so its LoRA never reaches the model.

--expect names the reading the node under test must show at every call. For the deterministic
samplers the output is also compared with the library's sampler function driven by float64
weight math with the LoRAs merged at the expected strengths at every call.

--wheel and --pack-wheel name the wheel files the environment was installed from; their
hashes are recorded, and where each module was imported from.

--endpoint-holds runs the cases of a first point after position 0 and of no points instead.
--hold-above-start changes the curve reading above the sigma of position 0 from 1 to the
first point's multiplier.

Usage: python apply_lora_curve_nodes.py <output folder> --expect curve|cursor [--wheel <path>] [--pack-wheel <path>]
                                        [--endpoint-holds] [--hold-above-start]
       python apply_lora_curve_nodes.py --compare <cursor folder> <curve folder>
       python apply_lora_curve_nodes.py --compare-outputs <folder> <folder>
"""
import hashlib
import json
import os
import subprocess
import sys

import torch

if len(sys.argv) > 1 and sys.argv[1] == "--compare":
    folders = sys.argv[2:4]
    outputs = [torch.load(os.path.join(folder, "outputs.pt")) for folder in folders]
    results = [json.load(open(os.path.join(folder, "results.json"), encoding="ascii")) for folder in folders]
    rows = {row["case"]: row for row in results[1]["rows"]}
    lines, failed = [f"cursor reading: {folders[0]} ({results[0]['nodes_head']})", f"curve reading: {folders[1]} ({results[1]['nodes_head']})"], False
    for key in sorted(outputs[0]):
        same = torch.equal(outputs[0][key], outputs[1][key])
        differ = rows[key]["calls_where_the_two_readings_differ"]
        ok = same == (differ == 0)
        failed = failed or not ok
        gap = float((outputs[0][key].double() - outputs[1][key].double()).abs().max())
        lines.append(f"{'PASS' if ok else 'FAIL'} {key}: calls where the readings differ {differ}; outputs "
                     + ("bit-identical" if same else f"differ, max abs {gap:.6g}"))
    failed = failed or sorted(outputs[0]) != sorted(outputs[1])
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    print("\n".join(lines))
    with open(os.path.join(folders[1], "compare_with_cursor.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    sys.exit(1 if failed else 0)

if len(sys.argv) > 1 and sys.argv[1] == "--compare-outputs":
    # two runs of the same cases: outputs must be the same bits exactly where the expected strengths are the same
    folders = sys.argv[2:4]
    outputs = [torch.load(os.path.join(folder, "outputs.pt")) for folder in folders]
    results = [json.load(open(os.path.join(folder, "results.json"), encoding="ascii")) for folder in folders]
    rows = [{row["case"]: row for row in one["rows"]} for one in results]
    lines, failed = [f"{folder} (library {one['dinkster_inference_head']}, nodes {one['nodes_head']})" for folder, one in zip(folders, results)], False
    for key in sorted(outputs[0]):
        same = torch.equal(outputs[0][key], outputs[1][key])
        expected = [rows[index][key]["expected_strengths_per_call"] for index in (0, 1)]
        differ = sum(1 for a, b in zip(*expected) if a != b)
        ok = same == (differ == 0)
        failed = failed or not ok
        gap = float((outputs[0][key].double() - outputs[1][key].double()).abs().max())
        lines.append(f"{'PASS' if ok else 'FAIL'} {key}: calls where the expected strengths differ {differ}; outputs "
                     + ("bit-identical" if same else f"differ, max abs {gap:.6g}"))
    failed = failed or sorted(outputs[0]) != sorted(outputs[1])
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    print("\n".join(lines))
    sys.exit(1 if failed else 0)

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dinkster_api.v1 import Curve, LocalAssetRef, Members, Record, initialize_inference_process
from safetensors.torch import save_file

import dinkster_inference

# dinkster_inference is a namespace package, so a second copy on the path would be merged with
# the installed one. A library given as a source root replaces the installed one whole.
if os.environ.get("APPLY_LORA_LIBRARY_ROOT"):
    dinkster_inference.__path__ = [os.path.join(os.environ["APPLY_LORA_LIBRARY_ROOT"], "dinkster_inference")]
initialize_inference_process()

import dinkster_inference.conds
import dinkster_inference.latent_formats
import dinkster_inference.model_patcher
import dinkster_inference.model_sampling
import dinkster_inference.ops
import dinkster_models
from dinkster_inference import samplers
from dinkster_inference.k_diffusion import sampling as k_sampling
from dinkster_models.lora_file_loaders import ApplyLora

CPU = torch.device("cpu")
CFG = 2.0
CHANNELS, FRAMES, HEIGHT, WIDTH, HIDDEN, CONTEXT, WORDS = 4, 2, 3, 3, 8, 6, 5
LAYERS = {"embed": (HIDDEN, CHANNELS), "context": (HIDDEN, CONTEXT), "out": (CHANNELS, HIDDEN)}
ALPHA = 1.5
TOLERANCE = 5e-5  # float32 sampling against the float64 reference
STRENGTH_TOLERANCE = 2e-6  # a strength solved from float32 weights
EIGHT = torch.linspace(1.0, 0.0, 9, dtype=torch.float64).float()
KARRAS = k_sampling.get_sigmas_karras(8, 0.02, 1.0)
ABOVE = torch.tensor([1.25, 1.0, 0.6, 1.1, 0.3, 0.0])
# A point in the middle of every interval of the 8 steps.
MID_STEPS = [(0.0, 1.0)] + [((step + 0.5) / 8, value) for step, value in enumerate((0.35, 0.9, -0.4, 0.6, 0.15, 1.2, 0.5, 0.8))]
# 64 points with different multipliers, so a return of a 64th of the range crosses one.
DENSE = [(index / 64, 0.2 + ((index * 37) % 64) / 64) for index in range(64)]
ZERO_FIRST = [(0.0, 0.0), (0.31, 0.9), (0.69, 0.0), (0.81, -0.5)]
DETERMINISTIC = ("euler", "heunpp2")

# name -> (sampler, sigmas, rows of (LoRA, signed model strength, points))
CASES = {
    "euler, 8 steps, a point in every step interval": ("euler", EIGHT, [("A", 0.8, MID_STEPS)]),
    "heunpp2, 8 steps, a point in every step interval": ("heunpp2", EIGHT, [("A", 0.8, MID_STEPS)]),
    "heunpp2, signed strength -0.8": ("heunpp2", EIGHT, [("A", -0.8, MID_STEPS)]),
    "heunpp2, first point after position 0": ("heunpp2", EIGHT, [("A", 0.8, [(0.31, 0.35), (0.69, 1.0)])]),
    "heunpp2, zero first point": ("heunpp2", EIGHT, [("A", 0.8, ZERO_FIRST)]),
    "heunpp2, all-zero schedule": ("heunpp2", EIGHT, [("A", 0.8, [(0.0, 0.0), (0.31, 0.0), (0.69, 0.0)])]),
    "heunpp2, empty schedule": ("heunpp2", EIGHT, [("A", 0.8, [])]),
    "heunpp2, scheduled A then constant B": ("heunpp2", EIGHT, [("A", 0.8, MID_STEPS), ("B", -0.6, [])]),
    "heunpp2, constant B then scheduled A": ("heunpp2", EIGHT, [("B", -0.6, []), ("A", 0.8, MID_STEPS)]),
    "dpmpp_2s_ancestral, 8 Karras steps, 64 points": ("dpmpp_2s_ancestral", KARRAS, [("A", 0.8, DENSE)]),
    "dpm_2_ancestral, 8 Karras steps, 64 points": ("dpm_2_ancestral", KARRAS, [("A", 0.8, DENSE)]),
    "exp_heun_2_x0, 8 Karras steps, 64 points": ("exp_heun_2_x0", KARRAS, [("A", 0.8, DENSE)]),
    "above position 0: euler at 1.25, 1.0, 0.6, 1.1, 0.3, zero first point": ("euler", ABOVE, [("A", 0.8, [(0.0, 0.0), (0.5, 0.7)])]),
    "above position 0: euler at 1.25, 1.0, 0.6, 1.1, 0.3, all-zero schedule": ("euler", ABOVE, [("A", 0.8, [(0.0, 0.0), (0.5, 0.0)])]),
}

# --endpoint-holds runs these instead: a first point after position 0, zero or not, and no points.
DELAYED_ZERO = [(0.3, 0.0), (0.55, 1.0)]
DELAYED_NONUNIT = [(0.3, 0.5), (0.8, 2.0)]
ENDPOINT_CASES = {
    "euler, delayed zero first point": ("euler", EIGHT, [("A", 0.8, DELAYED_ZERO)]),
    "heunpp2, delayed zero first point": ("heunpp2", EIGHT, [("A", 0.8, DELAYED_ZERO)]),
    "euler, delayed non-unit first point": ("euler", EIGHT, [("A", 0.8, DELAYED_NONUNIT)]),
    "heunpp2, delayed non-unit first point": ("heunpp2", EIGHT, [("A", 0.8, DELAYED_NONUNIT)]),
    "euler, empty curve": ("euler", EIGHT, [("A", 0.8, [])]),
    "heunpp2, empty curve": ("heunpp2", EIGHT, [("A", 0.8, [])]),
    "euler, the node's default curve of ones": ("euler", EIGHT, [("A", 0.8, [(0.0, 1.0), (1.0, 1.0)])]),
    "euler, delayed zero A then delayed non-unit B": ("euler", EIGHT, [("A", 0.8, DELAYED_ZERO), ("B", -0.6, DELAYED_NONUNIT)]),
    "euler, empty A then delayed zero B": ("euler", EIGHT, [("A", 0.8, []), ("B", -0.6, DELAYED_ZERO)]),
    "above position 0: euler at 1.25, 1.0, 0.6, 1.1, 0.3, delayed zero first point": ("euler", ABOVE, [("A", 0.8, DELAYED_ZERO)]),
    "above position 0: euler at 1.25, 1.0, 0.6, 1.1, 0.3, signed -0.8 with a delayed non-unit first point": ("euler", ABOVE, [("A", -0.8, DELAYED_NONUNIT)]),
    "above position 0: euler at 1.25, 1.0, 0.6, 1.1, 0.3, empty curve": ("euler", ABOVE, [("A", 0.8, [])]),
}
ENDPOINT_HOLDS = "--endpoint-holds" in sys.argv
HOLD_ABOVE_START = "--hold-above-start" in sys.argv
if ENDPOINT_HOLDS:
    CASES = ENDPOINT_CASES


def network_math(linear, x, sigma, context):
    hidden = linear("embed", x.movedim(1, -1)) + linear("context", context).mean(1).reshape(x.shape[0], 1, 1, 1, HIDDEN)
    hidden = torch.tanh(hidden) * (1.0 + sigma.reshape(-1, 1, 1, 1, 1))
    velocity = linear("out", hidden).movedim(-1, 1)
    return x - velocity * sigma.reshape(-1, 1, 1, 1, 1)


class Sampling(dinkster_inference.model_sampling.ModelSamplingDiscreteFlow, dinkster_inference.model_sampling.CONST):
    pass  # position 0 is sigma 1.0 and position p is sigma 1 - p


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ops = dinkster_inference.ops.manual_cast
        self.diffusion_model = torch.nn.Module()
        for name, (out_features, in_features) in LAYERS.items():
            setattr(self.diffusion_model, name, ops.Linear(in_features, out_features, dtype=torch.float32))
        self.model_sampling = Sampling()
        self.model_config = SimpleNamespace(unet_config={})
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

    def apply_model(self, x, timestep, c_crossattn=None, transformer_options={}, **kwargs):
        adapters = None
        state = getattr(self, "dynamic_hook_adapters", None)
        if state is not None:
            # per layer, the multipliers of the adapters the dispatch runs now, in the order it runs them
            selected = {name: state.selected(getattr(self.diffusion_model, name)) for name in LAYERS}
            adapters = {name: [float(entry[1].multiplier) for entry in one.adapters] for name, one in selected.items() if one is not None}
        weights = {name: getattr(self.diffusion_model, name).weight.detach().clone() for name in LAYERS}
        self.calls.append({"sigma": float(timestep[0]), "adapters": adapters, "weights": weights})
        return network_math(lambda name, value: getattr(self.diffusion_model, name)(value), x, timestep, c_crossattn)


def tensors(folder):
    generator = torch.Generator().manual_seed(2374)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator, dtype=torch.float64) * scale).float()

    state = {}
    for name, (out_features, in_features) in LAYERS.items():
        state[f"diffusion_model.{name}.weight"] = randn(out_features, in_features, scale=0.3)
        state[f"diffusion_model.{name}.bias"] = randn(out_features, scale=0.3)
    loras, assets = {}, {}
    for lora_name, ranks in (("A", (3, 2, 2)), ("B", (2, 3, 1))):
        loras[lora_name], file = {}, {}
        for (name, (out_features, in_features)), rank in zip(LAYERS.items(), ranks):
            up, down = randn(out_features, rank, scale=0.4), randn(rank, in_features, scale=0.4)
            loras[lora_name][name] = (ALPHA / rank) * (up.double() @ down.double())
            file[f"diffusion_model.{name}.lora_up.weight"] = up
            file[f"diffusion_model.{name}.lora_down.weight"] = down
            file[f"diffusion_model.{name}.alpha"] = torch.tensor(ALPHA)
        path = Path(folder) / f"lora_{lora_name}.safetensors"
        save_file(file, path)
        resolver = SimpleNamespace(resolve_local=lambda binding, path=path: (path, None))
        assets[lora_name] = LocalAssetRef(str(path), path.name, path.stat().st_size, str(path), resolver=resolver)
    return {"state": state, "loras": loras, "assets": assets, "noise": randn(1, CHANNELS, FRAMES, HEIGHT, WIDTH),
            "positive": randn(1, WORDS, CONTEXT), "negative": randn(1, WORDS, CONTEXT)}


def curve_at(points, sigma):
    """The curve's multiplier at a sigma: 1 above the sigma of position 0, the first point held from position 0."""
    ordered = sorted(points, key=lambda point: point[0])
    # --hold-above-start: the first point's multiplier also above the sigma of position 0
    value = ordered[0][1] if HOLD_ABOVE_START and ordered else 1.0
    for position, multiplier in ordered:
        if sigma <= (1.0 if position == ordered[0][0] else 1.0 - position):
            value = multiplier
    return value


def expected_strengths(rows, sigmas, reading):
    """Per model call, the strength of every LoRA of the rows."""
    out, lowest = [], 1.0
    for sigma in sigmas:
        lowest = min(lowest, sigma)
        one = {"A": 0.0, "B": 0.0}
        for lora, base, points in rows:
            if not points:
                one[lora] += base
            elif any(multiplier for _, multiplier in points):
                one[lora] += base * curve_at(points, sigma if reading == "curve" else lowest)
        out.append(one)
    return out


def reference(data, sampler, sigmas, rows, reading):
    """The library's sampler function on float64 weight math. Returns the output and the sigma of every model call."""
    weights0 = {key: value.double() for key, value in data["state"].items()}
    calls = []

    def predict(x, sigma, context, strengths):
        weights = {key: value.clone() for key, value in weights0.items()}
        for lora, strength in strengths.items():
            for name, delta in data["loras"][lora].items():
                weights[f"diffusion_model.{name}.weight"] += strength * delta
        return network_math(lambda name, value: torch.nn.functional.linear(value, weights[f"diffusion_model.{name}.weight"], weights[f"diffusion_model.{name}.bias"]),
                            x, sigma, data[context].double())

    def model(x, sigma, **kwargs):
        calls.append(float(sigma[0]))
        strengths = expected_strengths(rows, calls, reading)[-1]
        cond, uncond = predict(x, sigma, "positive", strengths), predict(x, sigma, "negative", strengths)
        return uncond + (cond - uncond) * CFG

    function = getattr(k_sampling, f"sample_{sampler}")
    return function(model, data["noise"].double() * sigmas[0].double(), sigmas.double(), extra_args={}, disable=True), calls


def make_patcher(data, dynamic):
    model = Model()
    model.load_state_dict(data["state"], strict=False)
    if not dynamic:
        return dinkster_inference.model_patcher.ModelPatcher(model, CPU, CPU)
    return dinkster_inference.model_patcher.ModelPatcherDynamic(model, CPU, CPU)


def solved_strengths(data, weights):
    """The strengths of LoRA A and B that give the weights of a call, and what they leave unexplained."""
    columns = torch.stack([torch.cat([data["loras"][lora][name].flatten() for name in LAYERS]) for lora in ("A", "B")], dim=1)
    target = torch.cat([(weights[name].double() - data["state"][f"diffusion_model.{name}.weight"].double()).flatten() for name in LAYERS])
    solution = torch.linalg.lstsq(columns, target.unsqueeze(1)).solution.squeeze(1)
    return {"A": float(solution[0]), "B": float(solution[1])}, float((columns @ solution - target).abs().max())


def run(data, sampler, sigmas, rows, dynamic):
    patcher = make_patcher(data, dynamic)
    model = patcher.model
    before = {key: value.clone() for key, value in model.state_dict().items()}
    members = Members([Record(str(index + 1), {"lora_name": data["assets"][lora], "strength_model": base, "strength_clip": 0.0,
                                                "curve": Curve(tuple(points), "step")})
                       for index, (lora, base, points) in enumerate(rows)])
    output_model = ApplyLora.execute(model=patcher, loras=members)["MODEL"]
    guider = samplers.CFGGuider(output_model)
    guider.set_conds([[data["positive"], {}]], [[data["negative"], {}]])
    guider.set_cfg(CFG)
    output = guider.sample(data["noise"].clone(), torch.zeros_like(data["noise"]), samplers.ksampler(sampler), sigmas, disable_pbar=True, seed=7)
    after = model.state_dict()
    restored = all(torch.equal(after[key], value) for key, value in before.items())
    if dynamic:
        restored = restored and all(model.dynamic_hook_adapters.selected(getattr(model.diffusion_model, name)) is None for name in LAYERS)
    return {"output": output, "calls": model.calls, "restored": bool(restored), "model_returned_unchanged": output_model is patcher,
            "sampled_on": type(guider.model_patcher).__name__}


def check(data, name, dynamic, expect, rows_out, outputs):
    sampler, sigmas, rows = CASES[name]
    result = run(data, sampler, sigmas, rows, dynamic)
    key = f"{'dynamic' if dynamic else 'ordinary'} | {name}"
    outputs[key] = result["output"]
    call_sigmas = [call["sigma"] for call in result["calls"]]
    wanted = expected_strengths(rows, call_sigmas, expect)
    other = expected_strengths(rows, call_sigmas, "cursor" if expect == "curve" else "curve")
    row = {
        "case": key,
        "model_calls": len(call_sigmas),
        "calls_above_an_earlier_sigma": sum(1 for index, sigma in enumerate(call_sigmas) if sigma > min(call_sigmas[:index + 1])),
        "calls_above_the_sigma_of_position_0": sum(1 for sigma in call_sigmas if sigma > 1.0),
        "calls_where_the_two_readings_differ": sum(1 for a, b in zip(wanted, other) if a != b),
        "calls_with_lora_A_off": sum(1 for one in wanted if one["A"] == 0.0),
        "strength_of_A_first_calls": [round(one["A"], 6) for one in wanted[:6]],
        "model_returned_unchanged": result["model_returned_unchanged"],
        "sampled_on": result["sampled_on"],
        "restored": result["restored"],
    }
    row["call_sigmas"] = [round(sigma, 6) for sigma in call_sigmas]
    row["expected_strengths_per_call"] = [[round(one["A"], 6), round(one["B"], 6)] for one in wanted]
    ok = result["restored"] and result["sampled_on"] == ("ModelPatcherDynamic" if dynamic else "ModelPatcher")
    if dynamic:
        # the adapters of a layer run in row order; a LoRA at strength 0 runs no adapter
        order = [lora for lora, _, points in rows if not points or any(multiplier for _, multiplier in points)]
        seen = [call["adapters"].get("embed", []) for call in result["calls"]]
        lists = [[one[lora] for lora in order if one[lora] != 0.0] for one in wanted]
        row["adapter_multipliers_are_the_expected_strengths_at_every_call"] = len(seen) == len(lists) and all(
            len(a) == len(b) and all(abs(x - y) <= 1e-12 for x, y in zip(a, b)) for a, b in zip(seen, lists))
        ok = ok and row["adapter_multipliers_are_the_expected_strengths_at_every_call"]
    else:
        solved = [solved_strengths(data, call["weights"]) for call in result["calls"]]
        row["max_abs_difference_of_solved_strengths"] = max(abs(strengths[lora] - one[lora]) for (strengths, _), one in zip(solved, wanted) for lora in ("A", "B"))
        row["max_abs_weight_left_unexplained"] = max(left for _, left in solved)
        ok = ok and row["max_abs_difference_of_solved_strengths"] <= STRENGTH_TOLERANCE and row["max_abs_weight_left_unexplained"] <= STRENGTH_TOLERANCE
    if sampler in DETERMINISTIC:
        target, reference_sigmas = reference(data, sampler, sigmas, rows, expect)
        other_target, _ = reference(data, sampler, sigmas, rows, "cursor" if expect == "curve" else "curve")
        row["calls_at_the_reference_sigmas"] = [round(sigma, 6) for sigma in call_sigmas] == [round(sigma, 6) for sigma in reference_sigmas]
        row["max_abs_difference_from_reference"] = float((result["output"].double() - target).abs().max())
        row["max_abs_difference_between_the_references_of_the_two_readings"] = float((target - other_target).abs().max())
        ok = ok and row["calls_at_the_reference_sigmas"] and row["max_abs_difference_from_reference"] <= TOLERANCE
    row["pass"] = bool(ok)
    rows_out.append(row)


def head_of(module_file, levels):
    folder = os.path.abspath(module_file)
    for _ in range(levels):
        folder = os.path.dirname(folder)
    done = subprocess.run(["git", "-C", folder, "rev-parse", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 and "site-packages" not in module_file else "installed, not a checkout"


def sha256_of(wheel):
    return hashlib.sha256(open(wheel, "rb").read()).hexdigest() if wheel else None


def main(folder, expect, wheel, pack_wheel):
    os.makedirs(folder, exist_ok=True)
    data = tensors(folder)
    import importlib.metadata as metadata
    results = {
        "expect": expect,
        "dinkster_inference_file": samplers.__file__,
        "dinkster_inference_version": metadata.version("dinkster-inference"),
        "dinkster_inference_head": head_of(samplers.__file__, 2),
        "dinkster_inference_wheel": os.path.basename(wheel) if wheel else None,
        "dinkster_inference_wheel_sha256": sha256_of(wheel),
        "dinkster_models_file": dinkster_models.__file__,
        "dinkster_models_version": metadata.version("dinkster-models"),
        "dinkster_models_wheel": os.path.basename(pack_wheel) if pack_wheel else None,
        "dinkster_models_wheel_sha256": sha256_of(pack_wheel),
        "nodes_head": head_of(dinkster_models.__file__, 5),
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "cfg": CFG,
        "cases": {name: {"sampler": sampler, "sigmas": [round(float(sigma), 6) for sigma in sigmas],
                         "rows": [{"lora": lora, "strength_model": base, "points": points} for lora, base, points in rows]}
                  for name, (sampler, sigmas, rows) in CASES.items()},
        "rows": [],
    }
    lines = [f"dinkster-inference {results['dinkster_inference_version']} at {results['dinkster_inference_file']} ({results['dinkster_inference_head']})",
             f"wheel {results['dinkster_inference_wheel']} sha256 {results['dinkster_inference_wheel_sha256']}",
             f"dinkster_models at {results['dinkster_models_file']} ({results['nodes_head']})",
             f"wheel {results['dinkster_models_wheel']} sha256 {results['dinkster_models_wheel_sha256']}",
             f"torch {torch.__version__}, CUDA devices visible {torch.cuda.device_count()}, expected reading: {expect}"]
    outputs, failed = {}, False
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    kind = dinkster_inference.model_patcher.ModelPatcherDynamic
    with mock.patch.object(aimdo.host_buffer, "HostBuffer", mock.MagicMock()):
        for label, dynamic in (("ordinary patcher (hooks patch weights)", False), ("dynamic patcher (hooks run as bypass adapters)", True)):
            lines.append(f"== {label}")
            for name in CASES:
                rows = []
                try:
                    # a dynamic patcher stays dynamic on CPU, also when the node clones it
                    with mock.patch.object(kind, "__new__", (lambda cls, *a, **k: object.__new__(cls)) if dynamic else kind.__new__):
                        check(data, name, dynamic, expect, rows, outputs)
                except Exception as error:
                    rows.append({"case": f"{'dynamic' if dynamic else 'ordinary'} | {name}", "error": f"{type(error).__name__}: {str(error)[:300]}", "pass": False})
                for row in rows:
                    results["rows"].append(row)
                    failed = failed or not row["pass"]
                    detail = "; ".join(f"{key}={value}" for key, value in row.items() if key not in ("case", "pass"))
                    lines.append(f"{'PASS' if row['pass'] else 'FAIL'} {row['case']}: {detail}")
    passed = sum(1 for row in results["rows"] if row["pass"])
    lines.append(f"RESULT {'PASS' if not failed else 'FAIL'}: {passed} of {len(results['rows'])} checks")
    torch.save(outputs, os.path.join(folder, "outputs.pt"))
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    print(lines[-1])
    return 1 if failed else 0


if __name__ == "__main__":
    arguments = sys.argv[1:]
    wheel = arguments[arguments.index("--wheel") + 1] if "--wheel" in arguments else None
    pack_wheel = arguments[arguments.index("--pack-wheel") + 1] if "--pack-wheel" in arguments else None
    with torch.no_grad():
        sys.exit(main(arguments[0], arguments[arguments.index("--expect") + 1], wheel, pack_wheel))
