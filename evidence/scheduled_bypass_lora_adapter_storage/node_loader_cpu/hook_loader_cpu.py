"""Scheduled-LoRA hooks from the real Create Hook LoRA node on the dynamic patcher, on CPU.

The LoRA files are read by dinkster_models.hook_lora.CreateHookLoraModelOnly.execute as its
pack exports it, with the pack's inference boundary around it, and chained with prev_hooks:
LoRA A at +0.75, LoRA B at -0.25, alpha 1.5. The hook group goes on both conditionings and a
small flow model is sampled with CFGGuider.sample and euler, 12 steps, inside
torch.inference_mode() as a sampling node runs. The library gives a CPU caller the ordinary
patcher whenever a dynamic one is constructed or cloned; that one choice is switched off here,
so hooks run as bypass adapters. The files hold float64 matrices and the layers are float32,
so every use of a source matrix that is not served from a kept copy is a real conversion.

Counted at every model call: conversions of the LoRA source matrices
(model_management.cast_to returning a new tensor for one of them), their bytes, and the
converted copies the adapters keep afterwards.

Stages:
- node: how the node hands the matrices over (inference tensors or not, modes after the call,
  whether a second call returns the same source dict);
- own job: one sampling with no memory job around it; the sampling opens one of its own;
- job 1: one sampling inside a memory job opened here, which the sampling joins;
- job 2: two samplings inside one memory job, with one source matrix changed in place
  between them, inside inference mode;
- job 3: one sampling inside a new memory job, after the change;
- corrupt: the node on a file that is not safetensors.
Every output is compared with float64 weight math in which both LoRAs are merged at their
strengths, with the matrices as they are at that time.

Usage: python hook_loader_cpu.py <output folder>
       python hook_loader_cpu.py --compare <control folder> <corrected folder>
"""
import json
import os
import subprocess
import sys

import torch

if len(sys.argv) > 1 and sys.argv[1] == "--compare":
    folders = sys.argv[2:4]
    outputs = [torch.load(os.path.join(folder, "outputs.pt")) for folder in folders]
    lines, failed = [], sorted(outputs[0]) != sorted(outputs[1])
    for key in sorted(outputs[0]):
        same = key in outputs[1] and torch.equal(outputs[0][key], outputs[1][key])
        failed = failed or not same
        lines.append(f"{'PASS' if same else 'FAIL'} {key}: " + ("bit-identical" if same else "DIFFERENT"))
    lines.append("RESULT " + ("PASS" if not failed else "FAIL"))
    print("\n".join(lines))
    with open(os.path.join(folders[1], "compare_with_control.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    sys.exit(1 if failed else 0)

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dinkster_api.v1 import initialize_inference_process
from dinkster_assets import MountDef, MountTable
from safetensors.torch import save_file

initialize_inference_process()

import dinkster_inference.conds
import dinkster_inference.latent_formats
import dinkster_inference.memory_reservations as memory_reservations
import dinkster_inference.model_management as model_management
import dinkster_inference.model_patcher
import dinkster_inference.model_sampling
import dinkster_inference.ops
import dinkster_models  # the pack's export applies the inference boundary
from dinkster_inference import samplers
from dinkster_inference.k_diffusion import sampling as k_sampling
from dinkster_models import hook_lora
from dinkster_models.hook_lora import CreateHookLoraModelOnly

CPU = torch.device("cpu")
CFG = 2.0
CHANNELS, FRAMES, HEIGHT, WIDTH, HIDDEN, CONTEXT, WORDS = 4, 2, 3, 3, 8, 6, 5
LAYERS = {"embed": (HIDDEN, CHANNELS), "context": (HIDDEN, CONTEXT), "out": (CHANNELS, HIDDEN)}
RANKS = {"A": (3, 2, 2), "B": (2, 3, 1)}
STRENGTHS = {"A": 0.75, "B": -0.25}
ALPHA = 1.5
TOLERANCE = 5e-5  # float32 sampling against the float64 reference
SIGMAS = torch.linspace(1.0, 0.0, 13, dtype=torch.float64).float()
MATRICES = 2 * len(LAYERS) * len(RANKS)  # an up and a down matrix per layer and LoRA
CHANGED = ("A", "embed", "lora_up")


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
        self.diffusion_model = torch.nn.Module()
        for name, (out_features, in_features) in LAYERS.items():
            setattr(self.diffusion_model, name, ops.Linear(in_features, out_features, dtype=torch.float32))
        self.model_sampling = Sampling()
        self.model_config = SimpleNamespace(unet_config={})
        self.latent_format = dinkster_inference.latent_formats.LatentFormat()
        self.current_patcher = None
        self.latent_shapes = None
        self.after_call = None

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
        out = network_math(lambda name, value: getattr(self.diffusion_model, name)(value), x, timestep, c_crossattn)
        if self.after_call is not None:
            self.after_call(self)
        return out


def tensors(folder):
    generator = torch.Generator().manual_seed(2374)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator, dtype=torch.float64) * scale

    state = {}
    for name, (out_features, in_features) in LAYERS.items():
        state[f"diffusion_model.{name}.weight"] = randn(out_features, in_features, scale=0.3).float()
        state[f"diffusion_model.{name}.bias"] = randn(out_features, scale=0.3).float()
    directory = Path(folder) / "loras"
    directory.mkdir(parents=True, exist_ok=True)
    mounts = MountTable()
    mounts.add(MountDef(id="loras", path=directory), kind="model/lora")
    assets = {}
    for lora, ranks in RANKS.items():
        file = {}
        for (name, (out_features, in_features)), rank in zip(LAYERS.items(), ranks):
            # float64 on file: the float32 layers need a converted copy of every matrix
            file[f"diffusion_model.{name}.lora_up.weight"] = randn(out_features, rank, scale=0.4)
            file[f"diffusion_model.{name}.lora_down.weight"] = randn(rank, in_features, scale=0.4)
            file[f"diffusion_model.{name}.alpha"] = torch.tensor(ALPHA)
        save_file(file, str(directory / f"lora_{lora}.safetensors"))
        assets[lora] = mounts.bind_name(f"lora_{lora}.safetensors", "model/lora")
    (directory / "corrupt.safetensors").write_bytes(b"not a safetensors file" * 8)
    assets["corrupt"] = mounts.bind_name("corrupt.safetensors", "model/lora")
    return {"state": state, "assets": assets, "noise": randn(1, CHANNELS, FRAMES, HEIGHT, WIDTH).float(),
            "positive": randn(1, WORDS, CONTEXT).float(), "negative": randn(1, WORDS, CONTEXT).float()}


def reference(data, sources):
    """The library's euler on float64 weight math, the LoRAs merged at their strengths (none when sources is None)."""
    weights = {key: value.double() for key, value in data["state"].items()}
    for lora, source in (sources or {}).items():
        for name in LAYERS:
            up, down = source[f"diffusion_model.{name}.lora_up.weight"].double(), source[f"diffusion_model.{name}.lora_down.weight"].double()
            weights[f"diffusion_model.{name}.weight"] = weights[f"diffusion_model.{name}.weight"] + STRENGTHS[lora] * (ALPHA / down.shape[0]) * (up @ down)

    def predict(x, sigma, context):
        return network_math(lambda name, value: torch.nn.functional.linear(value, weights[f"diffusion_model.{name}.weight"], weights[f"diffusion_model.{name}.bias"]),
                            x, sigma, data[context].double())

    def model(x, sigma, **kwargs):
        cond, uncond = predict(x, sigma, "positive"), predict(x, sigma, "negative")
        return uncond + (cond - uncond) * CFG

    return k_sampling.sample_euler(model, data["noise"].double() * SIGMAS[0].double(), SIGMAS.double(), extra_args={}, disable=True)


def modes():
    return {"inference_mode": torch.is_inference_mode_enabled(), "grad_enabled": torch.is_grad_enabled()}


def main(folder):
    os.makedirs(folder, exist_ok=True)
    data = tensors(folder)
    execute = CreateHookLoraModelOnly.execute
    results = {
        "dinkster_inference_file": samplers.__file__,
        "dinkster_inference_head": subprocess.run(["git", "-C", os.path.dirname(samplers.__file__), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "dinkster_models_file": dinkster_models.__file__,
        "nodes_head": subprocess.run(["git", "-C", os.path.dirname(dinkster_models.__file__), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(),
        "strengths": STRENGTHS, "alpha": ALPHA, "steps": len(SIGMAS) - 1, "source_matrices": MATRICES,
        "node_execute_has_the_inference_boundary": bool(getattr(getattr(execute, "__func__", execute), "_dinkster_inference_boundary", False)),
    }
    checks, outputs = {}, {}

    # -- node
    before = modes()
    group_a = execute(lora_name=data["assets"]["A"], strength_model=STRENGTHS["A"])["HOOKS"]
    group = execute(lora_name=data["assets"]["B"], strength_model=STRENGTHS["B"], prev_hooks=group_a)["HOOKS"]
    again = execute(lora_name=data["assets"]["A"], strength_model=STRENGTHS["A"])["HOOKS"]
    sources = {"A": group.hooks[0].weights, "B": group.hooks[1].weights}
    matrices = {f"{lora} {key}": value for lora, source in sources.items() for key, value in source.items() if key.endswith(".weight")}
    results["node"] = {
        "hooks": len(group.hooks),
        "source_matrices": len(matrices),
        "source_matrices_that_are_inference_tensors": sum(1 for value in matrices.values() if value.is_inference()),
        "source_dtypes": sorted({str(value.dtype) for value in matrices.values()}),
        "second_call_returns_the_same_source_dict": again.hooks[0].weights is sources["A"],
        "chained_group_keeps_the_first_source_dict": group_a.hooks[0].weights is sources["A"],
        "modes_before": before, "modes_after": modes(),
        "resident_ram_bytes": {lora: hook_lora._ram_bytes(source) for lora, source in sources.items()},
    }
    checks["node leaves inference mode and grad as it found them"] = modes() == before
    checks["node returns the same source dict for the same file"] = results["node"]["second_call_returns_the_same_source_dict"]

    # -- sampling
    kind = dinkster_inference.model_patcher.ModelPatcherDynamic
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    cast_to = model_management.cast_to
    counter = {"conversions": 0, "bytes": 0}

    def counted(weight, *a, **k):
        out = cast_to(weight, *a, **k)
        if out is not weight and any(weight is matrix for matrix in matrices.values()):
            counter["conversions"] += 1
            counter["bytes"] += out.numel() * out.element_size()
        return out

    with mock.patch.object(aimdo.host_buffer, "HostBuffer", mock.MagicMock()), \
            mock.patch.object(kind, "__new__", lambda cls, *a, **k: object.__new__(cls)), \
            mock.patch.object(model_management, "cast_to", counted):
        model = Model()
        model.load_state_dict(data["state"], strict=False)
        patcher = kind(model, CPU, CPU)
        pristine = {key: value.clone() for key, value in model.state_dict().items()}
        calls = []

        def after_call(called):
            adapters = called.dynamic_hook_adapters
            calls.append({"conversions": counter["conversions"], "bytes": counter["bytes"], "copies_kept": len(adapters.device_weights),
                          "in_a_memory_job": memory_reservations.current() is not None})
            counter["conversions"] = counter["bytes"] = 0

        model.after_call = after_call

        def sample(hooked=True):
            del calls[:]
            counter["conversions"] = counter["bytes"] = 0
            guider = samplers.CFGGuider(patcher)
            options = {"hooks": group} if hooked else {}
            guider.set_conds([[data["positive"], dict(options)]], [[data["negative"], dict(options)]])
            guider.set_cfg(CFG)
            output = guider.sample(data["noise"].clone(), torch.zeros_like(data["noise"]), samplers.ksampler("euler"), SIGMAS, disable_pbar=True, seed=7)
            assert type(guider.model_patcher) is kind
            return output, {"model_calls": len(calls), "conversions_per_call": [call["conversions"] for call in calls],
                            "conversions": sum(call["conversions"] for call in calls), "bytes": sum(call["bytes"] for call in calls),
                            "copies_kept_after_each_call": [call["copies_kept"] for call in calls],
                            "every_call_in_a_memory_job": all(call["in_a_memory_job"] for call in calls)}

        def left():
            adapters = getattr(model, "dynamic_hook_adapters", None)
            return {"jobs_with_copies": len(adapters._jobs), "copies_outside_a_job": len(adapters._serial_weights),
                    "adapters_selected": sum(1 for name in LAYERS if adapters.selected(getattr(model.diffusion_model, name)) is not None),
                    "weights_as_loaded": all(torch.equal(model.state_dict()[key], value) for key, value in pristine.items())}

        def close(output, target):
            return float((output.double() - target).abs().max())

        with torch.inference_mode():
            plain, _ = sample(hooked=False)
        outputs["no hooks"] = plain
        results["no_hooks_max_abs_difference_from_reference"] = close(plain, reference(data, None))
        checks["no hooks: output matches the float64 reference"] = results["no_hooks_max_abs_difference_from_reference"] <= TOLERANCE
        hooked_reference = reference(data, sources)
        results["max_abs_difference_between_hooked_and_unhooked_references"] = float((hooked_reference - reference(data, None)).abs().max())

        stages = {}
        with torch.inference_mode():
            output, stats = sample()
        outputs["own job"] = output
        stages["own job"] = {**stats, "max_abs_difference_from_reference": close(output, hooked_reference), "left": left()}

        with torch.inference_mode(), memory_reservations.job():
            output, stats = sample()
        outputs["job 1"] = output
        stages["job 1"] = {**stats, "max_abs_difference_from_reference": close(output, hooked_reference), "left": left()}

        lora, layer, part = CHANGED
        changed = sources[lora][f"diffusion_model.{layer}.{part}.weight"]
        with torch.inference_mode(), memory_reservations.job():
            output, stats = sample()
            outputs["job 2, before the change"] = output
            stages["job 2, before the change"] = {**stats, "max_abs_difference_from_reference": close(output, hooked_reference)}
            version = None if changed.is_inference() else changed._version
            changed.add_(0.125)
            results["change"] = {"matrix": " ".join(CHANGED), "is_inference_tensor": changed.is_inference(),
                                 "version_before": version, "version_after": None if changed.is_inference() else changed._version}
            changed_reference = reference(data, sources)
            output, stats = sample()
            outputs["job 2, after the change"] = output
            stages["job 2, after the change"] = {**stats, "max_abs_difference_from_reference": close(output, changed_reference),
                                                "max_abs_difference_from_the_reference_before_the_change": close(output, hooked_reference)}
        stages["job 2, after the change"]["left"] = left()

        with torch.inference_mode(), memory_reservations.job():
            output, stats = sample()
        outputs["job 3"] = output
        stages["job 3"] = {**stats, "max_abs_difference_from_reference": close(output, changed_reference), "left": left()}
        results["stages"] = stages

    for name, stage in stages.items():
        checks[f"{name}: output matches the float64 reference"] = stage["max_abs_difference_from_reference"] <= TOLERANCE
        if "left" in stage:
            checks[f"{name}: nothing left afterwards"] = stage["left"] == {"jobs_with_copies": 0, "copies_outside_a_job": 0, "adapters_selected": 0, "weights_as_loaded": True}
    checks["job 2: the change is seen, not the matrix as first converted"] = stages["job 2, after the change"]["max_abs_difference_from_the_reference_before_the_change"] > 100 * TOLERANCE
    checks["every model call ran in a memory job"] = all(stage["every_call_in_a_memory_job"] for stage in stages.values())

    # -- corrupt
    before = modes()
    try:
        execute(lora_name=data["assets"]["corrupt"], strength_model=1.0)
        results["corrupt"] = {"raised": None}
    except Exception as error:
        results["corrupt"] = {"raised": type(error).__name__}
    results["corrupt"]["modes_after"] = modes()
    checks["corrupt file: the node raises and leaves the modes as it found them"] = results["corrupt"]["raised"] is not None and modes() == before
    try:
        results["corrupt"]["a_good_file_loads_afterwards"] = execute(lora_name=data["assets"]["A"], strength_model=1.0)["HOOKS"].hooks[0].weights is sources["A"]
    except Exception as error:
        results["corrupt"]["a_good_file_loads_afterwards"] = f"{type(error).__name__}: {str(error)[:200]}"
    checks["corrupt file: a good file still loads afterwards, from the same source dict"] = results["corrupt"]["a_good_file_loads_afterwards"] is True

    results["checks"] = checks
    failed = not all(checks.values())
    lines = [f"dinkster-inference {results['dinkster_inference_head']} at {results['dinkster_inference_file']}",
             f"dinkster_models {results['nodes_head']} at {results['dinkster_models_file']}",
             f"torch {torch.__version__}, CUDA devices visible {torch.cuda.device_count()}, inference boundary on the node: {results['node_execute_has_the_inference_boundary']}",
             f"node: {results['node']['source_matrices_that_are_inference_tensors']} of {results['node']['source_matrices']} source matrices are inference tensors; "
             f"same source dict on a second call: {results['node']['second_call_returns_the_same_source_dict']}",
             f"change of {results['change']['matrix']}: {results['change']}"]
    for name, stage in stages.items():
        lines.append(f"{name}: {stage['model_calls']} calls, {stage['conversions']} conversions, {stage['bytes']} bytes, per call {stage['conversions_per_call']}, "
                     f"copies kept after each call {stage['copies_kept_after_each_call']}, left {stage.get('left')}")
    lines.extend(f"{'PASS' if ok else 'FAIL'} {name}" for name, ok in checks.items())
    lines.append(f"RESULT {'PASS' if not failed else 'FAIL'}: {sum(checks.values())} of {len(checks)} checks")
    torch.save(outputs, os.path.join(folder, "outputs.pt"))
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
