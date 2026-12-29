"""Apply LoRA rows on a dinkster-inference with and without the strength_curve module, CPU.

Runs the Apply LoRA node of the models pack found first on the path against the library found
first on the path, with real adapter files and a one-weight model, and writes for every case the
error or the predictions at a fixed list of sigmas, the number of adapter files read, and the
kind of keyframe group on every hook.

    python apply_lora_curve_support.py <out.json>
"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from dinkster_api.v1 import Curve, LocalAssetRef, Members, Record, initialize_inference_process
from safetensors.torch import save_file

import dinkster_inference  # noqa: E402

# dinkster_inference is a namespace package, so a second copy on the path would be merged with
# the installed one. A library given as a source root replaces the installed one whole.
LIBRARY_ROOT = os.environ.get("APPLY_LORA_LIBRARY_ROOT")
if LIBRARY_ROOT:
    dinkster_inference.__path__ = [str(Path(LIBRARY_ROOT) / "dinkster_inference")]
initialize_inference_process()
import dinkster_models.lora_file_loaders as loaders  # noqa: E402
from dinkster_inference import samplers  # noqa: E402
from dinkster_inference.model_patcher import ModelPatcher  # noqa: E402

CPU = torch.device("cpu")
BIG = float(2**24)
# percent 0 is sigma 10; 12 is above it; 6 comes back after 5
SIGMAS = [12.0, 10.0, 6.0, 5.0, 6.0, 2.0]


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
        self.diffusion_model[0].weight.data.fill_(BIG)
        self.current_patcher = None
        self.model_config = SimpleNamespace(unet_config={})
        self.model_sampling = SimpleNamespace(percent_to_sigma=lambda p: 10 * (1 - p))

    def apply_model(self, x, timestep, transformer_options):
        return self.diffusion_model(x.movedim(1, -1)).movedim(-1, 1)

    def memory_required(self, *args, **kwargs):
        return 0


def asset(folder, key, up):
    path = folder / f"{key}.safetensors"
    save_file({"diffusion_model.0.lora_up.weight": torch.tensor([[up]]),
               "diffusion_model.0.lora_down.weight": torch.ones(1, 1)}, path)
    resolver = SimpleNamespace(resolve_local=lambda binding: (path, None))
    return LocalAssetRef(str(path), path.name, path.stat().st_size, str(path), resolver=resolver)


def row(key, ref, gain, points):
    return Record(key, dict(lora_name=ref, strength_model=gain, strength_clip=0.0, curve=Curve(points, "step")))


def predictions(model, patcher):
    x = torch.tensor([[[[1.0, 2.0]]]])
    seen = []

    class Guider(samplers.CFGGuider):
        def outer_sample(self, noise, latent_image, sampler, sigmas, *args, **kwargs):
            samplers.process_conds(model, noise, self.conds, CPU)
            self.model_patcher.pre_run()
            try:
                for sigma in SIGMAS:
                    options = {**self.model_options, "transformer_options": {"sample_sigmas": sigmas}}
                    both = samplers.calc_cond_batch(model, list(self.conds.values()), x, torch.tensor([sigma]), options)
                    assert torch.equal(both[0], both[1])
                    seen.append([value.hex() for value in both[0].flatten().tolist()])
            finally:
                self.model_patcher.clean_hooks()
            return latent_image

    guider = Guider(patcher)
    guider.set_conds([[None, {}]], [[None, {}]])
    guider.sample(x, x, None, torch.tensor(SIGMAS + [0.0]))
    assert torch.equal(model.apply_model(x, None, {}), x * BIG)
    return seen


def main():
    out = Path(sys.argv[1])
    reads = []
    load_weights = loaders._load_weights

    def counted(ref, **kwargs):
        reads.append(Path(ref.name).name)
        return load_weights(ref, **kwargs)

    loaders._load_weights = counted
    with tempfile.TemporaryDirectory() as folder:
        a, b = asset(Path(folder), "A", BIG), asset(Path(folder), "B", 2.0)
        schedule = ((0.25, 0.0), (0.5, 2.0))
        cases = {
            "empty": [row("1", a, -1.0, ())],
            "ones": [row("1", a, -1.0, ((0.0, 1.0), (1.0, 1.0)))],
            "ones_from_25": [row("1", a, -1.0, ((0.25, 1.0),))],
            "two_rows_of_ones": [row("1", a, -1.0, ()), row("2", b, 0.25, ((0.0, 1.0), (1.0, 1.0)))],
            "scheduled": [row("1", a, -1.0, schedule)],
            "ones_then_scheduled": [row("1", a, -1.0, ()), row("2", b, 0.25, schedule)],
            "scheduled_then_ones": [row("1", a, -1.0, schedule), row("2", b, 0.25, ())],
            "scheduled_with_zero_strength": [row("1", b, 0.0, schedule)],
            "all_zero_schedule": [row("1", b, 0.25, ((0.25, 0.0),))],
        }
        results = {}
        for name, rows in cases.items():
            model = Model()
            source = ModelPatcher(model, CPU, CPU)
            reads.clear()
            entry = {}
            try:
                patched = loaders.ApplyLora.execute(model=source, loras=Members(rows))["MODEL"]
            except Exception as error:  # the error is the result
                entry["error"] = f"{type(error).__name__}: {error}"
            else:
                group = patched.get_attachment("model_hooks")
                entry["keyframe_groups"] = [f"{type(hook.hook_keyframe).__name__}:{len(hook.hook_keyframe.keyframes)}"
                                            for hook in (group.hooks if group else [])]
                entry["same_patcher_returned"] = patched is source
                entry["predictions"] = predictions(model, patched)
            entry["files_read"] = list(reads)
            results[name] = entry
    root = Path(samplers.__file__).parent
    outside = [name for name, module in sys.modules.items()
               if name.startswith("dinkster_inference.") and getattr(module, "__file__", None) and root not in Path(module.__file__).parents]
    assert not outside, outside
    report = {
        "library": str(root),
        "node": str(Path(loaders.__file__)),
        "strength_curve_found": importlib.util.find_spec("dinkster_inference.strength_curve") is not None,
        "supports_model_hooks": bool(getattr(samplers.CFGGuider, "supports_model_hooks", False)),
        "sigmas": SIGMAS,
        "cases": results,
    }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="ascii", newline="\n")


main()
