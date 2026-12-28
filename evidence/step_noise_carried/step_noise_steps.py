"""Where a sampling call of two checkouts first differs: the initial noise, or a draw during the steps.

Records, per case, a digest of the initial noise and of the latent the sampler reports at
every step, on the CPU. `--compare a.json b.json` prints which of them are equal. Runs
against whichever dinkster-inference checkout and sampling pack are first on PYTHONPATH.
The cases and the small model are those of step_noise_outputs.py, plus a latent of two
tensors.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--out")
parser.add_argument("--tag")
parser.add_argument("--compare", nargs=2)
parser.add_argument("--carry-generator", action="store_true",
                    help="prepare the noise from a generator of the call and hand it to sampling as noise_generator")
parser.add_argument("--shared-lcm-helper", action="store_true",
                    help="Sampler LCM Upscale draws through the library's step_noise_sampler instead of the pack's own")
args = parser.parse_args()

if args.compare:
    a, b = (json.loads(Path(p).read_text()) for p in args.compare)
    print(f"{a['tag']} {a['library_head'][:8]} pack {a['sampling_pack_head'][:8]} against {b['tag']} {b['library_head'][:8]} pack {b['sampling_pack_head'][:8]}, "
          f"device {a['device']}, CUDA devices visible {a['cuda_devices']} and {b['cuda_devices']}")
    print("case | initial noise equal | steps with equal latent | first step that differs | steps that draw noise | final equal")
    for label, x in a["cases"].items():
        y = b["cases"][label]
        if "error" in x or "error" in y:
            print(f"{label} | error: {x.get('error') or y.get('error')}")
            continue
        equal = [p == q for p, q in zip(x["steps"], y["steps"])]
        first = next((i for i, e in enumerate(equal) if not e), None)
        print(f"{label} | {x['noise'] == y['noise']} | {sum(equal)} of {len(equal)} | {first} | {x['drawing_steps']} | {x['final'] == y['final']}")
    sys.exit(0)

import torch
from dinkster_api.v1 import initialize_inference_process

initialize_inference_process()
import subprocess

from dinkster_sampling import advanced_samplers

import dinkster_inference.model_sampling as model_sampling
import dinkster_inference.nested_tensor as nested_tensor
import dinkster_inference.sample as sample_module
import dinkster_inference.samplers as samplers
from dinkster_inference.model_patcher import ModelPatcher

if args.shared_lcm_helper:
    from dinkster_inference.k_diffusion import sampling as k_sampling

    advanced_samplers._step_noise_sampler = k_sampling.step_noise_sampler

assert torch.cuda.device_count() == 0, "a CUDA device is visible"
DEVICE = torch.device("cpu")
SEED, STEPS = 739, 8


class LatentFormat:
    latent_channels = 4
    spacial_downscale_ratio = 8
    temporal_downscale_ratio = 1
    latent_dimensions = 2

    def fix_empty_latent(self, samples):
        return samples


class Sampling(model_sampling.ModelSamplingDiscrete, model_sampling.EPS):
    pass


class CurrentPatcher:
    def prepare_state(self, *a):
        pass

    def prepare_hook_patches_current_keyframe(self, *a):
        pass

    def get_free_memory(self, *a):
        return 1e30

    def apply_hooks(self, *a, **k):
        return {}


class TinyModel(torch.nn.Module):
    """Returns half its input as the denoised prediction."""

    def __init__(self):
        super().__init__()
        self.current_patcher = CurrentPatcher()
        self.latent_format = LatentFormat()
        self.model_sampling = Sampling()
        self.latent_shapes = None

    def get_dtype(self):
        return torch.float32

    def get_writable_model(self, *a):
        return None

    def memory_required(self, *a, **k):
        return 0

    def process_latent_in(self, samples):
        return samples

    def process_latent_out(self, samples):
        return samples

    def extra_conds(self, **k):
        return {}

    def extra_conds_shapes(self, **k):
        return {}

    def scale_latent_inpaint(self, *, sigma, noise, latent_image, **k):
        return self.model_sampling.noise_scaling(sigma.reshape([sigma.shape[0]] + [1] * (noise.ndim - 1)), noise, latent_image)

    def apply_model(self, samples, sigma, **k):
        return samples * 0.5


def digest(value):
    tensors = value.unbind() if getattr(value, "is_nested", False) else [value]
    h = hashlib.sha256()
    for tensor in tensors:
        # the raw bytes, also for dtypes numpy does not have
        h.update(tensor.detach().cpu().contiguous().flatten().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def plain(batch):
    return torch.linspace(-1.0, 1.0, batch * 4 * 8 * 8).reshape(batch, 4, 8, 8)


def two_tensors(batch):
    return nested_tensor.NestedTensor((plain(batch), torch.linspace(-1.0, 1.0, batch * 4 * 6).reshape(batch, 4, 1, 6)))


def sample(make, source, noise_inds):
    torch.manual_seed(1)
    patcher = ModelPatcher(TinyModel(), DEVICE, torch.device("cpu"))
    carried = {}
    if args.carry_generator:
        from dinkster_inference import sampling_seed

        carried["noise_generator"] = sampling_seed.generator(SEED)
        noise = sample_module.prepare_noise(source, SEED, noise_inds, generator=carried["noise_generator"])
    else:
        noise = sample_module.prepare_noise(source, SEED, noise_inds)
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {}]], [[None, {}]])
    guider.set_cfg(1.0)
    sigmas = samplers.calculate_sigmas(patcher.get_model_object("model_sampling"), "normal", STEPS)
    steps = []
    out = guider.sample(noise, source, make(), sigmas, denoise_mask=None, callback=lambda step, x0, x, total: steps.append(digest(x)),
                        disable_pbar=True, seed=SEED, **carried)
    return digest(noise), steps, digest(out), [float(s) for s in sigmas]


def lcm_upscale(scale):
    return lambda: advanced_samplers.SamplerLCMUpscale.execute(scale_ratio=scale, scale_steps=-1, upscale_method="bilinear")["SAMPLER"]


SAMPLERS = [(f"{name} s_churn=3", lambda name=name: samplers.ksampler(name, {"s_churn": 3.0}), "every step") for name in ("euler", "heun", "dpm_2", "heunpp2")]
SAMPLERS.append(("euler s_churn=3, churn only at sigma 1.5 and below", lambda: samplers.ksampler("euler", {"s_churn": 3.0, "s_tmax": 1.5}), "sigma 1.5 and below"))
SAMPLERS.append(("LCM Upscale scale 1.0", lcm_upscale(1.0), "every step but the last"))
NOISE = [("ordinary", plain, None, 2), ("indexed [0, 1]", plain, [0, 1], 2), ("indexed [3, 5]", plain, [3, 5], 2), ("indexed [5]", plain, [5], 1),
         ("two tensors", two_tensors, None, 2),
         # prepare_noise draws float32 and casts to the latent's dtype; the guider casts the noise back to float32
         ("ordinary, bfloat16 latent", lambda batch: plain(batch).to(torch.bfloat16), None, 2),
         ("ordinary, float16 latent", lambda batch: plain(batch).to(torch.float16), None, 2),
         ("indexed [0, 1], bfloat16 latent", lambda batch: plain(batch).to(torch.bfloat16), [0, 1], 2)]


def head(path):
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


results = {"tag": args.tag, "library_head": head(Path(samplers.__file__).parents[1]), "sampling_pack_head": head(Path(advanced_samplers.__file__).parent),
           "device": str(DEVICE), "cuda_devices": torch.cuda.device_count(), "torch": torch.__version__, "cases": {}}
print("library", results["library_head"], "pack", results["sampling_pack_head"], "CUDA devices visible", results["cuda_devices"])
for sampler_label, make, drawing in SAMPLERS:
    for noise_label, build, noise_inds, batch in NOISE:
        label = f"{sampler_label} | {noise_label}"
        try:
            noise, steps, final, sigmas = sample(make, build(batch), noise_inds)
            results["cases"][label] = {"noise": noise, "steps": steps, "final": final, "sigmas": sigmas, "drawing_steps": drawing}
        except Exception as error:
            results["cases"][label] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
        print(label, results["cases"][label].get("error", "ok"))
Path(args.out).write_text(json.dumps(results, indent=1), encoding="ascii")
