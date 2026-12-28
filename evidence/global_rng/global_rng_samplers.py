"""Which sampling paths draw from torch's global random stream.

For every sampler name of the library, the samplers that take noise options, and the
sampling pack's own sampler functions, on a small CPU (or CUDA) model:

- "disturbed": noise is prepared, the global stream is reseeded with another value, then
  the sampler runs. A result that differs from the undisturbed one came from a draw on the
  global stream.
- "prior state": the global stream is seeded with 1 or with 2 before noise is prepared.
  Where the two results differ, the result is no longer a function of the seed.

Runs against whichever dinkster-inference checkout is first on PYTHONPATH.
"""
import argparse
import json
import subprocess
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--device", default="cpu")
args = parser.parse_args()

try:
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_sampling import advanced_samplers
except ImportError:  # a library-only environment: the sampling pack's own sampler is left out
    advanced_samplers = None

import dinkster_inference.model_sampling as model_sampling
import dinkster_inference.sample as sample_module
import dinkster_inference.samplers as samplers
from dinkster_inference.model_patcher import ModelPatcher

DEVICE = torch.device(args.device)
SEED = 739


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


def latent():
    return torch.linspace(-1.0, 1.0, 4 * 8 * 8).reshape(1, 4, 8, 8)


MASK = (torch.arange(64).reshape(1, 1, 8, 8) % 2).float()


def sample(sampler, seed, prior=None, disturb=False, mask=None):
    """One sampling call as the nodes make it: noise from the seed, then the sampler."""
    if prior is not None:
        torch.manual_seed(prior)
    patcher = ModelPatcher(TinyModel(), DEVICE, torch.device("cpu"))
    source = latent()
    noise = sample_module.prepare_noise(source, SEED)
    if disturb:
        torch.manual_seed(999)
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {}]], [[None, {}]])
    guider.set_cfg(1.0)
    sigmas = samplers.calculate_sigmas(patcher.get_model_object("model_sampling"), "normal", 6)
    out = guider.sample(noise, source, sampler, sigmas, denoise_mask=mask, callback=None, disable_pbar=True, seed=seed)
    return noise, out.detach().cpu()


cases = [(name, lambda name=name: samplers.sampler_object(name), None) for name in samplers.SAMPLER_NAMES]
for name in ("euler", "heun", "dpm_2", "heunpp2"):
    cases.append((f"{name} s_churn=3", lambda name=name: samplers.ksampler(name, {"s_churn": 3.0}), None))
cases.append(("euler, inpaint option random, masked", lambda: samplers.ksampler("euler", inpaint_options={"random": True}), MASK))
cases.append(("euler, masked", lambda: samplers.sampler_object("euler"), MASK))
if advanced_samplers is not None:
    cases.append(("Sampler LCM Upscale node (scale 1.0)", lambda: advanced_samplers.SamplerLCMUpscale.execute(
        scale_ratio=1.0, scale_steps=-1, upscale_method="bislerp")["SAMPLER"], None))
cases.append(("Sampler LCM node", lambda: samplers.sampler_object("lcm"), None))

head = subprocess.run(["git", "-C", str(Path(samplers.__file__).parents[1]), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
results = {"library": samplers.__file__, "library_head": head, "device": str(DEVICE), "torch": torch.__version__, "cases": []}
print("library", head, "device", DEVICE)
for label, make, mask in cases:
    for seed_label, seed in (("seed passed", SEED), ("seed None", None)):
        row = {"sampler": label, "seed": seed_label}
        try:
            noise_a, plain = sample(make(), seed, prior=1, mask=mask)
            _, again = sample(make(), seed, prior=1, mask=mask)
            _, disturbed = sample(make(), seed, prior=1, disturb=True, mask=mask)
            noise_b, other_prior = sample(make(), seed, prior=2, mask=mask)
            row.update(finite=bool(torch.isfinite(plain).all()), repeatable=bool(torch.equal(plain, again)),
                       same_when_disturbed=bool(torch.equal(plain, disturbed)),
                       same_for_other_prior_state=bool(torch.equal(plain, other_prior)),
                       noise_same_for_other_prior_state=bool(torch.equal(noise_a, noise_b)),
                       noise_sum=float(noise_a.double().sum()))
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {str(error)[:160]}"
        results["cases"].append(row)
        print(json.dumps(row))
Path(args.out).write_text(json.dumps(results, indent=1), encoding="ascii")
