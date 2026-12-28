"""Outputs of the samplers that draw noise during the steps without a noise sampler.

The four Karras samplers with churn and Sampler LCM Upscale, on a small model, for
ordinary and indexed initial noise. Each case is sampled serially, with unrelated draws
on torch's global streams before and after noise preparation, and as two calls running
in parallel threads. The serial outputs are saved so two checkouts compare value by
value. Runs against whichever dinkster-inference checkout and sampling pack are first on
PYTHONPATH.
"""
import argparse
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--device", default="cpu")
parser.add_argument("--tag", required=True)
parser.add_argument("--carry-generator", action="store_true",
                    help="prepare the noise from a generator of the call and hand it to sampling as noise_generator")
parser.add_argument("--shared-lcm-helper", action="store_true",
                    help="Sampler LCM Upscale draws through the library's step_noise_sampler instead of the pack's own")
args = parser.parse_args()

from dinkster_api.v1 import initialize_inference_process

initialize_inference_process()
from dinkster_sampling import advanced_samplers

import dinkster_inference.model_sampling as model_sampling
import dinkster_inference.sample as sample_module
import dinkster_inference.samplers as samplers
from dinkster_inference.model_patcher import ModelPatcher

if args.shared_lcm_helper:
    from dinkster_inference.k_diffusion import sampling as k_sampling

    advanced_samplers._step_noise_sampler = k_sampling.step_noise_sampler

DEVICE = torch.device(args.device)
SEED, OTHER_SEED = 739, 756
STEPS = 8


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

    def __init__(self, gate=None):
        super().__init__()
        self.current_patcher = CurrentPatcher()
        self.latent_format = LatentFormat()
        self.model_sampling = Sampling()
        self.latent_shapes = None
        self.gate = gate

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
        if self.gate is not None:
            # Parallel calls: both threads reach their first model call before either goes on, then
            # every call yields so their steps interleave.
            self.gate()
            time.sleep(0.005)
        return samples * 0.5


def latent(batch):
    return torch.linspace(-1.0, 1.0, batch * 4 * 8 * 8).reshape(batch, 4, 8, 8)


def unrelated_draws():
    torch.randn(5)
    torch.rand(3, device=DEVICE)
    torch.randn(7, device=DEVICE)


def sample(make, noise_inds, batch, seed=SEED, prior=1, draws_before=False, draws_between=False, gate=None):
    """One sampling call as the nodes make it: noise from the seed, then the sampler."""
    if prior is not None:
        torch.manual_seed(prior)
    if draws_before:
        unrelated_draws()
    patcher = ModelPatcher(TinyModel(gate), DEVICE, torch.device("cpu"))
    source = latent(batch)
    carried = {}
    if args.carry_generator:
        from dinkster_inference import sampling_seed

        carried["noise_generator"] = sampling_seed.generator(seed)
        noise = sample_module.prepare_noise(source, seed, noise_inds, generator=carried["noise_generator"])
    else:
        noise = sample_module.prepare_noise(source, seed, noise_inds)
    if draws_between:
        unrelated_draws()
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[None, {}]], [[None, {}]])
    guider.set_cfg(1.0)
    sigmas = samplers.calculate_sigmas(patcher.get_model_object("model_sampling"), "normal", STEPS)
    out = guider.sample(noise, source, make(), sigmas, denoise_mask=None, callback=None, disable_pbar=True, seed=seed, **carried)
    return noise, out.detach().cpu()


def parallel(make, noise_inds, batch):
    """Two calls with different seeds in two threads, their model calls interleaved."""
    barrier = threading.Barrier(2, timeout=30)
    waited = threading.local()

    def gate():
        if not getattr(waited, "done", False):
            waited.done = True
            barrier.wait()

    outputs, errors = {}, []

    def work(seed):
        try:
            outputs[seed] = sample(make, noise_inds, batch, seed=seed, prior=None, gate=gate)[1]
        except Exception as error:  # reported with the case
            errors.append(f"{type(error).__name__}: {error}")

    threads = [threading.Thread(target=work, args=(seed,)) for seed in (SEED, OTHER_SEED)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise RuntimeError("; ".join(errors))
    return outputs


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def lcm_upscale(scale):
    return lambda: advanced_samplers.SamplerLCMUpscale.execute(scale_ratio=scale, scale_steps=-1, upscale_method="bilinear")["SAMPLER"]


SAMPLERS = [(f"{name} s_churn=3", lambda name=name: samplers.ksampler(name, {"s_churn": 3.0})) for name in ("euler", "heun", "dpm_2", "heunpp2")]
SAMPLERS.append(("euler s_churn=3, churn only at sigma 1.5 and below", lambda: samplers.ksampler("euler", {"s_churn": 3.0, "s_tmax": 1.5})))
SAMPLERS.append(("LCM Upscale scale 1.0", lcm_upscale(1.0)))
SAMPLERS.append(("LCM Upscale scale 2.0", lcm_upscale(2.0)))
NOISE = [("ordinary", None, 2), ("indexed [0, 1]", [0, 1], 2), ("indexed [3, 5]", [3, 5], 2), ("indexed [5]", [5], 1)]


def head(path):
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


results = {"library": samplers.__file__, "library_head": head(Path(samplers.__file__).parents[1]),
           "sampling_pack": advanced_samplers.__file__, "sampling_pack_head": head(Path(advanced_samplers.__file__).parent),
           "device": str(DEVICE), "torch": torch.__version__, "steps": STEPS,
           "carry_generator": args.carry_generator, "shared_lcm_helper": args.shared_lcm_helper, "cases": []}
print("library", results["library_head"], "sampling pack", results["sampling_pack_head"], "device", DEVICE, "torch", torch.__version__)
tensors = {}
for sampler_label, make in SAMPLERS:
    for noise_label, noise_inds, batch in NOISE:
        label = f"{sampler_label} | {noise_label}"
        row = {"sampler": sampler_label, "noise": noise_label}
        try:
            noise, serial = sample(make, noise_inds, batch)
            _, again = sample(make, noise_inds, batch)
            _, other = sample(make, noise_inds, batch, seed=OTHER_SEED)
            _, other_prior = sample(make, noise_inds, batch, prior=2)
            _, before = sample(make, noise_inds, batch, draws_before=True)
            _, between = sample(make, noise_inds, batch, draws_between=True)
            both = parallel(make, noise_inds, batch)
            tensors[label] = {"noise": noise, "serial": serial, "serial_other_seed": other}
            row.update(sha256=digest(serial), noise_sha256=digest(noise), finite=bool(torch.isfinite(serial).all()),
                       repeatable=bool(torch.equal(serial, again)),
                       differs_for_other_seed=not torch.equal(serial, other),
                       same_for_other_prior_state=bool(torch.equal(serial, other_prior)),
                       same_with_unrelated_draws_before_noise=bool(torch.equal(serial, before)),
                       same_with_unrelated_draws_after_noise=bool(torch.equal(serial, between)),
                       parallel_equals_serial=[bool(torch.equal(both[SEED], serial)), bool(torch.equal(both[OTHER_SEED], other))])
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {str(error)[:200]}"
        results["cases"].append(row)
        print(json.dumps(row))
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
name = f"{args.device}_{args.tag}"
(out_dir / f"{name}.json").write_text(json.dumps(results, indent=1), encoding="ascii")
torch.save(tensors, out_dir / f"{name}.pt")
print("wrote", name)
