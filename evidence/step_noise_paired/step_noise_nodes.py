"""Outputs of the sampling nodes for samplers that draw noise during the steps, on the CPU.

Sampler Custom, K Sampler and Sampler Custom Advanced on a small model, for ordinary and
indexed initial noise and for latents kept in float32, float16 and bfloat16. Every case is
run serially, repeated, with another seed, with unrelated draws on torch's global stream
before the node and inside every model call, and as two node calls in parallel threads
whose model calls interleave. The serial outputs are saved so two checkouts compare value
by value. Runs against whichever dinkster-inference and sampling pack python imports: a
checkout first on PYTHONPATH, or the installed distribution, whose version, wheel and
location are recorded.

Sampler Custom Advanced is also run twice from one Random Noise value and one guider, as
when one noise source feeds two sampler nodes: the second sampling has to equal the first.
It is run again as two samplings from one Random Noise value in parallel threads whose model
calls interleave, each on a model and guider of its own: each has to equal one sampling alone.

Sampler Custom Advanced is last run from noise sources that give noise and offer no
generator: Disable Noise, VOID Warped Noise Source and a class of another pack. For every
Sampler Custom Advanced case the guider records whether a generator arrived with the call.
Disable Noise and VOID Warped Noise Source carry seed 0 whatever the case seed is, so noise
drawn during the steps is the same for both case seeds; with Disable Noise nothing else
depends on the seed and the output does not change with it.

Usage: step_noise_nodes.py --out <directory> --tag <name>
       step_noise_nodes.py --compare <directory> <main tag> <tag>
"""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--out")
parser.add_argument("--tag")
parser.add_argument("--compare", nargs=3)
args = parser.parse_args()

FLAGS = (("repeatable", "repeat"), ("differs_for_other_seed", "seed changes it"), ("same_for_other_prior_state", "prior global state"),
         ("same_with_global_draws_before", "global draws before"), ("same_with_global_draws_in_model_calls", "global draws in model calls"),
         ("leaves_global_stream", "global stream left alone"), ("parallel_equals_serial", "parallel"))

if args.compare:
    directory, main_tag, tag = args.compare
    directory = Path(directory)
    main_rows = json.loads((directory / f"nodes_{main_tag}.json").read_text())
    rows = json.loads((directory / f"nodes_{tag}.json").read_text())
    main_tensors, tensors = torch.load(directory / f"nodes_{main_tag}.pt"), torch.load(directory / f"nodes_{tag}.pt")
    for name, data in ((main_tag, main_rows), (tag, rows)):
        print(f"{name}: inference {data['library']}, sampling pack {data['sampling_pack_head']}, torch {data['torch']}, CUDA devices visible {data['cuda_devices']}")
    print("holds: " + "; ".join(short for _, short in FLAGS))
    for name, data, reference in ((main_tag, main_rows, None), (tag, rows, main_tensors)):
        print()
        print(f"== {name}")
        groups = {}
        for row in data["cases"]:
            label = row["label"]
            if "error" in row:
                key = ("ERROR " + row["error"], "")
            else:
                held = ", ".join(short if row[key] else f"NOT {short}" for key, short in FLAGS)
                for key, short in (("second_sampling_equals_first", "second sampling equals first"),
                                   ("each_sampling_equals_one_alone", "each sampling equals one alone")):
                    if key in row:
                        held += f", {short}" if row[key] else f", NOT {short}"
                if "generator_handed_on" in row:
                    held += f"; generator handed to the guider: {row['generator_handed_on']}"
                verdict = ""
                if reference is not None:
                    ours, theirs = tensors[label], reference.get(label)
                    if theirs is None:
                        verdict = "no value on main"
                    else:
                        same = torch.equal(ours["serial"], theirs["serial"]) and torch.equal(ours["other_seed"], theirs["other_seed"])
                        verdict = "EQUAL main" if same else "DIFFERS from main"
                key = (verdict, held)
            groups.setdefault(key, []).append(label)
        for (verdict, held), labels in groups.items():
            print(f"  {len(labels)} cases{': ' + verdict if verdict else ''}; hold: {held}")
            for label in labels:
                print("     ", label)
    sys.exit(0)

from dinkster_api.v1 import initialize_inference_process

initialize_inference_process()
from dinkster_sampling import advanced_samplers, custom_sampling, noise as noise_nodes, standard_sampling
from dinkster_void import void_conditioning

import dinkster_inference.model_sampling as model_sampling
import dinkster_inference.samplers as samplers
from dinkster_inference.model_patcher import ModelPatcher

assert torch.cuda.device_count() == 0, "a CUDA device is visible"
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

    def __init__(self, gate=None, global_draws=False):
        super().__init__()
        self.current_patcher = CurrentPatcher()
        self.latent_format = LatentFormat()
        self.model_sampling = Sampling()
        self.latent_shapes = None
        self.gate = gate
        self.global_draws = global_draws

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
        if self.global_draws:
            torch.randn(5)
        return samples * 0.5


CONDITIONING = [[None, {}]]


def latent(batch, kept, batch_index):
    source = {"samples": torch.linspace(-1.0, 1.0, batch * 4 * 8 * 8).reshape(batch, 4, 8, 8).to(kept)}
    if batch_index is not None:
        source["batch_index"] = batch_index
    return source


def sigmas_for(patcher):
    return samplers.calculate_sigmas(patcher.get_model_object("model_sampling"), "normal", STEPS)


def sampler_custom(make):
    def run(patcher, source, seed):
        return custom_sampling.SamplerCustom.execute(
            model=patcher, add_noise=True, noise_seed=seed, cfg=1.0, positive=CONDITIONING, negative=CONDITIONING,
            sampler=make(), sigmas=sigmas_for(patcher), latent_image=source)["output"]["samples"]
    return run


HANDED_ON = []


class RecordingGuider(samplers.CFGGuider):
    """Records whether a generator arrived with the sampling call, and samples as its base does."""

    def sample(self, *a, **k):
        HANDED_ON.append("noise_generator" in k)
        return super().sample(*a, **k)


def guider_for(patcher):
    guider = RecordingGuider(patcher)
    guider.set_conds(CONDITIONING, CONDITIONING)
    guider.set_cfg(1.0)
    return guider


def random_noise(source, seed):
    return noise_nodes.RandomNoise.execute(noise_seed=seed)["NOISE"]


def disable_noise(source, seed):
    return noise_nodes.DisableNoise.execute()["NOISE"]


def void_noise(source, seed):
    # The warped noise is a latent of the sampled shape; the source returns it as it is.
    samples = source["samples"]
    warped = torch.randn(samples.shape, generator=torch.Generator().manual_seed(seed)).to(samples.dtype)
    return void_conditioning.VOIDWarpedNoiseSource.execute(warped_noise={"samples": warped})["NOISE"]


class NoiseAlone:
    """A noise source of another pack: Random Noise's tensor, its seed, and no generator."""

    def __init__(self, seed):
        self.seed = seed

    def generate_noise(self, latent):
        return noise_nodes.RandomNoise.execute(noise_seed=self.seed)["NOISE"].generate_noise(latent)


def noise_alone(source, seed):
    return NoiseAlone(seed)


def sampler_custom_advanced(make, noise_source=random_noise):
    def run(patcher, source, seed):
        return custom_sampling.SamplerCustomAdvanced.execute(
            noise=noise_source(source, seed), guider=guider_for(patcher), sampler=make(),
            sigmas=sigmas_for(patcher), latent_image=source)["output"]["samples"]
    run.advanced = True
    return run


def sampler_custom_advanced_shared(make, alone):
    def run(patcher, source, seed):
        guider = guider_for(patcher)
        shared = noise_nodes.RandomNoise.execute(noise_seed=seed)["NOISE"]
        return torch.cat([custom_sampling.SamplerCustomAdvanced.execute(
            noise=shared, guider=guider, sampler=make(), sigmas=sigmas_for(patcher),
            latent_image=source)["output"]["samples"] for _ in range(2)])
    run.advanced = True
    run.twice = True
    run.alone = alone
    return run


def sampler_custom_advanced_interleaved(make, alone):
    def run(patcher, source, seed):
        shared = noise_nodes.RandomNoise.execute(noise_seed=seed)["NOISE"]
        barrier = threading.Barrier(2, timeout=30)
        waited = threading.local()

        def gate():
            if not getattr(waited, "done", False):
                waited.done = True
                barrier.wait()

        outputs, errors = [None, None], []

        def work(slot):
            try:
                own = ModelPatcher(TinyModel(gate, patcher.model.global_draws), torch.device("cpu"), torch.device("cpu"))
                outputs[slot] = custom_sampling.SamplerCustomAdvanced.execute(
                    noise=shared, guider=guider_for(own), sampler=make(), sigmas=sigmas_for(own),
                    latent_image=source)["output"]["samples"]
            except Exception as error:  # reported with the case
                errors.append(f"{type(error).__name__}: {error}")

        threads = [threading.Thread(target=work, args=(slot,)) for slot in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise RuntimeError("; ".join(errors))
        return torch.cat(outputs)
    run.advanced = True
    run.twice = True
    run.alone = alone
    return run


def k_sampler_advanced(name):
    def run(patcher, source, seed):
        return standard_sampling.KSamplerAdvanced.execute(
            model=patcher, add_noise="enable", noise_seed=seed, steps=STEPS, cfg=1.0, sampler_name=name, scheduler="normal",
            positive=CONDITIONING, negative=CONDITIONING, latent_image=source, start_at_step=0, end_at_step=STEPS,
            return_with_leftover_noise=False)["LATENT"]["samples"]
    return run


def k_sampler(name):
    def run(patcher, source, seed):
        return standard_sampling.KSampler.execute(
            model=patcher, seed=seed, steps=STEPS, cfg=1.0, sampler_name=name, scheduler="normal",
            positive=CONDITIONING, negative=CONDITIONING, latent_image=source, denoise=1.0)["LATENT"]["samples"]
    return run


def call(run, batch, kept, batch_index, seed=SEED, prior=1, draws_before=False, gate=None, global_draws=False):
    if prior is not None:
        torch.manual_seed(prior)
    if draws_before:
        torch.randn(5)
        torch.rand(3)
    patcher = ModelPatcher(TinyModel(gate, global_draws), torch.device("cpu"), torch.device("cpu"))
    before = torch.get_rng_state()
    out = run(patcher, latent(batch, kept, batch_index), seed)
    untouched = bool(torch.equal(torch.get_rng_state(), before))
    return out.detach().float().cpu(), untouched


def parallel(run, batch, kept, batch_index):
    barrier = threading.Barrier(2, timeout=30)
    waited = threading.local()

    def gate():
        if not getattr(waited, "done", False):
            waited.done = True
            barrier.wait()

    outputs, errors = {}, []

    def work(seed):
        try:
            outputs[seed] = call(run, batch, kept, batch_index, seed=seed, prior=None, gate=gate)[0]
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


def lcm_upscale(scale):
    return lambda: advanced_samplers.SamplerLCMUpscale.execute(scale_ratio=scale, scale_steps=-1, upscale_method="bilinear")["SAMPLER"]


def churn(name, **more):
    return lambda: samplers.ksampler(name, {"s_churn": 3.0, **more})


STEP_NOISE = [(f"{name} s_churn=3", churn(name)) for name in ("euler", "heun", "dpm_2", "heunpp2")]
STEP_NOISE.append(("euler s_churn=3, churn only at sigma 1.5 and below", churn("euler", s_tmax=1.5)))
STEP_NOISE.append(("LCM Upscale scale 1.0", lcm_upscale(1.0)))
STEP_NOISE.append(("LCM Upscale scale 2.0", lcm_upscale(2.0)))
NOISE = [("ordinary", None, 2), ("indexed [0, 1]", [0, 1], 2), ("indexed [3, 5]", [3, 5], 2), ("indexed [5]", [5], 1)]

CASES = []
for sampler_label, make in STEP_NOISE:
    for noise_label, batch_index, batch in NOISE:
        CASES.append((f"Sampler Custom | {sampler_label} | {noise_label} | float32", sampler_custom(make), batch, torch.float32, batch_index))
for sampler_label, make in (STEP_NOISE[0], STEP_NOISE[5]):
    for noise_label, batch_index, batch in (NOISE[0], NOISE[2]):
        for kept in (torch.float16, torch.bfloat16):
            CASES.append((f"Sampler Custom | {sampler_label} | {noise_label} | {str(kept).removeprefix('torch.')}", sampler_custom(make), batch, kept, batch_index))
for name in ("euler", "euler_ancestral", "heunpp2", "dpmpp_sde"):
    for noise_label, batch_index, batch in (NOISE[0], NOISE[2]):
        CASES.append((f"K Sampler | {name} | {noise_label} | float32", k_sampler(name), batch, torch.float32, batch_index))
for name in ("euler_ancestral", "dpmpp_sde"):
    for noise_label, batch_index, batch in (NOISE[0], NOISE[2]):
        CASES.append((f"K Sampler (Advanced) | {name} | {noise_label} | float32", k_sampler_advanced(name), batch, torch.float32, batch_index))
for sampler_label, make in STEP_NOISE:
    for noise_label, batch_index, batch in NOISE:
        CASES.append((f"Sampler Custom Advanced with Random Noise | {sampler_label} | {noise_label} | float32", sampler_custom_advanced(make), batch, torch.float32, batch_index))
for sampler_label, make in (STEP_NOISE[0], STEP_NOISE[5]):
    for noise_label, batch_index, batch in (NOISE[0], NOISE[2]):
        for kept in (torch.float16, torch.bfloat16):
            CASES.append((f"Sampler Custom Advanced with Random Noise | {sampler_label} | {noise_label} | {str(kept).removeprefix('torch.')}", sampler_custom_advanced(make), batch, kept, batch_index))
        alone = f"Sampler Custom Advanced with Random Noise | {sampler_label} | {noise_label} | float32"
        CASES.append((f"Sampler Custom Advanced twice from one Random Noise | {sampler_label} | {noise_label} | float32", sampler_custom_advanced_shared(make, alone), batch, torch.float32, batch_index))
        CASES.append((f"Sampler Custom Advanced, two interleaved samplings from one Random Noise | {sampler_label} | {noise_label} | float32", sampler_custom_advanced_interleaved(make, alone), batch, torch.float32, batch_index))
for source_label, noise_source in (("Disable Noise", disable_noise), ("VOID Warped Noise Source", void_noise), ("a source of noise alone", noise_alone)):
    for sampler_label, make in (STEP_NOISE[0], STEP_NOISE[5]):
        for noise_label, batch_index, batch in (NOISE[0], NOISE[2]):
            CASES.append((f"Sampler Custom Advanced with {source_label} | {sampler_label} | {noise_label} | float32", sampler_custom_advanced(make, noise_source), batch, torch.float32, batch_index))


def head(path):
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def library():
    location = Path(samplers.__file__).parents[1]
    if "site-packages" not in location.parts:
        return f"checkout {head(location)}"
    distribution = importlib.metadata.distribution("dinkster-inference")
    origin = json.loads(distribution.read_text("direct_url.json") or "{}").get("url", "no direct_url.json")
    wheel = Path(origin.removeprefix("file:///"))
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest() if wheel.is_file() else "wheel not found"
    return f"installed {distribution.version} from wheel {wheel.name} sha256 {digest}"


results = {"library": library(), "sampling_pack_head": head(Path(advanced_samplers.__file__).parent),
           "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "steps": STEPS, "cases": []}
print("library", results["library"], "sampling pack", results["sampling_pack_head"], "torch", torch.__version__)
tensors = {}
for label, run, batch, kept, batch_index in CASES:
    row = {"label": label}
    try:
        HANDED_ON.clear()
        serial, untouched = call(run, batch, kept, batch_index)
        handed = list(HANDED_ON)
        again, _ = call(run, batch, kept, batch_index)
        other, _ = call(run, batch, kept, batch_index, seed=OTHER_SEED)
        other_prior, _ = call(run, batch, kept, batch_index, prior=2)
        before, _ = call(run, batch, kept, batch_index, draws_before=True)
        inside, _ = call(run, batch, kept, batch_index, global_draws=True)
        both = parallel(run, batch, kept, batch_index)
        tensors[label] = {"serial": serial, "other_seed": other}
        row.update(sha256=hashlib.sha256(serial.contiguous().numpy().tobytes()).hexdigest(), finite=bool(torch.isfinite(serial).all()),
                   repeatable=bool(torch.equal(serial, again)), differs_for_other_seed=not torch.equal(serial, other),
                   same_for_other_prior_state=bool(torch.equal(serial, other_prior)),
                   same_with_global_draws_before=bool(torch.equal(serial, before)),
                   same_with_global_draws_in_model_calls=bool(torch.equal(serial, inside)),
                   leaves_global_stream=untouched,
                   parallel_equals_serial=bool(torch.equal(both[SEED], serial) and torch.equal(both[OTHER_SEED], other)))
        if getattr(run, "twice", False):
            row["second_sampling_equals_first"] = bool(torch.equal(*serial.chunk(2)))
            one = tensors[run.alone]["serial"]
            row["each_sampling_equals_one_alone"] = bool(all(torch.equal(half, one) for half in serial.chunk(2)))
        if getattr(run, "advanced", False):
            row["generator_handed_on"] = "yes" if handed and all(handed) else "no" if not any(handed) else "some calls"
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {str(error)[:200]}"
    results["cases"].append(row)
    print(json.dumps(row))
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f"nodes_{args.tag}.json").write_text(json.dumps(results, indent=1), encoding="ascii")
torch.save(tensors, out_dir / f"nodes_{args.tag}.pt")
print("wrote", args.tag)
