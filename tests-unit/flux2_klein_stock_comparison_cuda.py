"""Real Flux2 Klein 4B text to image through the library alone, in a stock ComfyUI checkout or in
the installed dinkster-inference: a cold job, then a job with another prompt, in one process.

Dynamic memory is started the way main.py of stock ComfyUI starts it, with the public calls of
each side and one --reserve-vram for both. Nothing of either library is replaced or patched. The
process reports what each job produced and what it took;
flux2_klein_stock_comparison_summary.py compares the processes.
"""
import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

options = argparse.ArgumentParser()
options.add_argument("--arm", choices=("stock", "candidate"), required=True)
options.add_argument("--stock", type=Path, help="the ComfyUI checkout of the stock arm")
options.add_argument("--models", type=Path, required=True)
options.add_argument("--out", type=Path, required=True)
options.add_argument("--name", required=True)
options.add_argument("--reserve-vram", type=float, help="GiB; handed to the library as its --reserve-vram")
options.add_argument("--size", type=int, default=1024)
options.add_argument("--steps", type=int, default=20)
options.add_argument("--cfg", type=float, default=4.0)
options.add_argument("--seed", type=int, default=1064)
options.add_argument("--cpu", action="store_true", help="rehearsal with no device and no dynamic memory")
options = options.parse_args()

PROMPTS = (("cold", "a red fox sitting on a mossy log in a misty forest, morning light, detailed fur"),
           ("changed", "a snowy owl perched on a frozen pine branch at dusk, soft blue light, detailed feathers"))

if options.arm == "stock":
    sys.path.insert(0, str(options.stock))
    package, offloader = "comfy", "comfy_aimdo"
else:
    package, offloader = "dinkster_inference", "dinkster_aimdo"


def library(name):
    return importlib.import_module(f"{package}.{name}")


began = time.perf_counter()
sys.argv = [sys.argv[0]] + ([] if options.reserve_vram is None else ["--reserve-vram", repr(options.reserve_vram)]) \
    + (["--cpu"] if options.cpu else [])
library("options").enable_args_parsing()
cli = library("cli_args")
args = cli.args
aimdo = importlib.import_module(offloader + ".control")

# main.py of ComfyUI cf82f2ac, lines 79 to 83 and 295 to 323. dinkster-inference leaves these
# calls to its host and has no enables_dynamic_vram, --disable-nvml-pressure or --vram-headroom,
# so it is given what stock has for them by default.
dynamic = getattr(cli, "enables_dynamic_vram", lambda: not args.cpu)()
nvml_pressure = not getattr(args, "disable_nvml_pressure", False)
device_headroom = int(getattr(args, "vram_headroom", 0) * 1024 ** 3)
if dynamic:
    simple_vram_headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
    aimdo.init(simple_vram_headroom=simple_vram_headroom, nvml_pressure=nvml_pressure)

import numpy
import torch
from PIL import Image

mm = library("model_management")
memory_management = library("memory_management")
model_patcher = library("model_patcher")
sample = library("sample")
sd = library("sd")
utils = library("utils")

if dynamic:
    dynamic = mm.is_nvidia() and bool(aimdo.init_devices((d.index, device_headroom) for d in mm.get_all_torch_devices()))
if dynamic:
    aimdo.set_log_info()
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True
cuda = torch.cuda.is_available()
if not options.cpu and not dynamic:
    sys.exit("dynamic memory did not start on the device")

options.out.mkdir(parents=True, exist_ok=True)
report = {"name": options.name, "arm": options.arm, "size": options.size, "steps": options.steps, "cfg": options.cfg,
          "seed": options.seed, "dynamic": dynamic, "jobs": []}
report["setup"] = {
    "library": str(Path(mm.__file__).parent), "offloader": str(Path(aimdo.__file__).parent), "torch": torch.__version__,
    "allocator": torch.cuda.get_allocator_backend() if cuda else None,
    "reserve_vram_argument": args.reserve_vram, "extra_reserved_memory": mm.extra_reserved_memory(),
    "minimum_inference_memory": mm.minimum_inference_memory(),
    "offloader_headroom": aimdo.get_simple_vram_headroom() if dynamic else None,
    "nvml_pressure": nvml_pressure, "device_headroom": device_headroom,
    "device_total": torch.cuda.mem_get_info()[1] if cuda else None,
    "library_total": mm.get_total_memory(mm.get_torch_device()),
    "arguments": {k: repr(v) for k, v in sorted(vars(args).items())}}
report["setup_s"] = time.perf_counter() - began


def synchronize():
    if cuda:
        torch.cuda.synchronize()


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def memory():
    synchronize()
    seen = {}
    if cuda:
        free, total = torch.cuda.mem_get_info()
        seen = {"device_used": total - free, "torch_allocated": torch.cuda.memory_allocated(),
                "torch_reserved": torch.cuda.memory_reserved(), "torch_peak_allocated": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved": torch.cuda.max_memory_reserved()}
    if dynamic:
        seen["offloader_total"] = aimdo.get_total_vram_usage()
    try:
        seen["loaded"] = [{"model": type(m.model.model).__name__, "patcher": type(m.model).__name__,
                           "size": m.model_memory(), "on_device": m.model_loaded_memory()} for m in mm.current_loaded_models]
    except Exception as error:  # the report of what is loaded is not what is measured
        seen["loaded"] = repr(error)
    return seen


models = {}


def load():
    folder = options.models
    models["clip"] = sd.load_clip(ckpt_paths=[str(folder / "text_encoders" / "qwen_3_4b.safetensors")],
                                  embedding_directory=[], clip_type=sd.CLIPType.FLUX2, model_options={})
    models["model"] = sd.load_diffusion_model(str(folder / "diffusion_models" / "flux-2-klein-base-4b.safetensors"),
                                              model_options={})
    data, metadata = utils.load_torch_file(str(folder / "vae" / "flux2-vae.safetensors"), return_metadata=True)
    models["vae"] = sd.VAE(sd=data, metadata=metadata)
    models["vae"].throw_exception_if_invalid()


def job(label, prompt):
    record = {"label": label, "prompt": prompt, "began_at": time.time()}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if not models:
        load()
        record["loaded_s"] = time.perf_counter() - start
    clip, model, vae = models["clip"], models["model"], models["vae"]
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    synchronize()
    record["encoded_s"] = time.perf_counter() - start
    latent = torch.zeros([1, 128, options.size // 16, options.size // 16], device=mm.intermediate_device())
    latent = sample.fix_empty_latent_channels(model, latent, None, None)
    noise = sample.prepare_noise(latent, options.seed, None)
    steps = [time.perf_counter()]

    def callback(step, x0, x, total_steps):
        synchronize()
        steps.append(time.perf_counter())

    samples = sample.sample(model, noise, options.steps, options.cfg, "euler", "simple", positive, negative, latent,
                            denoise=1.0, disable_noise=False, start_step=None, last_step=None, force_full_denoise=False,
                            noise_mask=None, callback=callback, disable_pbar=True, seed=options.seed)
    synchronize()
    record["sampled_s"] = time.perf_counter() - start
    images = vae.decode(samples).cpu()
    samples = samples.cpu()
    synchronize()
    record["workflow_s"] = time.perf_counter() - start
    record["ended_at"] = time.time()
    record["step_s"] = [b - a for a, b in zip(steps, steps[1:])]
    record["memory"] = memory()
    record["patchers"] = {"model": type(model).__name__, "text": type(clip.patcher).__name__}
    record["conditioning"] = {"shape": list(positive[0][0].shape), "sha256": digest(positive[0][0])}
    record["latent"] = {"shape": list(samples.shape), "dtype": str(samples.dtype), "sha256": digest(samples)}
    record["image"] = {"shape": list(images.shape), "dtype": str(images.dtype), "sha256": digest(images),
                       "mean": float(images.float().mean()), "std": float(images.float().std())}
    stem = options.out / f"{options.name}-{label}"
    numpy.save(f"{stem}-latent.npy", samples.float().numpy())
    numpy.save(f"{stem}-image.npy", images.float().numpy())
    Image.fromarray((images[0].float().clamp(0, 1) * 255).round().byte().numpy()).save(f"{stem}.png")
    report["jobs"].append(record)
    print(f"JOB {label} workflow {record['workflow_s']:.3f} s image {record['image']['sha256'][:16]}", flush=True)


for label, prompt in PROMPTS:
    with torch.inference_mode():  # as execution.py of ComfyUI runs a prompt
        job(label, prompt)
(options.out / f"{options.name}.json").write_text(json.dumps(report, indent=1) + "\n")
print("REPORT " + json.dumps(report), flush=True)
