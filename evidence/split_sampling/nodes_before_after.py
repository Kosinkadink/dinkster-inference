"""K Sampler and K Sampler (Advanced) at origin/main against the working tree, case by case, on the CPU fixture model.

Run in a dinkster-nodes checkout with its environment: python nodes_before_after.py <checkout>. Compares the output
latent, its other entries, and every input the model received.
"""
import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "tests" / "first_party_runtime"))
from dinkster_api.v1 import MultiStreamLatent
from dinkster_sampling import standard_sampling as new
from test_standard_sampling_torch import _conditioning, _model

old_source = subprocess.run(["git", "-C", str(REPO), "show", "origin/main:packages/dinkster-nodes-sampling/src/dinkster_sampling/standard_sampling.py"],
                            capture_output=True, check=True).stdout
old_path = Path(__file__).with_name("standard_sampling_at_main.py")
old_path.write_bytes(old_source)
spec = importlib.util.spec_from_file_location("dinkster_sampling.standard_sampling_at_main", old_path)
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)


def latent(kind):
    samples = torch.tensor([[[[0.25, -0.5, 1.0], [2.0, -3.0, 0.75]]]], dtype=torch.float32)
    if kind == "plain":
        return {"samples": samples}
    if kind == "masked":
        return {"samples": samples, "batch_index": (2, 0), "noise_mask": torch.tensor([[[[1.0, 0.0, 0.5], [0.25, 0.75, 1.0]]]]),
                "downscale_ratio_spacial": 8, "downscale_ratio_temporal": 1, "preserved": "metadata"}
    if kind == "empty":
        return {"samples": torch.zeros_like(samples)}
    video = torch.tensor([[[[[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]]]]])
    audio = torch.tensor([[[2.0, -1.0, 3.0, -4.0]]])
    streams = MultiStreamLatent.from_pairs((("video", video), ("audio", audio)))
    masks = MultiStreamLatent.from_pairs((("video", torch.full_like(video, 0.5)), ("audio", torch.zeros_like(audio))))
    return {"samples": streams, "noise_mask": masks, "note": "preserved"}


def tensors(value):
    if type(value) is MultiStreamLatent:
        return [s.payload for s in value.streams]
    return [value]


def same(a, b):
    if set(a) != set(b):
        return f"keys {sorted(a)} / {sorted(b)}"
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, torch.Tensor) or type(x) is MultiStreamLatent:
            for s, t in zip(tensors(x), tensors(y), strict=True):
                if s.dtype != t.dtype or s.shape != t.shape or not torch.equal(s, t):
                    return f"{key}: {s.flatten()[:4].tolist()} / {t.flatten()[:4].tolist()}"
        elif x != y:
            return f"{key}: {x!r} / {y!r}"
    return None


def run(module, node, scheduler, **kwargs):
    model, raw = _model()
    raw.model_sampling.sigmas = torch.linspace(0.02, 1.0, 50)
    try:
        result = getattr(module, node).execute(model=model, scheduler=scheduler, **kwargs)["LATENT"]
    except Exception as error:  # the two versions must also fail alike
        return f"{type(error).__name__}: {error}", raw.inputs
    return result, raw.inputs


SAMPLERS = ("euler", "euler_ancestral", "dpmpp_2m", "uni_pc", "dpm_2", "heun")
SCHEDULERS = ("normal", "simple", "ddim_uniform", "sgm_uniform", "beta")
cases = differing = 0
errors = {}
report = []


def check(label, node, scheduler, expect_change=False, **kwargs):
    global cases, differing
    cases += 1
    a, calls_a = run(old, node, scheduler, **kwargs)
    b, calls_b = run(new, node, scheduler, **kwargs)
    if isinstance(a, str) or isinstance(b, str):
        errors[str(a)[:90]] = errors.get(str(a)[:90], 0) + 1
        problem = None if a == b else f"{a} / {b}"
    else:
        problem = same(a, b)
    if problem is None and (len(calls_a) != len(calls_b) or any(not torch.equal(x, y) for x, y in zip(calls_a, calls_b))):
        problem = f"model inputs {len(calls_a)} / {len(calls_b)}"
    if problem is not None:
        differing += 1
        report.append((label, len(calls_a), len(calls_b), problem))


for sampler, scheduler, kind in itertools.product(SAMPLERS, SCHEDULERS, ("plain", "masked", "empty", "streams")):
    for steps, denoise in ((4, 1.0), (5, 0.6), (3, 0.0), (7, 1.0)):
        for negative in ("given", None):
            check(f"K Sampler {sampler} {scheduler} {kind} steps={steps} denoise={denoise} negative={negative}", "KSampler", scheduler,
                  seed=739, steps=steps, cfg=1.0 if negative is None else 3.5, sampler_name=sampler, positive=_conditioning(),
                  negative=_conditioning() if negative else None, latent_image=latent(kind), denoise=denoise)
    for add_noise, start, end, leftover in itertools.product(("enable", "disable"), (0, 1, 3, 10), (0, 2, 4, 10_000), (True, False)):
        check(f"K Sampler (Advanced) {sampler} {scheduler} {kind} add_noise={add_noise} start={start} end={end} leftover={leftover}",
              "KSamplerAdvanced", scheduler, add_noise=add_noise, noise_seed=918, steps=4, cfg=2.0, sampler_name=sampler,
              positive=_conditioning(), negative=_conditioning(), latent_image=latent(kind), start_at_step=start, end_at_step=end,
              return_with_leftover_noise=leftover)

print("cases", cases, "differing", differing, "errors in both", errors)
groups = {}
for label, calls_before, calls_after, problem in report:
    groups.setdefault((label.split(" steps=")[0].split(" ", 3)[-1] if label.startswith("K Sampler (") is False else "advanced", label.rsplit("negative=", 1)[-1]), []).append((label, calls_before, calls_after, problem))
for key, items in sorted(groups.items()):
    print(key, len(items), "first:", items[0])
old_path.unlink()
