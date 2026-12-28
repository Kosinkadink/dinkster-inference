"""Full sampling against split and resumed sampling: MiniMax H3 on one GPU.

One sampling call over all steps is compared with the same steps as two calls: the first
stops with leftover noise, the second starts from its output with no added noise. Every
model call records its sigma, its input and its output, so a difference is placed at the
first call where it appears. Runs against whichever dinkster-inference checkout is first
on PYTHONPATH.
"""
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--placement", choices=("aimdo", "legacy"), default="aimdo")
parser.add_argument("--steps", type=int, default=4)
parser.add_argument("--sampler", default="euler")
parser.add_argument("--size", choices=("full", "small"), default="full")
parser.add_argument("--no-refs", action="store_true", help="drop the reference clip from the conditioning")
parser.add_argument("--force-forward", action="store_true", help="every linear layer takes its module forward (no fused calls)")
parser.add_argument("--runs", default="full-a,full-b,split1,split2,ksplit2,repeat")
args = parser.parse_args()

if args.placement == "aimdo":
    import comfy_aimdo.control

    comfy_aimdo.control.init()

import hashlib
import json
import logging
import time
from pathlib import Path

import psutil
import torch

LANE = Path(__file__).resolve().parents[1]
COND = LANE / "gpu-run" / "cond.pt"
DIT = LANE / "models" / "diffusion_models" / "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
WIDTH, HEIGHT, LENGTH = (480, 832, 56) if args.size == "full" else (320, 512, 22)
SEED = 2374
PRUNE = 0.7
COMMIT_LIMIT = 0.92


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def temporal_shape(length):
    frames = max(5, length)
    while frames % 17 != 5:
        frames += 1
    latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    return latent_t, round(frames / 24 * 40)


def flat(value):
    tensors = value.unbind() if hasattr(value, "unbind") and not isinstance(value, torch.Tensor) else [value]
    return [t.detach().to(device="cpu", dtype=torch.float64) for t in tensors]


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.to(torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(a, b):
    """Per stream: relative L2 difference, largest absolute difference, cosine."""
    out = []
    for x, y in zip(a, b):
        if x.shape != y.shape:
            out.append({"shape_a": list(x.shape), "shape_b": list(y.shape)})
            continue
        d = (x - y).norm().item()
        n = y.norm().item()
        out.append({"rel": d / n if n else (0.0 if d == 0 else float("inf")), "max_abs": (x - y).abs().max().item(),
                    "cos": torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0).item(),
                    "identical": bool(torch.equal(x, y))})
    return out


def check_commit():
    swap, ram = psutil.swap_memory(), psutil.virtual_memory()
    used = (ram.total - ram.available + swap.used) / (ram.total + swap.total)
    if used > COMMIT_LIMIT:
        log("stopping: system memory commit", round(used, 3))
        sys.exit(4)
    return used


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import dinkster_inference.memory_management as memory_management
    import dinkster_inference.model_management as mm
    import dinkster_inference.model_patcher as model_patcher
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd

    device = mm.get_torch_device()
    if args.placement == "aimdo":
        if not comfy_aimdo.control.init_device(device.index):
            raise RuntimeError("comfy-aimdo did not initialize the device")
        model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
        memory_management.aimdo_enabled = True

    results = {"arguments": vars(args), "library": samplers.__file__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "seed": SEED, "prune_ratio": PRUNE,
               "shape": [WIDTH, HEIGHT, LENGTH], "runs": {}, "comparisons": {}}
    results_path = out_dir / "results.json"

    def save():
        results_path.write_text(json.dumps(results, indent=1), encoding="ascii")

    model = sd.load_diffusion_model(str(DIT))
    results["patcher"] = type(model).__name__
    log("DiT", type(model).__name__, "dynamic", model.is_dynamic())
    base_model = model.model

    if args.force_forward:
        forced = 0
        for module in base_model.diffusion_model.modules():
            if hasattr(module, "comfy_force_forward"):
                module.comfy_force_forward = True
                forced += 1
        results["forced_forward_modules"] = forced
        log("module forward forced on", forced, "layers")

    cond = torch.load(COND, weights_only=False)["cond"]
    if args.no_refs:
        cond = [[c, {k: v for k, v in d.items() if k != "minimax_refs"}] for c, d in cond]
    else:
        cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    latent_t, audio_t = temporal_shape(LENGTH)
    empty = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, HEIGHT // 16, WIDTH // 16]),
                                        torch.zeros([1, 32, 2, audio_t])))
    empty = sample_module.fix_empty_latent_channels(model, empty, None, None)
    noise = sample_module.prepare_noise(empty, SEED)
    no_noise = sample_module.prepare_empty_noise(empty)
    sampler = samplers.sampler_object(args.sampler)
    model_sampling = model.get_model_object("model_sampling")
    sigmas = samplers.calculate_sigmas(model_sampling, "simple", args.steps)
    results["sigmas"] = [float(s) for s in sigmas]
    log("sigmas", results["sigmas"])

    # Every model call: its sigma, the schedule the sampler handed the model, input and output.
    calls = []
    state = {"repeat": False, "sample_sigmas": None, "perturb": False}
    model_class = type(base_model)
    inner_apply = model_class.apply_model

    def apply_model(self, x, t, *a, **kw):
        if state["sample_sigmas"] is not None:
            # Hand the model the whole schedule although this sampling call covers part of it.
            kw["transformer_options"]["sample_sigmas"] = state["sample_sigmas"].to(x.device)
        sample_sigmas = kw.get("transformer_options", {}).get("sample_sigmas")
        record = {"sigma": float(t.flatten()[0]), "input": flat(x),
                  "sample_sigmas": None if sample_sigmas is None else [float(s) for s in sample_sigmas]}
        out = inner_apply(self, x, t, *a, **kw)
        record["output"] = flat(out)
        if state["repeat"]:
            # The same input through the model again, inside the same sampling call.
            again = flat(inner_apply(self, x, t, *a, **kw))
            record["repeat_vs_first"] = compare(again, record["output"])
        if state["perturb"]:
            # The same call with its input moved by the smallest float32 step: every element, then one element.
            every = torch.nextafter(x, torch.full_like(x, float("inf")))
            record["input_every_ulp"] = compare(flat(every), record["input"])
            record["output_every_ulp"] = compare(flat(inner_apply(self, every, t, *a, **kw)), record["output"])
            one = x.clone()
            index = one.numel() // 3
            one.view(-1)[index] = torch.nextafter(one.view(-1)[index], one.new_tensor(float("inf")))
            record["input_one_ulp"] = compare(flat(one), record["input"])
            record["output_one_ulp"] = compare(flat(inner_apply(self, one, t, *a, **kw)), record["output"])
        calls.append(record)
        return out

    model_class.apply_model = apply_model

    def one_call(call_sigmas, call_noise, latent_image):
        guider = samplers.CFGGuider(model)
        guider.inner_set_conds({"positive": cond})
        guider.set_cfg(1.0)
        out = guider.sample(call_noise, latent_image, sampler, call_sigmas, denoise_mask=None, callback=None, disable_pbar=True, seed=SEED)
        return out.to(device="cpu")

    def exact_calls(split):
        """Two sampling calls whose second starts from the sampler state the first ended with, bit for bit.

        A sampling call returns its state divided out of the noise scale and through the latent format, and
        the next call scales it back. Here the second call takes the state itself instead.
        """
        handoff = {}
        inverse, scaling = model_sampling.inverse_noise_scaling, model_sampling.noise_scaling

        def keep_state(sigma, latent):
            handoff["state"] = latent.clone()
            return inverse(sigma, latent)

        def take_state(sigma, call_noise, latent_image, max_denoise=False):
            rebuilt = scaling(sigma, call_noise, latent_image, max_denoise)
            state = handoff["state"]
            changed = rebuilt != state
            handoff["rebuilt_vs_state"] = compare(flat(rebuilt), flat(state))
            handoff["elements"] = state.numel()
            handoff["elements_changed"] = int(changed.sum())
            return state

        try:
            model_sampling.inverse_noise_scaling = keep_state
            part = one_call(sigmas[:split + 1], noise, empty)
            model_sampling.inverse_noise_scaling = inverse
            model_sampling.noise_scaling = take_state
            out = one_call(sigmas[split:], no_noise, part)
        finally:
            model_sampling.inverse_noise_scaling = inverse
            model_sampling.noise_scaling = scaling
        return out, {k: v for k, v in handoff.items() if k != "state"}

    def run(label, split=None, ksampler=False, repeat=False, whole_schedule=False, exact=False):
        check_commit()
        calls.clear()
        state["repeat"] = repeat
        state["perturb"] = label == "perturb"
        state["sample_sigmas"] = sigmas if whole_schedule else None
        start = time.perf_counter()
        boundaries = []
        handoff = None
        if exact:
            out, handoff = exact_calls(split)
        elif split is None:
            out = one_call(sigmas, noise, empty)
        elif ksampler:
            # The path K Sampler (Advanced) takes: one schedule, sliced by step numbers inside KSampler.sample.
            part = sample_module.sample(model, noise, args.steps, 1.0, args.sampler, "simple", cond, cond, empty,
                                        start_step=0, last_step=split, force_full_denoise=False, disable_pbar=True, seed=SEED)
            boundaries.append(len(calls))
            out = sample_module.sample(model, no_noise, args.steps, 1.0, args.sampler, "simple", cond, cond, part,
                                       disable_noise=True, start_step=split, last_step=args.steps, force_full_denoise=True,
                                       disable_pbar=True, seed=SEED)
        else:
            # The path Sampler Custom Advanced takes: the caller slices the schedule.
            part = one_call(sigmas[:split + 1], noise, empty)
            boundaries.append(len(calls))
            out = one_call(sigmas[split:], no_noise, part)
        torch.cuda.synchronize()
        tensors = flat(out)
        record = {"label": label, "split": split, "ksampler": ksampler, "repeat": repeat, "seconds": time.perf_counter() - start,
                  "sha256": digest(tensors), "model_calls": len(calls), "second_call_starts_at": boundaries,
                  "call_sigmas": [c["sigma"] for c in calls], "call_sample_sigmas": [c["sample_sigmas"] for c in calls],
                  "repeat_vs_first": [c.get("repeat_vs_first") for c in calls] if repeat else None,
                  "perturbation": [{k: c[k] for k in ("input_every_ulp", "output_every_ulp", "input_one_ulp", "output_one_ulp")} for c in calls] if state["perturb"] else None,
                  "handoff": handoff, "commit_fraction": check_commit()}
        results["runs"][label] = record
        save()
        log(label, "calls", len(calls), "seconds", round(record["seconds"], 1), record["sha256"][:12])
        return {"latent": tensors, "calls": [dict(c) for c in calls]}

    def against(label, other, reference):
        steps = []
        for i, (a, b) in enumerate(zip(other["calls"], reference["calls"])):
            steps.append({"call": i, "sigma": a["sigma"], "reference_sigma": b["sigma"],
                          "input": compare(a["input"], b["input"]), "output": compare(a["output"], b["output"])})
        entry = {"calls": steps, "latent": compare(other["latent"], reference["latent"])}
        results["comparisons"][label] = entry
        save()
        for s in steps:
            log(" ", label, "call", s["call"], "sigma", round(s["sigma"], 5),
                "input rel", ["%.3g" % c.get("rel", -1) for c in s["input"]],
                "output rel", ["%.3g" % c.get("rel", -1) for c in s["output"]])
        log(" ", label, "latent rel", ["%.3g" % c.get("rel", -1) for c in entry["latent"]],
            "identical", [c.get("identical") for c in entry["latent"]])

    wanted = args.runs.split(",")
    done = {}
    for label in wanted:
        if label.startswith("full"):
            done[label] = run(label)
        elif label.startswith("xsplit"):
            done[label] = run(label, split=int(label[6:]), exact=True)
            log("  exact handoff: state rebuilt from the returned latent against the state itself",
                results["runs"][label]["handoff"])
        elif label.startswith("osplit"):
            done[label] = run(label, split=int(label[6:]), whole_schedule=True)
        elif label.startswith("split"):
            done[label] = run(label, split=int(label[5:]))
        elif label.startswith("ksplit"):
            done[label] = run(label, split=int(label[6:]), ksampler=True)
        elif label == "perturb":
            done[label] = run(label)
            for c in results["runs"][label]["perturbation"]:
                log("  perturb: every element +1 ulp: input rel", ["%.3g" % v["rel"] for v in c["input_every_ulp"]], "output rel", ["%.3g" % v["rel"] for v in c["output_every_ulp"]],
                    "| one element +1 ulp: input rel", ["%.3g" % v["rel"] for v in c["input_one_ulp"]], "output rel", ["%.3g" % v["rel"] for v in c["output_one_ulp"]])
        elif label == "repeat":
            done[label] = run(label, repeat=True)
            log("  repeat: second evaluation of each call against its first",
                [["%.3g" % c["rel"] for c in r] for r in results["runs"][label]["repeat_vs_first"]])
        else:
            raise ValueError(label)
        torch.save({"latent": [t.float() for t in done[label]["latent"]],
                    "calls": [{"sigma": c["sigma"], "input": [t.float() for t in c["input"]], "output": [t.float() for t in c["output"]]}
                              for c in done[label]["calls"]]}, out_dir / f"run_{label}.pt")
        if label != wanted[0]:
            against(f"{label}_vs_{wanted[0]}", done[label], done[wanted[0]])
    log("done")


main()
