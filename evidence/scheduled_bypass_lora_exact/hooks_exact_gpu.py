"""Scheduled LoRA hooks on the dynamic (AIMDO) patcher against an exact multi-call reference: MiniMax H3 on one GPU.

A hook whose strength changes over the steps is sampled in one call. Its reference samples the same
steps as one call per strength, each on a model with a static bypass LoRA at that strength (or no LoRA
at zero), and hands the sampler state from call to call bit for bit. For `euler` such a chain equals
one call exactly, so a scheduled hook is expected to equal its reference bit for bit.

Runs against whichever dinkster-inference checkout is first on PYTHONPATH. "reference" runs everything
that needs no hook, so it also runs on a checkout without the adapter path; "candidate" adds the hooked
runs. Both write a digest per model call, so the two checkouts compare run by run.
"""
import comfy_aimdo.control

comfy_aimdo.control.init()

import argparse
import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path

import psutil
import torch

LANE = Path(__file__).resolve().parents[1]
COND = LANE / "gpu-run" / "cond.pt"
DIT = LANE / "models" / "diffusion_models" / "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
WIDTH, HEIGHT, LENGTH, SEED = 480, 832, 56, 2374
PRUNE = 0.7
RANK = 16
COMMIT_LIMIT = 0.92
# Strength of the hook at each of the six steps.
SCHEDULES = {
    "on-off": (1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    "three-strengths": (1.0, 1.0, 0.5, 0.5, 0.0, 0.0),
    "off-on": (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    "first-step-only": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "on-off-on": (1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
}
COUNTED_PATCHER = ("load", "partially_load", "partially_unload", "partially_unload_ram", "patch_model", "unpatch_model",
                   "detach", "patch_hooks", "unpatch_hooks", "clean_hooks", "get_non_dynamic_delegate")
COUNTED_MANAGEMENT = ("load_models_gpu", "free_memory", "unload_all_models")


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
    return [t.detach().to(device="cpu", dtype=torch.float32) for t in tensors]


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(a, b):
    """Per stream: relative L2 difference, largest absolute difference, whether every element is equal."""
    out = []
    for x, y in zip(a, b):
        x, y = x.double(), y.double()
        d, n = (x - y).norm().item(), y.norm().item()
        out.append({"rel": d / n if n else (0.0 if d == 0 else float("inf")), "max_abs": (x - y).abs().max().item(),
                    "identical": bool(torch.equal(x, y))})
    return out


def check_commit():
    swap, ram = psutil.swap_memory(), psutil.virtual_memory()
    used = (ram.total - ram.available + swap.used) / (ram.total + swap.total)
    if used > COMMIT_LIMIT:
        log("stopping: system memory commit", round(used, 3))
        sys.exit(4)
    return used


class DevicePeak:
    """Highest device memory in use while a run samples, polled from a second thread."""

    def __init__(self):
        self.peak = 0.0
        self.samples = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stop.is_set():
            free, total = torch.cuda.mem_get_info()
            self.peak = max(self.peak, (total - free) / 2**20)
            self.samples += 1
            self.stop.wait(0.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("candidate", "reference"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--up-std", type=float, default=0.004)
    parser.add_argument("--no-chains", action="store_true", help="skip every multi-call run (a sampler that keeps history between steps has no exact chain)")
    parser.add_argument("--size", choices=("full", "small"), default="full", help="small: 320x512, 22 frames")
    parser.add_argument("--plan", choices=("comparison", "memory", "guidance"), default="comparison",
                        help="memory: hooked runs before any static bypass model exists, so no other adapter copies are on the device; "
                             "guidance: CFG 2 with a negative conditioning, hooks on both conditionings and on the positive one only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = args.mode == "candidate"

    import dinkster_inference.hooks as hooks
    import dinkster_inference.memory_management as memory_management
    import dinkster_inference.model_management as mm
    import dinkster_inference.model_patcher as model_patcher
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd

    device = mm.get_torch_device()
    if not comfy_aimdo.control.init_device(device.index):
        raise RuntimeError("comfy-aimdo did not initialize the device")
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True

    results = {"mode": args.mode, "arguments": vars(args), "library": samplers.__file__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "seed": SEED, "prune_ratio": PRUNE, "rank": RANK,
               "schedules": SCHEDULES, "runs": {}, "comparisons": {}, "checks": {}}
    results_path = out_dir / "results.json"

    def save():
        results_path.write_text(json.dumps(results, indent=1), encoding="ascii")

    model = sd.load_diffusion_model(str(DIT))
    results["patcher"] = type(model).__name__
    log("DiT", type(model).__name__, "dynamic", model.is_dynamic())
    assert model.is_dynamic()
    base_model = model.model

    # The same seeded LoRA as the earlier evidence: rank 16 on every linear layer of the transformer blocks.
    lora, targets = {}, []
    generator = torch.Generator().manual_seed(SEED)
    for name, module in base_model.diffusion_model.named_modules():
        if "blocks." in name and getattr(module, "in_features", None) and getattr(module, "out_features", None):
            up = torch.randn(module.out_features, RANK, generator=generator) * args.up_std
            down = torch.randn(RANK, module.in_features, generator=generator) / module.in_features ** 0.5
            if name.startswith("blocks."):
                lora[f"{name}.lora_up.weight"], lora[f"{name}.lora_down.weight"] = up, down
                lora[f"{name}.alpha"] = torch.tensor(float(RANK))
                targets.append(name)
    module_names = {id(m): n for n, m in base_model.diffusion_model.named_modules()}
    target_blocks = sorted({int(n.split(".")[1]) for n in targets})
    results["lora_modules"] = len(targets)
    results["lora_blocks"] = len(target_blocks)
    results["lora_mib"] = sum(t.numel() * t.element_size() for t in lora.values()) / 2**20
    log("LoRA modules", len(targets), "blocks", len(target_blocks), "MiB", round(results["lora_mib"], 1))

    cond = torch.load(COND, weights_only=False)["cond"]
    cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    width, height, length = (WIDTH, HEIGHT, LENGTH) if args.size == "full" else (320, 512, 22)
    results["shape"] = [width, height, length]
    latent_t, audio_t = temporal_shape(length)
    empty = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, height // 16, width // 16]),
                                        torch.zeros([1, 32, 2, audio_t])))
    empty = sample_module.fix_empty_latent_channels(model, empty, None, None)
    noise = sample_module.prepare_noise(empty, SEED)
    no_noise = sample_module.prepare_empty_noise(empty)
    sampler = samplers.sampler_object(args.sampler)
    model_sampling = model.get_model_object("model_sampling")
    sigmas = samplers.calculate_sigmas(model_sampling, "simple", args.steps)
    results["sigmas"] = [float(s) for s in sigmas]
    log("sampler", args.sampler, "sigmas", results["sigmas"])
    assert all(len(s) == args.steps for s in SCHEDULES.values())

    def percent_between(step):
        """A start percent whose sigma lies between the sigmas of step - 1 and step, so a keyframe starts at `step`."""
        wanted = (float(sigmas[step - 1]) + float(sigmas[step])) / 2
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            if float(model_sampling.percent_to_sigma(middle)) > wanted:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def segments_of(strengths):
        out = []
        for step, strength in enumerate(strengths):
            if out and out[-1][0] == strength:
                out[-1][2] = step + 1
            else:
                out.append([strength, step, step + 1])
        return out

    def hooked(strengths, source=None):
        group = hooks.create_hook_lora(lora, 1.0, 0.0)
        keyframes = hooks.HookKeyframeGroup()
        for strength, start, _ in segments_of(strengths):
            keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=0.0 if start == 0 else percent_between(start)))
        group.set_keyframes_on_hooks(keyframes)
        return hooks.set_hooks_for_conditioning(cond if source is None else source, group)

    static = {}

    def patcher_at(strength):
        if strength == 0.0:
            return model
        if strength not in static:
            static[strength], _ = sd.load_bypass_lora_for_models(model, None, lora, strength, 0.0)
        return static[strength]

    # Every model call: sigma, the adapters on the model it runs on and which of them ran, digests of input and output.
    calls, events, adapter_calls = [], [], {}
    model_class = type(base_model)
    inner_apply = model_class.apply_model

    def apply_model(self, x, t, *a, **kw):
        adapters = getattr(self, "dynamic_hook_adapters", None)
        applied = [] if adapters is None else adapters.applied
        adapter_calls.clear()
        record = {"sigma": float(t.flatten()[0]), "conds": list(kw.get("transformer_options", {}).get("cond_or_uncond", [])),
                  "adapters_on_model": len(applied),
                  "multipliers": sorted({round(float(adapter.multiplier), 6) for m in applied for _, adapter in m.adapters}),
                  "model_is_base": self is base_model, "input": flat(x)}
        out = inner_apply(self, x, t, *a, **kw)
        record["output"] = flat(out)
        ran = {module_names.get(key) for key in adapter_calls}
        record["adapters_ran"] = len(adapter_calls)
        record["adapters_ran_are_the_lora_layers"] = ran == set(targets) if ran else None
        record["blocks_with_adapters_run"] = len({int(n.split(".")[1]) for n in ran if n})
        record["adapter_runs_per_layer"] = sorted(set(adapter_calls.values()))
        record["adapter_device_mib"] = 0 if adapters is None else adapters.device_bytes() / 2**20
        calls.append(record)
        return out

    model_class.apply_model = apply_model

    if candidate:
        import dinkster_inference.hook_bypass as hook_bypass

        inner_call = hook_bypass._ModuleAdapters.__call__

        def counted(self, x, *a, **kw):
            adapter_calls[id(self.module)] = adapter_calls.get(id(self.module), 0) + 1
            return inner_call(self, x, *a, **kw)

        hook_bypass._ModuleAdapters.__call__ = counted

    # Loads, unloads and hook switches, each stamped with the number of model calls finished when it happened.
    def count(owner, name):
        inner = getattr(owner, name, None)
        if inner is None:
            return

        def wrapped(*a, **kw):
            events.append((name, len(calls)))
            return inner(*a, **kw)

        setattr(owner, name, wrapped)

    for name in COUNTED_PATCHER:
        count(model_patcher.ModelPatcherDynamic, name)
    for name in COUNTED_MANAGEMENT:
        count(mm, name)

    def one_call(patcher, positive, call_sigmas, call_noise, latent_image, on_step, negative=None, cfg=1.0):
        guider = samplers.CFGGuider(patcher)
        guider.inner_set_conds({"positive": positive} if negative is None else {"positive": positive, "negative": negative})
        guider.set_cfg(cfg)
        out = guider.sample(call_noise, latent_image, sampler, call_sigmas, denoise_mask=None, callback=on_step, disable_pbar=True, seed=SEED)
        return out.to(device="cpu"), guider.model_patcher

    done = {}

    def run(label, chain, negative=None, cfg=1.0):
        """`chain` is one (patcher, positive, first step, last step) per sampling call; more than one call hands the state over exactly.

        `negative` is one negative conditioning for every call of the chain, or one per call.
        """
        negatives = negative if isinstance(negative, tuple) else (negative,) * len(chain)
        check_commit()
        calls.clear()
        events.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_at_start = torch.cuda.memory_allocated() / 2**20
        stamps, loaded, patchers = [], [], []

        def on_step(step, x0, x, total):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            loaded.append(model.loaded_size() / 2**20)

        handoff = {}
        inverse, scaling = model_sampling.inverse_noise_scaling, model_sampling.noise_scaling

        def keep_state(sigma, latent):
            handoff["state"] = latent.clone()
            return inverse(sigma, latent)

        def take_state(sigma, call_noise, latent_image, max_denoise=False):
            return handoff["state"]

        start = time.perf_counter()
        try:
            with DevicePeak() as peak:
                part = empty
                for index, (patcher, positive, first, last) in enumerate(chain):
                    model_sampling.noise_scaling = take_state if index > 0 else scaling
                    model_sampling.inverse_noise_scaling = keep_state if index < len(chain) - 1 else inverse
                    part, used = one_call(patcher, positive, sigmas[first:last + 1], noise if index == 0 else no_noise, part, on_step,
                                          negatives[index], cfg)
                    patchers.append(used)
                torch.cuda.synchronize()
        finally:
            model_sampling.inverse_noise_scaling = inverse
            model_sampling.noise_scaling = scaling
        end = time.perf_counter()
        tensors = flat(part)
        torch.save(tensors, out_dir / f"latent_{label}.pt")
        step_seconds = [b - a for a, b in zip([start] + stamps[:-1], stamps)]
        total_calls = len(calls)
        placed = {}
        for name, position in events:
            where = "before_first_call" if position == 0 else "after_last_call" if position == total_calls else "between_calls"
            placed.setdefault(name, {"before_first_call": 0, "between_calls": 0, "after_last_call": 0})[where] += 1
        record = {
            "label": label, "cfg": cfg, "sampling_calls": len(chain), "call_steps": [[first, last] for _, _, first, last in chain],
            "sha256": digest(tensors), "model_calls": total_calls,
            "stays_dynamic": all(p.is_dynamic() for p in patchers), "sampled_on_loaded_model": all(c["model_is_base"] for c in calls),
            "seconds": end - start, "step_seconds": step_seconds,
            "loaded_mib_after_each_step": loaded,
            "peak_device_used_mib": peak.peak, "device_polls": peak.samples,
            "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_allocated_at_start_mib": allocated_at_start,
            "peak_adapter_device_mib": max(c["adapter_device_mib"] for c in calls),
            "process_rss_gib": psutil.Process().memory_info().rss / 2**30, "commit_fraction": check_commit(),
            "events": placed,
            "calls": [dict({k: v for k, v in c.items() if k not in ("input", "output")},
                           input_sha256=digest(c["input"]), output_sha256=digest(c["output"])) for c in calls],
        }
        results["runs"][label] = record
        save()
        done[label] = {"latent": tensors, "calls": [dict(c) for c in calls]}
        log(label, "sampling calls", len(chain), "model calls", total_calls, "seconds", round(record["seconds"], 1),
            "device MiB", round(peak.peak), record["sha256"][:12])
        return record

    def against(label, reference):
        """Places a difference at the first model call whose input or output is not equal."""
        a, b = done[label], done[reference]
        first = None
        for index, (x, y) in enumerate(zip(a["calls"], b["calls"])):
            for side in ("input", "output"):
                found = compare(x[side], y[side])
                if first is None and not all(c["identical"] for c in found):
                    first = {"call": index, "side": side, "sigma": x["sigma"], "difference": found}
        latent = compare(a["latent"], b["latent"])
        entry = {"reference": reference, "identical": all(c["identical"] for c in latent), "latent": latent,
                 "model_calls": [len(a["calls"]), len(b["calls"])], "first_difference": first}
        results["comparisons"][label] = entry
        save()
        log(" ", label, "against", reference, "identical", entry["identical"], "rel", ["%.3g" % c["rel"] for c in latent],
            "first difference", None if first is None else (first["call"], first["side"]))
        return entry["identical"]

    def whole(patcher, positive=None):
        return [(patcher, cond if positive is None else positive, 0, args.steps)]

    def reference_chain(strengths):
        return [(patcher_at(strength), cond, first, last) for strength, first, last in segments_of(strengths)]

    checks = results["checks"]
    half = args.steps // 2
    chains = not args.no_chains

    if args.plan == "memory":
        run("base", whole(model))
        run("hook-1", whole(model, hooked((1.0,) * args.steps)))
        run("hook-off-on", whole(model, hooked(SCHEDULES["off-on"])))
        run("hook-on-off-on", whole(model, hooked(SCHEDULES["on-off-on"])))
        run("base-again", whole(model))
        checks["base_repeats_at_the_end"] = against("base-again", "base")
        run("static-1", whole(patcher_at(1.0)))
        checks["hook_1_equals_static_1"] = against("hook-1", "static-1")
        save()
        log("checks", json.dumps(checks, indent=1))
        log("done")
        return

    if args.plan == "guidance":
        # A negative conditioning that differs from the positive one: the same payload with a zeroed text embedding.
        negative = [[torch.zeros_like(c), d] for c, d in cond]
        cfg = 2.0

        def on_both(strengths):
            # One group on both conditionings, so one model call can carry both.
            group = hooks.create_hook_lora(lora, 1.0, 0.0)
            keyframes = hooks.HookKeyframeGroup()
            for strength, start, _ in segments_of(strengths):
                keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=0.0 if start == 0 else percent_between(start)))
            group.set_keyframes_on_hooks(keyframes)
            return hooks.set_hooks_for_conditioning(cond, group), hooks.set_hooks_for_conditioning(negative, group)

        def nth_call(label, which, step):
            return [c for c in done[label]["calls"] if c["conds"] == [which]][step]

        def same(a, b, side="output"):
            return all(c["identical"] for c in compare(a[side], b[side]))

        def structure(label):
            return [c["conds"] for c in results["runs"][label]["calls"]]

        on_off = SCHEDULES["on-off"]
        run("cfg-base", whole(model), negative, cfg)
        run("cfg-static-1", whole(patcher_at(1.0)), negative, cfg)
        checks["cfg_static_1_differs_from_base"] = results["runs"]["cfg-static-1"]["sha256"] != results["runs"]["cfg-base"]["sha256"]
        positive, hooked_negative = on_both((1.0,) * args.steps)
        run("cfg-hook-both-1", whole(model, positive), hooked_negative, cfg)
        checks["cfg_hook_on_both_1_equals_static_1"] = against("cfg-hook-both-1", "cfg-static-1")
        run("cfg-reference-both-on-off", reference_chain(on_off), negative, cfg)
        positive, hooked_negative = on_both(on_off)
        record = run("cfg-hook-both-on-off", whole(model, positive), hooked_negative, cfg)
        checks["cfg_hook_on_both_on_off_equals_reference"] = against("cfg-hook-both-on-off", "cfg-reference-both-on-off")
        checks["cfg_hook_on_both_on_off_strength_per_call"] = [c["multipliers"] for c in record["calls"]] == [
            [s] if s else [] for s in on_off for _ in range(len(record["calls"]) // args.steps)]
        checks["cfg_call_structure"] = {label: structure(label)[:2] for label in ("cfg-base", "cfg-static-1", "cfg-hook-both-1")}
        save()

        # A hook on the positive conditioning only. A zero-strength hook on the positive conditioning makes the
        # runs it is compared with call the model once per conditioning too, so single calls compare.
        off, off_on = hooked((0.0,) * args.steps), SCHEDULES["off-on"]
        split = segments_of(off_on)[1][1]
        run("cfg-base-separate", whole(model, off), negative, cfg)
        run("cfg-static-1-separate", whole(patcher_at(1.0), off), negative, cfg)
        record = run("cfg-hook-positive-1", whole(model, hooked((1.0,) * args.steps)), negative, cfg)
        checks.update({
            "positive_only_adapters_run_per_call": sorted({(tuple(c["conds"]), c["adapters_ran"]) for c in record["calls"]}),
            "positive_only_adapters_run_on_the_positive_call_only": all(
                c["adapters_ran"] == (len(targets) if c["conds"] == [0] else 0) for c in record["calls"]),
            "positive_only_first_positive_call_equals_static_1": same(nth_call("cfg-hook-positive-1", 0, 0), nth_call("cfg-static-1-separate", 0, 0)),
            "positive_only_first_negative_call_equals_base": same(nth_call("cfg-hook-positive-1", 1, 0), nth_call("cfg-base-separate", 1, 0)),
            "positive_only_first_negative_call_differs_from_static_1": not same(nth_call("cfg-hook-positive-1", 1, 0), nth_call("cfg-static-1-separate", 1, 0)),
            "positive_only_differs_from_hook_on_both": record["sha256"] != results["runs"]["cfg-hook-both-1"]["sha256"],
        })
        save()
        run("cfg-reference-off-on-separate", [(model, off, 0, split), (patcher_at(1.0), off, split, args.steps)], negative, cfg)
        record = run("cfg-hook-positive-off-on", whole(model, hooked(off_on)), negative, cfg)
        checks.update({
            "positive_only_off_on_adapters_run_per_call": [(c["conds"], c["adapters_ran"]) for c in record["calls"]],
            "positive_only_off_on_unhooked_steps_equal_base": all(
                same(nth_call("cfg-hook-positive-off-on", which, step), nth_call("cfg-base-separate", which, step))
                for which in (0, 1) for step in range(split)),
            "positive_only_off_on_switch_step_inputs_equal_reference": all(
                same(nth_call("cfg-hook-positive-off-on", which, split), nth_call("cfg-reference-off-on-separate", which, split), "input")
                for which in (0, 1)),
            "positive_only_off_on_switch_step_positive_call_equals_static_1": same(
                nth_call("cfg-hook-positive-off-on", 0, split), nth_call("cfg-reference-off-on-separate", 0, split)),
            "positive_only_off_on_switch_step_negative_call_equals_base": same(
                nth_call("cfg-hook-positive-off-on", 1, split), nth_call("cfg-base-separate", 1, split)),
            "positive_only_off_on_switch_step_negative_call_differs_from_static_1": not same(
                nth_call("cfg-hook-positive-off-on", 1, split), nth_call("cfg-reference-off-on-separate", 1, split)),
        })
        run("cfg-base-again", whole(model), negative, cfg)
        checks["cfg_base_repeats_at_the_end"] = against("cfg-base-again", "cfg-base")
        hooked_runs = [r for label, r in results["runs"].items() if "hook" in label]
        checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
        checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not base_model.dynamic_hook_adapters.applied
        save()
        log("checks", json.dumps(checks, indent=1, default=str))
        log("done")
        return

    # No hook: one call, and the same steps as two calls with the exact handoff.
    run("base", whole(model))
    if chains:
        run("base-two-calls", [(model, cond, 0, half), (model, cond, half, args.steps)])
        checks["no_hook_two_calls_equal_one_call"] = against("base-two-calls", "base")

    # Constant strength: the static bypass LoRA in one call and in two, then the hook.
    run("static-1", whole(patcher_at(1.0)))
    checks["static_1_differs_from_base"] = results["runs"]["static-1"]["sha256"] != results["runs"]["base"]["sha256"]
    if chains:
        run("static-1-two-calls", [(patcher_at(1.0), cond, 0, half), (patcher_at(1.0), cond, half, args.steps)])
        checks["static_1_two_calls_equal_one_call"] = against("static-1-two-calls", "static-1")
    run("static-0.5", whole(patcher_at(0.5)))
    if candidate:
        run("hook-1", whole(model, hooked((1.0,) * args.steps)))
        checks["hook_1_equals_static_1"] = against("hook-1", "static-1")
        run("hook-0.5", whole(model, hooked((0.5,) * args.steps)))
        checks["hook_0.5_equals_static_0.5"] = against("hook-0.5", "static-0.5")
        run("hook-0", whole(model, hooked((0.0,) * args.steps)))
        checks["hook_0_equals_base"] = against("hook-0", "base")

    # Changed schedules: the hook in one call against one call per strength.
    for name, strengths in SCHEDULES.items():
        if chains:
            run(f"reference-{name}", reference_chain(strengths))
        if candidate:
            record = run(f"hook-{name}", whole(model, hooked(strengths)))
            applied = [c["multipliers"] for c in record["calls"]]
            ran = [c["adapters_ran"] for c in record["calls"]]
            checks[f"{name}_strength_per_step"] = applied == [[s] if s else [] for s in strengths]
            checks[f"{name}_every_lora_layer_ran_on_hooked_steps_only"] = (
                ran == [len(targets) if s else 0 for s in strengths]
                and all(c["adapters_ran_are_the_lora_layers"] for c, s in zip(record["calls"], strengths) if s)
                and all(c["blocks_with_adapters_run"] == (len(target_blocks) if s else 0) for c, s in zip(record["calls"], strengths)))
            if chains:
                checks[f"{name}_hook_equals_reference"] = against(f"hook-{name}", f"reference-{name}")
            constants = [results["runs"][k]["sha256"] for k in ("base", "static-1", "static-0.5")]
            checks[f"{name}_differs_from_constant_strengths"] = record["sha256"] not in constants

    run("base-again", whole(model))
    checks["base_repeats_at_the_end"] = against("base-again", "base")
    if candidate:
        modules = list(base_model.modules())
        hooked_runs = [r for label, r in results["runs"].items() if label.startswith("hook-")]
        checks.update({
            "hooked_runs_stay_dynamic_on_the_loaded_model": all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs),
            "no_adapter_forward_left": not any(isinstance(m.__dict__.get("forward"), hook_bypass._ModuleAdapters) for m in modules),
            "no_adapter_device_copies_left": base_model.dynamic_hook_adapters.device_bytes() == 0 and not base_model.dynamic_hook_adapters.applied,
            "no_hook_patches_left": not model.hook_patches and not model.patches,
        })
    save()
    log("checks", json.dumps(checks, indent=1))
    log("done")


if __name__ == "__main__":
    main()
