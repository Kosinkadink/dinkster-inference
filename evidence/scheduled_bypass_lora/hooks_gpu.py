"""Scheduled model LoRA hooks on the dynamic (AIMDO) patcher: MiniMax H3 on one GPU (scratch evidence).

Runs against whichever dinkster-inference checkout is first on PYTHONPATH. "proto" is the
branch that applies weight hooks as forward adapters; "main" is unmodified origin/main,
where hooked conditioning switches the guider to a non-dynamic patcher. Both sample the
same model, conditioning, seed and synthetic LoRA, so their latents compare directly.
"""
import comfy_aimdo.control

comfy_aimdo.control.init()

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import psutil
import torch

LANE = Path(__file__).resolve().parents[1]
COND = LANE / "gpu-run" / "cond.pt"
DIT = LANE / "models" / "diffusion_models" / "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
WIDTH, HEIGHT, LENGTH, SEED, STEPS = 480, 832, 56, 2374, 8
PRUNE = 0.7
RANK = 16
SCHEDULE = ((1.0, 0.0), (0.5, 0.35), (0.0, 0.7))  # (strength, start_percent)
COMMIT_LIMIT = 0.92


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def temporal_shape(length):
    frames = max(5, length)
    while frames % 17 != 5:
        frames += 1
    latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    return latent_t, round(frames / 24 * 40)


def parts(value):
    return [t.detach().float().cpu() for t in value.unbind()] if hasattr(value, "unbind") and not isinstance(value, torch.Tensor) else [value.detach().float().cpu()]


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def check_commit():
    swap, ram = psutil.swap_memory(), psutil.virtual_memory()
    used = (ram.total - ram.available + swap.used) / (ram.total + swap.total)
    if used > COMMIT_LIMIT:
        log("stopping: system memory commit", round(used, 3))
        sys.exit(4)
    return used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("proto", "main"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--up-std", type=float, default=0.004)
    parser.add_argument("--hooked-first", action="store_true", help="main only: sample the hooked runs before anything loads the dynamic patcher")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    comfy_aimdo.control.set_log_info()
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True

    results = {"mode": args.mode, "hooked_first": args.hooked_first, "library": samplers.__file__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "steps": STEPS, "seed": SEED, "prune_ratio": PRUNE,
               "rank": RANK, "up_std": args.up_std, "schedule": SCHEDULE, "runs": [], "checks": {}}
    results_path = out_dir / "results.json"

    def save():
        results_path.write_text(json.dumps(results, indent=1), encoding="ascii")

    t0 = time.perf_counter()
    model = sd.load_diffusion_model(str(DIT))
    results["dit_load_seconds"] = time.perf_counter() - t0
    results["patcher"] = type(model).__name__
    log("DiT", type(model).__name__, "dynamic", model.is_dynamic(), "seconds", round(results["dit_load_seconds"], 1))
    assert model.is_dynamic()
    base_model = model.model

    # A LoRA over every linear layer of the transformer blocks, in the regular lora_up/lora_down layout.
    # The token refiner's layers get their own LoRA: they run once while conditioning is prepared, not in a model call.
    lora, targets, refiner_lora = {}, [], {}
    generator = torch.Generator().manual_seed(SEED)
    for name, module in base_model.diffusion_model.named_modules():
        if "blocks." in name and getattr(module, "in_features", None) and getattr(module, "out_features", None):
            entries = lora if name.startswith("blocks.") else refiner_lora
            entries[f"{name}.lora_up.weight"] = torch.randn(module.out_features, RANK, generator=generator) * args.up_std
            entries[f"{name}.lora_down.weight"] = torch.randn(RANK, module.in_features, generator=generator) / module.in_features ** 0.5
            entries[f"{name}.alpha"] = torch.tensor(float(RANK))
            if entries is lora:
                targets.append(name)
    results["refiner_lora_modules"] = len(refiner_lora) // 3
    results["lora_modules"] = len(targets)
    results["lora_bytes"] = sum(t.numel() * t.element_size() for t in lora.values())
    results["lora_module_types"] = sorted({type(dict(base_model.diffusion_model.named_modules())[n]).__qualname__ for n in targets})
    log("LoRA modules", len(targets), "MiB", round(results["lora_bytes"] / 2**20, 1), results["lora_module_types"])
    dora = dict(lora)
    first = dict(base_model.diffusion_model.named_modules())[targets[0]]
    dora[f"{targets[0]}.dora_scale"] = torch.ones(first.out_features, 1)

    cond = torch.load(COND, weights_only=False)["cond"]
    cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    latent_t, audio_t = temporal_shape(LENGTH)
    latent = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, HEIGHT // 16, WIDTH // 16]),
                                         torch.zeros([1, 32, 2, audio_t])))
    latent = sample_module.fix_empty_latent_channels(model, latent, None, None)
    noise = sample_module.prepare_noise(latent, SEED)
    sampler = samplers.sampler_object("res_multistep")
    model_sampling = model.get_model_object("model_sampling")

    def hooked(source, schedule, lora_sd=lora):
        group = hooks.create_hook_lora(lora_sd, 1.0, 0.0)
        keyframes = hooks.HookKeyframeGroup()
        for strength, start_percent in schedule:
            keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=start_percent))
        group.set_keyframes_on_hooks(keyframes)
        return hooks.set_hooks_for_conditioning(source, group)

    def expected_strengths(schedule, sigmas):
        # The keyframe in effect at a step is the last one whose start sigma is at or above the step's sigma.
        starts = [(float(model_sampling.percent_to_sigma(p)), s) for s, p in schedule]
        return [[s for start, s in starts if start >= float(sigma)][-1] for sigma in sigmas[:-1]]

    # Every model call records its sigma, which conditionings it carries and the adapters applied to the model it runs on.
    calls = []
    capture = {"on": False}
    model_class = type(base_model)
    inner_apply = model_class.apply_model

    def apply_model(self, x, t, *a, **kw):
        adapters = getattr(self, "dynamic_hook_adapters", None)
        applied = [] if adapters is None else adapters.applied
        record = {"sigma": float(t.flatten()[0]), "conds": list(kw.get("transformer_options", {}).get("cond_or_uncond", [])),
                  "batch": int(x.shape[0]) if isinstance(x, torch.Tensor) else None,
                  "hooked_modules": len(applied),
                  "multipliers": sorted({round(float(adapter.multiplier), 6) for m in applied for _, adapter in m.adapters}),
                  "adapter_device_mib": 0 if adapters is None else adapters.device_bytes() / 2**20,
                  "model_is_base": self is base_model}
        out = inner_apply(self, x, t, *a, **kw)
        if capture["on"]:
            record["output"] = parts(out)
        calls.append(record)
        return out

    model_class.apply_model = apply_model

    adapter_calls = {}
    if args.mode == "proto":
        import dinkster_inference.hook_bypass as hook_bypass

        inner_call = hook_bypass._ModuleAdapters.__call__

        def counted(self, x, *a, **kw):
            adapter_calls[id(self.module)] = adapter_calls.get(id(self.module), 0) + 1
            return inner_call(self, x, *a, **kw)

        hook_bypass._ModuleAdapters.__call__ = counted

    def run(label, patcher, positive, negative=None, cfg=1.0, steps=STEPS, keep_outputs=False):
        check_commit()
        calls.clear()
        adapter_calls.clear()
        capture["on"] = keep_outputs
        guider = samplers.CFGGuider(patcher)
        conds = {"positive": positive}
        if negative is not None:
            conds["negative"] = negative
        set_conds_start = time.perf_counter()
        guider.inner_set_conds(conds)
        set_conds_seconds = time.perf_counter() - set_conds_start
        guider.set_cfg(cfg)
        sigmas = samplers.calculate_sigmas(model_sampling, "simple", steps)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamps, device_used = [], []

        def callback(step, x0, x, total):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            free, total_memory = torch.cuda.mem_get_info()
            device_used.append((total_memory - free) / 2**20)

        uuid_before = patcher.patches_uuid
        start = time.perf_counter()
        out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=None, callback=callback, disable_pbar=True, seed=SEED)
        torch.cuda.synchronize()
        end = time.perf_counter()
        tensors = parts(out)
        torch.save(tensors, out_dir / f"latent_{label}.pt")
        step_seconds = [b - a for a, b in zip([start] + stamps[:-1], stamps)]
        later = sorted(step_seconds[1:])
        used = guider.model_patcher
        record = {
            "label": label, "cfg": cfg, "steps": steps, "sha256": digest(tensors),
            "sampling_patcher": type(used).__name__, "sampling_patcher_dynamic": used.is_dynamic(),
            "sampled_on_loaded_model": all(c["model_is_base"] for c in calls),
            "set_conds_seconds": set_conds_seconds, "total_seconds": end - start, "first_step_seconds": step_seconds[0],
            "median_later_step_seconds": later[len(later) // 2] if later else None,
            "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_device_used_mib": max(device_used), "process_rss_gib": psutil.Process().memory_info().rss / 2**30,
            "commit_fraction": check_commit(),
            "dynamic_loaded_mib": model.loaded_size() / 2**20, "delegate_loaded_mib": None if used.is_dynamic() else used.loaded_size() / 2**20,
            "patches_uuid_changed": patcher.patches_uuid != uuid_before,
            "model_calls": len(calls),
            "calls": [{k: v for k, v in c.items() if k != "output"} for c in calls],
            "sigmas": [float(s) for s in sigmas],
            "peak_adapter_device_mib": max(c["adapter_device_mib"] for c in calls),
            "hooked_modules_called_per_model_call": sorted(set(adapter_calls.values())),
            "hooked_modules_seen": len(adapter_calls),
        }
        results["runs"].append(record)
        save()
        log(label, record["sampling_patcher"], "total", round(record["total_seconds"], 1), "later step", record["median_later_step_seconds"],
            "device MiB", round(record["peak_device_used_mib"]), "rss GiB", round(record["process_rss_gib"], 1), record["sha256"][:12])
        return record, [c for c in calls]

    def step_multipliers(record):
        # One entry per step: the multipliers on the model for the positive conditioning's call.
        return [c["multipliers"] for c in record["calls"] if 0 in c["conds"]]

    checks = results["checks"]

    # Applying a weight hook group straight on the dynamic patcher.
    probe = model.clone()
    group = hooks.create_hook_lora(lora, 1.0, 0.0)
    probe.register_all_hook_patches(group, hooks.create_target_dict(hooks.EnumWeightTarget.Model), {}, hooks.HookGroup())
    try:
        probe.apply_hooks(group)
        checks["direct_apply_on_dynamic"] = "applied"
        probe.clean_hooks()
    except RuntimeError as error:
        checks["direct_apply_on_dynamic"] = f"RuntimeError: {error}"
    probe.restore_hook_patches()
    log("direct apply:", checks["direct_apply_on_dynamic"])
    save()

    if not args.hooked_first:
        base_a, _ = run("base-a", model, cond)
        static, _ = sd.load_bypass_lora_for_models(model, None, lora, 1.0, 0.0)
        static_1, _ = run("static-bypass-1", static, cond)
        checks["static_bypass_stays_dynamic"] = static_1["sampling_patcher_dynamic"]

    if args.mode == "proto":
        hook_1, _ = run("hook-1", model, hooked(cond, ((1.0, 0.0),)))
        hook_0, _ = run("hook-0", model, hooked(cond, ((0.0, 0.0),)))
        hook_half, _ = run("hook-0.5", model, hooked(cond, ((0.5, 0.0),)))
        static_half_patcher, _ = sd.load_bypass_lora_for_models(model, None, lora, 0.5, 0.0)
        static_half, _ = run("static-bypass-0.5", static_half_patcher, cond)
        scheduled, _ = run("hook-scheduled", model, hooked(cond, SCHEDULE))
        expected = expected_strengths(SCHEDULE, scheduled["sigmas"])
        checks.update({
            "hooked_runs_stay_dynamic": all(r["sampling_patcher_dynamic"] and r["sampled_on_loaded_model"] for r in (hook_1, hook_0, hook_half, scheduled)),
            "hook_1_equals_static_bypass_1": hook_1["sha256"] == static_1["sha256"],
            "hook_0.5_equals_static_bypass_0.5": hook_half["sha256"] == static_half["sha256"],
            "hook_0_equals_base": hook_0["sha256"] == base_a["sha256"],
            "hook_1_differs_from_base": hook_1["sha256"] != base_a["sha256"],
            "hook_0.5_differs_from_hook_1": hook_half["sha256"] != hook_1["sha256"],
            "scheduled_differs_from_constant": scheduled["sha256"] not in (hook_1["sha256"], hook_half["sha256"], hook_0["sha256"]),
            "scheduled_expected_strengths": expected,
            "scheduled_applied_multipliers": step_multipliers(scheduled),
            "scheduled_matches_expected": step_multipliers(scheduled) == [[s] if s else [] for s in expected],
            "every_hooked_module_ran_in_every_call": min(hook_1["hooked_modules_called_per_model_call"]) >= hook_1["model_calls"] and hook_1["hooked_modules_seen"] == len(targets),
        })
        save()

        # Layers that run while conditioning is prepared are outside any hook; the static bypass reaches them.
        refiner_hook, _ = run("hook-refiner-only", model, hooked(cond, ((1.0, 0.0),), refiner_lora))
        refiner_static_patcher, _ = sd.load_bypass_lora_for_models(model, None, refiner_lora, 1.0, 0.0)
        refiner_static, _ = run("static-bypass-refiner-only", refiner_static_patcher, cond)
        checks.update({
            "refiner_hook_stays_dynamic": refiner_hook["sampling_patcher_dynamic"],
            "refiner_hook_equals_base": refiner_hook["sha256"] == base_a["sha256"],
            "refiner_static_bypass_differs_from_base": refiner_static["sha256"] != base_a["sha256"],
        })
        save()

        # Isolation: a zero-strength hook on the positive conditioning makes every run call the model once per conditioning.
        zero = hooked(cond, ((0.0, 0.0),))
        _, plain_calls = run("isolation-plain", model, zero, negative=cond, cfg=2.0, steps=2, keep_outputs=True)
        _, static_calls = run("isolation-static-bypass", static, zero, negative=cond, cfg=2.0, steps=2, keep_outputs=True)
        positive_only, hooked_calls = run("isolation-hook-positive", model, hooked(cond, ((1.0, 0.0),)), negative=cond, cfg=2.0, steps=2, keep_outputs=True)

        def first(found, index):
            return next(c for c in found if c["conds"] == [index])

        def same(a, b):
            return all(torch.equal(x, y) for x, y in zip(a["output"], b["output"]))

        checks.update({
            "isolation_calls": [(c["conds"], c["hooked_modules"]) for c in positive_only["calls"]],
            "isolation_positive_equals_static_bypass": same(first(hooked_calls, 0), first(static_calls, 0)),
            "isolation_negative_equals_plain": same(first(hooked_calls, 1), first(plain_calls, 1)),
            "isolation_positive_differs_from_plain": not same(first(hooked_calls, 0), first(plain_calls, 0)),
            "isolation_negative_differs_from_static_bypass": not same(first(hooked_calls, 1), first(static_calls, 1)),
        })
        capture["on"] = False
        save()

        base_b, _ = run("base-b", model, cond)
        modules = list(base_model.modules())
        checks.update({
            "base_repeats_after_hooks": base_b["sha256"] == base_a["sha256"],
            # The existing static bypass leaves the original bound forward as an instance attribute when it ejects.
            "no_adapter_forward_left": not any(isinstance(m.__dict__.get("forward"), hook_bypass._ModuleAdapters) for m in modules),
            "instance_forwards_left_by_static_bypass": sum("forward" in m.__dict__ for m in modules),
            "no_force_forward_left": not any(getattr(m, "comfy_force_forward", False) for m in modules),
            "no_adapter_device_copies_left": base_model.dynamic_hook_adapters.device_bytes() == 0 and not base_model.dynamic_hook_adapters.applied,
            "no_hook_patches_left": not model.hook_patches and not model.patches,
        })
        save()

        # A hook the adapters cannot express still takes the non-dynamic patcher, as on main.
        guider = samplers.CFGGuider(model)
        guider.inner_set_conds({"positive": hooked(cond, ((1.0, 0.0),))})
        checks["plain_lora_hook_keeps_dynamic"] = guider.model_patcher.is_dynamic()
        check_commit()
        guider = samplers.CFGGuider(model)
        guider.inner_set_conds({"positive": hooked(cond, ((1.0, 0.0),), dora)})
        checks["dora_hook_patcher"] = type(guider.model_patcher).__name__
        checks["dora_hook_takes_non_dynamic"] = not guider.model_patcher.is_dynamic()
        save()
    else:
        hook_1, _ = run("hook-1", model, hooked(cond, ((1.0, 0.0),)))
        checks["hooked_run_patcher"] = hook_1["sampling_patcher"]
        checks["hooked_run_stays_dynamic"] = hook_1["sampling_patcher_dynamic"]
        checks["hooked_run_sampled_on_loaded_model"] = hook_1["sampled_on_loaded_model"]
        save()
        scheduled, _ = run("hook-scheduled", model, hooked(cond, SCHEDULE))
        hook_0, _ = run("hook-0", model, hooked(cond, ((0.0, 0.0),)))
        refiner_hook, _ = run("hook-refiner-only", model, hooked(cond, ((1.0, 0.0),), refiner_lora))
        checks["refiner_hook_equals_zero_strength_hook"] = refiner_hook["sha256"] == hook_0["sha256"]
        if args.hooked_first:
            base_a, _ = run("base-after-hooks", model, cond)
        checks["zero_strength_hook_equals_dynamic_base"] = hook_0["sha256"] == base_a["sha256"]
        save()

    log("checks", json.dumps({k: v for k, v in checks.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
