"""Whether a LoRA on MiniMax H3's token refiner acts when it is a scheduled hook: small size, one GPU.

H3 runs its text projection and token refiner once per sampling call, while the conditioning is encoded,
not inside a model call. A weight hook is selected around model calls. This samples a synthetic LoRA that
targets only the linear layers of the token refiner three ways: not at all, through the library's static
bypass loader, and as a hook group on both conditionings at strength one. It records when the refiner ran,
what was selected or injected on its layers at that moment, and whether each result differs from no LoRA.

Runs against whichever dinkster-inference checkout is first on PYTHONPATH.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import torch

from hooks_exact_gpu import COND, DIT, PRUNE, RANK, SEED, DevicePeak, compare, digest, flat, log, temporal_shape

STEPS, CFG = 6, 2.0
WIDTH, HEIGHT, LENGTH = 320, 512, 22


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--up-std", type=float, default=0.004)
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)

    import comfy_aimdo.control

    import dinkster_inference.hook_bypass as hook_bypass
    import dinkster_inference.hooks as hooks
    import dinkster_inference.memory_management as memory_management
    import dinkster_inference.model_management as mm
    import dinkster_inference.model_patcher as model_patcher
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd
    import dinkster_inference.weight_adapter as weight_adapter

    device = mm.get_torch_device()
    if not comfy_aimdo.control.init_device(device.index):
        raise RuntimeError("comfy-aimdo did not initialize the device")
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True

    results = {"library": samplers.__file__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
               "arguments": vars(args), "shape": [WIDTH, HEIGHT, LENGTH], "steps": STEPS, "cfg": CFG, "seed": SEED,
               "runs": {}, "checks": {}}

    def save():
        (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="ascii")

    model = sd.load_diffusion_model(str(DIT))
    assert model.is_dynamic()
    base_model = model.model
    diffusion = base_model.diffusion_model

    # Rank 16 on every linear layer of the token refiner, and on nothing else.
    state, targets = {}, []
    generator = torch.Generator().manual_seed(SEED + 7)
    for name, module in diffusion.named_modules():
        if name.startswith("token_refiner.") and getattr(module, "in_features", None) and getattr(module, "out_features", None):
            state[f"{name}.lora_up.weight"] = torch.randn(module.out_features, RANK, generator=generator) * args.up_std
            state[f"{name}.lora_down.weight"] = torch.randn(RANK, module.in_features, generator=generator) / module.in_features ** 0.5
            state[f"{name}.alpha"] = torch.tensor(float(RANK))
            targets.append(name)
    refiner_layers = {name: diffusion.get_submodule(name) for name in targets}
    results["refiner_linear_layers"] = targets
    results["refiner_layer_types"] = sorted({type(m).__name__ for m in refiner_layers.values()})
    log("token refiner linear layers", len(targets), targets)

    cond = torch.load(COND, weights_only=False)["cond"]
    cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    negative = [[torch.zeros_like(c), d] for c, d in cond]
    latent_t, audio_t = temporal_shape(LENGTH)
    empty = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, HEIGHT // 16, WIDTH // 16]),
                                        torch.zeros([1, 32, 2, audio_t])))
    empty = sample_module.fix_empty_latent_channels(model, empty, None, None)
    noise = sample_module.prepare_noise(empty, SEED)
    sampler = samplers.sampler_object("euler")
    sigmas = samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", STEPS)

    # When the refiner runs: inside a model call or not, and what acts on its layers at that moment.
    state_now = {"in_model_call": False, "model_calls": 0}
    refiner_runs, adapter_calls = [], {"refiner": 0, "other": 0}
    refiner_ids = {id(m) for m in refiner_layers.values()}

    model_class = type(base_model)
    inner_apply = model_class.apply_model

    def apply_model(self, *a, **kw):
        state_now["in_model_call"] = True
        state_now["model_calls"] += 1
        try:
            return inner_apply(self, *a, **kw)
        finally:
            state_now["in_model_call"] = False

    model_class.apply_model = apply_model

    refiner = diffusion.token_refiner
    inner_refiner = type(refiner).forward

    def refiner_forward(self, *a, **kw):
        adapters = getattr(base_model, "dynamic_hook_adapters", None)
        selected = [] if adapters is None else [m for m in refiner_layers.values() if adapters.selected(m) is not None]
        injected = [m for m in refiner_layers.values()
                    if isinstance(getattr(m.__dict__.get("forward"), "__self__", None), weight_adapter.BypassForwardHook)]
        refiner_runs.append({"inside_a_model_call": state_now["in_model_call"], "model_calls_before": state_now["model_calls"],
                             "refiner_layers_with_a_selected_hook_adapter": len(selected),
                             "refiner_layers_with_a_static_bypass_forward": len(injected),
                             "refiner_layers_with_a_dispatch_hook": sum(1 for m in refiner_layers.values() if hasattr(m, "_dynamic_hook_adapters"))})
        return inner_refiner(self, *a, **kw)

    type(refiner).forward = refiner_forward

    inner_call = hook_bypass._ModuleAdapters.__call__

    def counted(self, x, *a, **kw):
        adapter_calls["refiner" if id(self.module) in refiner_ids else "other"] += 1
        return inner_call(self, x, *a, **kw)

    hook_bypass._ModuleAdapters.__call__ = counted

    latents = {}

    def run(label, patcher, positive, hooked_negative, extra=None):
        refiner_runs.clear()
        adapter_calls.update(refiner=0, other=0)
        state_now["model_calls"] = 0
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), DevicePeak() as peak:
            guider = samplers.CFGGuider(patcher)
            guider.inner_set_conds({"positive": positive, "negative": hooked_negative})
            guider.set_cfg(CFG)
            out = guider.sample(noise, empty, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=True, seed=SEED)
            torch.cuda.synchronize()
        latents[label] = flat(out.to(device="cpu"))
        record = {"sha256": digest(latents[label]), "model_calls": state_now["model_calls"],
                  "sampled_on_the_dynamic_patcher": guider.model_patcher.is_dynamic(),
                  "token_refiner_runs": [dict(r) for r in refiner_runs],
                  "hook_adapter_calls_on_refiner_layers": adapter_calls["refiner"],
                  "hook_adapter_calls_on_other_layers": adapter_calls["other"],
                  "peak_device_used_mib": peak.peak, "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
        record.update(extra or {})
        results["runs"][label] = record
        save()
        log(label, record["sha256"][:12], "model calls", record["model_calls"], "refiner runs", json.dumps(record["token_refiner_runs"]),
            "adapter calls on refiner layers", record["hook_adapter_calls_on_refiner_layers"])

    run("base", model, cond, negative)
    static, _ = sd.load_bypass_lora_for_models(model, None, dict(state), 1.0, 0.0)
    run("static-bypass-refiner-lora", static, cond, negative)

    group = hooks.create_hook_lora(state, 1.0, 0.0)
    hook = group.hooks[0]
    runs_as_adapter = hook_bypass.hook_runs_as_adapter(model, hook)
    positive = hooks.set_hooks_for_conditioning(cond, group)
    hooked_negative = hooks.set_hooks_for_conditioning(negative, group)
    run("hook-refiner-lora", model, positive, hooked_negative, {"hook_runs_as_adapter_before_sampling": runs_as_adapter})
    run("base-again", model, cond, negative)

    checks = results["checks"]
    checks["static_bypass_differs_from_no_lora"] = not all(c["identical"] for c in compare(latents["static-bypass-refiner-lora"], latents["base"]))
    checks["hook_equals_no_lora"] = all(c["identical"] for c in compare(latents["hook-refiner-lora"], latents["base"]))
    checks["hook_equals_static_bypass"] = all(c["identical"] for c in compare(latents["hook-refiner-lora"], latents["static-bypass-refiner-lora"]))
    checks["base_repeats_at_the_end"] = all(c["identical"] for c in compare(latents["base-again"], latents["base"]))
    results["static_bypass_against_no_lora"] = compare(latents["static-bypass-refiner-lora"], latents["base"])
    results["hook_against_static_bypass"] = compare(latents["hook-refiner-lora"], latents["static-bypass-refiner-lora"])
    save()
    log("checks", json.dumps(checks, indent=1))
    log("done")


if __name__ == "__main__":
    main()
