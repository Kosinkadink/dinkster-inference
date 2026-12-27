"""Where a hook LoRA and the static bypass LoRA first differ, layer by layer, on one model call (scratch)."""
import comfy_aimdo.control

comfy_aimdo.control.init()

import json
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import hooks_gpu as h  # noqa: E402


def sha(t):
    # Sum of the float32 bit patterns, computed on the device: any changed element changes it.
    return int(t.detach().float().contiguous().view(torch.int32).sum(dtype=torch.int64))


def main():
    logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    import dinkster_inference.hooks as hooks
    import dinkster_inference.memory_management as memory_management
    import dinkster_inference.model_management as mm
    import dinkster_inference.model_patcher as model_patcher
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd

    assert comfy_aimdo.control.init_device(mm.get_torch_device().index)
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True
    model = sd.load_diffusion_model(str(h.DIT))
    named = dict(model.model.diffusion_model.named_modules())
    lora, targets = {}, []
    generator = torch.Generator().manual_seed(h.SEED)
    for name, module in named.items():
        if "blocks." in name and getattr(module, "in_features", None) and getattr(module, "out_features", None):
            lora[f"{name}.lora_up.weight"] = torch.randn(module.out_features, h.RANK, generator=generator) * 0.004
            lora[f"{name}.lora_down.weight"] = torch.randn(h.RANK, module.in_features, generator=generator) / module.in_features ** 0.5
            lora[f"{name}.alpha"] = torch.tensor(float(h.RANK))
            targets.append(name)
    cond = torch.load(h.COND, weights_only=False)["cond"]
    cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=h.PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    latent_t, audio_t = h.temporal_shape(h.LENGTH)
    latent = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, h.HEIGHT // 16, h.WIDTH // 16]), torch.zeros([1, 32, 2, audio_t])))
    latent = sample_module.fix_empty_latent_channels(model, latent, None, None)
    noise = sample_module.prepare_noise(latent, h.SEED)
    sampler = samplers.sampler_object("res_multistep")
    model_sampling = model.get_model_object("model_sampling")

    records = {}

    def record(name):
        def hook(module, args, output):
            records.setdefault(name, []).append((sha(args[0]), sha(output), str(args[0].dtype), str(output.dtype)))
        return hook

    for name in targets:
        named[name].register_forward_hook(record(name))

    def run(patcher, positive):
        records.clear()
        guider = samplers.CFGGuider(patcher)
        guider.inner_set_conds({"positive": positive})
        sigmas = samplers.calculate_sigmas(model_sampling, "simple", 1)
        guider.sample(noise, latent, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=True, seed=h.SEED)
        return {k: list(v) for k, v in records.items()}

    static, _ = sd.load_bypass_lora_for_models(model, None, lora, 1.0, 0.0)
    injection = static.injections["bypass_lora"][0]
    a = run(static, cond)
    manager = next(c.cell_contents for c in injection.inject.__closure__ if hasattr(c.cell_contents, "hooks"))
    static_adapter_weights = sorted({f"{hk.adapter.weights[0].dtype}/{hk.adapter.weights[0].device}" for hk in manager.hooks})
    group = hooks.create_hook_lora(lora, 1.0, 0.0)
    b = run(model, hooks.set_hooks_for_conditioning(cond, group))

    weight_dtypes = {}
    for name in targets:
        weight = named[name].weight
        weight_dtypes.setdefault(f"{type(weight).__name__}/{getattr(weight, 'dtype', None)}", []).append(name)
    order = list(a.keys())
    same_in_diff_out = [n for n in order if a[n][0][0] == b[n][0][0] and a[n][0][1] != b[n][0][1]]
    diff_in = [n for n in order if a[n][0][0] != b[n][0][0]]
    first = next((n for n in order if a[n] != b[n]), None)
    out = {
        "targets": len(targets), "called_static": len(a), "called_hook": len(b),
        "calls_per_module_static": sorted({len(v) for v in a.values()}), "calls_per_module_hook": sorted({len(v) for v in b.values()}),
        "same_order": list(a.keys()) == list(b.keys()),
        "never_called": [n for n in targets if n not in b],
        "called_twice": [n for n in order if len(b[n]) > 1][:20],
        "input_dtypes": sorted({v[0][2] for v in b.values()}),
        "fp32_input_modules": [n for n in order if b[n][0][2] == "torch.float32"][:20],
        "first_difference": first, "first_difference_static": a.get(first), "first_difference_hook": b.get(first),
        "same_input_different_output": len(same_in_diff_out), "same_input_different_output_names": same_in_diff_out[:12],
        "different_input": len(diff_in),
        "weight_kinds": {k: [len(v), v[:3]] for k, v in weight_dtypes.items()},
        "static_adapter_weights": static_adapter_weights,
    }
    print(json.dumps(out, indent=1))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1), encoding="ascii")


if __name__ == "__main__":
    main()
