"""On the weight-patching (non-dynamic) patcher: is a LoRA weight hook at strength zero the unhooked model, bit for bit?

The regional candidate runs a region once with its base when the region's weight hooks are all at strength zero.
That is run on GPU for hooks applied as forward adapters. This checks the path a conditioning takes when routing
falls back to the static delegate, where a hook rewrites the weights: zero strength must leave them unchanged.
"""
import copy
import json

import torch

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

import dinkster_inference.hooks  # noqa: E402
import dinkster_inference.model_patcher  # noqa: E402
import dinkster_inference.ops  # noqa: E402
from dinkster_inference.weight_adapter.lora import LoRAAdapter  # noqa: E402

CPU = torch.device("cpu")
results = {"torch": torch.__version__, "cases": []}

for dtype in (torch.float32, torch.bfloat16, torch.float16):
    for mode in (dinkster_inference.hooks.EnumHookMode.MaxSpeed, dinkster_inference.hooks.EnumHookMode.MinVram):
        torch.manual_seed(7)
        ops = dinkster_inference.ops.manual_cast
        model = torch.nn.Sequential(ops.Linear(12, 20), torch.nn.GELU(), ops.Linear(20, 6))
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.5)
        model.to(dtype)
        model.model_loaded_weight_memory = 0
        untouched = copy.deepcopy(model)
        x = torch.randn(4, 12)
        unhooked = model(x)

        patcher = dinkster_inference.model_patcher.ModelPatcher(model, CPU, CPU)
        patcher.set_hook_mode(mode)
        hook = dinkster_inference.hooks.WeightHook()
        hook.hook_keyframe.add(dinkster_inference.hooks.HookKeyframe(strength=0.0))
        patches = {"0.weight": LoRAAdapter(set(), (torch.randn(20, 3), torch.randn(3, 12), 1.5, None, None, None)),
                   "2.weight": LoRAAdapter(set(), (torch.randn(6, 2), torch.randn(2, 20), 0.5, None, None, None))}
        patcher.add_hook_patches(hook, patches, strength_patch=0.8)
        group = dinkster_inference.hooks.HookGroup()
        group.add(hook)

        def apply(strength):
            # As the keyframe machinery does when a hook's strength changes: drop its cached patched weights.
            hook.hook_keyframe.keyframes[0].strength = strength
            patcher.cached_hook_patches.clear()
            patcher.patch_hooks(None)
            patcher.apply_hooks(group)

        case = {"weights": str(dtype), "hook_mode": mode.name}
        apply(0.0)
        case["strength_zero_weights_identical"] = all(torch.equal(v, untouched.state_dict()[k]) for k, v in model.state_dict().items())
        case["strength_zero_output_identical"] = bool(torch.equal(model(x), unhooked))
        # Control: the same hook at strength one does change the weights, so the hook is live.
        apply(1.0)
        case["strength_one_changes_the_output"] = not torch.equal(model(x), unhooked)
        # And back to zero after it was on.
        apply(0.0)
        case["zero_after_one_weights_identical"] = all(torch.equal(v, untouched.state_dict()[k]) for k, v in model.state_dict().items())
        case["zero_after_one_output_identical"] = bool(torch.equal(model(x), unhooked))
        patcher.patch_hooks(None)
        patcher.clean_hooks()
        results["cases"].append(case)
        print(case)

# Quantized layers: the hook path converts the stored weight to float, patches it and stores it again in the
# layer's format, so zero strength is a round trip through the format.
import dinkster_inference.utils  # noqa: E402
from dinkster_inference.quant_ops import QuantizedTensor  # noqa: E402


def quantized_layer(layout, quant_format, **options):
    torch.manual_seed(11)
    weight = torch.randn(20, 256, dtype=torch.bfloat16)
    q = QuantizedTensor.from_float(weight, layout, **options)
    state = {"layer.weight": q._qdata, "layer.bias": torch.randn(20, dtype=torch.bfloat16), "layer.weight_scale": q._params.scale}
    state, _ = dinkster_inference.utils.convert_old_quants(
        state, metadata={"_quantization_metadata": json.dumps({"layers": {"layer": dict({"format": quant_format}, **{
            k: v for k, v in options.items() if k.startswith("convrot")})}})})
    model = torch.nn.Module()
    model.layer = dinkster_inference.ops.mixed_precision_ops({}).Linear(256, 20, device="cpu", dtype=torch.bfloat16)
    model.load_state_dict(state, strict=False)
    model.model_loaded_weight_memory = 0
    return model


for layout, quant_format, options in (("TensorCoreFP8E4M3Layout", "float8_e4m3fn", {}),
                                      ("TensorWiseINT8Layout", "int8_tensorwise", {"per_channel": True}),
                                      ("TensorWiseINT8Layout", "int8_tensorwise", {"per_channel": True, "convrot": True, "convrot_groupsize": 256})):
    for mode in (dinkster_inference.hooks.EnumHookMode.MaxSpeed, dinkster_inference.hooks.EnumHookMode.MinVram):
        case = {"weights": f"{quant_format} {options}", "hook_mode": mode.name}
        try:
            model = quantized_layer(layout, quant_format, **options)
            case["quantized"] = isinstance(model.layer.weight, QuantizedTensor)
            stored = model.layer.weight._qdata.clone() if case["quantized"] else model.layer.weight.clone()
            x = torch.randn(4, 256, dtype=torch.bfloat16)
            unhooked = model.layer(x)
            patcher = dinkster_inference.model_patcher.ModelPatcher(model, CPU, CPU)
            patcher.set_hook_mode(mode)
            hook = dinkster_inference.hooks.WeightHook()
            hook.hook_keyframe.add(dinkster_inference.hooks.HookKeyframe(strength=0.0))
            patcher.add_hook_patches(hook, {"layer.weight": LoRAAdapter(set(), (torch.randn(20, 3), torch.randn(3, 256), 1.5, None, None, None))},
                                     strength_patch=0.8)
            group = dinkster_inference.hooks.HookGroup()
            group.add(hook)

            def now():
                return model.layer.weight._qdata if isinstance(model.layer.weight, QuantizedTensor) else model.layer.weight

            def apply(strength):
                hook.hook_keyframe.keyframes[0].strength = strength
                patcher.cached_hook_patches.clear()
                patcher.patch_hooks(None)
                patcher.apply_hooks(group)

            def distance():
                out = model.layer(x).float()
                return {"stored_weight_elements_changed": int((now().view(torch.uint8) != stored.view(torch.uint8)).sum()) if now().shape == stored.shape and now().dtype == stored.dtype else "format changed",
                        "stored_weight_elements": stored.numel(),
                        "output_identical": bool(torch.equal(out, unhooked.float())),
                        "output_rel": float(torch.linalg.vector_norm(out - unhooked.float()) / torch.linalg.vector_norm(unhooked.float()))}

            apply(0.0)
            case["strength_zero"] = distance()
            apply(1.0)
            case["strength_one"] = distance()
            apply(0.0)
            case["zero_after_one"] = distance()
            patcher.patch_hooks(None)
            patcher.clean_hooks()
            case["after_removing_hooks"] = distance()
        except Exception as error:  # a format this host cannot build or patch is recorded, not hidden
            import traceback
            case["error"] = f"{type(error).__name__}: {error}"
            case["where"] = [f"{f.filename.split(chr(92))[-1]}:{f.lineno} {f.name}: {f.line}" for f in traceback.extract_tb(error.__traceback__)][-4:]
        results["cases"].append(case)
        print(case)

print(json.dumps(results, indent=1))
