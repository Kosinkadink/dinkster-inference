"""Weight hooks applied in the forward pass instead of written into the weights.

A weight hook changes the model for some conditionings and some steps only, so the
weights in effect change between model calls. A patcher that streams weights on demand
has no resident weight to rewrite per call. For a plain LoRA on a linear layer the same
result comes from adding the LoRA path to the layer's output, which leaves the base
weights and their placement untouched.

Everything else a weight hook can carry stays unsupported here: callers ask
`hook_runs_as_adapter` first and keep their weight-patching path for the rest.
"""
import copy

import dinkster_inference.lora
import dinkster_inference.model_management
import dinkster_inference.ops
import dinkster_inference.utils
from dinkster_inference.weight_adapter.bypass import get_module_type_info
from dinkster_inference.weight_adapter.lora import LoRAAdapter


def patch_reason(model, key, patch):
    """Why one hook patch cannot run as a forward adapter, or None when it can."""
    _, adapter, strength_model, offset, function = patch
    if type(adapter) is not LoRAAdapter:
        return "it is not a plain LoRA"
    up, down, _, mid, dora_scale, reshape = adapter.weights
    if mid is not None or dora_scale is not None or reshape is not None:
        return "the LoRA has a mid, DoRA or resizing part"
    if strength_model != 1.0 or offset is not None or function is not None:
        return "it scales, slices or transforms the base weight"
    if not key.endswith(".weight"):
        return "it does not target a weight"
    module = dinkster_inference.utils.get_attr(model, key[:-len(".weight")])
    if not isinstance(module, dinkster_inference.ops.CastWeightBiasOp) or get_module_type_info(module)["is_conv"]:
        return "the layer is not a linear operation"
    if module._combined_linear is not None:
        return "the layer runs as part of a combined linear"
    if up.ndim != 2 or down.ndim != 2 or (up.shape[0], down.shape[1]) != (getattr(module, "out_features", None), getattr(module, "in_features", None)):
        return "the LoRA does not match the layer's shape"
    return None


def hook_runs_as_adapter(patcher, hook):
    """Whether the patches registration will use for this hook can run as adapters."""
    # Registration first restores the persistent patches, discarding the previous run's additions.
    registrations = patcher.hook_patches if patcher.hook_patches_backup is None else patcher.hook_patches_backup
    registered = registrations.get(hook.hook_ref)
    if registered is not None:
        return all(patch_reason(patcher.model, key, patch) is None
                   for key, patches in registered.items() for patch in patches)
    weights = hook.weights
    if hook.need_weight_init:
        weights = dinkster_inference.lora.load_lora(weights, dinkster_inference.lora.model_lora_keys_unet(patcher.model, {}), log_missing=False)
    model_keys = set(patcher.model.state_dict().keys())
    for k, patch in weights.items():
        key, offset, function = (k, None, None) if isinstance(k, str) else (k[0], k[1], k[2] if len(k) > 2 else None)
        if key in model_keys and patch_reason(patcher.model, key, (1.0, patch, 1.0, offset, function)) is not None:
            return False
    return True


class _ModuleAdapters:
    """A module's forward with the adapter paths of the applied hooks added to its output."""

    def __init__(self, module, adapters, device_weights):
        self.module = module
        self.adapters = adapters
        self.device_weights = device_weights
        self.had_forward = "forward" in module.__dict__
        self.forward = module.forward
        self.force_forward = module.comfy_force_forward
        # The matrices are kept in the precision the layer's weight is stored in, as a merged LoRA would be.
        self.dtype = module.weight.dtype if module.weight.dtype.is_floating_point else None
        # Fused callers read the weight directly; this sends them through forward.
        module.comfy_force_forward = True
        module.forward = self

    def __call__(self, x, *args, **kwargs):
        out = self.forward(x, *args, **kwargs)
        dtype = self.dtype or x.dtype
        for source, adapter in self.adapters:
            matrices = []
            for matrix in source.weights[:2]:
                key = (id(matrix), x.device, dtype)
                # Inference tensors have no mutation counter, so their copies cannot be reused safely.
                version = None if matrix.is_inference() else matrix._version
                entry = self.device_weights.get(key)
                if version is None or entry is None or entry[1] != version:
                    converted = dinkster_inference.model_management.cast_to(matrix, dtype=dtype, device=x.device)
                    # Keep the source alive so Python cannot reuse its identity for another matrix.
                    entry = (matrix, version, converted)
                    if version is not None:
                        self.device_weights[key] = entry
                matrices.append(entry[2])
            # Overlapping calls must not overwrite or clear each other's temporary weights.
            adapter = copy.copy(adapter)
            adapter.weights = (*matrices, source.weights[2], None, None, None)
            try:
                out = out + adapter.h(x, out)
            finally:
                adapter.weights = None
        return out

    def restore(self):
        if self.had_forward:
            self.module.forward = self.forward
        else:
            del self.module.forward
        self.module.comfy_force_forward = self.force_forward


class HookAdapters:
    """The forward adapters one model currently runs with, and their device copies.

    In a serialized sampling lifetime, matrix copies are shared by source tensor identity,
    target device and dtype. Entries retain (source, mutation version, converted matrix),
    never adapter alpha or strength. Untracked inference tensors bypass the cache.
    `remove` restores forwards but keeps copies; `release` drops them.
    """

    def __init__(self):
        self.applied = []
        self.device_weights = {}

    def apply(self, model, combined_patches):
        """Add the adapter path of every patch in `combined_patches` to its module's output."""
        for key, patches in combined_patches.items():
            adapters = []
            for patch in patches:
                reason = patch_reason(model, key, patch)
                if reason is not None:
                    raise RuntimeError(f"Weight hook on {key} cannot run without patching weights: {reason}")
                # Zero strength adds nothing, and skipping it keeps the output exactly the unhooked one.
                if patch[0] != 0.0:
                    adapter = copy.copy(patch[1])
                    adapter.multiplier = patch[0]
                    adapters.append((patch[1], adapter))
            if adapters:
                module = dinkster_inference.utils.get_attr(model, key[:-len(".weight")])
                self.applied.append(_ModuleAdapters(module, adapters, self.device_weights))

    def remove(self):
        while self.applied:
            self.applied.pop().restore()

    def release(self):
        self.remove()
        self.device_weights.clear()

    def device_bytes(self):
        return sum(entry[2].numel() * entry[2].element_size() for entry in self.device_weights.values())
