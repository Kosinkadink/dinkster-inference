"""Weight hooks applied in the forward pass instead of written into the weights.

A weight hook changes the model for some conditionings and some steps only, so the
weights in effect change between model calls. A patcher that streams weights on demand
has no resident weight to rewrite per call. For a plain LoRA on a linear layer the same
result comes from adding the LoRA path to the layer's output, which leaves the base
weights and their placement untouched.

Everything else a weight hook can carry stays unsupported here: callers ask
`hook_adapter_reason` before selecting this path.
"""
import copy
import contextvars
import threading

import dinkster_inference.lora
import dinkster_inference.memory_reservations
import dinkster_inference.model_management
import dinkster_inference.ops
import dinkster_inference.utils
from dinkster_inference.weight_adapter.bypass import get_module_type_info, parse_bypass_target
from dinkster_inference.weight_adapter.lora import LoRAAdapter


def patch_reason(model, key, patch):
    """Why one hook patch cannot run as a forward adapter, or None when it can."""
    _, adapter, strength_model, offset, function = patch
    try:
        key, output_slice = parse_bypass_target(key, offset, function)
    except ValueError as error:
        return str(error)
    if type(adapter) is not LoRAAdapter:
        kind = adapter[0] if isinstance(adapter, tuple) and adapter else type(adapter).__name__
        return f"{kind} is not a plain LoRA"
    up, down, _, mid, dora_scale, reshape = adapter.weights
    if mid is not None or dora_scale is not None or reshape is not None:
        return "the LoRA has a mid, DoRA or resizing part"
    if strength_model != 1.0:
        return "it scales the base weight"
    if not key.endswith(".weight"):
        return "it does not target a weight"
    module = dinkster_inference.utils.get_attr(model, key[:-len(".weight")])
    if (not isinstance(module, dinkster_inference.ops.CastWeightBiasOp) or get_module_type_info(module)["is_conv"]
            or not hasattr(module, "out_features") or not hasattr(module, "in_features")):
        return "the layer is not a linear operation"
    if module._combined_linear is not None:
        return "the layer runs as part of a combined linear"
    output_width = module.out_features
    if output_slice is not None:
        _, start, output_width = output_slice
        if start + output_width > module.out_features:
            return "the output slice exceeds the layer's width"
    if (up.ndim != 2 or down.ndim != 2 or up.shape[1] == 0 or up.shape[1] != down.shape[0]
            or (up.shape[0], down.shape[1]) != (output_width, getattr(module, "in_features", None))):
        return "the LoRA does not match the layer's shape"
    return None


def hook_adapter_reason(patcher, hook):
    """Why the patches registration will use cannot run as adapters, or None."""
    # Registration first restores the persistent patches, discarding the previous run's additions.
    registrations = patcher.hook_patches if patcher.hook_patches_backup is None else patcher.hook_patches_backup
    registered = registrations.get(hook.hook_ref)
    if registered is not None:
        for key, patches in registered.items():
            for patch in patches:
                reason = patch_reason(patcher.model, key, patch)
                if reason is not None:
                    return f"{key}: {reason}"
        return None
    weights = hook.weights
    if weights is None:
        return "the hook has no weights or registered patches"
    if hook.need_weight_init:
        weights = dinkster_inference.lora.load_lora(weights, dinkster_inference.lora.model_lora_keys_unet(patcher.model, {}), log_missing=False)
    model_keys = set(patcher.model.state_dict().keys())
    for k, patch in weights.items():
        try:
            key, _ = parse_bypass_target(k)
        except ValueError as error:
            return str(error)
        if key in model_keys:
            reason = patch_reason(patcher.model, k, (1.0, patch, 1.0, None, None))
            if reason is not None:
                return f"{key}: {reason}"
    return None


class _ModuleAdapters:
    """The adapter paths selected for one module in one invocation context."""

    def __init__(self, module, adapters, device_weights):
        self.module = module
        self.adapters = adapters
        self.device_weights = device_weights
        # The matrices are kept in the precision the layer's weight is stored in, as a merged LoRA would be.
        self.dtype = module.weight.dtype if module.weight.dtype.is_floating_point else None

    def __call__(self, x, out):
        dtype = self.dtype or x.dtype
        for source, selected, output_slice in self.adapters:
            # Copied contexts can run the same selection at once. Only this call
            # may fill and clear the adapter's temporary converted weights.
            adapter = copy.copy(selected)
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
            adapter.weights = (*matrices, source.weights[2], None, None, None)
            try:
                if output_slice is None:
                    out = out + adapter.h(x, out)
                else:
                    _, start, length = output_slice
                    patched = out.narrow(-1, start, length)
                    patched = patched + adapter.h(x, patched)
                    # Never change a base output another hook or caller may retain.
                    out = out.clone()
                    out.narrow(-1, start, length).copy_(patched)
            finally:
                adapter.weights = None
        return out

class HookAdapters:
    """Stable dispatch with invocation-local selection and job-owned device copies.

    A copied worker context inherits a selection, not a mutable selector shared with
    its submitter. Removing hooks never changes another context's forward. Device
    copies survive conditioning switches and cleanup until the memory job releases
    its last user and streams. Serialized callers without a job keep explicit cleanup.

    Within that lifetime, matrix copies are shared by source tensor identity,
    target device and dtype. Entries retain (source, mutation version, converted matrix),
    never adapter alpha or strength. Untracked inference tensors bypass the cache.
    """

    def __init__(self):
        self._selection = contextvars.ContextVar("hook_adapter_selection", default=None)
        self._serial = {}
        self._serial_weights = {}
        self._jobs = {}
        self._lock = threading.RLock()

    def __deepcopy__(self, memo):
        # A device deepclone gets dispatch of its own, never the source job's selection.
        clone = type(self)()
        memo[id(self)] = clone
        return clone

    @property
    def device_weights(self):
        job = dinkster_inference.memory_reservations.current()
        if job is None:
            return self._serial_weights
        with self._lock:
            if job not in self._jobs:
                weights = self._jobs[job] = {}

                def release():
                    with self._lock:
                        self._jobs.pop(job, None)
                        weights.clear()

                job.on_release(release)
            return self._jobs[job]

    def selected(self, module):
        job = dinkster_inference.memory_reservations.current()
        if job is None:
            return self._serial.get(module)
        selection = self._selection.get()
        if selection is not None and selection[0] is job:
            return selection[1].get(module)
        return None

    def _dispatch(self, module, args, kwargs, output):
        selected = self.selected(module)
        if selected is not None:
            return selected(args[0] if args else kwargs["input"], output)
        return output

    def apply(self, model, combined_patches):
        """Add the adapter path of every patch in `combined_patches` to its module's output."""
        selection = {}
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
                    _, output_slice = parse_bypass_target(key, patch[3], patch[4])
                    adapters.append((patch[1], adapter, output_slice))
            if adapters:
                module = dinkster_inference.utils.get_attr(model, key[:-len(".weight")])
                selection[module] = _ModuleAdapters(module, adapters, self.device_weights)
        # Install once, after validation, without replacing forward or toggling fused
        # flags. The hook itself retains no adapter or tensor from any job.
        with self._lock:
            for module in selection:
                if not hasattr(module, "_dynamic_hook_adapters"):
                    module._dynamic_hook_adapters = self
                    module.register_forward_hook(self._dispatch, with_kwargs=True)
        job = dinkster_inference.memory_reservations.current()
        if job is None:
            self._serial = selection
        else:
            self._selection.set((job, selection))

    def remove(self):
        if dinkster_inference.memory_reservations.current() is None:
            self._serial = {}
        else:
            self._selection.set(None)

    def release(self):
        self.remove()
        if dinkster_inference.memory_reservations.current() is None:
            self._serial_weights.clear()

    def device_bytes(self):
        return sum(entry[2].numel() * entry[2].element_size() for entry in self.device_weights.values())
