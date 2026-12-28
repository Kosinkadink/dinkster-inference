"""Execution-scoped resident CLIP text ranges, without a generation backend.

Plain CLIP and dense Qwen3 loops have checked adapters. Other encoder families
need their own checked loop adapters; their presence is not capability.
"""

import contextlib
import copy
import functools
import logging
import numbers

import torch

from . import clip_model, memory_reservations, model_management, model_patcher
from .block_placement import PlacementRefused, plan_spans


def preferences(clip, *, devices=None, counts=None, max_gpus=None, strategy="auto"):
    """Copy intent without requiring an ordinary encoder or changing shared options."""
    exact = None
    if strategy.startswith("exact:"):
        _, value, strategy = strategy.split(":", 2)
        exact = int(value)
        if exact < 1:
            raise ValueError("CLIP exact GPU count must be positive")
    required = strategy.startswith("require:")
    if required:
        strategy = strategy.removeprefix("require:")
    if max_gpus is not None and (type(max_gpus) is not int or max_gpus < 1):
        raise ValueError("CLIP GPU count must be a positive integer")
    selected = clip.clone()
    selected._clip_execution = (
        strategy, required, exact, max_gpus,
        tuple(devices) if devices is not None else None,
        tuple(counts) if counts is not None else None,
    ) if strategy != "auto" or exact is not None else None
    return selected


class _Ranges(torch.nn.Module):
    """Run the original CLIP loop on each range and preserve intermediate indices."""

    def __init__(self, encoder, devices, counts, groups):
        super().__init__()
        self.count = len(encoder.layers)
        self.ranges = []
        sizes = [model_management.module_size(layer) for layer in encoder.layers]
        for span in plan_spans(sizes, devices, counts=counts):
            view = copy.copy(encoder)
            view._modules = dict(encoder._modules)
            view.layers = torch.nn.ModuleList(encoder.layers[span.first:span.last])
            groups[devices.index(span.device)].append(view)
            self.ranges.append((span, view))

    def forward(self, x, mask=None, intermediate_output=None):
        home = x.device
        if isinstance(intermediate_output, int) and intermediate_output < 0:
            intermediate_output += self.count
        intermediate = None
        all_intermediate = [] if intermediate_output == "all" else None
        for span, view in self.ranges:
            device = torch.device("cpu") if span.device.type == "cpu" else span.device
            x = x.to(device)
            local_mask = None if mask is None else mask.to(device)
            local_index = None
            if all_intermediate is not None:
                local_index = "all"
            elif isinstance(intermediate_output, int) and span.first <= intermediate_output < span.last:
                local_index = intermediate_output - span.first
            with model_management.cuda_device_context(device):
                x, hidden = view(x, mask=local_mask, intermediate_output=local_index)
                if hidden is not None:
                    hidden = hidden.to(home)
                    if all_intermediate is not None:
                        all_intermediate.append(hidden)
                    else:
                        intermediate = hidden
        if all_intermediate is not None:
            intermediate = torch.cat(all_intermediate, dim=1)
        return x.to(home), intermediate


def _view(module, devices, counts, groups):
    if type(module) is clip_model.CLIPEncoder:
        return _Ranges(module, devices, counts, groups)
    result = copy.copy(module)
    result._modules = {
        name: _view(child, devices, counts, groups) if child is not None else None
        for name, child in module._modules.items()
    }
    # Module options are mutable, unlike the shared checkpoint parameters.
    result._parameters = module._parameters.copy()
    result._buffers = module._buffers.copy()
    return result


def _placed_clip(clip, model, device):
    placed = copy.copy(clip)
    placed.cond_stage_model = model
    placed.patcher = clip.patcher.clone()
    placed.patcher.model = model
    placed.patcher.load_device = device
    # Ranges are already loaded; do not load the view as a second owner.
    placed.load_model = lambda tokens={}: placed.patcher
    placed._clip_execution = None
    return placed


@contextlib.contextmanager
def layer_ranges(clip, devices, counts, tokens):
    """Private module views, shared checkpoint weights, and one resident owner per range.

    Source patcher options that would change weights or hooks are refused before
    unloading. ModelPatcher owns all movement, and every group detaches on exit.
    Indexed CPU devices are logical ranks for correctness tests, not GPU evidence.
    """
    patcher = clip.patcher
    if patcher.patches or patcher.object_patches.keys() - {"manual_cast_dtype"} or patcher.forced_hooks or patcher.current_hooks:
        raise PlacementRefused("CLIP ranges do not support weight patches, object patches or hooks")
    if (patcher.weight_wrapper_patches or patcher.injections or patcher.attachments or patcher.additional_models
            or any(patcher.callbacks.values()) or any(patcher.wrappers.values())
            or patcher.model_options != {"transformer_options": {}}):
        raise PlacementRefused("CLIP ranges do not support patcher extensions or custom model options")
    encoders = [module for module in patcher.model.modules() if type(module) is clip_model.CLIPEncoder]
    # A known text wrapper prevents a second encoder family from silently staying whole.
    from . import sd1_clip
    if type(patcher.model) not in (sd1_clip.SD1ClipModel, sd1_clip.SDClipModel):
        raise PlacementRefused("CLIP ranges support plain SD1 CLIP text encoders only")
    inner = getattr(patcher.model, patcher.model.clip) if type(patcher.model) is sd1_clip.SD1ClipModel else patcher.model
    from . import ops
    from .text_encoders import llama
    if type(inner) is sd1_clip.SDClipModel and type(inner.transformer) in (llama.Qwen3_06B, llama.Qwen3_4B, llama.Qwen3_8B):
        from .qwen_placement import place_qwen_ranges
        if isinstance(patcher, model_patcher.ModelPatcherDynamic) or any(getattr(module, "_v", None) is not None for module in patcher.model.modules()):
            raise PlacementRefused("ordinary Qwen ranges need a dynamic backing lifetime handoff, which is not implemented")
        if (inner.operations not in (ops.manual_cast, ops.disable_weight_init)
                or inner.transformer.dtype != torch.float32
                or patcher.object_patches.get("manual_cast_dtype") not in (None, torch.float32)):
            raise PlacementRefused("ordinary Qwen ranges support unquantized float32 encoding only")
        sections = tokens[patcher.model.clip_name] if type(patcher.model) is sd1_clip.SD1ClipModel else tokens
        if not sections or any(not section or any(not isinstance(token[0], numbers.Integral) for token in section) for section in sections):
            raise PlacementRefused("ordinary Qwen ranges require nonempty text-only token sections")
        capacity = max(len(section) for section in sections)
        batch = len(sections) + int(any(token[1] != 1.0 for section in sections for token in section))
        if counts is None:
            spans = plan_spans([model_management.module_size(layer) for layer in inner.transformer.model.layers], devices, shares=[1] * len(devices))
            counts = [sum(span.last - span.first for span in spans if span.device == device) for device in devices]
        if len(counts) != len(devices) or any(type(count) is not int or count <= 0 for count in counts):
            raise PlacementRefused("ordinary Qwen ranges need a positive block count per device")
        plan_spans([model_management.module_size(layer) for layer in inner.transformer.model.layers], devices, counts=counts)
        with memory_reservations.exclusive([patcher]):
            model_management.unload_model_and_clones(patcher)
            with place_qwen_ranges(inner.transformer, devices, capacity, batch=batch, counts=counts, head_device=devices[0], replay=False) as (transformer, placement):
                model = _view(patcher.model, devices, counts, [])
                selected_inner = getattr(model, model.clip) if type(model) is sd1_clip.SD1ClipModel else model
                selected_inner.transformer = transformer
                device = placement.embedding_device
                yield _placed_clip(clip, model, torch.device("cpu") if device.type == "cpu" else device)
        return
    if (type(inner) not in (sd1_clip.SDClipModel, sd1_clip.SD1CheckpointClipModel)
            or type(inner.transformer) is not clip_model.CLIPTextModel
            or inner.operations not in (ops.manual_cast, ops.disable_weight_init)):
        raise PlacementRefused("CLIP ranges support plain, unquantized CLIP text operations only")
    if len(encoders) != 1:
        raise PlacementRefused("CLIP ranges require exactly one CLIP text block loop")
    devices = tuple(torch.device(device) for device in devices)
    if not devices or len(set(devices)) != len(devices):
        raise PlacementRefused("CLIP ranges need distinct explicit devices")
    if any(device.type not in ("cpu", "cuda") or (device.type == "cuda" and device.index is None) for device in devices):
        raise PlacementRefused("CLIP ranges need CPU ranks or indexed CUDA devices")
    if counts is None:
        spans = plan_spans([model_management.module_size(layer) for layer in encoders[0].layers], devices, shares=[1] * len(devices))
        counts = [sum(span.last - span.first for span in spans if span.device == device) for device in devices]
    if counts is None or len(counts) != len(devices) or any(type(count) is not int or count <= 0 for count in counts):
        raise PlacementRefused("CLIP ranges need a positive block count per device")
    # Validate the entire cut before the source can be unloaded or changed.
    plan_spans([model_management.module_size(layer) for layer in encoders[0].layers], devices, counts=counts)
    with memory_reservations.job() as job, memory_reservations.exclusive([patcher], places=list(patcher.model.modules())):
        model_management.unload_model_and_clones(patcher)
        if any(getattr(module, "_v", None) is not None for module in patcher.model.modules()):
            raise PlacementRefused("detach dynamic placement before assigning CLIP ranges")
        if any(parameter.device.type != "cpu" for parameter in patcher.model.parameters()):
            raise PlacementRefused("CLIP ranges require an unloaded CPU source")
        groups = [torch.nn.ModuleList() for _ in devices]
        model = _view(patcher.model, devices, counts, groups)
        groups[0].append(model)
        patchers = [model_patcher.ModelPatcher(group, torch.device("cpu") if device.type == "cpu" else device, torch.device("cpu"))
                    for group, device in zip(groups, devices)]
        for owner in patchers:
            owner.set_model_compute_dtype(patcher.object_patches.get("manual_cast_dtype"))
        with memory_reservations.executing(patchers), contextlib.ExitStack() as cleanup:
            def detach(owner):
                if owner in model_management.loaded_models():
                    model_management.unload_model_and_clones(owner, unload_additional_models=False, all_devices=True)
                else:
                    owner.detach()
                job.place(weights={owner: 0})

            for owner in patchers:
                cleanup.callback(detach, owner)
            working = {}
            for device in devices:
                device = torch.device("cpu") if device.type == "cpu" else device
                working[device] = working.get(device, 0) + model_management.minimum_inference_memory()
            job.place(working=working, weights={owner: owner.model_size() for owner in patchers})
            model_management.load_models_gpu(patchers, force_full_load=True)
            for device, group in zip(devices, groups):
                expected = torch.device("cpu") if device.type == "cpu" else device
                if any(parameter.device != expected for parameter in group.parameters()):
                    raise PlacementRefused("ModelPatcher did not load a resident CLIP range")
            yield _placed_clip(clip, model, patchers[0].load_device)


def encoding(call):
    """Consume clone-local choices before options or ordinary encoding are changed."""
    @functools.wraps(call)
    def run(clip, *args, **kwargs):
        request = getattr(clip, "_clip_execution", None)
        with memory_reservations.job(), memory_reservations.executing([clip.patcher]):
            if clip.cond_stage_model is not clip.patcher.model:
                clip = copy.copy(clip)
                clip.cond_stage_model = clip.patcher.model
            if request is None:
                return call(clip, *args, **kwargs)
            strategy, required, exact, max_gpus, devices, counts = request
            with contextlib.ExitStack() as stack:
                try:
                    if strategy == "tp":
                        raise PlacementRefused("tensor parallel needs rank-local Q/K/V and MLP weights, head partitioning, row-output reductions and rank-local loading")
                    if strategy == "pp":
                        raise PlacementRefused("concurrent pipeline scheduling is not implemented; sequential placement uses layer_ranges")
                    if strategy != "layer_ranges":
                        raise PlacementRefused(f"strategy {strategy!r} has no explicit ordinary encoding placement adapter")
                    if devices is None:
                        devices = [device for device in model_management.get_all_torch_devices() if device.type != "cpu"]
                        if clip.patcher.load_device in devices:
                            devices.remove(clip.patcher.load_device)
                            devices.insert(0, clip.patcher.load_device)
                        if max_gpus is not None:
                            devices = devices[:max_gpus]
                    devices = tuple(torch.device(device) for device in devices)
                    if exact is not None and len(devices) != exact:
                        raise PlacementRefused(f"requested exactly {exact} CLIP devices but found {len(devices)}")
                    if max_gpus is not None and len(devices) > max_gpus:
                        raise PlacementRefused(f"CLIP ranges have {len(devices)} devices, exceeding their limit of {max_gpus}")
                    if not devices:
                        raise PlacementRefused("no accelerator devices are available for CLIP ranges")
                    tokens = args[0] if args else kwargs["tokens"]
                    placed = stack.enter_context(layer_ranges(clip, devices, counts, tokens))
                except PlacementRefused as error:
                    if required or exact is not None:
                        raise
                    logging.warning("CLIP execution preference unavailable: %s. Keeping ordinary encoding on %s.", error, clip.patcher.load_device)
                    clip = copy.copy(clip)
                    clip._clip_execution = None
                    return call(clip, *args, **kwargs)
                # Once encoding starts, errors propagate; a partial call is never retried.
                return call(placed, *args, **kwargs)
    return run
