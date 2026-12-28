"""Branch-local VAE preferences for independent images and spatial decode."""

from contextlib import closing
from copy import copy
import logging

import torch

from dinkster_inference import memory_reservations, model_management
from dinkster_inference.multigpu import MultiGPUThreadPool, create_multigpu_deepclones
from dinkster_inference.window_dispatch import ordered_device_jobs


def preferences(max_gpus, strategy):
    exact = None
    if strategy.startswith("exact:"):
        _, count, strategy = strategy.split(":", 2)
        exact = int(count)
    required = strategy.startswith("require:")
    if required:
        strategy = strategy.removeprefix("require:")
    if strategy not in ("auto", "batch", "chunks", "spatial"):
        raise ValueError(f"Unsupported VAE execution method: {strategy}")
    if max_gpus is not None and (type(max_gpus) is not int or not 2 <= max_gpus <= 8):
        raise ValueError("Parallel VAE execution needs between 2 and 8 GPUs")
    if exact is not None and (not required or exact != max_gpus):
        raise ValueError("An exact VAE GPU count needs Require and a matching limit")
    return None if strategy == "auto" else (strategy, required, max_gpus, exact)


def execute(vae, operation, samples, *args, **kwargs):
    strategy, required, limit, exact = vae._execution_preferences

    def unavailable(reason):
        message = f"VAE {operation.__name__}: {reason}."
        if required:
            raise ValueError(message)
        logging.warning("%s Keeping ordinary VAE execution.", message)
        return operation(vae, samples, *args, **kwargs)

    if strategy == "chunks":
        return unavailable("this VAE has no independent temporal chunk execution adapter; spatial tiles are a different method")
    encode = operation.__name__.startswith("encode")
    spatial = strategy == "spatial"
    if spatial:
        if encode:
            return unavailable("spatial replica dispatch supports decode, not encode")
        owned = hasattr(vae.first_stage_model, "decode_tile_batch")
        if operation.__name__ == "decode" and not owned:
            return unavailable("ordinary decode has no spatial tile adapter; use explicit decode_tiled instead")
        if samples.ndim not in (4, 5) or vae.extra_1d_channel is not None or (vae.handles_tiling and not owned):
            return unavailable("this decoder has no supported spatial replica tile entry")
        if not owned and samples.ndim == 5:
            tile_t = kwargs.get("tile_t", args[3] if len(args) > 3 else None)
            if (999 if tile_t is None else max(2, tile_t)) < samples.shape[2]:
                return unavailable("spatial replica execution cannot substitute for temporal tile splitting")
        if owned and (getattr(vae.first_stage_model, "noncausal", False) or not getattr(vae.first_stage_model, "tiling", True)):
            return unavailable("this decoder has disabled spatial replica tiling")
    else:
        independent = vae.encode_independent_images if encode else getattr(vae, "decode_independent_images", False)
        if not independent or samples.ndim != 4 or vae.latent_dim != 2:
            return unavailable("batch items require a checked independent-image encoder or decoder and a 4-D image batch")
    options = kwargs.get("vae_options", args[0] if args and isinstance(args[0], dict) else {})
    if kwargs.get("tile_pool") is not None or any(key in options for key in ("tile_pool", "tile_workers")):
        return unavailable("a VAE execution preference cannot replace an explicit spatial tile pool")
    devices = [vae.device, *[device for device in model_management.get_all_torch_devices() if device != vae.device]]
    work_limit = len(devices) if spatial else samples.shape[0]
    devices = devices[:min(work_limit, limit or len(devices))]
    if len(devices) < 2 or (exact is not None and len(devices) != exact):
        return unavailable("not enough devices or independent work for the requested GPU count")
    prepared = {patcher.load_device: patcher for patcher in [vae.patcher, *vae.patcher.get_additional_models_with_key("multigpu")]}
    if not set(devices).issubset(prepared) and vae.patcher.cached_patcher_init is None:
        return unavailable("this loader cannot recreate independent VAE weights")

    # Admission failures and failures after dispatch are never policy fallbacks.
    # They belong to the caller's job and must propagate after its workers drain.
    patcher = create_multigpu_deepclones(vae.patcher, len(devices), reuse_loaded=True)
    prepared = {item.load_device: item for item in [patcher, *patcher.get_additional_models_with_key("multigpu")]}
    selected = [prepared[device] for device in devices]
    if len({id(item.model) for item in selected}) != len(selected):
        return unavailable("replica workers need independent VAE models")
    if not required and limit is not None and len(devices) < limit:
        logging.warning("VAE %s: using %d devices below preferred limit %d; fewer devices or independent work items are available.",
                        operation.__name__, len(devices), limit)
    if spatial:
        routed = copy(vae)
        routed.patcher = patcher
        routed._execution_preferences = None
        routed._execution_no_fallback = required
        pool = MultiGPUThreadPool(devices)
        try:
            return getattr(routed, operation.__name__)(samples, *args, **{**kwargs, "tile_pool": pool})
        finally:
            pool.shutdown()
    workers = {}
    for device, item in zip(devices, selected):
        worker = copy(vae)
        worker.patcher = item
        worker.first_stage_model = item.model
        worker.device = device
        worker._execution_preferences = None
        worker._execution_no_fallback = required
        workers[device] = worker
    shape = list((1, vae.output_channels, *samples.shape[1:-1]) if encode else (1, *samples.shape[1:]))
    scale = vae.spacial_compression_encode() if encode else 1
    if encode and vae.crop_input:
        shape[2:] = [(dimension // scale) * scale for dimension in shape[2:]]
    for axis, enabled in zip((-2, -1), vae.seamless_tiling):
        if enabled:
            from dinkster_inference.sd import SEAMLESS_PAD
            shape[axis] += 2 * SEAMLESS_PAD * scale
    estimate = vae.memory_used_encode if encode else vae.memory_used_decode
    memory_used = estimate(tuple(shape), vae.vae_dtype)
    with memory_reservations.executing(selected):
        working = {device: memory_used for device in devices}
        memory_reservations.current().place(
            working=working,
            weights={item: item.model_size() for item in selected},
        )
        model_management.load_models_gpu(selected, memory_required=memory_used, force_full_load=vae.disable_offload)
        pool = MultiGPUThreadPool(devices)
        try:
            def prepare(device, index):
                return samples[index:index + 1].to(device=device, copy=True)

            def evaluate(device, item):
                return getattr(workers[device], operation.__name__)(item, *args, **kwargs)

            results = ordered_device_jobs(pool, devices, range(samples.shape[0]), evaluate, prepare=prepare)
            with closing(results):
                output = None
                for index, result in enumerate(results):
                    if output is None:
                        working[vae.output_device] = working.get(vae.output_device, 0) + samples.shape[0] * result.numel() * result.element_size()
                        memory_reservations.current().place(working=working)
                        output = torch.empty((samples.shape[0], *result.shape[1:]), device=vae.output_device, dtype=result.dtype)
                    output[index:index + 1].copy_(result)
                return output
        finally:
            pool.shutdown()
