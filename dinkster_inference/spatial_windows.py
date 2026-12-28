"""Spatial MultiDiffusion for the ordinary Python context-handler model path.

Install SpatialContextHandler as model_options['context_handler']. Tile sizes and
overlaps are latent units on the last two axes of BCHW or BCTHW tensors. Model
evaluation remains the supplied calc_cond_batch call, including its worker pools.
"""

from dataclasses import dataclass
from contextlib import closing

import torch

from dinkster_inference import conds, model_management, patcher_extension
from dinkster_inference.context_windows import (
    ContextHandlerABC, ContextWindowABC, ContextResults, create_weights_pyramid,
)
from dinkster_inference.window_dispatch import WindowAxisMapping, WindowMapping, copy_window_value, evaluate_window_jobs, prepare_window_control


@dataclass(frozen=True)
class SpatialContextWindow(ContextWindowABC):
    height_indices: tuple[int, ...]
    width_indices: tuple[int, ...]

    def get_tensor(self, full, device=None):
        h = torch.tensor(self.height_indices, device=full.device)
        w = torch.tensor(self.width_indices, device=full.device)
        return full[..., h[:, None], w].to(device)

    def add_window(self, full, to_add):
        h = torch.tensor(self.height_indices, device=full.device)
        w = torch.tensor(self.width_indices, device=full.device)
        full[..., h[:, None], w] += to_add
        return full


class SpatialContextHandler(ContextHandlerABC):
    """Cartesian static windows with flat or separable pyramid overlap fusion.

    Zero tile size leaves that axis whole. Nonwrapped edge tiles shift back to
    keep their size; wrapped tiles continue across the seam. Packed multimodal
    latents need family-specific geometry. Every control in a chain must opt in
    to spatial mappings. Spatial conditioning uses CONDNoiseShape; prompt tokens
    and other model conditioning stay invariant even when their sizes coincide.
    """

    def __init__(self, tile_h=0, tile_w=0, overlap_h=16, overlap_w=16,
                 wrap_h=False, wrap_w=False, fuse_method="pyramid", temporal_handler=None):
        for tile, overlap in ((tile_h, overlap_h), (tile_w, overlap_w)):
            if not isinstance(tile, int) or not isinstance(overlap, int) or tile < 0 or overlap < 0:
                raise ValueError("Tile sizes and overlaps must be nonnegative integers")
            if tile and overlap >= tile:
                raise ValueError("Overlap must be smaller than the enabled tile size")
        if fuse_method not in ("flat", "pyramid"):
            raise ValueError("Spatial fusion must be flat or pyramid")
        if temporal_handler is not None and temporal_handler.sequential_steps > 0:
            raise ValueError("Sequential temporal warmup requires a spatial sampling adapter")
        self.tile_h, self.tile_w = tile_h, tile_w
        self.overlap_h, self.overlap_w = overlap_h, overlap_w
        self.wrap_h, self.wrap_w = wrap_h, wrap_w
        self.fuse_method = fuse_method
        self.temporal_handler = temporal_handler

    def get_context_windows(self, model, x_in, model_options):
        if x_in.ndim not in (4, 5) or min(x_in.shape[-2:]) < 1:
            raise ValueError("Spatial windows require nonempty BCHW or BCTHW latents")
        axes = []
        for extent, tile, overlap, wrap in (
            (x_in.shape[-2], self.tile_h, self.overlap_h, self.wrap_h),
            (x_in.shape[-1], self.tile_w, self.overlap_w, self.wrap_w),
        ):
            if tile == 0 or tile >= extent:
                axes.append([tuple(range(extent))])
                continue
            windows = []
            for start in range(0, extent, tile - overlap):
                if not wrap and start + tile >= extent:
                    windows.append(tuple(range(extent - tile, extent)))
                    break
                windows.append(tuple((start + i) % extent for i in range(tile)))
            axes.append(windows)
        return [SpatialContextWindow(h, w) for h in axes[0] for w in axes[1]]

    def should_use_context(self, model, conds, x_in, timestep, model_options):
        spatial = len(self.get_context_windows(model, x_in, model_options)) > 1
        temporal = self.temporal_handler is not None and self.temporal_handler.should_use_context(
            model, conds, x_in, timestep, model_options)
        return spatial or temporal

    def get_resized_cond(self, cond_in, x_in, window, device=None):
        if cond_in is None:
            return None
        resized = []
        for original in cond_in:
            item = original.copy()
            control = original.get("control")
            if control is not None:
                selected = prepare_window_control(control, device)
                for root in (control, selected):
                    current = root
                    while current is not None:
                        if getattr(current, "supports_spatial_context_mapping", False) is not True:
                            raise ValueError("Spatial ControlNet conditioning requires a spatial adapter on every chain node")
                        current = getattr(current, "previous_controlnet", None)
                item["control"] = selected
            area = item.get("area")
            if area is not None:
                if self.wrap_h or self.wrap_w:
                    raise ValueError("Wrapped spatial windows do not support regional areas")
                dims = len(area) // 2
                if dims not in (2, 3) or len(area) != 2 * dims:
                    raise ValueError("Spatial conditioning area must contain sizes and offsets")
                sizes, offsets = list(area[:dims]), list(area[dims:])
                for axis, indices in ((dims - 2, window.height_indices), (dims - 1, window.width_indices)):
                    start = max(offsets[axis], indices[0])
                    end = min(offsets[axis] + sizes[axis], indices[-1] + 1)
                    sizes[axis], offsets[axis] = max(0, end - start), start - indices[0]
                if 0 in sizes:
                    continue
                item["area"] = tuple(sizes + offsets)
            # Masks are in full latent coordinates, including for regional areas.
            mask = item.get("mask")
            if isinstance(mask, torch.Tensor):
                if mask.shape[-2:] != x_in.shape[-2:]:
                    raise ValueError("Spatial mask must match the full latent height and width")
                item["mask"] = window.get_tensor(mask, device)
            model_conds = item.get("model_conds", {})
            if "latent_shapes" in model_conds:
                raise ValueError("Packed multimodal spatial conditioning requires a spatial adapter")
            item["model_conds"] = model_conds.copy()
            for key, value in model_conds.items():
                if isinstance(value, conds.CONDNoiseShape):
                    if value.cond.shape[-2:] != x_in.shape[-2:]:
                        raise ValueError("Spatial model conditioning must match the full latent height and width")
                    item["model_conds"][key] = value._copy_with(window.get_tensor(value.cond, device))
            resized.append(item)
        return resized

    def prepare_context_windows(self, model, x_in, conds, timestep,
                                enumerated_context_windows, model_options, device=None):
        """Slice and transfer window payloads on the caller before worker execution."""
        model_options = copy_window_value(model_options, device)
        prepared = []
        for window_idx, window in enumerated_context_windows:
            model_management.throw_exception_if_processing_interrupted()
            sub_x = window.get_tensor(x_in, device)
            sub_conds = [self.get_resized_cond(c, x_in, window, device) for c in conds]
            sub_conds = copy_window_value(sub_conds, device)
            previous = model_options.get("transformer_options", {})
            mappings = previous.get("context_window_mapping", (WindowMapping(tuple(x_in.shape), ()),))
            if len(mappings) != 1:
                raise ValueError("Spatial composition requires a single unpacked modality")
            mapping = mappings[0]
            axes = mapping.axes + (
                WindowAxisMapping("height", x_in.ndim - 2, window.height_indices, mapping.full_shape[-2]),
                WindowAxisMapping("width", x_in.ndim - 1, window.width_indices, mapping.full_shape[-1]),
            )
            options = {**model_options, "transformer_options": {
                **previous, "context_window": previous.get("context_window", window),
                "spatial_context_window": window,
                "context_window_mapping": (WindowMapping(mapping.full_shape, axes),),
            }}
            sub_timestep = timestep.to(device)
            ordinary = None
            tensor_payload = None
            if device is not None and any(item.get("control") is not None
                                          for group in sub_conds if group is not None for item in group):
                from dinkster_inference.samplers import prepare_cond_batch_inputs

                ordinary = prepare_cond_batch_inputs(model, sub_conds, sub_x, sub_timestep, options)
                tensor_payload = (ordinary.x_in, ordinary.timestep, ordinary.model_options, tuple(ordinary.batches))
            prepared.append((window_idx, window, sub_x, sub_conds, sub_timestep, options, ordinary, tensor_payload))
        return prepared

    def evaluate_context_windows(self, calc_cond_batch, model, x_in, conds, timestep,
                                 enumerated_context_windows, model_options,
                                 device=None, first_device=None, prepared_windows=None):
        """Evaluate prepared windows, retaining their identity for ordered assembly."""
        if prepared_windows is None:
            prepared_windows = self.prepare_context_windows(
                model, x_in, conds, timestep, enumerated_context_windows, model_options, device)
        results = []
        for window_idx, window, sub_x, sub_conds, sub_timestep, options, ordinary, _ in prepared_windows:
            model_management.throw_exception_if_processing_interrupted()
            if ordinary is None:
                out = calc_cond_batch(model, sub_conds, sub_x, sub_timestep, options)
            else:
                from dinkster_inference.samplers import calc_cond_batch_prepared

                out = calc_cond_batch_prepared(model, ordinary)
            if len(out) != len(sub_conds) or any(t.shape != sub_x.shape for t in out):
                raise ValueError("Spatial model outputs must match the input window and conditioning count")
            # ContextResults keeps the temporal path's per-cond, per-modality layout.
            results.append(ContextResults(window_idx, [[t] for t in out], sub_conds, window))
        return results

    def combine_context_window_results(self, result, accum, counts):
        window = result.window
        if self.fuse_method == "flat":
            weights = torch.ones((len(window.height_indices), len(window.width_indices)),
                                 dtype=counts.dtype, device=counts.device)
        else:
            h = torch.tensor(create_weights_pyramid(len(window.height_indices)), dtype=counts.dtype, device=counts.device)
            w = torch.tensor(create_weights_pyramid(len(window.width_indices)), dtype=counts.dtype, device=counts.device)
            weights = h[:, None] * w
        for full, part in zip(accum, result.sub_conds_out):
            # Transfer the model's output dtype, then promote for fusion on the accumulator device.
            window.add_window(full, part[0].to(full.device).to(full.dtype) * weights)
        window.add_window(counts, weights)

    def execute(self, calc_cond_batch, model, conds, x_in, timestep, model_options):
        temporal = self.temporal_handler
        if temporal is not None and temporal.should_use_context(model, conds, x_in, timestep, model_options):
            if temporal.dim not in (0, 2) or (temporal.dim == 2 and x_in.ndim != 5):
                raise ValueError("Spatial composition requires batch-axis or BCTHW temporal windows")
            # The temporal loop assembles on the caller; only spatial jobs enter
            # the pool. A worker never submits nested CFG or window jobs to itself.
            dispatch = {key: model_options[key] for key in ("multigpu_clones", "multigpu_thread_pool") if key in model_options}
            outer_options = {key: value for key, value in model_options.items() if key not in dispatch}

            def evaluate_spatial(m, c, x, t, options):
                return self._execute_spatial(calc_cond_batch, m, c, x, t,
                                             {**options, **dispatch}, preserve_precision=True)

            return temporal.execute(evaluate_spatial, model, conds, x_in, timestep, outer_options)
        return self._execute_spatial(calc_cond_batch, model, conds, x_in, timestep, model_options)

    def _execute_spatial(self, calc_cond_batch, model, conds, x_in, timestep, model_options, preserve_precision=False):
        if patcher_extension.get_all_wrappers(
                patcher_extension.WrappersMP.CALC_COND_BATCH, model_options, is_model_options=True):
            # Wrappers may rewrite inputs or depend on previous window results.
            # Preserve their serial contract instead of planning their batches.
            model_options = {key: value for key, value in model_options.items()
                             if key not in ("multigpu_clones", "multigpu_thread_pool")}
        windows = self.get_context_windows(model, x_in, model_options)
        device = model_management.intermediate_device()
        dtype = torch.float64 if x_in.dtype == torch.float64 else torch.float32
        accum = [torch.zeros_like(x_in, device=device, dtype=dtype) for _ in conds]
        counts = torch.zeros(x_in.shape[-2:], device=device, dtype=dtype)
        with closing(evaluate_window_jobs(
            self.evaluate_context_windows, calc_cond_batch, model, conds, x_in,
            timestep, enumerate(windows), model_options, prepare=self.prepare_context_windows,
        )) as results:
            for result in results:
                self.combine_context_window_results(result, accum, counts)
                del result
        output = []
        for full in accum:
            full.div_(counts)
            # Cast on the accumulator device so the final transfer uses the
            # requested output dtype, not an extra full FP32 device temporary.
            # Temporal assembly consumes intermediate FP32 buffers here without
            # a full-window round trip through the model's device.
            output.append(full if preserve_precision else full.to(dtype=x_in.dtype).to(x_in.device))
        return output
