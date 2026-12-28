"""Paired trained H3 then Flux forwards; CUDA execution belongs to the claimed machine worker.

Normal and candidate use the same checkout and differ only in next-block staging.
Fixed random conditioning isolates diffusion execution; no encoder, VAE, sampler,
or quality claim is made. Each side runs in a fresh process with the same budget.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


class SourceDiagnostics:
    """Profile-pass observations, never a source of allocation, registration or waits.

    Source bytes describe gather inputs, including packed padding, not physical
    memcpy bytes. CUDA correlation gaps remain explicit in trace_summary.
    """

    def __init__(self, model, units):
        from dinkster_inference import memory_management, model_management, model_patcher, ops, pinned_memory
        import torch

        self.memory, self.mm, self.patcher = memory_management, model_management, model_patcher
        self.ops, self.pins, self.torch = ops, pinned_memory, torch
        self.names = {id(module): name for name, module in model.named_modules()}
        self.targets = {id(module): index for index, unit in enumerate(units) for module in unit.modules()}
        self.scopes = []
        self.active = None
        self.modules = ()
        self.gathers = []
        self.enabled = False

    @contextmanager
    def scope(self, phase, target, modules):
        if not self.enabled:
            yield None
            return
        previous, previous_modules = self.active, self.modules
        self.modules = tuple(dict.fromkeys(modules))
        registered = {id(entry["pin"]) for module in self.modules
                      for entry in module.__dict__.get("_pins", {}).values()
                      if entry.get("pin") is not None and entry.get("registered", False)}
        row = {"id": len(self.scopes), "phase": phase, "target": target,
               "modules": [self.names.get(id(module), "unknown") for module in self.modules],
               "gathers": [], "pin_events": []}
        self.scopes.append(row)
        self.active = row, registered
        try:
            yield row
        except BaseException as error:
            row["error"] = type(error).__name__
            raise
        finally:
            self.active, self.modules = previous, previous_modules

    def _pin_event(self, kind, **values):
        if self.active is not None:
            self.active[0]["pin_events"].append({"kind": kind, **values})

    def _snapshot_pins(self, modules):
        return {(id(module), subset): {"module": self.names.get(id(module), "unknown"),
                                      "subset": subset, "pin": id(entry["pin"]),
                                      "bytes": entry["pin"].nbytes, "registered": entry.get("registered", False)}
                for module in modules for subset, entry in module.__dict__.get("_pins", {}).items()
                if entry.get("pin") is not None}

    def _describe(self, tensor):
        owner, subset, registered = "unknown", None, None
        for module in self.modules:
            if any(tensor is getattr(module, key, None) for key in ("weight", "bias")):
                owner = self.names.get(id(module), "unknown")
            for key, entry in module.__dict__.get("_pins", {}).items():
                if tensor is entry.get("pin"):
                    owner, subset, registered = self.names.get(id(module), "unknown"), key, entry.get("registered", False)
        if registered:
            new_registration = any(event["kind"] == "registration" and event["success"]
                                   and event["pointer"] == tensor.data_ptr() for event in self.active[0]["pin_events"])
            category = "new_registered_packed" if new_registration else "existing_registered_packed" if id(tensor) in self.active[1] else "acquired_registered_packed"
        elif subset is not None:
            category = "pageable"
        elif tensor.device.type == "cpu" and not isinstance(tensor, self.memory.QuantizedTensor):
            category = "other_pinned_host" if tensor.is_pinned() else "pageable"
        else:
            category = "unknown"
        return {"module": owner, "subset": subset, "category": category,
                "device": str(tensor.device), "bytes": tensor.nbytes,
                "packed": subset is not None, "parts": []}

    def report(self):
        totals = {}
        for phase in ("stage", "demand"):
            rows = [row for row in self.scopes if row["phase"] == phase]
            categories, source_bytes, events = Counter(), Counter(), Counter()
            for row in rows:
                for gather in row["gathers"]:
                    for source in gather["sources"]:
                        for part in source["parts"] or [source]:
                            categories[part["category"]] += 1
                            source_bytes[part["category"]] += part["bytes"]
                for event in row["pin_events"]:
                    events[event["kind"] + "_attempts"] += 1
                    if event.get("success", True):
                        events[event["kind"] + "_successes"] += 1
                        events[event["kind"] + "_bytes"] += event.get("bytes", 0)
            totals[phase] = {"source_components": dict(categories), "source_bytes": dict(source_bytes), "pin_events": dict(events)}
        attempts = [row for row in self.scopes if row["phase"] == "stage" and row.get("has_next")]
        refused = [row for row in attempts if not row.get("admitted", False)]
        return {"profiled_only": True, "byte_basis": "logical gather inputs including CPU packing, not physical H2D",
                "registration_coverage": "Python cudart registration calls; native eviction also observed through pin metadata",
                "totals": totals, "scopes": self.scopes,
                "lookahead": {"attempted_units": len(attempts), "admitted_units": len(attempts) - len(refused),
                              "lost_lookahead_units": len(refused),
                              "refusals": dict(Counter(row.get("reason", "unknown") for row in refused))}}

    @contextmanager
    def install(self):
        # Wrap only the already-profiled pass. Unprofiled timing passes stay
        # untouched, and every original call retains its arguments and result.
        original_cast = self.ops.cast_modules_with_vbar
        original_gather = self.mm.cast_to_gathered
        original_read = self.memory.read_tensor_file_slice_into
        original_runtime = self.torch.cuda.cudart
        original_steal = self.pins._steal_pin
        diagnostics = self

        def cast(modules, *args, **kwargs):
            if self.active is not None:
                return original_cast(modules, *args, **kwargs)
            target = self.targets.get(id(modules[0])) if modules else None
            with self.scope("demand", target, modules):
                return original_cast(modules, *args, **kwargs)

        def gather(tensors, destination, *args, **kwargs):
            if self.active is None:
                return original_gather(tensors, destination, *args, **kwargs)
            row = {"id": len(self.active[0]["gathers"]), "sources": [], "completed": False,
                   "destinations": [str(value.device) for value in (destination, kwargs.get("r2")) if value is not None]}
            for tensor in tensors:
                if tensor is None:
                    continue
                source = self._describe(tensor)
                if isinstance(tensor, self.memory.QuantizedTensor):
                    names, _ = tensor.__tensor_flatten__()
                    source["bytes"] = sum(getattr(tensor, name).nbytes for name in names)
                    source["parts"] = [self._describe(getattr(tensor, name)) | {"part": name, "module": source["module"]} for name in names]
                row["sources"].append(source)
            self.active[0]["gathers"].append(row)
            reads = {}
            self.gathers.append(reads)
            try:
                with self.torch.profiler.record_function(f"source_gather_{self.active[0]['id']}_{row['id']}"):
                    result = original_gather(tensors, destination, *args, **kwargs)
                    row["completed"] = True
                    return result
            finally:
                self.gathers.pop()
                for tensor, source in zip((value for value in tensors if value is not None), row["sources"]):
                    if source["parts"]:
                        names, _ = tensor.__tensor_flatten__()
                        for name, part in zip(names, source["parts"]):
                            if reads.get(id(getattr(tensor, name)), False):
                                part["category"] = "file"
                        # Metadata copies inside QuantizedTensor are not separate
                        # gather calls. Keep their component attribution visible.
                        source["category"] = "mixed_quantized"
                    elif reads.get(id(tensor), False):
                        source["category"] = "file"

        def read(tensor, *args, **kwargs):
            result = original_read(tensor, *args, **kwargs)
            if self.gathers:
                self.gathers[-1][id(tensor)] = bool(result)
            return result

        class Runtime:
            def __init__(self, runtime):
                self.runtime = runtime

            def __getattr__(self, name):
                return getattr(self.runtime, name)

            def cudaHostRegister(self, pointer, size, flags):
                result = self.runtime.cudaHostRegister(pointer, size, flags)
                diagnostics._pin_event("registration", pointer=pointer, bytes=size, success=result == 0)
                return result

            def cudaHostUnregister(self, pointer):
                result = self.runtime.cudaHostUnregister(pointer)
                diagnostics._pin_event("unregistration", pointer=pointer, success=result == 0)
                return result

        def eviction(original, kind):
            def observe(patcher, *args, **kwargs):
                if self.active is None:
                    return original(patcher, *args, **kwargs)
                before = self._snapshot_pins(patcher.model.modules())
                try:
                    return original(patcher, *args, **kwargs)
                finally:
                    after = self._snapshot_pins(patcher.model.modules())
                    for key, old in before.items():
                        new = after.get(key)
                        removed = new is None or old["pin"] != new["pin"]
                        if removed or old["registered"] and not new["registered"]:
                            self._pin_event(kind, **old, storage_removed=removed)
            return observe

        def steal(module, stack, buckets, size, priority, subset):
            victim = next((entry[-1] for entry in reversed(buckets.get(size, ())) if entry[-1] is not None), None)
            result = original_steal(module, stack, buckets, size, priority, subset)
            if result:
                self._pin_event("steal", bytes=size, module=self.names.get(id(module), "unknown"),
                                victim=self.names.get(id(victim), "unknown"), subset=subset)
            return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(self.ops, "cast_modules_with_vbar", cast))
            stack.enter_context(patch.object(self.mm, "cast_to_gathered", gather))
            stack.enter_context(patch.object(self.memory, "read_tensor_file_slice_into", read))
            stack.enter_context(patch.object(self.torch.cuda, "cudart", lambda: Runtime(original_runtime())))
            stack.enter_context(patch.object(self.pins, "_steal_pin", steal))
            for name in ("unregister_inactive_pins", "partially_unload_ram"):
                original = getattr(self.patcher.ModelPatcherDynamic, name)
                stack.enter_context(patch.object(self.patcher.ModelPatcherDynamic, name, eviction(original, name)))
            self.enabled = True
            try:
                yield
            finally:
                self.enabled = False


def trace_summary(path):
    events = json.loads(path.read_text())["traceEvents"]
    copies = [e for e in events if e.get("cat") == "gpu_memcpy" and "htod" in e.get("name", "").lower()]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    overlap = 0.0
    for event in copies:
        start, end = event["ts"], event["ts"] + event.get("dur", 0)
        overlap += sum(max(0, min(end, b) - max(start, a)) for a, b in merged)
    byte_values = [e.get("args", {}).get("bytes") for e in copies]
    # Attribute device work through launch correlations, not CPU range overlap.
    # A transfer for block N must overlap kernels launched by block N-1.
    launches = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    scopes = [e for e in events if e.get("cat") == "user_annotation"]

    def correlations(scope):
        return {e.get("args", {}).get("correlation") for e in launches
                if e.get("pid") == scope.get("pid") and e.get("tid") == scope.get("tid")
                and scope["ts"] <= e["ts"] < scope["ts"] + scope.get("dur", 0)} - {None}

    staged_overlap = 0.0
    staged_copies = []
    source_gathers = []
    for scope in scopes:
        if scope.get("name", "").startswith("source_gather_"):
            _, _, scope_id, gather_id = scope["name"].split("_")
            ids = correlations(scope)
            linked = [event for event in copies if event.get("args", {}).get("correlation") in ids]
            source_gathers.append({"scope_id": int(scope_id), "gather_id": int(gather_id),
                                   "h2d_events": len(linked), "h2d_bytes": sum(event.get("args", {}).get("bytes", 0) for event in linked)})
        if not scope.get("name", "").startswith("next_block_transfer_"):
            continue
        target = int(scope["name"].rsplit("_", 1)[1])
        copy_ids = correlations(scope)
        selected = [e for e in copies if e.get("args", {}).get("correlation") in copy_ids]
        staged_copies.extend(selected)
        current_ids = set().union(*(correlations(block) for block in scopes
                                  if block.get("name") == f"diffusion_block_{target - 1}"))
        current_intervals = []
        for start, end in sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels
                                 if e.get("args", {}).get("correlation") in current_ids):
            if current_intervals and start <= current_intervals[-1][1]:
                current_intervals[-1][1] = max(current_intervals[-1][1], end)
            else:
                current_intervals.append([start, end])
        for event in selected:
            start, end = event["ts"], event["ts"] + event.get("dur", 0)
            staged_overlap += sum(max(0, min(end, b) - max(start, a)) for a, b in current_intervals)
    launch_ids = {event.get("args", {}).get("correlation") for event in launches} - {None}
    unlinked = [event for event in copies if event.get("args", {}).get("correlation") not in launch_ids]
    return {
        "h2d_events": len(copies),
        "h2d_bytes": sum(byte_values) if copies and all(isinstance(n, (int, float)) for n in byte_values) else None,
        "h2d_us": sum(e.get("dur", 0) for e in copies),
        "h2d_overlapping_kernel_us": overlap,
        "staged_h2d_events": len(staged_copies),
        "staged_h2d_bytes": sum(e.get("args", {}).get("bytes", 0) for e in staged_copies),
        "staged_h2d_overlapping_current_block_us": staged_overlap,
        "kernel_events": len(kernels),
        "trace_has_cuda_evidence": bool(copies and kernels),
        "source_gather_h2d": source_gathers,
        "h2d_without_launch_events": len(unlinked),
        "h2d_without_launch_bytes": sum(event.get("args", {}).get("bytes", 0) for event in unlinked),
    }


def worker(options):
    if os.environ.get("DINKSTER_ACCELERATOR") == "cpu" or not os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise RuntimeError("The outer machine worker must expose its exclusively claimed CUDA device")
    try:
        limits = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,enforced.power.limit", "--format=csv,noheader,nounits",
        ], text=True)
        rows = [row.split(",") for row in limits.splitlines() if row.strip()]
        indices = [int(index) for index, _ in rows]
        watts = [float(value) for _, value in rows]
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise RuntimeError("X570 both-card power limits unreadable; do not change the limits") from error
    if sorted(indices) != [0, 1] or any(not 0 < value <= 350 for value in watts):
        raise RuntimeError("X570 both-card 350 W power-cap gate failed; do not change the limits")
    os.environ["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"
    import dinkster_aimdo.control as aimdo

    if not aimdo.init("cuda"):
        raise RuntimeError("AIMDO initialization failed")
    import numpy as np
    import torch

    from dinkster_inference.cli_args import args, PerformanceFeature

    if os.environ.get("DINKSTER_ACCELERATOR") == "cpu" or not torch.cuda.is_available():
        raise RuntimeError("This trained-forward worker requires an exclusively claimed CUDA device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly the single claimed CUDA device")
    args.use_pytorch_cross_attention = True
    args.disable_xformers = True
    args.disable_comfy_compiler = True
    args.disable_cuda_graphs = True
    args.fast.discard(PerformanceFeature.DiffusionGraphs)
    args.async_offload = 2
    args.deterministic = True
    # Deterministic mode otherwise disables the queue's non-blocking guard.
    # This harness transfers weights H2D, not the preview D2H path it guards.
    args.force_non_blocking = True
    total = torch.cuda.get_device_properties(0).total_memory
    headroom = total - int(options.budget_gib * 1024 ** 3)
    if headroom < 0:
        raise ValueError("Budget exceeds physical device memory")
    args.reserve_vram = headroom / 1024 ** 3
    if not aimdo.init_device(0):
        raise RuntimeError("AIMDO claimed-device initialization failed")
    from dinkster_inference import memory_management

    memory_management.aimdo_enabled = True
    aimdo.set_simple_vram_headroom(headroom)
    from dinkster_inference import graph_memory, model_management as mm, model_patcher, model_prefetch as prefetch, sd

    if not mm.device_supports_non_blocking(torch.device("cuda:0")) or mm.NUM_STREAMS != 2:
        raise RuntimeError("Matched streaming comparison requires non-blocking transfers and two streams")
    # This standalone process has no server startup to select the VBAR patcher.
    # Both sides must load through the same dynamic path before staging differs.
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    if options.mode == "normal":
        prefetch._stage_next = lambda *args: None
    torch.manual_seed(options.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    checkpoint = options.h3_model if options.family == "h3" else options.flux_model
    patcher = sd.load_diffusion_model(str(checkpoint), model_options={"dtype": torch.bfloat16})
    if not patcher.is_dynamic():
        raise RuntimeError("Selected checkpoint did not create the dynamic VBAR patcher")
    mm.load_models_gpu([patcher], memory_required=2 << 30)
    model = patcher.model.diffusion_model
    dtype = patcher.model.get_dtype_inference()
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(options.seed)

    def noise(shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    timestep = torch.full((1,), 500.0 if options.family == "h3" else 0.5, device=device, dtype=dtype)
    if options.family == "h3":
        inputs = [noise((1, 24, options.h3_frames, options.height, options.width)), noise((1, 32, 2, options.audio_tokens))]
        context = noise((1, options.text_tokens, model.condition_proj.in_features))
        units = list(model.blocks)
        call = lambda: model(inputs, timestep, context, transformer_options={"prefetch_dynamic_vbars": True}, minimax_payload={"audio_scale": 1.0})
    else:
        inputs = noise((1, 16, options.height, options.width))
        context = noise((1, options.text_tokens, model.params.context_in_dim))
        y = noise((1, model.params.vec_in_dim))
        guidance = torch.full((1,), 3.5, device=device, dtype=dtype)
        units = list(model.double_blocks) + list(model.single_blocks)
        call = lambda: model(inputs, timestep, context, y=y, guidance=guidance, transformer_options={"prefetch_dynamic_vbars": True})

    staged = [0]
    stage_admission = Counter()
    stage_offsets = []
    unit_indices = {id(unit): index for index, unit in enumerate(units)}
    peaks = []
    handles = []
    ranges = []
    stage_next = prefetch._stage_next
    diagnostics = SourceDiagnostics(model, units)
    invocations = {}
    cleanup = {"queues": 0, "prefetched": 0, "pending": 0}

    def remember_invocation():
        state = graph_memory.graph_state()
        invocations[id(state)] = state

    def observe_cleanup():
        # Keep the actual owners even if forward exit closed their contexts.
        # A later empty context must not hide a retained cast or queue.
        for name, field in (("queues", "queues"), ("prefetched", "prefetches"), ("pending", "casts")):
            cleanup[name] = max(cleanup[name], sum(len(getattr(state, field)) for state in invocations.values()))

    def observe_stage(queue, device):
        remember_invocation()
        before = getattr(queue, "staged", None)
        roots = queue[1] if len(queue) > 1 else None
        root = roots[0] if isinstance(roots, (list, tuple)) else roots
        target = unit_indices.get(id(root), -1)
        roots_list = roots if isinstance(roots, (list, tuple)) else (roots,)
        modules = [module for root in roots_list if root is not None for module in root.modules() if hasattr(module, "_v")]
        with diagnostics.scope("stage", target, modules) as attribution:
            with torch.profiler.record_function(f"next_block_transfer_{target}"):
                reason = stage_next(queue, device)
            if attribution is not None:
                attribution.update(reason=reason or "disabled_control", has_next=roots is not None,
                                   admitted=before is None and getattr(queue, "staged", None) is not None)
        stage_admission[reason or "disabled_control"] += 1
        if before is None and getattr(queue, "staged", None) is not None:
            staged[0] += 1
            stream, (_, modules), _ = queue.staged
            buffer = mm.STREAM_AIMDO_CAST_BUFFERS[stream]
            offsets = []
            for module in modules:
                record = mm.PREFETCHED_CASTS[module]
                vbar, address, size = record["allocation"] if "allocation" in record else module._v
                transfer = record.get("xfer_dest")
                source = record.get("packed_source")
                pointer = transfer.data_ptr() if transfer is not None else None
                offsets.append({"vbar_offset": address - vbar.base_addr, "vbar_bytes": size,
                                "resident": record["resident"],
                                "planned_scratch": record.get("planned_scratch", False),
                                "packed_subset": source[0] if source is not None else None,
                                "packed_source_bytes": source[2].nbytes if source is not None else 0,
                                "transfer_bytes": transfer.numel() * transfer.element_size() if transfer is not None else 0,
                                "fallback_offset": pointer - buffer.base_addr if pointer is not None
                                and buffer.base_addr <= pointer < buffer.base_addr + buffer.size() else None})
            stage_offsets.append({"target": target, "stream": stream.cuda_stream,
                                  "slot_base": buffer.base_addr, "slot_capacity": buffer.size(), "modules": offsets})

    prefetch._stage_next = observe_stage

    def begin_block(index):
        def begin(module, values):
            remember_invocation()
            scope = torch.profiler.record_function(f"diffusion_block_{index}")
            scope.__enter__()
            ranges.append(scope)
            peaks.append(aimdo.get_total_vram_usage())
        return begin

    def end_block(module, values, result):
        ranges.pop().__exit__(None, None, None)

    for index, unit in enumerate(units):
        handles.append(unit.register_forward_pre_hook(begin_block(index)))
        handles.append(unit.register_forward_hook(end_block, always_call=True))

    timings = []
    arrays = {}
    trace = options.output_dir / f"{options.family}-{options.mode}-trace.json"
    try:
        with torch.inference_mode():
            for iteration in range(options.warmup + options.repeats + 1):
                profiling = iteration == options.warmup + options.repeats
                profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) if profiling else nullcontext()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                peaks.clear()
                invocations.clear()
                before = staged[0]
                started = time.perf_counter()
                with profiler as measured, diagnostics.install() if profiling else nullcontext():
                    result = call()
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                if prefetch.GRAPH_CAPTURE_STREAMS or any(hasattr(s, "_comfy_graph") for s in model.modules()):
                    raise RuntimeError("Unexpected graph capture in ordinary-layout streaming comparison")
                if iteration >= options.warmup:
                    values = list(result) if isinstance(result, (list, tuple)) else [result]
                    for index, value in enumerate(values):
                        array = value.detach().float().cpu().numpy()
                        if not np.isfinite(array).all():
                            raise RuntimeError("Non-finite trained model output")
                        arrays[f"pass_{iteration - options.warmup}_output_{index}"] = array
                    timings.append({"seconds": elapsed, "profiled": profiling, "staged_units": staged[0] - before,
                                    "torch_peak_allocated": torch.cuda.max_memory_allocated(),
                                    "aimdo_sampled_peak": max(peaks, default=0)})
                if profiling:
                    measured.export_chrome_trace(str(trace))
                del result
                prefetch.cleanup_prefetch_queues()
                observe_cleanup()
    finally:
        for handle in handles:
            handle.remove()
        prefetch.cleanup_prefetch_queues()
        observe_cleanup()
        mm.reset_cast_buffers()
    np.savez(options.output_dir / f"{options.family}-{options.mode}-outputs.npz", **arrays)
    summary = {
        "family": options.family, "mode": options.mode, "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(), "dtype": str(dtype), "attention": "pytorch",
        "both_card_power_limits_watts": watts,
        "checkpoint": str(checkpoint), "budget_bytes": int(options.budget_gib * 1024 ** 3),
        "layout": {"name": "ordinary", "diffusion_graphs": False, "diffusion_graph_group_size": None,
                   "unit_v_block_present": [getattr(unit, "_v_block", None) is not None for unit in units],
                   "capture_observed": False},
        "config": {k: getattr(options, k) for k in ("seed", "height", "width", "h3_frames", "audio_tokens", "text_tokens", "warmup", "repeats")},
        "timings": timings, "trace": trace_summary(trace),
        "stage_admission": dict(stage_admission),
        "stage_offsets": stage_offsets,
        "source_attribution": diagnostics.report(),
        "cleanup": {**cleanup, "cast_buffers": len(mm.STREAM_AIMDO_CAST_BUFFERS)},
    }
    (options.output_dir / f"{options.family}-{options.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h3-model", type=Path, required=True)
    parser.add_argument("--flux-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budget-gib", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=2374)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--h3-frames", type=int, default=3)
    parser.add_argument("--audio-tokens", type=int, default=8)
    parser.add_argument("--text-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--family", choices=("h3", "flux"), help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("normal", "candidate"), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if min(options.height, options.width, options.h3_frames, options.audio_tokens, options.text_tokens, options.repeats) < 1 or options.warmup < 1:
        parser.error("Geometry/repeats must be positive and at least one warm pass is required")
    if options.budget_gib <= 0:
        parser.error("Budget must be positive")
    options.output_dir = options.output_dir.resolve()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    if options.worker:
        worker(options)
        return

    import numpy as np

    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Use an exact clean feature checkout for the paired evidence")
    weights = {family: {"path": str(path.resolve()), "sha256": digest(path), "bytes": path.stat().st_size,
                        "mtime_ns": path.stat().st_mtime_ns}
               for family, path in (("h3", options.h3_model), ("flux", options.flux_model))}
    packet = {"source": source, "weights": weights, "results": {}, "scope": "trained diffusion forwards with fixed random conditioning"}
    summary_path = options.output_dir / "paired-summary.json"
    summary_path.write_text(json.dumps(packet, indent=2) + "\n")
    for family in ("h3", "flux"):
        for mode in ("normal", "candidate"):
            command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker", "--family", family, "--mode", mode]
            log = options.output_dir / f"{family}-{mode}.log"
            try:
                with log.open("w") as output:
                    subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=3600)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                packet["blocker"] = {"family": family, "mode": mode, "error": str(error), "log": str(log)}
                summary_path.write_text(json.dumps(packet, indent=2) + "\n")
                raise
        left = np.load(options.output_dir / f"{family}-normal-outputs.npz")
        right = np.load(options.output_dir / f"{family}-candidate-outputs.npz")
        if set(left.files) != set(right.files):
            raise RuntimeError("Paired output contracts differ")
        max_error = 0.0
        for name in left.files:
            if not np.isfinite(left[name]).all() or not np.isfinite(right[name]).all():
                raise RuntimeError("Non-finite paired output")
            np.testing.assert_allclose(left[name], right[name], rtol=0.01, atol=0.01, equal_nan=False)
            max_error = max(max_error, float(np.abs(left[name] - right[name]).max()))
        normal = json.loads((options.output_dir / f"{family}-normal.json").read_text())
        candidate = json.loads((options.output_dir / f"{family}-candidate.json").read_text())
        weight = weights[family]
        stat = Path(weight["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (weight["bytes"], weight["mtime_ns"]):
            raise RuntimeError("Checkpoint changed during paired run")
        real_streaming = all(side["trace"]["trace_has_cuda_evidence"] and side["trace"]["h2d_bytes"] for side in (normal, candidate))
        staged = sum(row["staged_units"] for row in candidate["timings"])
        same_bytes = normal["trace"]["h2d_bytes"] == candidate["trace"]["h2d_bytes"]
        cleaned = all(not count for side in (normal, candidate) for count in side["cleanup"].values())
        packet["results"][family] = {"normal": normal, "candidate": candidate, "max_abs_error": max_error,
            "equivalence": True, "streaming_and_lookahead_observed": bool(real_streaming and staged),
            "overlap_observed": candidate["trace"]["staged_h2d_overlapping_current_block_us"] > 0, "transfer_bytes_match": same_bytes,
            "cleanup_complete": cleaned}
        packet["results"][family]["lookahead_diagnostics"] = {
            "normal": normal["source_attribution"]["lookahead"],
            "candidate": candidate["source_attribution"]["lookahead"],
        }
        summary_path.write_text(json.dumps(packet, indent=2) + "\n")
        if not real_streaming or not staged or not same_bytes or not cleaned or candidate["trace"]["staged_h2d_overlapping_current_block_us"] <= 0:
            raise RuntimeError(f"{family}: measured streaming/overlap/bytes/cleanup gate failed; inspect evidence, do not claim a speedup")


if __name__ == "__main__":
    main()
