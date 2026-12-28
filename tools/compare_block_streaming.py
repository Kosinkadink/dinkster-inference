"""Paired trained H3 then Flux forwards; CUDA execution belongs to the claimed machine worker.

Normal and candidate use the same checkout and differ only in next-block staging.
Fixed random conditioning isolates diffusion execution; no encoder, VAE, sampler,
or quality claim is made. Each side runs in a fresh process with the same budget.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(16 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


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
    for scope in scopes:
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
    }


def worker(options):
    if os.environ.get("DINKSTER_ACCELERATOR") == "cpu" or not os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise RuntimeError("The outer machine worker must expose its exclusively claimed CUDA device")
    limits = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,enforced.power.limit", "--format=csv,noheader,nounits",
    ], text=True)
    watts = [float(row.split(",")[1]) for row in limits.splitlines() if row.strip()]
    if len(watts) != 2 or any(value > 350 for value in watts):
        raise RuntimeError("X570 both-card 350 W power-cap gate failed; do not change the limits")
    os.environ["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"
    import comfy_aimdo.control as aimdo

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
    stage_diagnostics = {"first_refusal": None, "first_failed_span": None,
                         "retained_bytes": 0, "limit_bytes": 2 << 20, "truncated": False,
                         "offset_sampling": "first_success_per_target", "max_targets": 64, "max_spans": 512}
    observed_targets = set()
    unit_indices = {id(unit): index for index, unit in enumerate(units)}
    peaks = []
    handles = []
    ranges = []
    stage_next = prefetch._stage_next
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
        modules = list(dict.fromkeys(s for r in (roots if isinstance(roots, (list, tuple)) else (roots,))
                                    if r is not None for s in r.modules() if hasattr(s, "_v")))
        spans = []
        for index, module in enumerate(modules[:512]):
            vbar, address, size = module._v
            watermark = vbar.get_watermark() * (32 << 20)
            outside = address - vbar.base_addr + size > watermark
            weights = [module.weight, module.bias]
            geometry = prefetch.dinkster_inference.memory_management.tensors_to_geometries(weights)
            needs_cast = any(data is not None and data.dtype != shape.dtype for data, shape in zip(weights, geometry))
            pin = prefetch.dinkster_inference.pinned_memory.get_pin(module, subset="weights-fast" if module._pin_state["fast_disk"] else "weights", register=False)
            if pin is None and not module._pin_state["fast_disk"]:
                pin = prefetch.dinkster_inference.pinned_memory.get_pin(module, subset="weights-loaded", register=False)
            spans.append({"module_index": index, "vbar_offset": address - vbar.base_addr, "vbar_bytes": size,
                          "watermark_bytes": watermark, "planned_scratch": outside,
                          "planned_transfer_bytes": prefetch.dinkster_inference.memory_management.vram_aligned_size([pin] if pin is not None else weights) if outside or needs_cast else 0,
                          "planned_cast_bytes": prefetch.dinkster_inference.memory_management.vram_aligned_size(geometry) if outside and needs_cast else 0})
        failed_span = []
        native_fault = prefetch.comfy_aimdo.model_vbar.vbar_fault

        def observe_fault(allocation):
            try:
                signature = native_fault(allocation)
            except BaseException:
                failed_span.append(allocation)
                raise
            if signature is None:
                failed_span.append(allocation)
            return signature

        prefetch.comfy_aimdo.model_vbar.vbar_fault = observe_fault
        try:
            with torch.profiler.record_function(f"next_block_transfer_{target}"):
                reason = stage_next(queue, device)
        finally:
            prefetch.comfy_aimdo.model_vbar.vbar_fault = native_fault
        stage_admission[reason or "disabled_control"] += 1
        if before is None and getattr(queue, "staged", None) is not None:
            staged[0] += 1
            if target in observed_targets or len(observed_targets) >= 64:
                if target not in observed_targets:
                    stage_diagnostics["truncated"] = True
                return
            observed_targets.add(target)
            stream, (_, modules), _ = queue.staged
            buffer = mm.STREAM_AIMDO_CAST_BUFFERS[stream]
            offsets = []
            planned_offset = 0
            for module, span in zip(modules, spans):
                record = mm.PREFETCHED_CASTS[module]
                vbar, address, size = record["allocation"] if "allocation" in record else module._v
                transfer = record.get("xfer_dest")
                cast = record.get("cast_dest")
                pointer = transfer.data_ptr() if transfer is not None else None
                cast_pointer = cast.data_ptr() if cast is not None else None
                planned_transfer = span["planned_transfer_bytes"] if not record["resident"] else 0
                planned_cast = span["planned_cast_bytes"] if not record["resident"] else 0
                offsets.append({**span, "vbar_offset": address - vbar.base_addr, "vbar_bytes": size,
                                "actual_planned_scratch": record.get("planned_scratch", False),
                                "planned_transfer_offset": planned_offset if planned_transfer else None,
                                "planned_cast_offset": planned_offset + planned_transfer if planned_cast else None,
                                "resident": record["resident"],
                                "transfer_bytes": transfer.numel() * transfer.element_size() if transfer is not None else 0,
                                "cast_bytes": cast.numel() * cast.element_size() if cast is not None else 0,
                                "cast_offset": cast_pointer - buffer.base_addr if cast_pointer is not None
                                and buffer.base_addr <= cast_pointer < buffer.base_addr + buffer.size() else None,
                                "fallback_offset": pointer - buffer.base_addr if pointer is not None
                                and buffer.base_addr <= pointer < buffer.base_addr + buffer.size() else None})
                planned_offset += planned_transfer + planned_cast
            observation = {"target": target, "stream": stream.cuda_stream, "slot_base": buffer.base_addr,
                           "slot_capacity": buffer.size(), "planned_bytes": planned_offset, "modules": offsets,
                           "spans_truncated": len(modules) > len(spans)}
            encoded_size = len(json.dumps(observation, indent=2))
            if stage_diagnostics["retained_bytes"] + encoded_size <= stage_diagnostics["limit_bytes"]:
                stage_offsets.append(observation)
                stage_diagnostics["retained_bytes"] += encoded_size
            else:
                stage_diagnostics["truncated"] = True
        elif target >= 0 and reason and (stage_diagnostics["first_refusal"] is None or stage_diagnostics["first_failed_span"] is None):
            failed = None
            if failed_span:
                allocation = failed_span[0]
                vbar, address, size = allocation
                failed = {"vbar_offset": address - vbar.base_addr, "vbar_bytes": size,
                          "watermark_bytes": vbar.get_watermark() * (32 << 20), "source": "actual_native_fault"}
            elif reason.startswith("cast_buffer_capacity:"):
                capacity = int(reason.split(":", 1)[1].split("<", 1)[0])
                offset = 0
                for span in spans:
                    required = span["planned_transfer_bytes"] + span["planned_cast_bytes"]
                    if offset + required > capacity:
                        failed = {**span, "planned_offset": offset, "capacity": capacity,
                                  "source": "admission_capacity_and_planned_sizes"}
                        break
                    offset += required
            elif reason == "nonresident_vbar_page":
                for module, span in zip(modules, spans):
                    vbar, address, size = module._v
                    if span["planned_scratch"]:
                        continue
                    residency = vbar.get_residency()
                    first = (address - vbar.base_addr) // (32 << 20)
                    last = (address - vbar.base_addr + size + (32 << 20) - 1) // (32 << 20)
                    if last > len(residency) or not all(flag & 1 for flag in residency[first:last]):
                        failed = {**span, "source": "post_refusal_residency_snapshot"}
                        break
            # Unit-level refusals have no uniquely offending module. Keep the
            # bounded spans rather than guessing an address from the reason.
            if stage_diagnostics["first_refusal"] is None:
                stage_diagnostics["first_refusal"] = {"target": target, "reason": reason, "failed_span": failed,
                                                      "spans": spans, "spans_truncated": len(modules) > len(spans)}
            if failed is not None and stage_diagnostics["first_failed_span"] is None:
                stage_diagnostics["first_failed_span"] = {"target": target, "reason": reason, "span": failed}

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
                with profiler as measured:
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
        "stage_diagnostics": stage_diagnostics,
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
        summary_path.write_text(json.dumps(packet, indent=2) + "\n")
        if not real_streaming or not staged or not same_bytes or not cleaned or candidate["trace"]["staged_h2d_overlapping_current_block_us"] <= 0:
            raise RuntimeError(f"{family}: measured streaming/overlap/bytes/cleanup gate failed; inspect evidence, do not claim a speedup")


if __name__ == "__main__":
    main()
