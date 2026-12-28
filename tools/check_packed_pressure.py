"""Bounded packed-staging diagnostic; CUDA mode requires a separate exclusive claim.

--cpu-controls checks the oracle/gates and production refusal/recovery with CPU
transport doubles. It makes no claim about CUDA copies or native residency.
"""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
NATIVE_SHA = "86da530346f1cb9c934556911b957c1ce43cca05500cf3d5f31552f2a1fc45cd"
BASE = "db1926b980089b1f02ee244b2ddd8dd596592969"
MIB = 1 << 20


def check_output(actual, demand):
    import torch

    if (actual.shape != demand.shape or actual.dtype != demand.dtype
            or not torch.isfinite(demand).all() or not torch.count_nonzero(demand)
            or not torch.equal(actual, demand)):
        raise AssertionError("Packed output must be finite, nonzero and exactly equal to demand")


def check_passes(rows):
    pressure, recovery = rows
    if (pressure["phase"] != "pressure" or pressure["reason"] != "scratch_busy"
            or pressure["planned"] or pressure["packed_bytes"] or pressure["private_bytes"] <= 0):
        raise AssertionError("Live scratch pressure must refuse staging and let demand use private casts")
    if (recovery["phase"] != "recovery" or recovery["reason"] != "staged"
            or recovery["planned"] != 2 or recovery["packed_bytes"] <= 0
            or recovery["private_bytes"] or not recovery["readers_retained"]):
        raise AssertionError("Released pressure must recover two retained packed scratch sources")
    if any(row["leftovers"] or row["speculative_pin_calls"] for row in rows):
        raise AssertionError("A completed pass must release its readers without speculative repacking")


def packed_h2d_bytes(events):
    """Count only physical H2D copies correlated to packed-source stage calls."""
    scopes = [event for event in events if event.get("cat") == "user_annotation"
              and event.get("name") == "packed_pressure_packed_copy"]
    correlations = {event.get("args", {}).get("correlation") for scope in scopes for event in events
                    if event.get("cat") in ("cuda_runtime", "cuda_driver")
                    and event.get("pid") == scope.get("pid") and event.get("tid") == scope.get("tid")
                    and scope["ts"] <= event["ts"] < scope["ts"] + scope.get("dur", 0)} - {None}
    return sum(event.get("args", {}).get("bytes", 0) for event in events
               if event.get("cat") == "gpu_memcpy" and "htod" in event.get("name", "").lower()
               and event.get("args", {}).get("correlation") in correlations)


def cpu_controls():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("DINKSTER_ACCELERATOR") != "cpu":
        raise RuntimeError("CPU controls require CUDA_VISIBLE_DEVICES='' and DINKSTER_ACCELERATOR=cpu")
    import torch

    if torch.cuda.device_count() or torch.cuda.is_available():
        raise RuntimeError("CPU controls refuse a CUDA-capable interpreter environment")
    # Force namespace paths before pytest can pick up another editable checkout.
    sys.path.insert(0, str(ROOT))
    import dinkster_inference

    dinkster_inference.__path__ = [str(ROOT / "dinkster_inference")]
    import pytest

    return pytest.main(["-q", str(ROOT / "tests-unit/packed_pressure_test.py"),
                        str(ROOT / "tests-unit/next_block_prefetch_test.py"),
                        "-k", "packed_diagnostic or (planned_staging and pressure) or (candidate_admits and scratch_busy)"])


def cuda_probe(options, report):
    if os.environ.get("DINKSTER_ACCELERATOR") == "cpu" or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CUDA mode requires visibility from a separately authorized exclusive claim")
    if os.environ.get("PYTORCH_ALLOC_CONF") != "backend:cudaMallocAsync":
        raise RuntimeError("CUDA mode requires PYTORCH_ALLOC_CONF=backend:cudaMallocAsync")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting the interpreter")
    report["source"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, report["source"]], cwd=ROOT, check=True)
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("Use a clean diagnostic checkout")
    if subprocess.check_output(["git", "diff", BASE, "--", "dinkster_inference", "comfy", "pyproject.toml"], cwd=ROOT):
        raise RuntimeError("The diagnostic must not change the frozen library or dependencies")
    sys.path.insert(0, str(ROOT))
    import torch
    import dinkster_aimdo.control as control

    library = Path(control.__file__).resolve().parent / "aimdo.so"
    if hashlib.sha256(library.read_bytes()).hexdigest() != NATIVE_SHA or not callable(getattr(control, "trim_pool", None)):
        raise RuntimeError("Not the exact hosted native candidate with trim_pool")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly the single exclusively claimed CUDA device")
    if not control.init("cuda") or not control.init_device(0):
        raise RuntimeError("Native initialization failed")
    loaded = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                     if line.rstrip().endswith("aimdo.so")})
    if loaded != [str(library)] or hashlib.sha256(Path(loaded[0]).read_bytes()).hexdigest() != NATIVE_SHA:
        raise RuntimeError("The mapped native binary differs from the candidate")
    report.update(native_sha256=NATIVE_SHA, loaded_native=loaded, trim_pool_callable=True,
                  python=sys.version, packages=sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()),
                  torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0))
    from dinkster_inference.cli_args import args

    args.disable_comfy_compiler = args.disable_cuda_graphs = True
    args.async_offload = 2
    args.deterministic = args.force_non_blocking = True
    from dinkster_inference import graph_memory, memory_management, memory_reservations as reservations
    from dinkster_inference import model_management as mm, model_patcher, model_prefetch as prefetch, ops, pinned_memory

    roots = {"dinkster_inference": ROOT, "dinkster_aimdo": library.parents[1]}
    strays = [name for name, module in list(sys.modules.items())
              if name.split(".")[0] in roots and getattr(module, "__file__", None)
              and roots[name.split(".")[0]] not in Path(module.__file__).resolve().parents]
    if strays:
        raise RuntimeError(f"Modules imported outside the frozen source/native roots: {strays}")
    report["library_tree"] = subprocess.check_output(["git", "rev-parse", "HEAD:dinkster_inference"], cwd=ROOT, text=True).strip()
    report["native_control_sha256"] = hashlib.sha256(Path(control.__file__).read_bytes()).hexdigest()
    if torch.cuda.get_allocator_backend() != "cudaMallocAsync" or mm.NUM_STREAMS != 2:
        raise RuntimeError("Require cudaMallocAsync and two nonblocking offload streams")
    device, cpu = torch.device("cuda:0"), torch.device("cpu")
    if torch.cuda.mem_get_info(device)[0] < 4 << 30:
        raise RuntimeError("Less than 4 GiB driver-free; stop without applying physical OOM pressure")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = torch.float16 if options.destination == "converted" else torch.float32
    width = 2048
    memory_management.aimdo_enabled = False
    layers = [ops.manual_cast.Linear(width, width, bias=False, dtype=torch.float32, device=cpu) for _ in range(4)]
    memory_management.aimdo_enabled = True
    with torch.no_grad():
        for index, module in enumerate(layers):
            module.weight.zero_()
            module.weight.diagonal().copy_(((torch.arange(width) + index) % 13 + 1) / 16)
            module.weight[0, -1] = (index + 1) / 32
    patcher = model_patcher.ModelPatcherDynamic(torch.nn.Sequential(*layers), device, cpu)
    rows, states = report["passes"], []
    in_stage = False
    active_row = None
    stage, gather, pin, get_pin = prefetch._stage_next, mm.cast_to_gathered, pinned_memory.pin_memory, pinned_memory.get_pin

    def observe_stage(queue, target):
        nonlocal in_stage
        if active_row is None or len(queue) < 2 or queue[1] is not candidate:
            return stage(queue, target)
        in_stage = True
        try:
            reason = stage(queue, target)
        finally:
            in_stage = False
        records = [mm.PREFETCHED_CASTS.get(module, {}) for module in candidate]
        planned = [record for record in records if record.get("planned_scratch")]
        active_row.update(reason=reason, planned=len(planned),
                          packed_bytes=sum(record["packed_source"][2].nbytes for record in planned),
                          readers_retained=bool(planned) and all(record["packed_source"][1].get("staging_readers", 0) == 1
                                                                and pinned_memory.registered_packed_source(module, record["packed_source"]) is not None
                                                                for module, record in zip(candidate, records) if record.get("planned_scratch")))
        return reason

    def observe_gather(sources, destination, **kwargs):
        if in_stage:
            for record in mm.PREFETCHED_CASTS.values():
                source = record.get("packed_source")
                if source is not None and len(sources) == 1 and sources[0] is source[2]:
                    assert source[1]["staging_readers"] == 1
                    with torch.profiler.record_function("packed_pressure_packed_copy"):
                        return gather(sources, destination, **kwargs)
        return gather(sources, destination, **kwargs)

    def observe_pin(*arguments, **keywords):
        if in_stage:
            active_row["speculative_pin_calls"] += 1
            raise AssertionError("Speculation attempted to pack a new source")
        return pin(*arguments, **keywords)

    def observe_get_pin(*arguments, **keywords):
        if in_stage and keywords.get("register", True):
            active_row["speculative_pin_calls"] += 1
            raise AssertionError("Speculation attempted to register a source")
        return get_pin(*arguments, **keywords)

    def leftovers(state):
        return (len(state.queues) + len(state.prefetches) + len(state.casts) + len(mm.SCRATCH_HOLDS)
                + sum(entry.get("staging_readers", 0) for module in layers for entry in getattr(module, "_pins", {}).values()))

    def forward(roots, enabled):
        with prefetch.graph_execution():
            state = graph_memory.graph_state()
            states.append(state)
            queue = prefetch.make_prefetch_queue(roots, device, {"prefetch_dynamic_vbars": True})
            if queue is None:
                raise RuntimeError("The diagnostic did not enter the streaming queue")
            result = given

            def core(module):
                nonlocal result
                result = module(result)
                if active_row is not None:
                    allocations = [allocation for record in mm.PREFETCHED_CASTS.values()
                                   for allocation in record.get("private_allocations", ())]
                    assert all(allocation.job is reservations.current() and allocation in reservations._PRIVATE_ALLOCATIONS
                               for allocation in allocations), "Demand cast escaped the existing reservation owner"
                    active_row["private_bytes"] += sum(allocation.size for allocation in allocations)

            with patch.object(prefetch, "_stage_next", observe_stage if enabled else lambda *a: "disabled_control"):
                for root in roots:
                    prefetch.prefetch_queue_pop(queue, device, root, dtype=dtype, core=lambda root=root: core(root))
                prefetch.prefetch_queue_pop(queue, device, None)
            torch.cuda.synchronize(device)
            return result.cpu().clone()

    try:
        with torch.inference_mode(), ExitStack() as stack:
            stack.enter_context(patch.object(mm, "cast_to_gathered", observe_gather))
            stack.enter_context(patch.object(pinned_memory, "pin_memory", observe_pin))
            stack.enter_context(patch.object(pinned_memory, "get_pin", observe_get_pin))
            with reservations.job() as job:
                mm.load_models_gpu([patcher], memory_required=128 * MIB)
                ordered = sorted(layers, key=lambda module: module._v[1])
                vbar = ordered[0]._v[0]
                if any(module._v[0] is not vbar for module in ordered):
                    raise RuntimeError("Expected one model-owned VBAR")
                vbar.set_watermark_limit(32 * MIB)
                vbar.set_watermark(32 * MIB)
                if vbar.get_watermark() != 1:
                    raise RuntimeError("Expected one resident VBAR page")
                if any((module._v[1] - vbar.base_addr + module._v[2] <= 32 * MIB) != (index < 2)
                       for index, module in enumerate(ordered)):
                    raise RuntimeError("Expected two resident and two scratch-only slots")
                for module in layers:
                    if options.destination == "converted":
                        module.weight._model_dtype = dtype
                current, candidate = ordered[0], torch.nn.Sequential(*ordered[1:])
                given = (((torch.arange(width, device=device) % 17) - 8) / 16).to(dtype).unsqueeze(0)
                # Direct tensors provide an oracle independent of either transport path.
                reference = given
                for module in ordered:
                    reference = torch.nn.functional.linear(reference, module.weight.to(device=device, dtype=dtype))
                reference = reference.cpu().clone()
                # A cold full-unit demand cast warms both manager-owned scratch slots.
                for _ in range(4):
                    for module in ordered:
                        module._v_signature = None
                    check_output(forward([torch.nn.Sequential(*ordered)], False), reference)
                demand = forward([current, candidate], False)
                check_output(demand, reference)
                report["working_reserved"] = job.working[device]
                report["scratch_capacity"] = [buffer.size() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values()]
                report["pressure_bytes"] = sum(report["scratch_capacity"])
                if report["pressure_bytes"] > report["working_reserved"]:
                    raise RuntimeError("Held scratch exceeds this job's admitted working reservation")
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                    for phase in ("pressure", "recovery"):
                        active_row = dict(phase=phase, speculative_pin_calls=0, private_bytes=0)
                        rows.append(active_row)
                        with prefetch.graph_execution():
                            state = graph_memory.graph_state()
                            states.append(state)
                            held = []
                            try:
                                if phase == "pressure":
                                    for stream, buffer in mm.STREAM_AIMDO_CAST_BUFFERS.items():
                                        reader = object()
                                        hold = mm.claim_scratch(stream, device, reader)
                                        assert hold is not None
                                        held.append((hold, reader, None))
                                        tensor = prefetch.dinkster_aimdo.torch.aimdo_to_tensor(buffer.get(buffer.size()), device)
                                        held[-1] = (hold, reader, tensor)
                                        job.queues_on(stream)
                                        hold.submitted = True
                                        with torch.cuda.stream(stream):
                                            tensor.fill_(37)
                                        stream.synchronize()
                                    if len(held) != 2:
                                        raise RuntimeError("Pressure requires both warmed scratch slots")
                                check_output(forward([current, candidate], True), demand)
                                for hold, reader, tensor in held:
                                    assert bool(torch.all(tensor == 37)), "Demand overwrote held pressure"
                            finally:
                                for hold, reader, tensor in held:
                                    mm.release_scratch(hold, reader)
                                held.clear()
                                buffer = tensor = hold = reader = None
                        active_row["leftovers"] = leftovers(state)
                        active_row = None
                profile.export_chrome_trace(str(options.output / "trace.json"))
                check_passes(rows)
                report["correlated_packed_h2d_bytes"] = packed_h2d_bytes(json.loads((options.output / "trace.json").read_text())["traceEvents"])
                if report["correlated_packed_h2d_bytes"] != rows[1]["packed_bytes"]:
                    raise AssertionError("No exact physical H2D evidence for all admitted packed sources")
            with reservations.job():
                mm.load_models_gpu([patcher], memory_required=128 * MIB)
                for module in layers:
                    module.weight._model_dtype = dtype
                check_output(forward([current, candidate], False), demand)
            if any(leftovers(state) for state in states):
                raise AssertionError("An ended invocation retained transport owners")
            report["exact_output"] = report["subsequent_job_equal"] = True
    finally:
        prefetch.cleanup_prefetch_queues()
        mm.reset_cast_buffers()
        mm.free_memory(1e30, device)
    report["cleanup"] = {"jobs": len(reservations._JOBS), "models": len(mm.current_loaded_models),
                         "scratch_holds": len(mm.SCRATCH_HOLDS), "cast_buffers": len(mm.STREAM_AIMDO_CAST_BUFFERS)}
    if any(report["cleanup"].values()):
        raise AssertionError("Final cleanup retained models, jobs or scratch buffers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-controls", action="store_true")
    parser.add_argument("--destination", choices=("native", "converted"))
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.cpu_controls:
        return cpu_controls()
    if options.destination is None or options.output is None:
        parser.error("CUDA mode requires --destination and --output")
    options.output.mkdir(parents=True, exist_ok=False)
    report = {"destination": options.destination, "passes": [], "success": False}
    try:
        cuda_probe(options, report)
        report["success"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (options.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
