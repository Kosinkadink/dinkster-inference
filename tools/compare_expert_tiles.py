"""Compare resident and dynamically offloaded expert pairs in fresh processes.

Default geometry matches one released MAGI-2 routed bank pair, not its weights
or routing distribution. This is a synthetic full-sweep transport experiment,
not model parity or a quality test. --real-slices instead uses existing local
layer-2 experts 0 and 17. The first forward can populate lazy resident pages;
only then does explicit eviction precede an uninterrupted reload forward.
Cancellation and reuse run separately afterward. This small-subset test does
not establish automatic eviction under model pressure.
--aligned-model qualifies a complete real BF16 layer-2 tile using the pinned
local MAGI-2 RoutedExperts implementation and synthetic sparse routing.
--automatic-pressure compares that tile without pressure and with one bounded
two-chunk ordinary allocation. It uses shared admission, releases pressure before the
next forward, and neither unloads tiles nor changes their watermarks.
No downloads or external code are used.
Each mode flushes a phases.jsonl journal before assertions; it survives failed
runs even when outputs and the final summary cannot be written. An empty
post-cancel VBAR is not an eviction failure or proof of eviction/reload.
Run CUDA only inside an assigned exclusive single-card claim. --cpu-smoke
checks the harness with reduced geometry and makes no CUDA/offload claim.
"""

import argparse
from contextlib import contextmanager, nullcontext
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class PhaseRecords:
    """Flush diagnostic evidence before a later assertion or cleanup can fail."""

    def __init__(self, path, snapshot):
        self.path = path
        self.snapshot = snapshot
        self.phases = []

    def record(self, name, **values):
        phase = {"name": name, **self.snapshot(), **values}
        self.phases.append(phase)
        with self.path.open("a") as output:
            output.write(json.dumps(phase) + "\n")
            output.flush()
            os.fsync(output.fileno())
        return phase

    def evict(self, name, patcher, device):
        before = self.record(name + "-before")
        resident = before["loaded_bytes"]
        try:
            # An empty unload can lower the native watermark. Leave it alone
            # when no residency was observed instead of forcing scratch-only.
            freed = patcher.partially_unload(device, memory_to_free=1e30) if resident > 0 else 0
        except BaseException as error:
            self.record(name + "-error", error_type=type(error).__name__, error=str(error))
            raise
        after = self.record(name, freed_bytes=freed, eviction_attempted=resident > 0)
        if resident == 0 and freed == 0 and after["loaded_bytes"] == 0:
            outcome = "no_resident_bytes"
        elif resident > 0 and freed > 0 and after["loaded_bytes"] < resident:
            outcome = ("verified_eviction" if before["vbar_resident_pages"] > 0
                       and after["vbar_loaded_bytes"] < before["vbar_loaded_bytes"] else "non_vbar_eviction")
        else:
            outcome = "failed_to_free_verified_residency" if resident > 0 else "inconsistent_free_count"
        self.record(name + "-result", outcome=outcome)
        return outcome


def real_weight(options, projection, expert):
    """Read a bounded local fixture before execution; never read in forward."""
    import torch

    rows, columns = (4096, 512) if projection == "W_gate_up" else (512, 2048)
    if options.format == "bf16":
        path = options.real_slices / f"layer2-{projection}-expert{expert}.bf16"
        raw = bytearray(path.read_bytes())
        if len(raw) != rows * columns * 2:
            raise ValueError("Unexpected released expert slice size")
        return {"weight": torch.frombuffer(raw, dtype=torch.bfloat16).reshape(1, rows, columns).clone()}
    from safetensors import safe_open

    folder = options.real_slices / f"converted-{options.format}-18-128"
    manifest = json.loads((folder / "magi2-packed.json").read_text())
    if manifest["source"]["revision"] != "43a3c128df8df62625dde2742306ce401c3cef34":
        raise ValueError("Unexpected released source revision")
    entry = manifest["tensors"][f"block.layers.2.mlp.moe_mlp.{projection}"]
    part = next(p for p in entry["parts"] if p["start"] <= expert < p["end"])
    path = folder / part["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != part["sha256"]:
        raise ValueError("Converted fixture digest mismatch")
    with safe_open(path, framework="pt", device="cpu") as source:
        offset = expert - part["start"]
        state = {name: source.get_slice(key)[offset:offset + 1].clone() for name, key in part["keys"].items()}
    if options.format == "nvfp4":
        from comfy_kitchen.float_utils import swap_nibbles, to_blocked

        state["weight"] = swap_nibbles(state["weight"])
        state["weight_scale"] = to_blocked(state["weight_scale"][0].view(torch.float8_e4m3fn)).unsqueeze(0)
    state["comfy_quant"] = torch.tensor(list(json.dumps({"format": "nvfp4" if options.format == "nvfp4" else "int8_tensorwise"}).encode()), dtype=torch.uint8)
    return state


def aligned_reference(x, banks):
    """Independent fixed-routing oracle; no provider or model activation helper."""
    import torch
    from torch.nn import functional as F

    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in (0, 3, 11, 15):
        gate, up = F.linear(x, banks[0][expert].to(x.device)).float().chunk(2, dim=-1)
        gate = gate.clamp(max=7)
        hidden = (gate / (1 + torch.exp(-1.702 * gate)) * (1 + up.clamp(-7, 7))).to(x.dtype)
        result += F.linear(hidden, banks[1][expert].to(x.device)).float() * (5.16 / 4)
    return result.to(x.dtype)


def pressure_size(free, resident):
    """Target half the observed residency against AIMDO's measured 256 MiB floor.

    This is an allocation request, not a budget/watermark change. Page rounding,
    other cached allocations and polling can change the actual eviction result.
    Keep at least 128 MiB of the observed driver-free memory unrequested.
    """
    mib = 1 << 20
    target = min(64 * mib, resident // 2)
    requested = min(24209522688, free - 128 * mib, free - 256 * mib + target)
    return max(0, requested // (2 * mib) * (2 * mib)), target


def cuda_context_evidence(driver):
    """Observe driver context state without creating or selecting a context."""
    current = ctypes.c_void_p()
    ordinal = ctypes.c_int(-1)
    driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    driver.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    current_status = driver.cuCtxGetCurrent(ctypes.byref(current))
    device_status = driver.cuCtxGetDevice(ctypes.byref(ordinal))
    return {"get_current_status": current_status, "handle": current.value,
            "get_device_status": device_status, "ordinal": ordinal.value}


def check_cuda_context(evidence, device, *, allow_absent=False):
    # CUDA_ERROR_INVALID_CONTEXT (201) is expected only before normal tensor
    # initialization, with a successful query reporting no current context.
    if (allow_absent and evidence["get_current_status"] == 0
            and evidence["handle"] is None and evidence["get_device_status"] == 201):
        return
    if (evidence["get_current_status"] != 0 or evidence["handle"] is None
            or evidence["get_device_status"] != 0 or evidence["ordinal"] != device.index):
        raise RuntimeError(f"Unexpected CUDA context for {device}: {json.dumps(evidence)}")


def allocator_evidence(aimdo, device):
    """Read the pinned diagnostic ABI without changing native budget state.

    Context offsets were checked against this ELF's DWARF, not a version name.
    Fields are observational samples, not an atomic native snapshot. Native
    debug output records the budget at the actual hooked allocation as well.
    """
    path = Path(aimdo.__file__).with_name("aimdo.so")
    binary_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if binary_hash != "86da530346f1cb9c934556911b957c1ce43cca05500cf3d5f31552f2a1fc45cd":
        raise RuntimeError("Allocator diagnostic requires the pinned 2d6e23a1 Linux ELF")
    context = aimdo.get_devctx(device.index)
    if not context or ctypes.c_int.from_address(context).value != device.index:
        raise RuntimeError("Allocator context does not match the assigned CUDA device")
    fields = {name: kind.from_address(context + offset).value for name, offset, kind in (
        ("capacity_bytes", 8, ctypes.c_uint64),
        ("extra_headroom_bytes", 24, ctypes.c_uint64),
        ("malloc_async_clamp_bytes", 32, ctypes.c_uint64),
        ("usage_bytes", 40, ctypes.c_uint64),
        ("last_poll_usage_bytes", 48, ctypes.c_uint64),
        ("measured_deficit_bytes", 56, ctypes.c_int64),
        ("last_poll_timestamp_ms", 64, ctypes.c_uint64),
    )}
    fields.update(binary_sha256=binary_hash, context_address=context,
                  wall_timestamp_ms=int(time.time() * 1000),
                  simple_headroom_bytes=aimdo.get_simple_vram_headroom())
    driver = ctypes.CDLL("libcuda.so.1")
    cuda_context = cuda_context_evidence(driver)
    check_cuda_context(cuda_context, device)
    pools = {}
    for name, function in (("current", driver.cuDeviceGetMemPool), ("default", driver.cuDeviceGetDefaultMemPool)):
        pool = ctypes.c_void_p()
        function.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        status = function(ctypes.byref(pool), device.index)
        if status or not pool.value:
            raise RuntimeError(f"Cannot inspect {name} CUDA pool: {status}")
        attributes = {}
        driver.cuMemPoolGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        for attribute, key in ((5, "reserved_bytes"), (7, "used_bytes")):
            value = ctypes.c_uint64()
            status = driver.cuMemPoolGetAttribute(pool, attribute, ctypes.byref(value))
            if status:
                raise RuntimeError(f"Cannot inspect CUDA pool attribute: {status}")
            attributes[key] = value.value
        pools[name] = {"handle": pool.value, **attributes}
    return {**fields, "cuda_context": cuda_context, "pools": pools}


def worker(options):
    if options.pressure_case:
        # Exercise the supported shared async-pool pressure admission path on
        # both sides, without a process-wide empty-cache operation.
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
    if options.cpu_smoke:
        os.environ["DINKSTER_ACCELERATOR"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif os.environ.get("DINKSTER_ACCELERATOR") == "cpu" or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Expose only the exclusively assigned CUDA card before launching")
    import numpy as np
    import torch
    from dinkster_inference.cli_args import args

    args.cpu = options.cpu_smoke
    if options.cpu_smoke:
        if torch.cuda.device_count() or torch.cuda.is_available():
            raise RuntimeError("CPU preflight found CUDA visibility")
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one assigned CUDA device must be available")
        total = torch.cuda.get_device_properties(0).total_memory
        if not 23 * 1024 ** 3 <= total <= 25 * 1024 ** 3:
            raise RuntimeError("This comparison requires a physical 24 GiB card")
    power = None
    if not options.cpu_smoke:
        power = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,enforced.power.limit", "--format=csv,noheader,nounits",
        ], text=True)
        if "x570" in socket.gethostname().lower():
            limits = [float(line.rsplit(",", 1)[1]) for line in power.splitlines() if line.strip()]
            if len(limits) != 2 or any(limit > 350 for limit in limits):
                raise RuntimeError("Both X570 cards must already be capped at 350 W")
    args.use_pytorch_cross_attention = True
    args.disable_xformers = True
    args.disable_comfy_compiler = True
    args.disable_cuda_graphs = True
    args.async_offload = 2
    args.force_non_blocking = True
    dtype = torch.bfloat16 if options.real_slices or not options.cpu_smoke else torch.float32
    device = torch.device("cpu" if options.cpu_smoke else "cuda:0")
    if options.pressure_case and not options.cpu_smoke and torch.cuda.get_allocator_backend() != "cudaMallocAsync":
        raise RuntimeError("The pressure comparison requires the shared cudaMallocAsync path")
    if not options.cpu_smoke and options.mode == "offloaded":
        import dinkster_aimdo.control as aimdo

        if not aimdo.init("cuda") or not aimdo.init_device(0):
            raise RuntimeError("AIMDO initialization failed")
        headroom = (400 << 20) if options.real_slices else total - int(options.budget_gib * 1024 ** 3)
        args.reserve_vram = headroom / 1024 ** 3
        aimdo.set_simple_vram_headroom(headroom)
        if options.pressure_case:
            if not callable(getattr(aimdo, "trim_pool", None)) or not hasattr(aimdo.lib, "aimdo_pool_trim"):
                raise RuntimeError("The integrated diagnostic requires the qualified pool-trim allocator")
            aimdo.set_log_vverbose()
    from dinkster_inference import memory_management, memory_reservations, model_management as mm
    from dinkster_inference import model_patcher, model_prefetch as prefetch, ops
    from dinkster_inference.expert_tiles import ExpertTiles, ExpertTileSource
    from compare_block_streaming import digest, trace_summary

    if not options.cpu_smoke and options.mode == "offloaded":
        memory_management.aimdo_enabled = True

    routed_module = None
    if options.aligned_model:
        # The model file is a pinned local checkout, not fetched or evaluated
        # from checkpoint metadata. Keep this diagnostic out of product loading.
        if digest(options.aligned_model) != "726cfb9f3e8cc06f593b6d1dc674c1560c4645041e78c2756290c5cf30acebf5":
            raise ValueError("Expected the qualified aligned-callable MAGI-2 model source")
        spec = importlib.util.spec_from_file_location("qualified_magi2", options.aligned_model)
        routed_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = routed_module
        spec.loader.exec_module(routed_module)

    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            operations = ops.mixed_precision_ops(compute_dtype=dtype, full_precision_mm=True)
            common = dict(tile_size=options.tile_size, operations=operations, device="cpu")
            self.gate_up = ExpertTiles(options.experts, options.width, 2 * options.hidden, **common)
            self.down = ExpertTiles(options.experts, options.hidden, options.width, **common)
            if routed_module is not None:
                dims = routed_module.Dimensions(heads=1, experts=256, routed=512, top_k=4)
                self.routed = routed_module.RoutedExperts(2, dims, device="cpu", operations=operations)
                bias = torch.full((256,), -10.0)
                bias[[0, 3, 11, 15]] = torch.tensor([7.0, 6.0, 8.0, 9.0])
                self.routed.load_state_dict({"router.weight": torch.zeros(256, 512), "router.expert_bias": bias})

        def get_dynamic_vram__units(self):
            return list(zip(self.gate_up.tiles, self.down.tiles)), [self.routed.router] if routed_module is not None else []

        def forward(self, x, cancel=False):
            if routed_module is not None:
                source = ExpertTileSource({2: (self.gate_up, self.down)})
                owner = self

                class CheckedSource:
                    @contextmanager
                    def acquire(self, layer, start, stop, **kwargs):
                        if (layer, start, stop) != (2, 0, 16):
                            raise AssertionError("Routing escaped the complete real aligned tile")
                        with source.acquire(layer, start, stop, **kwargs) as (gate, down):
                            def project(values, local_id):
                                consumed.append(local_id)
                                result = down(values, local_id)
                                if cancel and local_id == 11:
                                    records.record("cancel-tile-live", tile_index=0,
                                                   tiles=[tile_state(owner.gate_up.tiles[0]), tile_state(owner.down.tiles[0])])
                                    raise InterruptedError("cancellation inside live aligned projection lease")
                                return result
                            try:
                                yield gate, project
                            finally:
                                expired.extend((gate, down))
                with prefetch.graph_execution():
                    result = self.routed(x, CheckedSource())
                if not options.cpu_smoke and options.mode == "offloaded":
                    native_peaks.append(aimdo.get_total_vram_usage())
                return result
            units, _ = self.get_dynamic_vram__units()
            result = torch.empty((options.experts, options.tokens, options.width), device=device, dtype=dtype)
            with prefetch.graph_execution():
                queue = prefetch.make_prefetch_queue(units, device, {"prefetch_dynamic_vbars": True})
                for index, (gate, down) in enumerate(units):
                    def core():
                        with self.gate_up.tile_resident(x, index) as project:
                            with self.down.tile_resident(x, index) as reduce:
                                if cancel:
                                    records.record("cancel-tile-live", tile_index=index,
                                                   tiles=[tile_state(gate), tile_state(down)])
                                for local in range(gate.num_experts):
                                    g, u = project(x, local).float().chunk(2, dim=-1)
                                    g = g.clamp(max=7)
                                    hidden = (g * torch.sigmoid(1.702 * g) * (u.clamp(-7, 7) + 1)).to(dtype)
                                    result[index * options.tile_size + local] = reduce(hidden, local)
                        if not options.cpu_smoke and options.mode == "offloaded":
                            native_peaks.append(aimdo.get_total_vram_usage())
                        if cancel:
                            raise InterruptedError("synthetic cancellation after a consumed tile")
                    prefetch.prefetch_queue_pop(queue, device, gate, dtype=None, core=core)
                prefetch.prefetch_queue_pop(queue, device, None)
            return result

    torch.manual_seed(options.seed)
    model = Pair()
    reference_banks = []
    generator = torch.Generator(device="cpu").manual_seed(options.seed)
    # Construct one tile at a time. No BF16 or FP32 bank is ever materialized.
    for bank in (model.gate_up, model.down):
        references = []
        for index, tile in enumerate(bank.tiles):
            if options.real_slices:
                projection = "W_gate_up" if bank is model.gate_up else "W_down"
                ids = range(16) if options.aligned_model else ((0, 17)[index],)
                states = [real_weight(options, projection, expert) for expert in ids]
                if options.aligned_model:
                    references = [state["weight"][0].clone() for state in states]
                    tile.load_state_dict({"weight": torch.cat([state["weight"] for state in states])})
                else:
                    tile.load_state_dict(states[0])
                continue
            shape = (tile.num_experts, tile.out_features, tile.in_features)
            weight = torch.randint(-16, 17, shape, dtype=torch.int8, generator=generator)
            scale = torch.linspace(0.0002, 0.0007, tile.num_experts * tile.out_features).reshape(tile.num_experts, tile.out_features, 1)
            tile.load_state_dict({
                "weight": weight, "weight_scale": scale,
                "comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8),
            })
        reference_banks.append(references)
    packed_bytes = sum(memory_management.vram_aligned_size([tile.weight, tile.bias])
                       for bank in (model.gate_up, model.down) for tile in bank.tiles)
    if not options.real_slices and not options.cpu_smoke and options.mode == "offloaded" and packed_bytes <= options.budget_gib * 1024 ** 3:
        raise ValueError("The offload budget must force eviction of the packed bank")
    startup = None
    if options.pressure_case and not options.cpu_smoke and options.mode == "offloaded":
        startup_path = options.output_dir / f"{options.mode}-startup.jsonl"
        startup_path.write_text("")
        startup = PhaseRecords(startup_path, lambda: {})
        before = startup.record("before-pytorch-input-initialization",
                                cuda_context=cuda_context_evidence(ctypes.CDLL("libcuda.so.1")))
        check_cuda_context(before["cuda_context"], device, allow_absent=True)
    # The ordinary input tensor establishes PyTorch's selected primary context.
    # No diagnostic context is created, pushed or selected beside it.
    x = torch.linspace(-0.5, 0.7, options.tokens * options.width, device=device, dtype=dtype).reshape(options.tokens, options.width)
    if startup is not None:
        after = startup.record("after-pytorch-input-initialization",
                               cuda_context=cuda_context_evidence(ctypes.CDLL("libcuda.so.1")))
        check_cuda_context(after["cuda_context"], device)
        startup.record("initialized-allocator", allocator=allocator_evidence(aimdo, device))
    expected = aligned_reference(x, reference_banks) if options.aligned_model else None
    del reference_banks
    consumed, expired, reference_errors = [], [], []
    native_peaks = []
    patcher = None
    tile_names = {id(tile): f"{name}.tiles.{index}"
                  for name, bank in (("gate_up", model.gate_up), ("down", model.down))
                  for index, tile in enumerate(bank.tiles)}

    def tile_state(tile):
        allocation = getattr(tile, "_v", None)
        staged = mm.PREFETCHED_CASTS.get(tile)
        return {"name": tile_names[id(tile)],
                "vbar_offset": allocation[1] - allocation[0].base_addr if allocation is not None else None,
                "vbar_span_bytes": allocation[2] if allocation is not None else None,
                "has_vbar_signature": getattr(tile, "_v_signature", None) is not None,
                "staged_resident": staged.get("resident") if staged is not None else None,
                "staged_scratch": staged.get("scratch") is not None if staged is not None else None}

    def snapshot():
        vbar = getattr(model, "dynamic_vbars", {}).get(device)
        residency = list(vbar.get_residency()) if vbar is not None else None
        holds = list(mm.SCRATCH_HOLDS.values())
        return {
            "driver_free_bytes": torch.cuda.mem_get_info(device)[0] if not options.cpu_smoke else None,
            "torch_allocated_bytes": torch.cuda.memory_allocated(device) if not options.cpu_smoke else None,
            "torch_reserved_bytes": torch.cuda.memory_reserved(device) if not options.cpu_smoke else None,
            "native_usage_bytes": aimdo.get_total_vram_usage() if not options.cpu_smoke and options.mode == "offloaded" else None,
            "allocator_evidence": allocator_evidence(aimdo, device) if options.pressure_case and not options.cpu_smoke and options.mode == "offloaded" else None,
            "managed_cuda_context": memory_reservations.managed_cuda_device(device) if not options.cpu_smoke else False,
            "job_working_bytes": memory_reservations.current().working.get(device, 0) if memory_reservations.current() else 0,
            "loaded_bytes": patcher.loaded_size() if patcher is not None else None,
            "vbar_loaded_bytes": vbar.loaded_size() if vbar is not None else None,
            "vbar_watermark_pages": vbar.get_watermark() if vbar is not None else None,
            "vbar_residency": residency,
            "vbar_resident_pages": sum(bool(flag & 1) for flag in residency) if residency is not None else None,
            "vbar_pinned_pages": sum(bool(flag & 2) for flag in residency) if residency is not None else None,
            "torch_cast_scratch_bytes": sum(t.numel() * t.element_size() for t in mm.STREAM_CAST_BUFFERS.values()),
            "aimdo_cast_scratch_bytes": sum(buffer.size() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values()),
            "scratch_holds": [{"stream_id": id(hold.stream), "owner_id": id(hold.owner),
                               "readers": [tile_names.get(id(reader), f"id:{id(reader)}") for reader in hold.readers.values()],
                               "submitted": hold.submitted, "retiring": hold.retiring,
                               "error": str(hold.error) if hold.error is not None else None} for hold in holds],
            "prefetch_queues": len(prefetch.PREFETCH_QUEUES),
            "prefetched_casts": len(mm.PREFETCHED_CASTS),
            "pending_vbar_casts": len(mm.PENDING_VBAR_CASTS),
        }

    phase_path = options.output_dir / f"{options.mode}-phases.jsonl"
    phase_path.write_text("")
    records = PhaseRecords(phase_path, snapshot)
    phases = records.phases
    fixture_hashes = {str(path.relative_to(options.real_slices)): digest(path)
                      for path in options.real_slices.rglob("*") if path.is_file()} if options.real_slices else {}

    def measure(name, call):
        native_peaks.clear()
        records.record(name + "-before")
        trace = options.output_dir / f"{options.mode}-{name}.json"
        profiling = nullcontext()
        if not options.cpu_smoke:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            profiling = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
        started = time.perf_counter()
        with profiling as profile:
            result = call()
            if not options.cpu_smoke:
                torch.cuda.synchronize()
        data = {"name": name, "seconds": time.perf_counter() - started}
        if sys.platform != "win32":
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            data["host_peak_rss"] = rss if sys.platform == "darwin" else rss * 1024
        data["pinned_host_bytes"] = mm.TOTAL_PINNED_MEMORY
        data["torch_cast_scratch_bytes"] = sum(t.numel() * t.element_size() for t in mm.STREAM_CAST_BUFFERS.values())
        if not options.cpu_smoke:
            profile.export_chrome_trace(str(trace))
            data.update(torch_peak_allocated=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved=torch.cuda.max_memory_reserved(),
                        aimdo_sampled_peak=max(native_peaks, default=None), transfer=trace_summary(trace))
        records.record(**data)
        return result

    def pressure_cycle():
        before = records.record("pressure-before", case=options.pressure_case)
        if options.pressure_case != "bounded" or options.mode != "offloaded":
            records.record("pressure-control", requested_bytes=0)
            return
        requested, target = ((8 << 20, 0) if options.cpu_smoke else
                             pressure_size(before["driver_free_bytes"], before["vbar_loaded_bytes"]))
        records.record("pressure-plan", requested_bytes=requested, target_eviction_bytes=target,
                       cpu_scope="bounded CPU allocation, not GPU pressure" if options.cpu_smoke else None)
        chunks = (max(0, requested - (2 << 20)), min(requested, 2 << 20))
        records.record("pressure-chunks", chunk_bytes=chunks, total_ceiling_bytes=24209522688)
        pressure = []
        try:
            # The ordinary shared entry points admit demand without selecting
            # a tile or calling its unload method. The native allocation hook
            # decides whether and which pages give way.
            for index, size in enumerate(chunks):
                if not size:
                    continue
                if index and not options.cpu_smoke:
                    # Cross the native 2000 ms polling interval with the first
                    # allocation held. This does not change the allocator clock.
                    time.sleep(2.05)
                records.record(f"pressure-chunk-{index}-before", requested_bytes=size)
                memory_reservations.ensure_room(device, size)
                records.record(f"pressure-chunk-{index}-reserved", requested_bytes=size)
                mm.free_memory(size, device, for_dynamic=True)
                records.record(f"pressure-chunk-{index}-admitted", requested_bytes=size)
                pressure.append(torch.empty(size, device=device, dtype=torch.uint8))
                pressure[-1][0] = 17
                pressure[-1][-1] = 29
                if not options.cpu_smoke:
                    torch.cuda.synchronize()
                records.record(f"pressure-chunk-{index}-held", requested_bytes=size)
            records.record("pressure-held", requested_bytes=requested)
        except memory_reservations.AdmissionRefused as error:
            records.record("pressure-refused", outcome="admission_refused", error_type=type(error).__name__, error=str(error),
                           reason=error.reason, requested_bytes=error.requested, available_bytes=error.available,
                           temporary=error.temporary)
        except torch.OutOfMemoryError as error:
            records.record("pressure-refused", outcome="allocation_oom", error_type=type(error).__name__, error=str(error))
        finally:
            pressure.clear()
            if not options.cpu_smoke:
                torch.cuda.synchronize()
            records.record("pressure-released")
        # Admission for the following forward may reclaim free async-pool
        # cache. It does not reload/prioritize this model or set a watermark.
        working = memory_reservations.current().working.get(device, 0)
        mm.free_memory(working + (128 << 20), device, for_dynamic=True)
        records.record("post-pressure-admitted")

    if options.pressure_case and not options.cpu_smoke:
        # Finish setup/reference submissions before attesting exclusive control.
        torch.cuda.synchronize()
    managed = memory_reservations.managed_cuda_context([device]) if options.pressure_case and not options.cpu_smoke else nullcontext()
    with torch.no_grad(), managed, memory_reservations.job():
        if options.pressure_case and getattr(mm, "_GRAPH_POOL_RECLAIM_ENABLED", False):
            raise RuntimeError("Graph pool reclaim must remain disabled")
        try:
            if not options.cpu_smoke and options.mode == "offloaded":
                patcher = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
                measure("load", lambda: mm.load_models_gpu([patcher], memory_required=256 << 20))
            else:
                measure("load", lambda: model.to(device))
            outputs = []
            for index in range(options.repeats):
                if index == 1 and options.pressure_case:
                    measure("pressure-cycle", pressure_cycle)
                elif index > 0 and patcher is not None and options.real_slices and not options.pressure_case:
                    torch.cuda.synchronize()
                    records.evict(f"evict-{index}", patcher, torch.device("cpu"))
                result = measure(f"sweep-{index}", lambda: model(x))
                if not torch.isfinite(result).all():
                    raise RuntimeError("Nonfinite expert output")
                if expected is not None:
                    reference_errors.append(float((result.float() - expected.float()).abs().max()))
                    torch.testing.assert_close(result, expected, rtol=0.002, atol=0.002)
                outputs.append(result.float().cpu().numpy())
                np.savez(options.output_dir / f"{options.mode}-outputs.npz", *outputs)
                records.record("outputs-saved", completed_outputs=len(outputs))
                del result

            records.record("cancel-before")
            try:
                model(x, cancel=True)
            except InterruptedError:
                records.record("cancel-caught")
            if not options.cpu_smoke:
                torch.cuda.synchronize()
            records.record("cancel-after")
            if options.aligned_model:
                for call in expired:
                    try:
                        call(x, 0)
                    except RuntimeError as error:
                        if "outside its context" not in str(error):
                            raise
                    else:
                        raise AssertionError("Aligned lease callable survived exit")
                expired.clear()
            if prefetch.PREFETCH_QUEUES or mm.PREFETCHED_CASTS or mm.PENDING_VBAR_CASTS or mm.SCRATCH_HOLDS:
                raise RuntimeError("Cancellation left owned casts, queues or scratch")
            result = measure("cancel-reuse", lambda: model(x))
            if not torch.isfinite(result).all():
                raise RuntimeError("Nonfinite expert output after cancellation")
            if expected is not None:
                reference_errors.append(float((result.float() - expected.float()).abs().max()))
                torch.testing.assert_close(result, expected, rtol=0.002, atol=0.002)
            outputs.append(result.float().cpu().numpy())
            np.savez(options.output_dir / f"{options.mode}-outputs.npz", *outputs)
            records.record("outputs-saved", completed_outputs=len(outputs))
            del result
            records.record("execution-passed")
        except BaseException as error:
            records.record("execution-failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            records.record("cleanup-before")
            prefetch.cleanup_prefetch_queues()
            if patcher is not None:
                mm.unload_all_models()
            mm.reset_cast_buffers()
            records.record("cleanup-after")
    sweeps = {phase["name"]: phase for phase in phases if "transfer" in phase and phase["name"].startswith("sweep-")}
    transport = len(sweeps) == options.repeats and all(phase["transfer"]["h2d_bytes"] for phase in sweeps.values())
    reloaded = any(phase.get("outcome") == "verified_eviction"
                   and sweeps.get(phase["name"].replace("evict-", "sweep-").removesuffix("-result"), {}).get("transfer", {}).get("h2d_bytes", 0)
                   for phase in phases)
    by_name = {phase["name"]: phase for phase in phases}
    before = by_name.get("pressure-before", {}).get("vbar_loaded_bytes")
    held = by_name.get("pressure-held", {}).get("vbar_loaded_bytes")
    pressure_outcome = (by_name["pressure-refused"]["outcome"] if "pressure-refused" in by_name else "not_applied" if held is None else
                        "partial_eviction" if 0 < held < before else "full_eviction" if before > held == 0 else "no_eviction")
    automatic_reload = (before is not None and held is not None and held < before
                        and bool(sweeps.get("sweep-1", {}).get("transfer", {}).get("h2d_bytes")))
    summary = {"scope": "real complete layer-2 BF16 tile [0,16), synthetic single-head routing" if options.aligned_model else "real layer-2 experts 0 and 17" if options.real_slices else "reduced CPU harness smoke" if options.cpu_smoke else "synthetic INT8 expert full sweep",
               "model_source_sha256": digest(options.aligned_model) if options.aligned_model else None,
               "pressure_case": options.pressure_case,
               "pressure_outcome": pressure_outcome,
               "allocator_backend": torch.cuda.get_allocator_backend() if not options.cpu_smoke else None,
               "consumed_tile_local_ids": sorted(set(consumed)), "independent_reference_max_errors": reference_errors,
               "format": options.format if options.real_slices else "int8",
               "math": f"selected-expert decode then {dtype} linear; no native FP4",
               "fixture_sha256": fixture_hashes,
               "timing_scope": "profiled wall time including transfers and synchronization; not throughput",
               "host_memory_scope": "process RSS high-water mark including setup/profiler; pinned bytes reported separately",
               "mode": options.mode, "torch": torch.__version__, "device": str(device),
               "device_name": "cpu" if options.cpu_smoke else torch.cuda.get_device_name(),
               "power_limits": power, "packed_bytes": packed_bytes, "budget_gib": options.budget_gib,
               "geometry": {key: getattr(options, key) for key in ("experts", "tile_size", "width", "hidden", "tokens", "seed")},
               "qualification": {"repeated_h2d_transport": bool(transport),
                                 "verified_resident_eviction_and_reload": bool(reloaded),
                                 "automatic_eviction_and_reload": bool(automatic_reload),
                                 "cancellation_cleanup_and_reuse": True},
               "phases": phases}
    (options.output_dir / f"{options.mode}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experts", type=int, default=4096)
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2374)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--budget-gib", type=float, default=2)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--real-slices", type=Path, help="Existing local released layer-2 fixtures; reads occur only during setup")
    parser.add_argument("--format", choices=("bf16", "int8-row", "nvfp4"), default="bf16")
    parser.add_argument("--aligned-model", type=Path, help="Pinned local aligned-callable MAGI-2 model.py; qualifies a complete real BF16 tile")
    parser.add_argument("--automatic-pressure", action="store_true", help="Compare no-pressure control with ordinary allocation pressure, without explicit unload")
    parser.add_argument("--pressure-case", choices=("control", "bounded"), help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("resident", "offloaded"), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.real_slices:
        options.real_slices = options.real_slices.resolve()
        options.experts, options.tile_size, options.width, options.hidden = 2, 1, 512, 2048
    if options.aligned_model:
        if not options.real_slices or options.format != "bf16":
            parser.error("Aligned routing requires the complete real BF16 fixture")
        options.aligned_model = options.aligned_model.resolve()
        options.experts, options.tile_size = 16, 16
        receipt = json.loads((options.real_slices / "aligned-tile-receipt.json").read_text())
        if receipt["revision"] != "43a3c128df8df62625dde2742306ce401c3cef34" or len(receipt["files"]) != 32:
            parser.error("Expected all 32 real projection slices from the pinned release")
        for name, expected_hash in receipt["files"].items():
            if hashlib.sha256((options.real_slices / name).read_bytes()).hexdigest() != expected_hash:
                parser.error("Complete aligned fixture digest mismatch")
    if min(options.experts, options.tile_size, options.width, options.hidden, options.tokens, options.repeats) <= 0 or not 0 < options.budget_gib < 23:
        parser.error("Geometry/repeats must be positive; budget must be between 0 and 23 GiB")
    if options.repeats < 2:
        parser.error("At least two sweeps are required to compare cancellation and reload")
    if options.cpu_smoke and not options.real_slices and max(options.experts, options.width, options.hidden) > 128:
        parser.error("Pass reduced geometry (each dimension <= 128) for CPU smoke")
    options.output_dir = options.output_dir.resolve()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    if (options.automatic_pressure or options.pressure_case) and not options.aligned_model:
        parser.error("Automatic pressure qualification requires the complete aligned BF16 tile")
    if options.automatic_pressure:
        if options.pressure_case or options.mode:
            parser.error("Automatic pressure is a top-level comparison")
        arguments = sys.argv[1:]
        arguments = [arg for arg in arguments if arg != "--automatic-pressure"]
        output_index = arguments.index("--output-dir") + 1
        results = {}
        for case in ("control", "bounded"):
            arguments[output_index] = str(options.output_dir / case)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *arguments,
                            "--pressure-case", case], check=True, timeout=3600)
            results[case] = json.loads((options.output_dir / case / "comparison.json").read_text())
        import numpy as np

        with np.load(options.output_dir / "control" / "offloaded-outputs.npz") as control, np.load(
                options.output_dir / "bounded" / "offloaded-outputs.npz") as bounded:
            exact = control.files == bounded.files and all(np.array_equal(control[k], bounded[k]) for k in control.files)
        (options.output_dir / "pressure-comparison.json").write_text(json.dumps(
            {"control_vs_pressure_exact": bool(exact), "results": results}, indent=2) + "\n")
        if not exact:
            raise RuntimeError("Pressure changed the routed outputs")
        return
    if options.mode:
        worker(options)
        return
    import numpy as np

    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if dirty and not options.cpu_smoke:
        raise RuntimeError("GPU evidence requires an exact clean feature checkout")
    for mode in ("resident", "offloaded"):
        with (options.output_dir / f"{mode}-console.log").open("w") as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--mode", mode],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
    with np.load(options.output_dir / "resident-outputs.npz") as left, np.load(options.output_dir / "offloaded-outputs.npz") as right:
        complete = left.files == right.files and len(left.files) == options.repeats + 1
        errors = []
        exact = complete
        for key in sorted(set(left.files) & set(right.files)):
            exact = exact and np.array_equal(left[key], right[key])
            errors.append(float(np.max(np.abs(left[key] - right[key]))))
    summary = {"source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "dirty": dirty, "cpu_smoke": options.cpu_smoke, "max_errors": errors,
               "output_comparison": {"complete": complete, "exact": bool(exact)},
               "results": {mode: json.loads((options.output_dir / f"{mode}-summary.json").read_text()) for mode in ("resident", "offloaded")}}
    (options.output_dir / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not exact:
        raise RuntimeError("Paired outputs differ; comparison evidence was saved")
    if not options.cpu_smoke and not options.pressure_case:
        qualification = summary["results"]["offloaded"]["qualification"]
        if not qualification["repeated_h2d_transport"] or (options.real_slices and not qualification["verified_resident_eviction_and_reload"]):
            raise RuntimeError("Transport or resident eviction/reload proof incomplete; comparison evidence was saved")


if __name__ == "__main__":
    main()
