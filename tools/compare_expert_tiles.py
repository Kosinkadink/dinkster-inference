"""Compare resident and dynamically offloaded INT8 expert pairs in fresh processes.

Default geometry matches one released MAGI-2 routed bank pair, not its weights
or routing distribution. This is a synthetic full-sweep transport experiment,
not model parity or a quality test. No downloads or external code are used.
Run CUDA only inside an assigned exclusive single-card claim. --cpu-smoke
checks the harness with reduced geometry and makes no CUDA/offload claim.
"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(options):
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
    dtype = torch.float32 if options.cpu_smoke else torch.bfloat16
    device = torch.device("cpu" if options.cpu_smoke else "cuda:0")
    if not options.cpu_smoke and options.mode == "offloaded":
        import dinkster_aimdo.control as aimdo

        if not aimdo.init("cuda") or not aimdo.init_device(0):
            raise RuntimeError("AIMDO initialization failed")
        headroom = total - int(options.budget_gib * 1024 ** 3)
        args.reserve_vram = headroom / 1024 ** 3
        aimdo.set_simple_vram_headroom(headroom)
    from dinkster_inference import memory_management, memory_reservations, model_management as mm
    from dinkster_inference import model_patcher, model_prefetch as prefetch, ops
    from dinkster_inference.expert_tiles import ExpertTiles
    from compare_block_streaming import trace_summary

    if not options.cpu_smoke and options.mode == "offloaded":
        memory_management.aimdo_enabled = True

    class Pair(torch.nn.Module):
        def __init__(self):
            super().__init__()
            operations = ops.mixed_precision_ops(compute_dtype=dtype, full_precision_mm=True)
            common = dict(tile_size=options.tile_size, operations=operations, device="cpu")
            self.gate_up = ExpertTiles(options.experts, options.width, 2 * options.hidden, **common)
            self.down = ExpertTiles(options.experts, options.hidden, options.width, **common)

        def get_dynamic_vram__units(self):
            return list(zip(self.gate_up.tiles, self.down.tiles)), []

        def forward(self, x, cancel=False):
            units, _ = self.get_dynamic_vram__units()
            result = torch.empty((options.experts, options.tokens, options.width), device=device, dtype=dtype)
            with prefetch.graph_execution():
                queue = prefetch.make_prefetch_queue(units, device, {"prefetch_dynamic_vbars": True})
                for index, (gate, down) in enumerate(units):
                    def core():
                        with self.gate_up.tile_resident(x, index) as project:
                            with self.down.tile_resident(x, index) as reduce:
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
    generator = torch.Generator(device="cpu").manual_seed(options.seed)
    # Construct one tile at a time. No BF16 or FP32 bank is ever materialized.
    for bank in (model.gate_up, model.down):
        for tile in bank.tiles:
            shape = (tile.num_experts, tile.out_features, tile.in_features)
            weight = torch.randint(-16, 17, shape, dtype=torch.int8, generator=generator)
            scale = torch.linspace(0.0002, 0.0007, tile.num_experts * tile.out_features).reshape(tile.num_experts, tile.out_features, 1)
            tile.load_state_dict({
                "weight": weight, "weight_scale": scale,
                "comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8),
            })
    packed_bytes = sum(memory_management.vram_aligned_size([tile.weight, tile.bias])
                       for bank in (model.gate_up, model.down) for tile in bank.tiles)
    if not options.cpu_smoke and options.mode == "offloaded" and packed_bytes <= options.budget_gib * 1024 ** 3:
        raise ValueError("The offload budget must force eviction of the packed bank")
    x = torch.linspace(-0.5, 0.7, options.tokens * options.width, device=device, dtype=dtype).reshape(options.tokens, options.width)
    native_peaks = []
    phases = []
    patcher = None

    def measure(name, call):
        native_peaks.clear()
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
        if not options.cpu_smoke:
            profile.export_chrome_trace(str(trace))
            data.update(torch_peak_allocated=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved=torch.cuda.max_memory_reserved(),
                        aimdo_sampled_peak=max(native_peaks, default=None), transfer=trace_summary(trace))
        phases.append(data)
        return result

    with torch.no_grad(), memory_reservations.job():
        try:
            if not options.cpu_smoke and options.mode == "offloaded":
                patcher = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
                measure("load", lambda: mm.load_models_gpu([patcher], memory_required=256 << 20))
            else:
                measure("load", lambda: model.to(device))
            outputs = []
            for index in range(options.repeats):
                if index == 1:
                    try:
                        model(x, cancel=True)
                    except InterruptedError:
                        pass
                    if prefetch.PREFETCH_QUEUES or mm.PREFETCHED_CASTS or mm.PENDING_VBAR_CASTS or mm.SCRATCH_HOLDS:
                        raise RuntimeError("Cancellation left owned casts, queues or scratch")
                result = measure(f"sweep-{index}", lambda: model(x))
                if not torch.isfinite(result).all():
                    raise RuntimeError("Nonfinite expert output")
                outputs.append(result.float().cpu().numpy())
                del result
            if not options.cpu_smoke and options.mode == "offloaded":
                if not all(phase["transfer"]["h2d_bytes"] for phase in phases[1:]):
                    raise RuntimeError("The traces did not prove repeated eviction/reload transfers")
        finally:
            prefetch.cleanup_prefetch_queues()
            if patcher is not None:
                mm.unload_all_models()
            mm.reset_cast_buffers()
    np.savez(options.output_dir / f"{options.mode}-outputs.npz", *outputs)
    summary = {"scope": "reduced CPU harness smoke" if options.cpu_smoke else "synthetic INT8 expert full sweep",
               "mode": options.mode, "torch": torch.__version__, "device": str(device),
               "device_name": "cpu" if options.cpu_smoke else torch.cuda.get_device_name(),
               "power_limits": power, "packed_bytes": packed_bytes, "budget_gib": options.budget_gib,
               "geometry": {key: getattr(options, key) for key in ("experts", "tile_size", "width", "hidden", "tokens", "seed")},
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
    parser.add_argument("--mode", choices=("resident", "offloaded"), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if min(options.experts, options.tile_size, options.width, options.hidden, options.tokens, options.repeats) <= 0 or not 0 < options.budget_gib < 23:
        parser.error("Geometry/repeats must be positive; budget must be between 0 and 23 GiB")
    if options.repeats < 2:
        parser.error("At least two sweeps are required to compare cancellation and reload")
    if options.cpu_smoke and max(options.experts, options.width, options.hidden) > 128:
        parser.error("Pass reduced geometry (each dimension <= 128) for CPU smoke")
    options.output_dir = options.output_dir.resolve()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    if options.mode:
        worker(options)
        return
    import numpy as np

    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if dirty and not options.cpu_smoke:
        raise RuntimeError("GPU evidence requires an exact clean feature checkout")
    for mode in ("resident", "offloaded"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--mode", mode], check=True, timeout=3600)
    with np.load(options.output_dir / "resident-outputs.npz") as left, np.load(options.output_dir / "offloaded-outputs.npz") as right:
        if left.files != right.files:
            raise RuntimeError("Paired sweep outputs differ in structure")
        errors = []
        for key in left.files:
            np.testing.assert_array_equal(left[key], right[key])
            errors.append(float(np.max(np.abs(left[key] - right[key]))))
    summary = {"source": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "dirty": dirty, "cpu_smoke": options.cpu_smoke, "max_errors": errors,
               "results": {mode: json.loads((options.output_dir / f"{mode}-summary.json").read_text()) for mode in ("resident", "offloaded")}}
    (options.output_dir / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
