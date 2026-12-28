"""Placement-configurable version of the supplied real-model Rust/llama control."""

import argparse
import ctypes as c
import json
import resource
import statistics
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["llama", "managed"])
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--budget-gib", type=float, default=12)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--split-metrics", action="store_true")
    parser.add_argument("--profile-last", action="store_true")
    args = parser.parse_args()
    reference = "llama-8B-BF16-quiet.json" if args.engine == "llama" else "managed-8B-BF16.json"
    control = json.loads((args.controls / reference).read_text())
    ids = control["prompt"]
    path = str(args.controls / "models/Qwen3-8B-BF16.gguf")
    started = time.perf_counter()
    data = {"arguments": vars(args) | {"controls": str(args.controls), "output": str(args.output), "library": str(args.library)}, "prompt": ids}
    if args.engine == "llama":
        lib = c.CDLL(str(args.library))
        lib.load.restype = lib.run.restype = None
        lib.load(path.encode(), args.layers, args.threads)
        if args.split_metrics:
            lib.last_prefill_ms.restype = c.c_double
        def generate(n):
            out = (c.c_int * n)()
            lib.run((c.c_int * 512)(*ids), out, n)
            return list(out), {"first_token_ms": lib.last_prefill_ms()} if args.split_metrics else {}
    else:
        import dinkster_runtime as rt
        backend = rt.DinksterBackend(budget_gib=args.budget_gib, device_ordinal=0)
        cm = rt.managed_grant([{"kind": "qwen3_llm.generation", "path": path}], ranks=1)
        grant = cm.__enter__()
        grant.assign(backend, int(args.budget_gib * 1024**3))
        try:
            model = rt.DinksterLlmEngine(backend, path, max_seq_len=1024, max_prefill_len=512, grant=grant)
            grant.loaded(model)
        except Exception as error:
            data.update(error=str(error), load_ms=(time.perf_counter() - started) * 1000)
            args.output.write_text(json.dumps(data, indent=2))
            raise
        data["dispatch"] = model.dispatch
        def generate(n):
            return model.generate(ids, max_new_tokens=n, do_sample=False, grant=grant)
    data["load_ms"] = (time.perf_counter() - started) * 1000
    data["host_max_rss_after_load_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for n in (1, 128):
        rows = []
        for _ in range(args.runs):
            started = time.perf_counter()
            tokens, metrics = generate(n)
            elapsed = (time.perf_counter() - started) * 1000
            rows.append({"wall_ms": elapsed, "tokens": tokens, "exact_resident_control": tokens == control[str(n)]["tokens"][-1], "metrics": metrics})
            if "first_token_ms" in metrics:
                metrics["decode_ms"] = elapsed - metrics["first_token_ms"]
            print(json.dumps({"n": n, "wall_ms": elapsed, "exact_resident_control": rows[-1]["exact_resident_control"], "metrics": metrics}), flush=True)  # noqa: T201
        data[str(n)] = {"runs": rows, "warm_median_ms": statistics.median(row["wall_ms"] for row in rows[1:])}
    data["host_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.profile_last:
        cudart = c.CDLL("libcudart.so")
        assert cudart.cudaProfilerStart() == 0
        profiled_tokens, _ = generate(128)
        assert cudart.cudaProfilerStop() == 0
        data["profiled_run_exact"] = profiled_tokens == control["128"]["tokens"][-1]
    if args.engine == "managed":
        data["device_bytes"] = model.mapped_bytes_by_rank()
        data["peak_vmm_bytes"] = backend.peak_vmm_bytes
        model.close()
        cm.__exit__(None, None, None)
        backend.close()
    args.output.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
