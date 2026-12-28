"""Placement-configurable version of the supplied real-model Rust/llama control."""

import argparse
import ctypes as c
import json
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
        def generate(n):
            out = (c.c_int * n)()
            lib.run((c.c_int * 512)(*ids), out, n)
            return list(out), {}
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
    for n in (1, 128):
        rows = []
        for _ in range(args.runs):
            started = time.perf_counter()
            tokens, metrics = generate(n)
            elapsed = (time.perf_counter() - started) * 1000
            rows.append({"wall_ms": elapsed, "tokens": tokens, "exact_resident_control": tokens == control[str(n)]["tokens"][-1], "metrics": metrics})
            print(json.dumps({"n": n, "wall_ms": elapsed, "exact_resident_control": rows[-1]["exact_resident_control"], "metrics": metrics}), flush=True)  # noqa: T201
        data[str(n)] = {"runs": rows, "warm_median_ms": statistics.median(row["wall_ms"] for row in rows[1:])}
    if args.engine == "managed":
        data["device_bytes"] = model.mapped_bytes_by_rank()
        data["peak_vmm_bytes"] = backend.peak_vmm_bytes
        model.close()
        cm.__exit__(None, None, None)
        backend.close()
    args.output.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
