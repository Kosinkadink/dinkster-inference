"""Matched resident llama.cpp Qwen control with tensor placement receipts."""

import argparse
import ctypes as c
import json
import os
import resource
import statistics
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--room-gib", type=float)
    parser.add_argument("--legacy-layers", type=int)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--runs", type=int, default=6)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("at least two runs required")
    ids = json.loads((args.controls / "torch-8B-BF16-quiet.json").read_text())["prompt"]
    assert len(ids) == 512 and 151643 not in ids
    lib = c.CDLL(str(args.library.resolve()))
    lib.load.argtypes = [c.c_char_p, c.c_int, c.c_int]
    lib.load.restype = lib.run.restype = None
    if args.legacy_layers is None:
        lib.close_model.restype = None
    lib.run.argtypes = [c.POINTER(c.c_int), c.POINTER(c.c_int), c.c_int]
    lib.last_prefill_ms.restype = c.c_double
    data = {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "prompt": ids,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "kv_dtype": "BF16" if args.legacy_layers is None else "F16",
        "capacity": 1024,
        "allocator_cap_enforced": False,
        "embedding_override": "CUDA0" if args.legacy_layers is None else None,
        "split_proportions": [32, 33] if args.split else None,
    }
    reservations = []
    if args.room_gib is not None:
        if args.room_gib <= 0:
            parser.error("--room-gib must be positive")
        runtime = c.CDLL("/usr/local/cuda/lib64/libcudart.so")
        runtime.cudaMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
        runtime.cudaFree.argtypes = [c.c_void_p]
        data["physical_free_room_bytes"] = int(args.room_gib * 1024**3)
        data["reservation_bytes"] = []
        data["free_after_reservation_bytes"] = []
        assert os.environ.get("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0") in ("", "0")
        for device in range(2 if args.split else 1):
            assert runtime.cudaSetDevice(device) == 0
            assert runtime.cudaFree(None) == 0
            free, total = c.c_size_t(), c.c_size_t()
            assert runtime.cudaMemGetInfo(c.byref(free), c.byref(total)) == 0
            size = free.value - data["physical_free_room_bytes"]
            assert size > 0
            pointer = c.c_void_p()
            assert runtime.cudaMalloc(c.byref(pointer), size) == 0
            reservations.append((device, pointer))
            data["reservation_bytes"].append(size)
            assert runtime.cudaMemGetInfo(c.byref(free), c.byref(total)) == 0
            data["free_after_reservation_bytes"].append(free.value)
            assert free.value <= data["physical_free_room_bytes"]
        assert runtime.cudaSetDevice(0) == 0
    started = time.perf_counter()
    lib.load(str(args.model.resolve()).encode(), int(args.split) if args.legacy_layers is None else args.legacy_layers, 32)
    data["load_ms"] = (time.perf_counter() - started) * 1000
    try:
        if args.profile_only:
            runtime = c.CDLL("/usr/local/cuda/lib64/libcudart.so")
            output = (c.c_int * 128)()
            assert runtime.cudaProfilerStart() == 0
            lib.run((c.c_int * 512)(*ids), output, 128)
            assert runtime.cudaProfilerStop() == 0
            data.update(performance_measured=False, tokens=list(output))
            args.output.write_text(json.dumps(data, indent=2) + "\n")
            return
        for n in (1, 128):
            rows = []
            for _ in range(args.runs):
                output = (c.c_int * n)()
                started = time.perf_counter()
                lib.run((c.c_int * 512)(*ids), output, n)
                wall = (time.perf_counter() - started) * 1000
                first = lib.last_prefill_ms()
                row = {"wall_ms": wall, "first_token_ms": first, "decode_ms": wall - first, "tokens": list(output)}
                rows.append(row)
                print(json.dumps(row), flush=True)  # noqa: T201
            assert all(row["tokens"] == rows[0]["tokens"] for row in rows)
            data[str(n)] = {
                "runs": rows,
                "warm_median_ms": statistics.median(row["wall_ms"] for row in rows[1:]),
                "warm_first_ms": statistics.median(row["first_token_ms"] for row in rows[1:]),
                "warm_decode_ms": statistics.median(row["decode_ms"] for row in rows[1:]),
            }
            args.output.write_text(json.dumps(data, indent=2) + "\n")
        data["host_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.output.write_text(json.dumps(data, indent=2) + "\n")
    finally:
        if args.legacy_layers is None:
            lib.close_model()
        for device, pointer in reservations:
            assert runtime.cudaSetDevice(device) == 0
            assert runtime.cudaFree(pointer) == 0


if __name__ == "__main__":
    main()
