"""Bounded eager Qwen3-0.6B token-zero differential on exclusively claimed GPUs.

Two one-token public generate calls, then one isolated differing linear on each
GPU at BF16 and FP32. Local official weights only; no benchmark or retries.
"""

import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


BASE = "abfa90353db83b5224c0587716ca752cb0e03e3d"
WEIGHTS = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
UUIDS = [
    "GPU-d958ae5c-6055-5992-72cf-49a022f9615a",
    "GPU-c809aa00-974a-a2ab-8c91-8c53decff0c3",
]


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(tensor):
    import torch

    return hashlib.sha256(
        tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    ).hexdigest()


def snapshot(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, (tuple, list)):
        return [snapshot(item) for item in value]
    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"type": type(value).__name__}


def compare(left, right):
    import torch

    if torch.is_tensor(left) and torch.is_tensor(right):
        if left.shape != right.shape or left.dtype != right.dtype:
            return {"equal": False, "left": describe(left), "right": describe(right)}
        diff = (left.double() - right.double()).abs()
        return {
            "equal": torch.equal(left, right),
            "max_abs": diff.max().item() if diff.numel() else 0,
            "different": int(torch.count_nonzero(diff)),
            "elements": diff.numel(),
        }
    if isinstance(left, list) and isinstance(right, list):
        items = [compare(a, b) for a, b in zip(left, right)]
        return {
            "equal": len(left) == len(right) and all(x["equal"] for x in items),
            "items": items,
        }
    if isinstance(left, dict) and isinstance(right, dict):
        items = {
            key: compare(left[key], right[key]) for key in left.keys() & right.keys()
        }
        return {
            "equal": left.keys() == right.keys()
            and all(x["equal"] for x in items.values()),
            "items": items,
        }
    return {"equal": left == right}


def describe(value):
    import torch

    if torch.is_tensor(value):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": digest(value),
        }
    if isinstance(value, list):
        return [describe(item) for item in value]
    if isinstance(value, dict):
        return {key: describe(item) for key, item in value.items()}
    return value


def idle_check():
    apps = command(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name",
        "--format=csv,noheader",
    )
    for line in apps.splitlines():
        uuid, pid, _ = [part.strip() for part in line.split(",", 2)]
        if uuid in UUIDS and int(pid) != os.getpid():
            raise RuntimeError(f"competing compute process: {line}")
    return command(
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free", "--format=csv"
    )


def memory(devices):
    import torch

    return [
        {
            "device": str(d),
            "allocated": torch.cuda.memory_allocated(d),
            "reserved": torch.cuda.memory_reserved(d),
            "driver_free": torch.cuda.mem_get_info(d)[0],
        }
        for d in devices
    ]


def prefill(model, devices, counts, expected_token, report, tensors):
    import torch
    from dinkster_inference import memory_reservations as mr
    from dinkster_inference.qwen_placement import QwenRanges, place_qwen_ranges

    report["driver_before"] = idle_check()
    baseline = memory(devices)
    plan = QwenRanges(model, devices, 20, fixed_kv=True, replay=False, counts=counts)
    report["preload_plan"] = plan.describe()
    for row, available in zip(report["preload_plan"]["memory"], baseline):
        if (
            row["weight_bytes"] + row["working_bytes"] + 512 * 2**20
            >= available["driver_free"]
        ):
            raise RuntimeError("unsafe pre-load fit; no allocation attempted")
    del plan
    report["baseline"] = baseline
    traces, pending, boundaries = [], {}, []
    with (
        place_qwen_ranges(
            model, devices, 20, fixed_kv=True, replay=False, counts=counts
        ) as (placed, placement),
        contextlib.ExitStack() as hooks,
    ):
        report["resident_parameter_sha256"] = {
            name: digest(p) for name, p in model.named_parameters()
        }

        def before(name):
            def hook(module, args, kwargs):
                pending[name] = {
                    "name": name,
                    "type": type(module).__name__,
                    "device": str(next(module.parameters(), torch.empty(0)).device),
                    "args": snapshot(args),
                    "kwargs": snapshot(kwargs),
                }

            return hook

        def after(name):
            def hook(module, args, kwargs, output):
                row = pending.pop(name)
                row["output"] = snapshot(output)
                traces.append(row)

            return hook

        for name, module in model.named_modules():
            if name and not list(module.children()):
                handle = module.register_forward_pre_hook(
                    before(name), with_kwargs=True
                )
                hooks.callback(handle.remove)
                handle = module.register_forward_hook(after(name), with_kwargs=True)
                hooks.callback(handle.remove)
        original_move = placement._move

        def move(tensor, source, target, kind):
            if tensor is None or source == target:
                return original_move(tensor, source, target, kind)
            before_copy = snapshot(tensor)
            for d in {source, target}:
                with torch.cuda.device(d):
                    assert not torch.cuda.is_current_stream_capturing()
            moved = original_move(tensor, source, target, kind)
            after_copy = snapshot(moved)
            equality = compare(before_copy, after_copy)
            assert equality["equal"]
            boundaries.append(
                {
                    "source": str(source),
                    "target": str(target),
                    "kind": kind,
                    "before": before_copy,
                    "after": after_copy,
                    "comparison": equality,
                }
            )
            return moved

        placement._move = move
        original_logits = placed.logits

        def logits(hidden):
            tensors["head_input"] = snapshot(hidden)
            result = original_logits(hidden)
            tensors["logits"] = snapshot(result)
            return result

        placed.logits = logits
        # One output would normally request capacity five. Keep the original
        # qualification's capacity/strides while running only its prefill.
        placed.cache_capacity = lambda needed, state: 20
        embeds = placed.get_input_embeddings()(
            torch.tensor([[3, 11, 5, 23]], device=placement.embedding_device)
        )
        tensors["embeds_before_generate"] = snapshot(embeds)
        tokens = placed.generate(
            embeds=embeds,
            do_sample=False,
            seed=2374,
            max_length=1,
            stop_tokens=[],
            execution_dtype=model.dtype,
        )
        report["tokens"] = tokens
        report["placement"] = placement.describe()
        assert tokens == [expected_token], (tokens, expected_token)
        assert report["placement"]["replay"]["captures"] == 0
        values, ids = torch.topk(tensors["logits"].flatten().float(), 10)
        report["top_ids"], report["top_values"] = ids.tolist(), values.tolist()
        report["top_two_margin"] = float(values[0] - values[1])
        report["numeric_logits"] = tensors["logits"].flatten().float().tolist()
        report["logits"] = describe(tensors["logits"])
        report["module_trace"] = [describe(row) for row in traces]
        report["boundaries"] = [describe(row) for row in boundaries]
        del embeds
    tensors["module_trace"], tensors["boundaries"] = traces, boundaries
    assert all(p.device.type == "cpu" for p in model.parameters())
    gc.collect()
    for d in devices:
        torch.cuda.synchronize(d)
        torch.cuda.empty_cache()
    report["after_detach"] = memory(devices)
    report["reserved_after_scope"] = [mr.reserved(d) for d in devices]
    assert not any(report["reserved_after_scope"])


def isolate(model, left, right, devices, report, tensors):
    import torch

    assert [x["name"] for x in left] == [x["name"] for x in right]
    comparisons = [
        {
            "name": a["name"],
            "args": compare(a["args"], b["args"]),
            "kwargs": compare(a["kwargs"], b["kwargs"]),
            "output": compare(a["output"], b["output"]),
        }
        for a, b in zip(left, right)
    ]
    report["module_comparisons"] = comparisons
    index = next(i for i, row in enumerate(comparisons) if not row["output"]["equal"])
    row, a, b = comparisons[index], left[index], right[index]
    report["first_differing_module"] = row
    if not row["args"]["equal"] or not row["kwargs"]["equal"]:
        raise RuntimeError(
            "first observed module difference already has unequal input; requires narrower tracing"
        )
    module = dict(model.named_modules())[row["name"]]
    if not isinstance(module, torch.nn.Linear) or len(a["args"]) != 1 or a["kwargs"]:
        raise RuntimeError(
            "first difference is not a plain linear; no unsupported isolation attempted"
        )
    x, weight, bias = a["args"][0], module.weight.detach(), module.bias
    assert x.dtype == weight.dtype == torch.bfloat16
    report["isolated_input"], report["isolated_weight"] = describe(x), describe(weight)
    tensors["input"], tensors["weight"] = x, weight.cpu().clone()
    results = {}
    for dtype in (torch.bfloat16, torch.float32):
        outputs, copies = [], []
        for device in devices:
            xd, wd = (
                x.to(device=device, dtype=dtype),
                weight.to(device=device, dtype=dtype),
            )
            bd = None if bias is None else bias.to(device=device, dtype=dtype)
            copies.append(
                {
                    "input_equal": torch.equal(xd.cpu(), x.to(dtype)),
                    "weight_equal": torch.equal(wd.cpu(), weight.to(dtype)),
                }
            )
            with torch.cuda.device(device):
                outputs.append(snapshot(torch.nn.functional.linear(xd, wd, bd)))
            del xd, wd, bd
        assert all(c["input_equal"] and c["weight_equal"] for c in copies)
        tensors[str(dtype)] = outputs
        results[str(dtype)] = {"copy_checks": copies, "cross_gpu": compare(*outputs)}
        if dtype == torch.bfloat16:
            results[str(dtype)]["direct3090_vs_single"] = compare(
                outputs[1], a["output"]
            )
            results[str(dtype)]["direct5060_vs_split"] = compare(
                outputs[0], b["output"]
            )
            assert results[str(dtype)]["direct3090_vs_single"]["equal"]
            assert results[str(dtype)]["direct5060_vs_split"]["equal"]
    report["isolated_linear"] = results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch

    report = {
        "base": BASE,
        "head": command("git", "rev-parse", "HEAD"),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prompt": [3, 11, 5, 23],
        "settings": {
            "do_sample": False,
            "seed": 2374,
            "max_length": 1,
            "capacity": 20,
            "fixed_kv": True,
            "replay": False,
        },
        "cases": {},
    }
    tensors = {}
    devices = [torch.device("cuda", i) for i in range(2)]
    try:
        assert os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") == UUIDS
        assert command("git", "status", "--porcelain") == ""
        assert (
            command(
                "git",
                "diff",
                BASE,
                "HEAD",
                "--",
                "dinkster_inference",
                "tools/qwen_checkpoint_probe.py",
            )
            == ""
        )
        report["driver_before"] = idle_check()
        assert torch.cuda.device_count() == 2
        assert [
            "GPU-" + str(torch.cuda.get_device_properties(d).uuid) for d in devices
        ] == UUIDS
        report["torch"], report["cuda"] = torch.__version__, torch.version.cuda
        report["peer_access"] = [
            torch.cuda.can_device_access_peer(0, 1),
            torch.cuda.can_device_access_peer(1, 0),
        ]
        report["bf16_reduced_precision_reduction"] = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        report["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        report["checkpoint_sha256"] = hashlib.file_digest(
            (args.checkpoint / "model.safetensors").open("rb"), "sha256"
        ).hexdigest()
        assert report["checkpoint_sha256"] == WEIGHTS
        with torch.cuda.device(devices[1]):
            from tools.qwen_checkpoint_probe import (
                checkpoint_inventory,
                load_checkpoint,
            )

            inventory = checkpoint_inventory(args.checkpoint, 20)
            assert (
                inventory["dtype"] == "BF16" and inventory["weight_bytes"] == 1192099840
            )
            with torch.inference_mode():
                model = load_checkpoint(inventory)
                source = {name: digest(p) for name, p in model.named_parameters()}
                for name, owners, counts, expected in (
                    ("single3090", [devices[1]], [28], 13),
                    ("split11_17", devices, [11, 17], 5),
                ):
                    report["cases"][name], tensors[name] = {}, {}
                    prefill(
                        model,
                        owners,
                        counts,
                        expected,
                        report["cases"][name],
                        tensors[name],
                    )
                    assert report["cases"][name]["resident_parameter_sha256"] == source
                report["embeddings_equal"] = compare(
                    tensors["single3090"]["embeds_before_generate"],
                    tensors["split11_17"]["embeds_before_generate"],
                )
                assert report["embeddings_equal"]["equal"]
                report["logits_comparison"] = compare(
                    tensors["single3090"]["logits"], tensors["split11_17"]["logits"]
                )
                tensors["isolation"] = {}
                isolate(
                    model,
                    tensors["single3090"]["module_trace"],
                    tensors["split11_17"]["module_trace"],
                    devices,
                    report,
                    tensors["isolation"],
                )
                del model
        gc.collect()
        for d in devices:
            torch.cuda.synchronize(d)
            torch.cuda.empty_cache()
        report["final_memory"] = memory(devices)
        assert all(
            row["allocated"] == row["reserved"] == 0 for row in report["final_memory"]
        )
        report["status"] = "PASS"
    except BaseException as error:
        report["status"], report["error"] = "FAIL", repr(error)
        raise
    finally:
        tensor_path = args.output.with_suffix(".pt")
        torch.save(tensors, tensor_path)
        report["tensor_path"] = str(tensor_path)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        sys.stdout.write(
            json.dumps(
                {
                    "status": report.get("status"),
                    "output": str(args.output),
                    "error": report.get("error"),
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
