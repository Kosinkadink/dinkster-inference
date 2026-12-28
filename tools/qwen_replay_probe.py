"""Claimed-device Qwen replay checks through public generate, using local weights."""

import argparse
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import weakref
from unittest.mock import patch


def check_replay(
    model,
    prompt,
    devices,
    outputs=16,
    repeats=2,
    do_sample=False,
    diagnostics=False,
    **options,
):
    import torch
    from dinkster_inference.qwen_placement import place_qwen_ranges
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    devices = [torch.device(device) for device in devices]
    if not devices or any(device.type != "cuda" for device in devices):
        raise ValueError("this hardware probe requires explicitly claimed CUDA devices")
    if outputs < 6 or repeats < 2 or not prompt:
        raise ValueError("use at least six outputs, two requests and a nonempty prompt")
    capacity = len(prompt) + outputs
    report = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [
            {
                "device": str(device),
                "name": torch.cuda.get_device_name(device),
                "capability": torch.cuda.get_device_capability(device),
                "uuid": str(torch.cuda.get_device_properties(device).uuid),
                "total_memory": torch.cuda.get_device_properties(device).total_memory,
            }
            for device in devices
        ],
        "peer_access": [
            [
                source == target or torch.cuda.can_device_access_peer(source, target)
                for target in devices
            ]
            for source in devices
        ],
        "prompt": prompt,
        "outputs": outputs,
        "do_sample": do_sample,
        "runs": [],
    }

    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    baselines = {}
    baseline_diagnostics = {}
    for mode in (
        "eager",
        "replay",
        "transition",
        "capture_failure",
        "replay_failure",
        "callback_failure",
    ):
        sync()
        placement_started = time.perf_counter()
        with place_qwen_ranges(
            model, devices, capacity, fixed_kv=True, replay=mode != "eager", **options
        ) as (placed, placement):
            sync()
            placement_seconds = time.perf_counter() - placement_started
            native_captures = []
            graphs = []
            move = placement._move

            def checked_move(tensor, source, target, kind):
                for device in {source, target}:
                    with torch.cuda.device(device):
                        if torch.cuda.is_current_stream_capturing():
                            raise AssertionError("transfer entered a captured stream")
                return move(tensor, source, target, kind)

            placement._move = checked_move
            diagnostic = {}
            original_forward = placement.forward
            original_logits = placed.logits

            def digest(tensor):
                # One tensor at a time; never persist checkpoint/KV tensor copies.
                data = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
                return hashlib.sha256(data).hexdigest()

            def observed_forward(*args, **kwargs):
                result = original_forward(*args, **kwargs)
                from dinkster_inference.text_encoders.llama import FixedKV

                caches = result[2]
                if any(type(cache) is not FixedKV for cache in caches):
                    raise AssertionError("diagnostic requires actual plain fixed KV")
                positions = [cache.index for cache in caches]
                if len(set(positions)) != 1:
                    raise AssertionError("layer KV indices differ")
                expected_index = len(current) + len(diagnostic["positions"])
                if positions[0] != expected_index:
                    raise AssertionError("request consumed an incorrect KV prefix")
                for cache in caches:
                    if int(cache.seqlen.item()) != cache.index:
                        raise AssertionError("device KV length differs from host index")
                    expected_position = (
                        0 if not diagnostic["positions"] else expected_index - 1
                    )
                    if int(cache.position.item()) != expected_position:
                        raise AssertionError(
                            "device write position differs from consumed prefix"
                        )
                diagnostic["positions"].append(positions[0])
                # Hash consumed prefixes at the final step, not uninitialized tails.
                if len(diagnostic["positions"]) == outputs:
                    diagnostic["active_kv_sha256"] = [
                        [
                            digest(cache.key[:, : cache.index]),
                            digest(cache.value[:, : cache.index]),
                        ]
                        for cache in caches
                    ]
                return result

            def observed_logits(hidden):
                result = original_logits(hidden)
                diagnostic["logits_sha256"].append(digest(result))
                return result

            if diagnostics:
                placement.forward = observed_forward
                placed.logits = observed_logits
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
            runs = []
            for request in range(repeats if mode in ("eager", "replay") else 1):
                # Four requests cover changed, short and restored prefixes in one scope.
                current = (prompt, list(reversed(prompt)), prompt[:1], prompt)[
                    request % 4
                ]
                diagnostic = {"positions": [], "logits_sha256": []}
                callbacks, steps, live = [], [], []
                embeds = placed.get_input_embeddings()(
                    torch.tensor([current], device=placement.embedding_device)
                )
                sync()
                memory_before = [
                    torch.cuda.memory_allocated(device) for device in devices
                ]
                started = last = time.perf_counter()

                def callback(tokens):
                    nonlocal last
                    sync()
                    now = time.perf_counter()
                    steps.append(now - last)
                    last = now
                    callbacks.append(list(tokens))
                    live.append(placement.replay_stats["live_graphs"])
                    if mode == "transition":
                        placement.replay_enabled = len(tokens) not in (2, 3)
                    if mode == "callback_failure" and len(tokens) == 3:
                        raise RuntimeError("probe callback failure")

                original_graph = torch.cuda.graph
                original_replay = torch.cuda.CUDAGraph.replay
                attempts = 0

                def fail_replay(graph):
                    if torch.cuda.current_device() == placement.spans[-1].device.index:
                        raise RuntimeError("probe replay failure")
                    return original_replay(graph)

                @contextlib.contextmanager
                def fail_later_shard(*args, **kwargs):
                    nonlocal attempts
                    attempts += 1
                    if mode == "capture_failure" and attempts == len(placement.spans):
                        raise RuntimeError("probe capture failure")
                    graphs.append(weakref.ref(args[0]))
                    with original_graph(*args, **kwargs) as captured:
                        yield captured
                    native_captures.append(torch.cuda.current_device())

                with (
                    stream_generated_tokens(callback),
                    patch("torch.cuda.graph", fail_later_shard),
                    patch.object(torch.cuda.CUDAGraph, "replay", fail_replay)
                    if mode == "replay_failure"
                    else contextlib.nullcontext(),
                ):
                    try:
                        tokens = placed.generate(
                            embeds=embeds,
                            do_sample=do_sample,
                            seed=2374,
                            max_length=outputs,
                            stop_tokens=[],
                            execution_dtype=model.dtype,
                        )
                    except RuntimeError as error:
                        expected = {
                            "callback_failure": "probe callback failure",
                            "replay_failure": "probe replay failure",
                        }.get(mode)
                        if str(error) != expected:
                            raise
                        tokens = callbacks[-1]
                sync()
                elapsed = time.perf_counter() - started
                gc.collect()
                if any(graph() is not None for graph in graphs):
                    raise AssertionError("request retained native graph objects")
                if callbacks != [tokens[: index + 1] for index in range(len(tokens))]:
                    raise AssertionError("callbacks differ from generated tokens")
                if mode == "eager":
                    if (
                        tuple(current) in baselines
                        and tokens != baselines[tuple(current)]
                    ):
                        raise AssertionError("restored eager request tokens changed")
                    baselines[tuple(current)] = tokens
                    if diagnostics:
                        previous = baseline_diagnostics.get(tuple(current))
                        if previous is not None and previous != diagnostic:
                            raise AssertionError(
                                "restored eager request retained stale KV"
                            )
                        baseline_diagnostics[tuple(current)] = diagnostic
                expected_tokens = baselines[tuple(current)][: len(tokens)]
                divergence = next(
                    (
                        index
                        for index, (left, right) in enumerate(
                            zip(tokens, expected_tokens)
                        )
                        if left != right
                    ),
                    None,
                )
                differences = []
                if diagnostics and mode != "eager":
                    expected = baseline_diagnostics[tuple(current)]
                    for field in ("positions", "logits_sha256", "active_kv_sha256"):
                        actual = diagnostic.get(field)
                        reference = expected.get(field)
                        if field != "active_kv_sha256":
                            reference = reference[: len(tokens)]
                        if actual is not None and actual != reference:
                            differences.append(field)
                if placement.replay_stats["live_graphs"]:
                    raise AssertionError(
                        "request retained graphs after generate returned"
                    )
                runs.append(
                    {
                        "tokens": tokens,
                        "prompt": current,
                        "first_token_divergence_zero_based": divergence,
                        "diagnostics": diagnostic if diagnostics else None,
                        "diagnostic_differences": differences,
                        "seconds": elapsed,
                        "step_seconds": steps,
                        "steady_decode_median_seconds": (
                            statistics.median(steps[2:]) if len(steps) > 2 else None
                        ),
                        "live_graphs_at_callbacks": live,
                        "allocated_before_generate": memory_before,
                        "allocated_after_generate": [
                            torch.cuda.memory_allocated(device) for device in devices
                        ],
                    }
                )
                if divergence is not None or differences:
                    # Carry partial evidence through the CLI's error result.
                    error = AssertionError(
                        f"{mode} differs from same-placement fixed-KV eager"
                    )
                    error.evidence = {
                        "completed_modes": report["runs"],
                        "mode": mode,
                        "request": runs[-1],
                        "expected_tokens": expected_tokens,
                        "placement": placement.describe(),
                        "peak_memory": [
                            {
                                "device": str(device),
                                "allocated": torch.cuda.max_memory_allocated(device),
                                "reserved": torch.cuda.max_memory_reserved(device),
                            }
                            for device in devices
                        ],
                    }
                    raise error
            evidence = placement.describe()
            stats = evidence["replay"]
            if len(native_captures) != stats["captures"]:
                raise AssertionError(
                    "reported captures differ from native capture exits"
                )
            shards = len(placement.spans)
            if mode == "replay":
                if stats["captures"] != repeats * shards or stats["capture_failures"]:
                    raise AssertionError(
                        f"expected one capture per shard per request: {stats}"
                    )
                if stats["replays"] != repeats * shards * (outputs - 1):
                    raise AssertionError(
                        "decode ran eagerly instead of replaying every shard"
                    )
            if mode == "capture_failure" and (
                stats["capture_failures"] != 1 or stats["captures"] != shards - 1
            ):
                raise AssertionError("failed capture did not invalidate the request")
            report["runs"].append(
                {
                    "mode": mode,
                    "placement_seconds": placement_seconds,
                    "requests": runs,
                    "placement": evidence,
                    "native_capture_devices": native_captures,
                    "peak_memory": [
                        {
                            "device": str(device),
                            "allocated": torch.cuda.max_memory_allocated(device),
                            "reserved": torch.cuda.max_memory_reserved(device),
                            "free_after_requests": torch.cuda.mem_get_info(device)[0],
                        }
                        for device in devices
                    ],
                }
            )
        if placement.replay_stats["live_graphs"] or any(
            parameter.device.type != "cpu" for parameter in model.parameters()
        ):
            raise AssertionError("detach retained a graph or resident model weights")
        report["runs"][-1]["allocated_after_detach"] = [
            torch.cuda.memory_allocated(device) for device in devices
        ]
    report["token_agreement"] = True
    report["performance_scope"] = (
        "diagnostic correctness only; CPU hashing/synchronization invalidates timing"
        if diagnostics
        else "local checkpoint, fixed-KV eager versus replay; setup included in request times"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prompt-ids", required=True, type=Path)
    parser.add_argument("--devices", required=True, nargs="+")
    parser.add_argument("--counts", type=int, nargs="+")
    parser.add_argument("--embedding-device")
    parser.add_argument("--head-device")
    parser.add_argument("--outputs", type=int, default=16)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="hash full step logits and final active KV; not a timing run",
    )
    parser.add_argument("--max-weight-gib", type=float, default=2.0)
    parser.add_argument(
        "--allocator-cap-gib",
        type=float,
        help="per-device Torch allocator cap, not physical free-room reservation",
    )
    parser.add_argument(
        "--planner-room-gib",
        type=float,
        help="per-device placement room including resident weights and KV",
    )
    parser.add_argument(
        "--compare-eager-report",
        type=Path,
        help="report cross-placement eager token divergence without failing replay parity",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for name in ("allocator_cap_gib", "planner_room_gib"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    import torch
    from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint

    devices = [torch.device(name) for name in args.devices]
    if (
        not devices
        or any(device.type != "cuda" or device.index is None for device in devices)
        or len(set(devices)) != len(devices)
    ):
        parser.error("use distinct, explicitly indexed CUDA devices")

    try:
        prompt = json.loads(args.prompt_ids.read_text())
        inventory = checkpoint_inventory(args.checkpoint, len(prompt) + args.outputs)
        if inventory["weight_bytes"] > args.max_weight_gib * 2**30:
            raise ValueError("checkpoint exceeds approved host weight budget")
        with torch.inference_mode():
            load_started = time.perf_counter()
            model = load_checkpoint(inventory)
            load_seconds = time.perf_counter() - load_started
            cap_bytes = (
                None
                if args.allocator_cap_gib is None
                else int(args.allocator_cap_gib * 2**30)
            )
            room_bytes = (
                None
                if args.planner_room_gib is None
                else int(args.planner_room_gib * 2**30)
            )
            previous_fractions = {}
            try:
                if cap_bytes is not None:
                    for device in devices:
                        total = torch.cuda.get_device_properties(device).total_memory
                        if cap_bytes > total:
                            raise ValueError(
                                "allocator cap exceeds physical device memory"
                            )
                        previous_fractions[device] = (
                            torch.cuda.get_per_process_memory_fraction(device)
                        )
                        torch.cuda.set_per_process_memory_fraction(
                            cap_bytes / total, device
                        )
                result = check_replay(
                    model,
                    prompt,
                    args.devices,
                    args.outputs,
                    do_sample=args.sample,
                    repeats=args.repeats,
                    diagnostics=args.diagnostics,
                    counts=args.counts,
                    embedding_device=args.embedding_device,
                    head_device=args.head_device,
                    room=None
                    if room_bytes is None
                    else [room_bytes] * len(args.devices),
                )
            finally:
                for device, fraction in previous_fractions.items():
                    torch.cuda.set_per_process_memory_fraction(fraction, device)
            result["memory_limits"] = {
                "torch_allocator_cap_bytes_per_device": cap_bytes,
                "planner_room_bytes_per_device": room_bytes,
                "physical_free_room_reservation": False,
                "scope": "Torch allocator and placement limits only; not a physical memory cap",
            }
        result["checkpoint"] = str(args.checkpoint)
        result["checkpoint_load_seconds"] = load_seconds
        result["inventory"] = inventory
        if args.compare_eager_report is not None:
            reference = json.loads(args.compare_eager_report.read_text())
            for field in ("prompt", "outputs", "do_sample"):
                if reference[field] != result[field]:
                    raise ValueError(f"comparison report differs in {field}")
            left = next(row for row in reference["runs"] if row["mode"] == "eager")
            right = next(row for row in result["runs"] if row["mode"] == "eager")
            if len(left["requests"]) != len(right["requests"]):
                raise ValueError("comparison report request counts differ")
            result["cross_placement_eager"] = []
            for expected, actual in zip(left["requests"], right["requests"]):
                if expected["prompt"] != actual["prompt"]:
                    raise ValueError("comparison report request prompts differ")
                a, b = expected["tokens"], actual["tokens"]
                if len(a) != len(b):
                    raise ValueError("comparison report token lengths differ")
                index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                result["cross_placement_eager"].append(
                    {
                        "first_token_divergence_zero_based": index,
                        "reference_token": None if index is None else a[index],
                        "actual_token": None if index is None else b[index],
                        "reference_report": str(args.compare_eager_report),
                        "scope": "diagnostic only, separate from same-placement replay parity",
                    }
                )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    except Exception as error:
        args.output.write_text(
            json.dumps(
                {
                    "error": str(error),
                    "type": type(error).__name__,
                    "evidence": getattr(error, "evidence", None),
                },
                indent=2,
            )
            + "\n"
        )
        raise


if __name__ == "__main__":
    main()
