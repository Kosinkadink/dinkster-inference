"""Claimed-device Qwen replay checks through public generate, using local weights."""

import argparse
import contextlib
import gc
import json
from pathlib import Path
import statistics
import time
import weakref
from unittest.mock import patch


def check_replay(
    model, prompt, devices, outputs=16, repeats=2, do_sample=False, **options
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
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
            runs = []
            for request in range(repeats if mode in ("eager", "replay") else 1):
                # The second request changes the prefix without changing capacity.
                current = prompt if request % 2 == 0 else list(reversed(prompt))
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
                    baselines[tuple(current)] = tokens
                elif tokens != baselines[tuple(current)][: len(tokens)]:
                    raise AssertionError(f"{mode} tokens differ from fixed-KV eager")
                if placement.replay_stats["live_graphs"]:
                    raise AssertionError(
                        "request retained graphs after generate returned"
                    )
                runs.append(
                    {
                        "tokens": tokens,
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
        "local checkpoint, fixed-KV eager versus replay; setup included in request times"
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
    parser.add_argument("--max-weight-gib", type=float, default=2.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch
    from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint

    try:
        prompt = json.loads(args.prompt_ids.read_text())
        inventory = checkpoint_inventory(args.checkpoint, len(prompt) + args.outputs)
        if inventory["weight_bytes"] > args.max_weight_gib * 2**30:
            raise ValueError("checkpoint exceeds approved host weight budget")
        with torch.inference_mode():
            load_started = time.perf_counter()
            model = load_checkpoint(inventory)
            load_seconds = time.perf_counter() - load_started
            result = check_replay(
                model,
                prompt,
                args.devices,
                args.outputs,
                do_sample=args.sample,
                counts=args.counts,
                embedding_device=args.embedding_device,
                head_device=args.head_device,
            )
        result["checkpoint"] = str(args.checkpoint)
        result["checkpoint_load_seconds"] = load_seconds
        result["inventory"] = inventory
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    except Exception as error:
        args.output.write_text(
            json.dumps({"error": str(error), "type": type(error).__name__}, indent=2)
            + "\n"
        )
        raise


if __name__ == "__main__":
    main()
