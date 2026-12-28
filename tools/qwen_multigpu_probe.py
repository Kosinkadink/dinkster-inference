"""Measure the pinned shared Qwen adapter, including actual per-card KV ownership."""

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ADAPTER_COMMIT = "3f5edc2bfa122e3482797f86a850cbacb543d6d9"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--counts", nargs=2, type=int)
    args = parser.parse_args()
    if args.runs < 2 or not 1 <= args.tokens <= 512:
        parser.error("require at least two runs and 1-512 output tokens")
    actual = subprocess.check_output(
        ["git", "-C", str(args.adapter_root), "rev-parse", "HEAD"], text=True
    ).strip()
    assert actual == ADAPTER_COMMIT, (actual, ADAPTER_COMMIT)
    assert not subprocess.check_output(
        [
            "git",
            "-C",
            str(args.adapter_root),
            "diff",
            "HEAD",
            "--",
            "dinkster_inference",
            "tools/qwen_checkpoint_probe.py",
        ],
        text=True,
    )
    sys.path.insert(0, str(args.adapter_root.resolve()))

    import psutil
    import torch
    from dinkster_inference import qwen_placement, utils
    from dinkster_inference.block_placement import PlacementRefused
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens
    from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint

    assert (
        Path(qwen_placement.__file__)
        .resolve()
        .is_relative_to(args.adapter_root.resolve())
    )
    assert torch.cuda.device_count() == 2, "claim GPU1+2 together"
    torch.set_grad_enabled(False)
    torch.set_num_threads(32)
    torch.set_num_interop_threads(1)
    utils.set_progress_bar_enabled(False)
    llama.tqdm = lambda it, **kw: it
    devices = [torch.device("cuda", 0), torch.device("cuda", 1)]

    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    started = time.perf_counter()
    inventory = checkpoint_inventory(args.model_dir, capacity=1024)
    model = load_checkpoint(inventory)
    if args.counts and (min(args.counts) < 1 or sum(args.counts) != model.num_layers):
        parser.error("--counts must assign every model layer to two nonempty ranges")
    load_ms = (time.perf_counter() - started) * 1000
    ids = json.loads((args.controls / "torch-8B-BF16-quiet.json").read_text())["prompt"]
    assert len(ids) == 512
    data = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "adapter_commit": actual,
        "adapter_file": qwen_placement.__file__,
        "torch": torch.__version__,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "inventory": inventory,
        "cpu_load_ms": load_ms,
        "prompt": ids,
        "graph_replay": False,
        "peer_access": torch.cuda.can_device_access_peer(0, 1),
    }
    if inventory["weight_bytes"] > 48 * 1024**3:
        try:
            qwen_placement.QwenRanges(model, [devices[-1]], 1024, room=[48 * 1024**3])
        except PlacementRefused as error:
            data["single48_planner_refusal"] = str(error)
        else:
            raise AssertionError("oversized single48 placement must refuse")

    reference_tokens, reference_logits, reference_extra = None, None, None
    for label, owners in [("single", devices[-1:]), ("split48", devices)]:
        sync()
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            # The large single-device control needs the physical 96 GB card.
            cap = (
                48 * 1024**3
                if label == "split48" or inventory["weight_bytes"] < 48 * 1024**3
                else None
            )
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                cap / total if cap else 1.0, device
            )
        room = [46 * 1024**3] * len(owners) if cap else None
        placement_started_at = time.time()
        start = time.perf_counter()
        with qwen_placement.place_qwen_ranges(
            model,
            owners,
            1024,
            counts=[model.num_layers]
            if label == "single"
            else args.counts
            or [model.num_layers // 2, model.num_layers - model.num_layers // 2],
            room=room,
        ) as (placed, placement):
            sync()
            result = {
                "placement_started_at": placement_started_at,
                "placement_load_ms": (time.perf_counter() - start) * 1000,
                "allocator_cap_bytes": cap,
                "parameter_bytes": {
                    str(d): sum(
                        p.numel() * p.element_size()
                        for p in placed.parameters()
                        if p.device == d
                    )
                    for d in owners
                },
            }
            placed.cache_capacity = lambda needed, state: 1024
            state = {}
            original_forward = placement.forward

            def forward(*a, **kw):
                out = original_forward(*a, **kw)
                cache = out[2]
                pointers = [(k.data_ptr(), v.data_ptr()) for k, v, _ in cache]
                if "kv_pointers" in state:
                    assert state["kv_pointers"] == pointers
                else:
                    state["kv_pointers"] = pointers
                state["kv_bytes"] = {
                    str(d): sum(
                        k.numel() * k.element_size() + v.numel() * v.element_size()
                        for k, v, _ in cache
                        if k.device == d
                    )
                    for d in owners
                }
                state["kv_devices"] = [str(k.device) for k, _, _ in cache]
                state["kv_positions"] = [index for _, _, index in cache]
                state["kv_live_allocated"] = {
                    str(d): torch.cuda.memory_allocated(d) for d in owners
                }
                assert len(set(state["kv_positions"])) == 1
                assert all(
                    k.dtype == model.dtype
                    and v.dtype == model.dtype
                    and k.device == v.device
                    for k, v, _ in cache
                )
                state["last_logits"] = (
                    placed.logits(out[0]).float().cpu()
                    if state.get("check_logits")
                    else None
                )
                return out

            placement.forward = forward

            def generate(prompt, n, check_logits=False):
                state.clear()
                state["check_logits"] = check_logits
                placement.transfers.clear()
                placement.range_calls = [0] * len(placement.spans)
                callbacks, times = [], []
                sync()
                started_at = time.time()
                start = time.perf_counter()

                def callback(tokens):
                    callbacks.append(list(tokens))
                    times.append((time.perf_counter() - start) * 1000)

                with stream_generated_tokens(callback):
                    embeds = placed.get_input_embeddings()(
                        torch.tensor([prompt], device=placement.embedding_device)
                    )
                    tokens = placed.generate(
                        embeds=embeds,
                        max_length=n,
                        do_sample=False,
                        stop_tokens=[],
                        execution_dtype=model.dtype,
                    )
                sync()
                elapsed = (time.perf_counter() - start) * 1000
                assert (
                    callbacks == [tokens[: i + 1] for i in range(len(tokens))]
                    and len(tokens) == n
                )
                assert state["kv_positions"] == [len(prompt) + n - 1] * model.num_layers
                row = {
                    "started_at": started_at,
                    "completed_at": time.time(),
                    "wall_ms": elapsed,
                    "first_token_ms": times[0],
                    "decode_ms": times[-1] - times[0],
                    "tokens": tokens,
                    "callback_times_ms": times,
                    "callbacks_exact": True,
                    "kv_pointers_stable": True,
                    "kv_bytes": state["kv_bytes"],
                    "kv_devices": state["kv_devices"],
                    "kv_positions": state["kv_positions"],
                    "kv_live_allocated": state["kv_live_allocated"],
                    "placement": placement.describe(),
                    "rss": psutil.Process().memory_info().rss,
                    "cuda": {
                        str(d): {
                            "allocated": torch.cuda.memory_allocated(d),
                            "peak_allocated": torch.cuda.max_memory_allocated(d),
                            "peak_reserved": torch.cuda.max_memory_reserved(d),
                        }
                        for d in owners
                    },
                }
                print(  # noqa: T201
                    json.dumps(
                        {
                            "case": label,
                            **{
                                k: v
                                for k, v in row.items()
                                if k
                                not in (
                                    "tokens",
                                    "callback_times_ms",
                                    "kv_devices",
                                    "kv_positions",
                                    "placement",
                                )
                            },
                        }
                    ),
                    flush=True,
                )
                return row

            for n in dict.fromkeys((1, args.tokens)):
                rows = [generate(ids, n) for _ in range(args.runs)]
                assert all(row["tokens"] == rows[0]["tokens"] for row in rows)
                result[str(n)] = {
                    "runs": rows,
                    "warm_median_ms": statistics.median(
                        row["wall_ms"] for row in rows[1:]
                    ),
                }
                if n == args.tokens:
                    if label == "single":
                        reference_tokens = rows[0]["tokens"]
                    else:
                        assert rows[0]["tokens"] == reference_tokens
                        result["exact_single_tokens"] = True
                data[label] = result
                args.output.write_text(json.dumps(data, indent=2) + "\n")
            # Separate untimed numerical check; no CPU logit copy enters medians.
            generate(ids, 3, check_logits=True)
            if label == "single":
                reference_logits = state["last_logits"]
            else:
                torch.testing.assert_close(
                    state["last_logits"], reference_logits, rtol=0.02, atol=0.02
                )
                result["last_teacher_free_logit_max_abs"] = (
                    (state["last_logits"] - reference_logits).abs().max().item()
                )
            changed = ids[:-1] + [151644]
            result["extra"] = [
                generate(prompt, 8) for prompt in (ids[:256], changed, ids)
            ]
            if label == "single":
                reference_extra = [row["tokens"] for row in result["extra"]]
            else:
                assert [row["tokens"] for row in result["extra"]] == reference_extra
                result["extra_exact_single"] = True
            result["completed_at"] = time.time()
            data["host_max_rss_kib"] = resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
