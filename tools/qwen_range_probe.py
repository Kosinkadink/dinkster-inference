"""Local resident Qwen correctness handoff; no downloads or performance estimates."""

import argparse
import contextlib
import json
from pathlib import Path


def check_ranges(model, prompt, devices, outputs=3, reference_device="cpu", **options):
    import torch
    from dinkster_inference.qwen_placement import place_qwen_ranges
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    if not prompt or any(
        type(token) is not int or not 0 <= token < model.model.config.vocab_size
        for token in prompt
    ):
        raise ValueError("prompt needs nonempty in-vocabulary integer token IDs")
    if outputs < 1:
        raise ValueError("outputs must be positive")
    capacity = len(prompt) + outputs

    def evaluate(placed, placement, teacher=None):
        owner = placement.embedding_device
        ids = torch.tensor([prompt], dtype=torch.long, device=owner)
        cache = placed.init_kv_cache(1, capacity, owner, model.dtype)
        logits, tokens, positions, kv_devices = [], [], [], []
        for step in range(outputs):
            hidden, _, cache = placed(ids, past_key_values=cache)
            scores = placed.logits(hidden).float().cpu()
            logits.append(scores)
            token = int(scores[:, -1].argmax(-1).item())
            tokens.append(token)
            positions.append(
                [
                    item.index if type(item) is llama.FixedKV else item[2]
                    for item in cache
                ]
            )
            kv_devices.append(
                [
                    str(
                        item.key.device
                        if type(item) is llama.FixedKV
                        else item[0].device
                    )
                    for item in cache
                ]
            )
            ids = torch.tensor(
                [[teacher[step] if teacher is not None else token]],
                dtype=torch.long,
                device=owner,
            )
        expected_positions = [
            [len(prompt) + step] * model.num_layers for step in range(outputs)
        ]
        if positions != expected_positions:
            raise AssertionError("layer KV positions differ from consumed token counts")
        del cache
        repeated = []
        for _ in range(2):
            callbacks = []
            with stream_generated_tokens(lambda values: callbacks.append(list(values))):
                generated = placed.generate(
                    embeds=placed.get_input_embeddings()(
                        torch.tensor([prompt], dtype=torch.long, device=owner)
                    ),
                    do_sample=False,
                    max_length=outputs,
                    stop_tokens=[],
                    execution_dtype=model.dtype,
                )
            if callbacks != [generated[: step + 1] for step in range(outputs)]:
                raise AssertionError("stream callbacks do not match generated tokens")
            repeated.append(generated)
        if repeated != [tokens, tokens]:
            raise AssertionError(
                "repeated greedy generation differs from teacher-forced tokens"
            )
        return logits, {
            "tokens": tokens,
            "repeat_tokens": repeated,
            "cache_positions": positions,
            "kv_devices": kv_devices,
            "callbacks_match": True,
            "placement": placement.describe(),
        }

    with torch.inference_mode():
        with place_qwen_ranges(model, [reference_device], capacity) as (
            placed,
            placement,
        ):
            expected, baseline = evaluate(placed, placement)
        with place_qwen_ranges(model, devices, capacity, **options) as (
            placed,
            placement,
        ):
            actual, split = evaluate(placed, placement, baseline["tokens"])
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0.02, atol=0.02)
        if split["tokens"] != baseline["tokens"]:
            raise AssertionError(
                "split greedy tokens differ from the single-device reference"
            )
    return {
        "prompt": prompt,
        "capacity": capacity,
        "baseline": baseline,
        "split": split,
        "logit_rtol": 0.02,
        "logit_atol": 0.02,
        "teacher_forced_max_abs": max(
            (left - right).abs().max().item() for left, right in zip(actual, expected)
        ),
        "performance_measured": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prompt-ids", type=Path)
    parser.add_argument("--devices", nargs="+", default=["cpu:0", "cpu:1"])
    parser.add_argument("--reference-device", default="cpu")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--counts", nargs="+", type=int)
    policy.add_argument("--shares", nargs="+", type=float)
    parser.add_argument(
        "--room",
        nargs="+",
        type=int,
        help="usable bytes per rank after workspace reserve",
    )
    parser.add_argument("--embedding-device")
    parser.add_argument("--head-device")
    parser.add_argument("--outputs", type=int, default=3)
    parser.add_argument("--max-weight-gib", type=float, default=1.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.smoke == bool(args.checkpoint) or (
        not args.smoke and args.prompt_ids is None
    ):
        parser.error("choose --smoke or --checkpoint with --prompt-ids")
    # Select CPU mode before importing model management, without hiding GPUs in
    # a hardware run. Device indices refer to the caller's visible GPU mapping.
    from dinkster_inference.cli_args import args as library_args

    library_args.cpu = all(
        device.startswith("cpu") for device in [*args.devices, args.reference_device]
    )
    from tools.qwen_checkpoint_probe import (
        checkpoint_inventory,
        load_checkpoint,
        smoke_checkpoint,
    )

    try:
        prompt = (
            json.loads(args.prompt_ids.read_text())
            if args.prompt_ids
            else [3, 11, 5, 23]
        )
        context = (
            smoke_checkpoint()
            if args.smoke
            else contextlib.nullcontext(args.checkpoint)
        )
        with context as directory:
            inventory = checkpoint_inventory(
                directory, capacity=len(prompt) + args.outputs
            )
            if inventory["weight_bytes"] > args.max_weight_gib * 2**30:
                raise ValueError(
                    "checkpoint exceeds --max-weight-gib; approve host weight memory explicitly"
                )
            model = load_checkpoint(inventory)
            result = check_ranges(
                model,
                prompt,
                args.devices,
                args.outputs,
                args.reference_device,
                counts=args.counts,
                shares=args.shares,
                room=args.room,
                embedding_device=args.embedding_device,
                head_device=args.head_device,
            )
            result["checkpoint"] = (
                str(directory)
                if not args.smoke
                else "reduced deterministic CPU fixture"
            )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    except Exception as error:
        args.output.write_text(
            json.dumps({"error": str(error), "type": type(error).__name__}, indent=2)
            + "\n"
        )
        raise


if __name__ == "__main__":
    main()
