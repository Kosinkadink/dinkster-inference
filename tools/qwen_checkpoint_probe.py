"""Local dense Qwen3 checkpoint preflight and actual-forward CPU evidence.

No downloads, CUDA execution, placement policy or private KV implementation.
The reduced smoke fixture proves the input path, not large-model fidelity.
"""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import tempfile


def qwen_model(config, dtype, device):
    from dinkster_inference import ops
    from dinkster_inference.text_encoders import llama

    if not isinstance(config, dict) or config.get("model_type") != "qwen3":
        raise ValueError(
            "requires a dense text-only Qwen3 config.json (model_type=qwen3)"
        )
    unsupported = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "hidden_act": "silu",
        "head_dim": 128,
        "rope_scaling": None,
        "sliding_window": None,
        "use_sliding_window": False,
        "quantization_config": None,
    }
    for name, expected in unsupported.items():
        if config.get(name, expected) != expected:
            raise ValueError(f"unsupported Qwen3 {name}: {config[name]!r}")
    tied = config.get("tie_word_embeddings", False)
    if type(tied) is not bool:
        raise ValueError("Qwen3 tie_word_embeddings must be a boolean")
    fields = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
    )
    values = {name: config[name] for name in fields}
    if any(type(value) is not int or value <= 0 for value in values.values()):
        raise ValueError("Qwen3 dimensions must be positive integers")
    if values["num_attention_heads"] % values["num_key_value_heads"]:
        raise ValueError("attention heads must be divisible by KV heads")
    values.update(
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=config["rope_theta"],
        lm_head=not tied,
    )
    # The wrapper's name describes its defaults, not a restriction on dimensions.
    # All math, cache construction and generation remain in the shared implementation.
    return llama.Qwen3_8B(values, dtype, device, ops.disable_weight_init).eval()


def checkpoint_inventory(directory, capacity=640, batch=1):
    """Validate headers without loading weights; the loader checks tied equality.

    weight_bytes counts resident weights once. checkpoint_weight_bytes also
    includes an optional serialized copy of the tied vocabulary projection.
    """
    import torch
    from safetensors import safe_open

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    model = qwen_model(config, torch.bfloat16, "meta")
    # HF retains model.* on decoder keys but keeps lm_head at the root.
    expected = {
        ("lm_head.weight" if name == "model.lm_head.weight" else name): tuple(
            value.shape
        )
        for name, value in model.state_dict().items()
    }
    tied = not model.model.config.lm_head
    if (
        type(capacity) is not int
        or capacity < 1
        or capacity > config["max_position_embeddings"]
    ):
        raise ValueError("capacity must be positive and within max_position_embeddings")
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive integer")
    index_path = directory / "model.safetensors.index.json"
    weight_map = None
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        if not isinstance(weight_map, dict) or any(
            not isinstance(name, str) or not name for name in weight_map.values()
        ):
            raise ValueError(
                "checkpoint weight_map must map tensor keys to shard filenames"
            )
        files = sorted(set(weight_map.values()))
        if any(Path(name).name != name for name in files):
            raise ValueError(
                "checkpoint shard names must stay inside the checkpoint directory"
            )
    else:
        files = ["model.safetensors"]
    seen, layers, outside, dtypes = {}, [0] * config["num_hidden_layers"], 0, set()
    redundant = 0
    for name in files:
        with safe_open(directory / name, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key in seen:
                    raise ValueError(f"duplicate tensor: {key}")
                if weight_map is not None and weight_map.get(key) != name:
                    raise ValueError(f"index does not assign {key} to {name}")
                view = shard.get_slice(key)
                shape, dtype = tuple(view.get_shape()), view.get_dtype()
                redundant_head = tied and key == "lm_head.weight"
                expected_shape = expected.get(
                    "model.embed_tokens.weight" if redundant_head else key
                )
                if expected_shape is None or shape != expected_shape:
                    raise ValueError(
                        f"unexpected tensor or shape: {key} {shape}, expected {expected_shape}"
                    )
                if dtype not in {"BF16", "F16", "F32"}:
                    raise ValueError(
                        f"unsupported weight dtype {dtype} for {key}; dense floating weights required"
                    )
                size = math.prod(shape) * {"BF16": 2, "F16": 2, "F32": 4}[dtype]
                seen[key] = name
                dtypes.add(dtype)
                if redundant_head:
                    redundant += size
                elif key.startswith("model.layers."):
                    layers[int(key.split(".")[2])] += size
                else:
                    outside += size
    missing = expected.keys() - seen.keys()
    if missing:
        raise ValueError(f"missing checkpoint tensors: {', '.join(sorted(missing))}")
    if weight_map is not None and set(weight_map) != set(seen):
        raise ValueError("checkpoint index names tensors absent from its shards")
    if len(dtypes) != 1:
        raise ValueError(
            "mixed weight dtypes are not supported by this dense evidence loader"
        )
    # Execution dtype is the checkpoint dtype; this is storage arithmetic, not a GPU budget.
    element_bytes = 4 if dtypes == {"F32"} else 2
    kv_layer = (
        2 * batch * capacity * config["num_key_value_heads"] * 128 * element_bytes
    )
    return {
        "status": "headers_validated",
        "checkpoint": str(directory.resolve()),
        "config": config,
        "shards": files,
        "tensor_count": len(seen),
        "dtype": next(iter(dtypes)),
        "weight_bytes": sum(layers) + outside,
        "checkpoint_weight_bytes": sum(layers) + outside + redundant,
        "redundant_tied_weight_bytes": redundant,
        "layer_weight_bytes": layers,
        "outside_layer_weight_bytes": outside,
        "batch": batch,
        "capacity": capacity,
        "kv_bytes_per_layer": kv_layer,
        "kv_bytes": kv_layer * len(layers),
        "footprint_scope": "weights and KV only; excludes activations, workspace, transfers, graphs and allocator reserve",
        "split_status": "not run; shared planner and Qwen execution adapter required",
    }


def load_checkpoint(report):
    """Load already-validated local shards into the existing Qwen forward on CPU."""
    import torch
    from safetensors.torch import load_file

    dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[
        report["dtype"]
    ]
    model = qwen_model(report["config"], dtype, "meta")
    redundant_head = None
    for name in report["shards"]:
        weights = load_file(Path(report["checkpoint"]) / name, device="cpu")
        if "lm_head.weight" in weights:
            if model.model.config.lm_head:
                weights["model.lm_head.weight"] = weights.pop("lm_head.weight")
            else:
                redundant_head = weights.pop("lm_head.weight")
        result = model.load_state_dict(weights, strict=False, assign=True)
        if result.unexpected_keys:
            raise ValueError(
                f"checkpoint changed after validation; unexpected tensors: {result.unexpected_keys}"
            )
    if any(value.is_meta for value in model.state_dict().values()):
        raise ValueError(
            "checkpoint changed after validation; some model tensors remain unfilled"
        )
    # Some tied HF checkpoints serialize both keys. Validate the supplied copy
    # even across shards, but register only the embedding used by shared logits.
    if redundant_head is not None:
        embedding = model.model.embed_tokens.weight
        if redundant_head.dtype != embedding.dtype or not torch.equal(
            redundant_head, embedding
        ):
            raise ValueError("tied lm_head.weight must equal model.embed_tokens.weight")
    return model


def cpu_forward_check(model, prompt, outputs=3):
    """Compare cached teacher forcing and greedy generation with full-prefix forwards."""
    import torch
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    if (
        not isinstance(prompt, list)
        or not prompt
        or any(
            type(token) is not int or not 0 <= token < model.model.config.vocab_size
            for token in prompt
        )
    ):
        raise ValueError("prompt must be nonempty in-vocabulary integer token IDs")
    if (
        type(outputs) is not int
        or outputs < 1
        or len(prompt) + outputs > model.model.config.max_position_embeddings
    ):
        raise ValueError("output count must be positive and fit the configured context")
    ids = torch.tensor([prompt], dtype=torch.long, device="cpu")
    with torch.inference_mode():
        cache = model.init_kv_cache(
            1, len(prompt) + outputs, torch.device("cpu"), model.dtype
        )
        hidden, _, cache = model.prefill(model.get_input_embeddings()(ids), cache)
        reference = []
        max_abs = 0.0
        for step in range(outputs):
            full, _ = model(ids)
            expected, actual = model.logits(full), model.logits(hidden)
            torch.testing.assert_close(actual, expected)
            max_abs = max(
                max_abs, (actual.float() - expected.float()).abs().max().item()
            )
            token = expected[:, -1].argmax(-1, keepdim=True)
            reference.append(token.item())
            if step + 1 < outputs:
                ids = torch.cat((ids, token), dim=1)
                hidden, _, cache = model(
                    None,
                    embeds=model.get_input_embeddings()(token),
                    past_key_values=cache,
                )
        from dinkster_inference.text_encoders import llama

        indices = [
            item.index if isinstance(item, llama.FixedKV) else item[2] for item in cache
        ]
        if indices != [len(prompt) + outputs - 1] * model.num_layers:
            raise AssertionError(f"cache positions diverged: {indices}")
        runs = []
        for _ in range(2):
            callbacks = []
            with stream_generated_tokens(lambda tokens: callbacks.append(list(tokens))):
                generated = model.generate(
                    embeds=model.get_input_embeddings()(
                        torch.tensor([prompt], dtype=torch.long, device="cpu")
                    ),
                    do_sample=False,
                    max_length=outputs,
                    stop_tokens=[],
                    execution_dtype=model.dtype,
                )
            if generated != reference or callbacks != [
                reference[: i + 1] for i in range(outputs)
            ]:
                raise AssertionError(
                    "generation or streaming differs from full-prefix greedy reference"
                )
            runs.append(generated)
    return {
        "prompt": prompt,
        "tokens": reference,
        "repeat_tokens": runs,
        "callbacks_match": True,
        "cache_positions": indices,
        "cached_full_prefix_max_abs": max_abs,
        "device": "cpu",
    }


@contextlib.contextmanager
def smoke_checkpoint(tied=False):
    import torch
    from safetensors.torch import save_file

    config = dict(
        model_type="qwen3",
        vocab_size=67,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=tied,
    )
    model = qwen_model(config, torch.float32, "meta")
    generator = torch.Generator(device="cpu").manual_seed(2374)
    weights = {}
    for name, tensor in model.state_dict().items():
        value = torch.randn(tensor.shape, generator=generator, device="cpu") * 0.02
        if "norm" in name:
            value += 1
        weights["lm_head.weight" if name == "model.lm_head.weight" else name] = value
    with tempfile.TemporaryDirectory(prefix="qwen-input-") as tmp:
        directory = Path(tmp)
        (directory / "config.json").write_text(json.dumps(config))
        save_file(weights, directory / "model.safetensors")
        yield directory


def smoke_check():
    import torch

    with smoke_checkpoint() as directory:
        report = checkpoint_inventory(directory, capacity=16)
        loaded = load_checkpoint(report)
        checks = [
            cpu_forward_check(loaded, prompt)
            for prompt in ([3, 11, 5, 23], [3], [3, 12, 5, 23])
        ]
    if torch.cuda.is_initialized():
        raise AssertionError("CPU smoke unexpectedly initialized CUDA")
    return {
        "status": "cpu_smoke_pass",
        "fixture": "reduced deterministic synthetic weights, not Qwen3-32B evidence",
        "torch": torch.__version__,
        "cuda_initialized": torch.cuda.is_initialized(),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--capacity", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-forward", action="store_true")
    parser.add_argument(
        "--prompt-ids", type=Path, help="JSON array of exact token IDs, not prompt text"
    )
    parser.add_argument("--outputs", type=int, default=3)
    parser.add_argument("--max-cpu-weight-gib", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.checkpoint and not args.smoke:
        parser.error("provide --checkpoint or --smoke")
    if args.cpu_forward and (not args.checkpoint or not args.prompt_ids):
        parser.error("--cpu-forward requires --checkpoint and --prompt-ids")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["DINKSTER_ACCELERATOR"] = "cpu"
    import torch
    from safetensors import SafetensorError
    from dinkster_inference.cli_args import args as library_args

    library_args.cpu = True
    torch.set_num_threads(1)
    result = {}
    try:
        if args.smoke:
            result["smoke"] = smoke_check()
        if args.checkpoint:
            report = checkpoint_inventory(args.checkpoint, args.capacity, args.batch)
            result["checkpoint"] = report
            if args.cpu_forward:
                if (
                    not math.isfinite(args.max_cpu_weight_gib)
                    or report["weight_bytes"] > args.max_cpu_weight_gib * 1024**3
                ):
                    raise ValueError(
                        "CPU loading exceeds --max-cpu-weight-gib; headers were validated without loading weights"
                    )
                result["cpu_forward"] = cpu_forward_check(
                    load_checkpoint(report),
                    json.loads(args.prompt_ids.read_text()),
                    args.outputs,
                )
    except (
        ValueError,
        KeyError,
        OSError,
        AssertionError,
        RuntimeError,
        SafetensorError,
    ) as error:
        result.update(status="failed", error=str(error))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        return 1
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
