"""Verify every converted Qwen BF16 matrix and promoted norm against source."""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = json.loads((args.source / "model.safetensors.index.json").read_text())["weight_map"]
    targets = {tensor.name: tensor for tensor in GGUFReader(str(args.gguf)).tensors}
    mapping = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
    names = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
    counts = collections.Counter()
    checked = set()
    for shard in sorted(set(index.values())):
        with safe_open(str(args.source / shard), framework="pt", device="cpu") as source:
            for key in source.keys():
                if key in mapping:
                    target = mapping[key]
                else:
                    match = re.fullmatch(r"model.layers.(\d+)\.(.*)\.weight", key)
                    assert match and match[2] in names, key
                    target = f"blk.{match[1]}.{names[match[2]]}.weight"
                tensor = source.get_tensor(key)
                converted = targets[target]
                assert list(converted.shape) == list(reversed(tensor.shape)), key
                if str(converted.tensor_type.name) == "BF16":
                    expected = tensor.view(torch.uint16).numpy().reshape(-1)
                    actual = converted.data.reshape(-1).view(np.uint16)
                else:
                    assert converted.tensor_type.name == "F32" and tensor.ndim == 1, key
                    expected = tensor.float().numpy().reshape(-1)
                    actual = converted.data.reshape(-1)
                assert np.array_equal(actual, expected), key
                counts[converted.tensor_type.name] += 1
                checked.add(target)
    assert checked == set(targets), set(targets) - checked
    result = {"source": str(args.source), "gguf": str(args.gguf), "all_values_exact": True, "tensor_types": dict(counts), "tensors": len(checked), "bytes": args.gguf.stat().st_size}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))  # noqa: T201


if __name__ == "__main__":
    main()
