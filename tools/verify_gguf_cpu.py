"""Inventory local GGUF files and verify sampled packed operations on CPU.

Run from the repository root with PYTHONPATH=. No model forward, network access,
Rust runtime or accelerator is used. This checks sampled blocks, not full models.
"""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import gguf
import numpy as np
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.gguf import (
    GGUF_BLOCK_SHAPES,
    GGUFWeightTensor,
    decode_gguf_rows,
    decode_gguf_tensor,
    is_encoded_gguf_tensor,
    load_gguf_state_dict,
)
from dinkster_inference.gguf_ops import GGUFOps


def verify_file(path, *, load_as=None):
    reader = gguf.GGUFReader(path)
    counts = collections.Counter(t.tensor_type.name for t in reader.tensors)
    digest = hashlib.sha256()
    result = {
        "path": str(path),
        "file_bytes": Path(path).stat().st_size,
        "architecture": reader.get_field("general.architecture").contents(),
        "types": dict(counts),
        "unsupported": [],
        "verified_tensors": 0,
        "verified_blocks": 0,
        "max_decode_error": 0.0,
        "scope": "sampled CPU decode, row lookup, Linear and Embedding; no model inference",
    }
    if load_as is not None:
        state, info = load_gguf_state_dict(path, text_model=load_as == "text")
        result["loaded_tensors"] = len(state)
        result["loaded_packed_types"] = dict(collections.Counter(
            weight.ggml_type.name for weight in state.values() if is_encoded_gguf_tensor(weight)
        ))
        result["loaded_metadata"] = info.metadata
        result["mapped_keys_sha256"] = hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest()
    for tensor in reader.tensors:
        name = tensor.tensor_type.name
        if name in ("F32", "F16", "BF16"):
            continue
        if name not in GGUF_BLOCK_SHAPES:
            result["unsupported"].append({"name": tensor.name, "type": name})
            continue
        elements, size = GGUF_BLOCK_SHAPES[name]
        raw = tensor.data.view(np.uint8).reshape(-1, size)
        indices = [0, len(raw) // 2, len(raw) - 1]
        sample = raw[indices].copy()
        digest.update(tensor.name.encode() + b"\0" + sample.tobytes())
        expected = torch.from_numpy(
            gguf.quants.dequantize(sample, tensor.tensor_type).copy()
        ).reshape(3, elements)
        weight = GGUFWeightTensor(
            torch.from_numpy(sample), ggml_type=tensor.tensor_type,
            tensor_shape=(3, elements), dequant_dtype=torch.float32,
        )
        original = weight.as_subclass(torch.Tensor).clone()
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            decoded = decode_gguf_tensor(weight, dtype=dtype)
            reference = expected.to(dtype)
            if not torch.isfinite(reference).all():
                raise ValueError(f"{tensor.name}: nonfinite reference values")
            # Request float32 decode explicitly to match the independent
            # reference, then test each output conversion without tolerances.
            torch.testing.assert_close(decoded, reference, rtol=0, atol=0)
            result["max_decode_error"] = max(
                result["max_decode_error"],
                (decoded.float() - reference.float()).abs().max().item(),
            )
            rows = torch.tensor([2, 0, 2, 1])
            torch.testing.assert_close(
                decode_gguf_rows(weight, rows, dtype=dtype), reference[rows],
                rtol=0, atol=0,
            )
        linear = GGUFOps.Linear(elements, 3, bias=False, dtype=torch.float32)
        embedding = GGUFOps.Embedding(3, elements, dtype=torch.float32)
        linear.load_state_dict({"weight": weight})
        embedding.load_state_dict({"weight": weight})
        inputs = torch.linspace(-0.75, 1.25, 2 * elements).reshape(2, elements)
        tokens = torch.tensor([[2, 0, 2, 1]])
        torch.testing.assert_close(
            linear(inputs), torch.nn.functional.linear(inputs, expected), rtol=0, atol=0,
        )
        torch.testing.assert_close(
            embedding(tokens, out_dtype=torch.float32), expected[tokens], rtol=0, atol=0,
        )
        torch.testing.assert_close(weight.as_subclass(torch.Tensor), original, rtol=0, atol=0)
        result["verified_tensors"] += 1
        result["verified_blocks"] += len(indices)
    result["sample_sha256"] = digest.hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--load-as", choices=("diffusion", "text"), help="Also run the ordinary state-dict loader")
    options = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        results = [verify_file(path, load_as=options.load_as) for path in options.paths]
    sys.stdout.write(json.dumps(results, indent=2) + "\n")
    if any(result["unsupported"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
