"""Whether the matrices of a LoRA file loaded the way the hook LoRA node loads it are inference tensors (CPU).

The node's execute runs inside torch.inference_mode() (the pack exports its nodes through
inference_nodes) and calls utils.load_torch_file(path, safe_load=True). Both of the
library's safetensors readers are tried, in and outside inference mode, and the hook the
library builds from the loaded weights is checked for carrying the same tensor objects.
"""
import json
import sys
import tempfile
from pathlib import Path

import torch

assert torch.cuda.device_count() == 0, "hide the GPU for this check"

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

import safetensors.torch

import dinkster_inference.hooks as hooks
import dinkster_inference.memory_management as memory_management
import dinkster_inference.utils as utils

state = {"diffusion_model.blocks.0.attn.to_q.lora_up.weight": torch.randn(64, 16),
         "diffusion_model.blocks.0.attn.to_q.lora_down.weight": torch.randn(16, 64),
         "diffusion_model.blocks.0.attn.to_q.alpha": torch.tensor(16.0)}


def describe(weights):
    matrices = [t for k, t in weights.items() if k.endswith(".weight")]
    group = hooks.create_hook_lora(weights, 1.0, 0.0)
    carried = [t for hook in group.hooks for t in hook.weights.values()]
    return {"matrices": len(matrices), "inference_tensors": sum(t.is_inference() for t in matrices),
            "hook_carries_the_same_objects": all(any(t is c for c in carried) for t in matrices)}


report = {"torch": torch.__version__}
with tempfile.TemporaryDirectory() as directory:
    path = str(Path(directory, "lora.safetensors"))
    safetensors.torch.save_file(state, path)
    for reader, aimdo in (("safetensors.safe_open, the reader without AIMDO", False), ("load_safetensors, the reader with AIMDO", True)):
        memory_management.aimdo_enabled = aimdo
        for scope, mode in (("inside inference mode, as the node runs", torch.inference_mode), ("outside inference mode", torch.enable_grad)):
            try:
                with mode():
                    weights = utils.load_torch_file(path, safe_load=True)
                    report[f"{reader} | {scope}"] = describe(weights)
                del weights
            except Exception as error:
                report[f"{reader} | {scope}"] = f"{type(error).__name__}: {str(error)[:160]}"
    memory_management.aimdo_enabled = False
json.dump(report, sys.stdout, indent=1)
