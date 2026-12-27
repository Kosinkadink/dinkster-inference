"""Registers a governor through inference #373's hook that changes nothing and records what
each of the three calls is handed, and what runtime #22's streamer would take to stream."""
import json

import torch

calls = {"get_free": 0, "free_memory": [], "streamer_attach": []}


def _outermost_block(root, module_name):
    parts = module_name.split(".")
    node = root
    for i, part in enumerate(parts[:-1]):
        node = getattr(node, part)
        if isinstance(node, (torch.nn.ModuleList, torch.nn.Sequential)) and parts[i + 1].isdigit():
            return ".".join(parts[: i + 2])
    return None


def offloaded_as_the_streamer_sees_them(patcher):
    """The selection of runtime #22's `DinksterPyTorchStreamer._offloaded`: parameters on the
    CPU of modules that cast their weights, inside a repeated block."""
    root = patcher.get_model_object("diffusion_model")
    blocks, nbytes, meta, cast_modules, modules = set(), 0, 0, 0, 0
    for module_name, module in root.named_modules():
        if not module._parameters:
            continue
        modules += 1
        if not getattr(module, "comfy_cast_weights", False):
            continue
        cast_modules += 1
        block = _outermost_block(root, module_name)
        if block is None:
            continue
        for param in module._parameters.values():
            if param is not None and param.device.type == "cpu":
                blocks.add(block)
                data = param._qdata if hasattr(param, "_qdata") else param.data
                nbytes += data.numel() * data.element_size()
            elif param is not None and param.device.type == "meta":
                meta += 1
    return {"blocks": len(blocks), "bytes": nbytes, "meta_params": meta, "cast_modules": cast_modules, "modules_with_params": modules}


def install(mm):
    def get_free(device, mem_free_total, mem_free_torch):
        calls["get_free"] += 1
        return mem_free_total, mem_free_torch

    def free_memory(memory_short, device):
        calls["free_memory"].append({"memory_short": int(memory_short), "device": str(device)})

    def streamer_attach(loaded_model, lowvram_model_memory):
        patcher = loaded_model.model
        entry = {
            "patcher": type(patcher).__name__,
            "dynamic": bool(patcher.is_dynamic()) if hasattr(patcher, "is_dynamic") else False,
            "lowvram_model_memory": float(lowvram_model_memory),
            "loaded_size": int(patcher.loaded_size()),
            "model_size": int(patcher.model_size()),
            "streamer_would_take": offloaded_as_the_streamer_sees_them(patcher),
        }
        calls["streamer_attach"].append(entry)
        print("GOVERNOR streamer_attach " + json.dumps(entry), flush=True)

    mm.register_external_cuda_governor(get_free, free_memory, streamer_attach)


def report():
    return {"get_free_calls": calls["get_free"], "free_memory_calls": calls["free_memory"], "streamer_attach_calls": calls["streamer_attach"]}
