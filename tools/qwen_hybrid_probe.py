"""Isolated actual-Qwen CPU-prefix/GPU-suffix experiment; no library changes."""

import argparse
import copy
import ctypes
import dataclasses
import glob
import json
import resource
import statistics
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--cpu-layers", type=int, default=8)
    parser.add_argument("--cpu-fp32", action="store_true")
    parser.add_argument("--kv-bf16", action="store_true")
    parser.add_argument("--sync-diagnostic", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--prefill-fp32-linear", action="store_true")
    parser.add_argument("--cpu-matvec", type=Path)
    parser.add_argument("--check-matvec", action="store_true")
    parser.add_argument("--split-suffix", action="store_true")
    parser.add_argument("--suffix-graphs", action="store_true")
    parser.add_argument("--validate-extra", action="store_true")
    parser.add_argument("--cache-capacity", type=int)
    parser.add_argument("--gpu-prefill-prefix", action="store_true")
    parser.add_argument("--fidelity", action="store_true")
    parser.add_argument("--room-gib", type=float)
    args = parser.parse_args()
    if not 0 <= args.cpu_layers < 36 or args.runs < 2:
        parser.error("require 0-35 CPU layers and at least two runs")
    if args.cpu_fp32 and (args.prefill_fp32_linear or args.cpu_matvec):
        parser.error("BF16 linear experiments cannot use --cpu-fp32")
    if args.suffix_graphs and not args.split_suffix or args.split_suffix and args.cpu_layers == 0:
        parser.error("--suffix-graphs requires --split-suffix with a CPU prefix")
    if args.validate_extra and not args.suffix_graphs:
        parser.error("--validate-extra requires --suffix-graphs")
    if args.gpu_prefill_prefix and (not args.split_suffix or args.cpu_fp32):
        parser.error("--gpu-prefill-prefix requires a BF16 --split-suffix")
    if args.fidelity and (
        not args.gpu_prefill_prefix or args.cpu_matvec or args.prefill_fp32_linear
        or args.cpu_layers != 8 or not args.cache_capacity
        or args.cache_capacity < 512 + args.tokens
        or not 23 <= args.tokens <= 128
    ):
        parser.error("--fidelity requires the phase-aware eight-layer split and a fixed sufficient cache capacity")

    import psutil
    import safetensors.torch as st
    import torch
    import torch.nn.functional as F
    from dinkster_inference import ops, utils
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    reservation_bytes, free_after_reservation = 0, None
    if args.room_gib is not None:
        if args.room_gib <= 0 or args.fidelity:
            parser.error("positive --room-gib is only for timed hybrid runs")
        runtime = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")
        runtime.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        assert runtime.cudaSetDevice(0) == 0
        assert runtime.cudaFree(None) == 0
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        assert runtime.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
        reservation_bytes = free.value - int(args.room_gib * 1024**3)
        assert reservation_bytes > 0
        reservation = ctypes.c_void_p()
        assert runtime.cudaMalloc(ctypes.byref(reservation), reservation_bytes) == 0
        assert runtime.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
        free_after_reservation = free.value
        assert free_after_reservation <= int(args.room_gib * 1024**3)

    torch.set_num_threads(32)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    utils.set_progress_bar_enabled(False)
    llama.tqdm = lambda it, **kw: it
    reference = json.loads((args.controls / "torch-8B-BF16-quiet.json").read_text())
    ids = reference["prompt"]
    assert len(ids) == 512
    cpu_dtype = torch.float32 if args.cpu_fp32 else torch.bfloat16
    kv_dtype = torch.bfloat16 if args.kv_bf16 else torch.float16
    started = time.perf_counter()
    model = llama.Qwen3_8B({"lm_head": True, "fixed_kv": False}, torch.bfloat16, "cpu", ops.disable_weight_init).eval()
    weights = {}
    for filename in glob.glob(str(args.controls / "models/hf/Qwen3-8B/*.safetensors")):
        weights.update(st.load_file(filename))
    weights["model.lm_head.weight"] = weights.pop("lm_head.weight")
    model.load_state_dict(weights, strict=True)
    del weights
    for i, layer in enumerate(model.model.layers):
        layer.to(device="cpu" if i < args.cpu_layers else "cuda", dtype=cpu_dtype if i < args.cpu_layers else torch.bfloat16)
    model.model.embed_tokens.to(dtype=cpu_dtype)
    model.model.norm.to("cuda")
    model.model.lm_head.to("cuda")
    if args.gpu_prefill_prefix:
        largest = max(m.weight.numel() for layer in model.model.layers[:args.cpu_layers] for m in layer.modules() if isinstance(m, torch.nn.Linear))
        prefill_weight_buffer = torch.empty(min(largest, 96 * 1024**2 // 2), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - started) * 1000
    placement = {str(i): str(next(layer.parameters()).device) for i, layer in enumerate(model.model.layers)}
    parameter_bytes = {}
    for p in model.parameters():
        key = f"{p.device.type}/{p.dtype}"
        parameter_bytes[key] = parameter_bytes.get(key, 0) + p.numel() * p.element_size()

    kernel = None
    if args.cpu_matvec:
        native = ctypes.CDLL(str(args.cpu_matvec.resolve()))
        kernel = native.qwen_bf16_matvec
        kernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        kernel.restype = ctypes.c_int
    checked = {}

    def norm_copy(module, positional):
        if positional[0].device.type == "cuda":
            state["h2d_prefix_weight_bytes"] += module.weight.numel() * module.weight.element_size()

    for i, layer in enumerate(model.model.layers[:args.cpu_layers]):
        for name, module in layer.named_modules():
            if args.gpu_prefill_prefix and isinstance(module, llama.RMSNorm):
                module.register_forward_pre_hook(norm_copy)
            if not isinstance(module, torch.nn.Linear):
                continue
            original_linear = module.forward
            label = f"{i}.{name}"

            def linear(x, module=module, original=original_linear, label=label):
                if args.gpu_prefill_prefix and x.device.type == "cuda" and not state.get("fidelity_resident"):
                    state["h2d_prefix_weight_bytes"] += module.weight.numel() * module.weight.element_size()
                    rows = prefill_weight_buffer.numel() // module.weight.shape[1]
                    outputs = []
                    for begin in range(0, module.weight.shape[0], rows):
                        host = module.weight[begin:begin + rows]
                        weight = prefill_weight_buffer[:host.numel()].view(host.shape)
                        weight.copy_(host)
                        outputs.append(F.linear(x, weight, None))
                    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
                if args.prefill_fp32_linear and x.numel() > x.shape[-1]:
                    return F.linear(x.float(), module.weight.float(), None).to(x.dtype)
                if kernel is None or x.numel() != x.shape[-1] or not x.is_contiguous() or not module.weight.is_contiguous() or x.dtype != torch.bfloat16:
                    return original(x)
                out = torch.empty((*x.shape[:-1], module.weight.shape[0]), dtype=x.dtype)
                status = kernel(x.data_ptr(), module.weight.data_ptr(), out.data_ptr(), module.weight.shape[0], x.shape[-1])
                if status:
                    return original(x)
                if args.check_matvec and label not in checked:
                    expected = F.linear(x.float(), module.weight.float()).to(x.dtype)
                    difference = (out.float() - expected.float()).abs()
                    checked[label] = {"max_abs_error": difference.max().item(), "reference_max_abs": expected.abs().max().item(), "equal_fraction": (out == expected).float().mean().item(), "finite": bool(torch.isfinite(out).all())}
                    assert checked[label]["finite"] and checked[label]["max_abs_error"] <= 0.01 * checked[label]["reference_max_abs"]
                return out

            if args.prefill_fp32_linear or kernel is not None or args.gpu_prefill_prefix:
                module.forward = linear

    graph_session = {}

    def init_cache(batch, capacity, device, dtype):
        if args.suffix_graphs and graph_session.get("capacity") == capacity:
            return list(graph_session["cache"])
        caches = []
        for i in range(36):
            key = torch.empty((batch, 8, capacity, 128), device="cpu" if i < args.cpu_layers else "cuda", dtype=kv_dtype)
            caches.append((key, torch.empty_like(key), 0))
        if args.suffix_graphs:
            graph_session.clear()
            graph_session.update(capacity=capacity, cache=caches, graphs={}, pool=torch.cuda.graph_pool_handle(), input=torch.empty((batch, 1, 4096), device="cuda", dtype=torch.bfloat16))
        return caches

    model.init_kv_cache = init_cache
    if args.cache_capacity is not None:
        if args.cache_capacity < 1:
            parser.error("--cache-capacity must be positive")
        model.cache_capacity = lambda needed, state: max(needed, args.cache_capacity)

    def attention(q, k, v, heads, mask=None, **kw):
        # Tuple KV is stored exactly in the selected dtype. SDPA requires q/k/v
        # to agree; explicitly disclose this attention activation conversion.
        out = F.scaled_dot_product_attention(q.to(k.dtype), k, v, attn_mask=None if mask is None else mask.to(k.dtype), enable_gqa=True)
        return out.to(q.dtype).transpose(1, 2).reshape(q.shape[0], -1, heads * q.shape[-1])

    state = {}
    original_forward = model.model.forward
    if args.split_suffix:
        # Two shallow views share the immutable modules. Both segments execute
        # the existing Llama2_ forward, including its cache and block loop.
        prefix, suffix = copy.copy(model.model), copy.copy(model.model)
        prefix._modules, suffix._modules = model.model._modules.copy(), model.model._modules.copy()
        prefix.layers = torch.nn.ModuleList(model.model.layers[:args.cpu_layers])
        suffix.layers = torch.nn.ModuleList(model.model.layers[args.cpu_layers:])
        prefix.config = dataclasses.replace(model.model.config, num_hidden_layers=args.cpu_layers)
        suffix.config = dataclasses.replace(model.model.config, num_hidden_layers=36 - args.cpu_layers)
        prefix.norm = None

    def split_forward(*a, **kw):
        past = kw["past_key_values"]
        position = past[0][2]
        prefix_kw = kw | {"past_key_values": past[:args.cpu_layers]}
        gpu_prefill = args.gpu_prefill_prefix and position == 0 and kw["embeds"].shape[1] > 1
        if gpu_prefill:
            x = kw["embeds"]
            state["h2d_activation_bytes"] += x.numel() * 2
            prefix_kw["embeds"] = x.to("cuda")
            prefix_kw["past_key_values"] = [(torch.empty_like(k, device="cuda"), torch.empty_like(v, device="cuda"), index) for k, v, index in past[:args.cpu_layers]]
        cpu_x, _, cpu_kv = llama.Llama2_.forward(prefix, *a, **prefix_kw)
        if gpu_prefill:
            restored = []
            for layer_index, ((host_k, host_v, _), (gpu_k, gpu_v, index)) in enumerate(zip(past[:args.cpu_layers], cpu_kv)):
                if args.fidelity:
                    before = [tensor[:, :, :index].cpu().clone() for tensor in (gpu_k, gpu_v)]
                host_k[:, :, :index].copy_(gpu_k[:, :, :index])
                host_v[:, :, :index].copy_(gpu_v[:, :, :index])
                if args.fidelity:
                    state["fidelity_transfers"].append({
                        "layer": layer_index, "position": index,
                        "key_exact": torch.equal(before[0], host_k[:, :, :index]),
                        "value_exact": torch.equal(before[1], host_v[:, :, :index]),
                        "key_max_abs": (before[0].float() - host_k[:, :, :index].float()).abs().max().item(),
                        "value_max_abs": (before[1].float() - host_v[:, :, :index].float()).abs().max().item(),
                        "dtype": str(host_k.dtype),
                    })
                state["d2h_prefix_kv_bytes"] += 2 * host_k.shape[0] * host_k.shape[1] * index * host_k.shape[3] * host_k.element_size()
                restored.append((host_k, host_v, index))
            cpu_kv = restored
            state["gpu_prefix_prefill_ms"] += (time.perf_counter() - state["prefix_start"]) * 1000
        else:
            state["cpu_ms"] += (time.perf_counter() - state["prefix_start"]) * 1000
        copy_start = time.perf_counter()
        if cpu_x.device.type == "cpu":
            state["h2d_activation_bytes"] += cpu_x.numel() * 2
        decode = args.suffix_graphs and cpu_x.shape[1] == 1 and position > 0
        if decode:
            gpu_x = graph_session["input"]
            gpu_x.copy_(cpu_x)
        else:
            gpu_x = cpu_x.to(device="cuda", dtype=torch.bfloat16)
        if args.sync_diagnostic:
            torch.cuda.synchronize()
        state["boundary_ms"] += (time.perf_counter() - copy_start) * 1000
        suffix_kw = kw | {"embeds": gpu_x, "past_key_values": past[args.cpu_layers:]}
        if not decode:
            output, _, gpu_kv = llama.Llama2_.forward(suffix, *a, **suffix_kw)
        elif position in graph_session["graphs"]:
            graph, output, gpu_kv = graph_session["graphs"][position]
            graph.replay()
            state["replays"] += 1
        else:
            capture_start = time.perf_counter()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                llama.Llama2_.forward(suffix, *a, **suffix_kw)
            torch.cuda.current_stream().wait_stream(stream)
            # TransformerBlock writes its residual output over its input. Each
            # execution must start with the CPU prefix, not the prior output.
            gpu_x.copy_(cpu_x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=graph_session["pool"]):
                output, _, gpu_kv = llama.Llama2_.forward(suffix, *a, **suffix_kw)
            gpu_x.copy_(cpu_x)
            graph.replay()
            state["h2d_activation_bytes"] += 2 * cpu_x.numel() * 2
            graph_session["graphs"][position] = (graph, output, gpu_kv)
            state["captures"] += 1
            state["capture_ms"] += (time.perf_counter() - capture_start) * 1000
        return output, None, cpu_kv + gpu_kv

    def forward(*a, **kw):
        state["gpu_aux"] = None
        state["prefix_start"] = time.perf_counter()
        result = split_forward(*a, **kw) if args.split_suffix else original_forward(*a, **kw)
        if args.sync_diagnostic:
            torch.cuda.synchronize()
        return result

    model.model.forward = forward

    def layer_inputs(module, positional, kw):
        kw["optimized_attention"] = attention
        if args.split_suffix:
            return positional, kw
        if next(module.parameters()).device.type == "cuda":
            if state["gpu_aux"] is None:
                state["cpu_ms"] += (time.perf_counter() - state["prefix_start"]) * 1000
                copy_start = time.perf_counter()
                x = kw["x"]
                state["h2d_activation_bytes"] += x.numel() * 2
                kw["x"] = x.to(device="cuda", dtype=torch.bfloat16)
                freqs = llama.rope_matrix(kw["freqs_cis"])
                mask = kw["attention_mask"]
                state["h2d_aux_bytes"] += freqs.numel() * freqs.element_size() + (0 if mask is None else mask.numel() * 2)
                state["gpu_aux"] = (None if mask is None else mask.to(device="cuda", dtype=torch.bfloat16), freqs.to("cuda"))
                if args.sync_diagnostic:
                    torch.cuda.synchronize()
                state["boundary_ms"] += (time.perf_counter() - copy_start) * 1000
            kw["attention_mask"], kw["freqs_cis"] = state["gpu_aux"]
        return positional, kw

    for layer in model.model.layers:
        layer.register_forward_pre_hook(layer_inputs, with_kwargs=True)

    data = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "torch": torch.__version__, "threads": torch.get_num_threads(), "load_ms": load_ms, "placement": placement, "parameter_bytes": parameter_bytes, "kv_dtype": str(kv_dtype), "prompt": ids, "rss_after_load": psutil.Process().memory_info().rss}
    data["reservation_bytes"] = reservation_bytes
    data["physical_free_room_bytes"] = int(args.room_gib * 1024**3) if args.room_gib else None
    data["free_after_reservation_bytes"] = free_after_reservation

    if args.fidelity:
        # This diagnostic copies tensors to CPU and never reports performance.
        data["performance_measured"] = False
        data["fidelity"] = []
        checkpoints = {0, 19, 20, 21, 22, args.tokens - 1}
        changed = ids[:-1] + [151644]
        original_scores = None
        for case, prompt in (("original", ids), ("changed", changed), ("short", ids[:256]), ("restored", ids)):
            case_data = {"case": case, "prompt": prompt, "paths": {}, "comparisons": {}}
            scores_by_path, caches_by_path = {}, {}
            # The original control history is forced on every path, including
            # changed prompts. A sampled candidate never becomes the next input.
            history = reference["128"]["tokens"][-1][:args.tokens]
            case_data["forced_history"] = history
            divergence_logits = {}
            for path in ("resident", "resident-prefill-cpu-decode", "cpu-prefill-graph-control", "staged-eager", "staged-capture", "staged-replay"):
                all_gpu_prefill = path.startswith("resident")
                args.suffix_graphs = path in ("cpu-prefill-graph-control", "staged-capture", "staged-replay")
                args.gpu_prefill_prefix = path != "cpu-prefill-graph-control"
                args.prefill_fp32_linear = path == "cpu-prefill-graph-control"
                if path in ("cpu-prefill-graph-control", "staged-capture"):
                    graph_session.clear()
                if all_gpu_prefill:
                    for layer in model.model.layers[:args.cpu_layers]:
                        layer.to("cuda")
                    model.model.embed_tokens.to("cuda")
                    cache = [(torch.empty((1, 8, args.cache_capacity, 128), device="cuda", dtype=kv_dtype), torch.empty((1, 8, args.cache_capacity, 128), device="cuda", dtype=kv_dtype), 0) for _ in range(36)]
                else:
                    cache = init_cache(1, args.cache_capacity, "cpu", cpu_dtype)
                state.update(cpu_ms=0.0, boundary_ms=0.0, h2d_activation_bytes=0, h2d_aux_bytes=0, captures=0, replays=0, capture_ms=0.0, h2d_prefix_weight_bytes=0, d2h_prefix_kv_bytes=0, gpu_prefix_prefill_ms=0.0, fidelity_transfers=[])
                scores = []
                for step in range(args.tokens):
                    state["fidelity_resident"] = path == "resident" or path == "resident-prefill-cpu-decode" and step == 0
                    token_ids = prompt if step == 0 else [history[step - 1]]
                    owner = model.model.embed_tokens.weight.device
                    embeds = model.model.embed_tokens(torch.tensor([token_ids], device=owner))
                    if path == "resident" or path == "resident-prefill-cpu-decode" and step == 0:
                        hidden, _, cache = llama.Llama2_.forward(model.model, None, embeds=embeds, past_key_values=cache)
                    else:
                        hidden, _, cache = model.model.forward(None, embeds=embeds, past_key_values=cache)
                    score = model.logits(hidden).float().cpu().flatten()
                    assert torch.isfinite(score).all()
                    scores.append(score)
                    assert [position for _, _, position in cache] == [len(prompt) + step] * 36
                    if path == "resident-prefill-cpu-decode" and step == 0:
                        restored = []
                        for layer_index, (k, v, position) in enumerate(cache[:args.cpu_layers]):
                            before_k, before_v = k[:, :, :position].cpu().clone(), v[:, :, :position].cpu().clone()
                            host_k, host_v = k.cpu(), v.cpu()
                            state["fidelity_transfers"].append({"layer": layer_index, "position": position, "key_exact": torch.equal(before_k, host_k[:, :, :position]), "value_exact": torch.equal(before_v, host_v[:, :, :position]), "key_max_abs": (before_k.float() - host_k[:, :, :position].float()).abs().max().item(), "value_max_abs": (before_v.float() - host_v[:, :, :position].float()).abs().max().item(), "dtype": str(host_k.dtype)})
                            restored.append((host_k, host_v, position))
                        cache = restored + cache[args.cpu_layers:]
                        for layer in model.model.layers[:args.cpu_layers]:
                            layer.to("cpu")
                        model.model.embed_tokens.to("cpu")
                if path == "resident":
                    for layer in model.model.layers[:args.cpu_layers]:
                        layer.to("cpu")
                    model.model.embed_tokens.to("cpu")
                case_data["paths"][path] = {"gpu_prefill_prefix": args.gpu_prefill_prefix, "prefill_fp32_linear": args.prefill_fp32_linear, "suffix_graphs": args.suffix_graphs, "argmax_tokens": [int(score.argmax()) for score in scores], "transfers": list(state["fidelity_transfers"]), "captures": state["captures"], "replays": state["replays"]}
                case_data["paths"][path]["all_transfers_exact"] = all(row["key_exact"] and row["value_exact"] for row in state["fidelity_transfers"])
                if path in ("cpu-prefill-graph-control", "staged-capture"):
                    assert state["captures"] == args.tokens - 1
                elif path == "staged-replay":
                    assert state["captures"] == 0 and state["replays"] == args.tokens - 1
                scores_by_path[path] = scores
                # Tuple KV appends at its index; prior positions remain immutable.
                # One final CPU copy can therefore compare any history prefix.
                caches_by_path[path] = [(k[:, :, :position].cpu().clone(), v[:, :, :position].cpu().clone(), position) for k, v, position in cache]
            for left, right in (("resident", "resident-prefill-cpu-decode"), ("resident-prefill-cpu-decode", "staged-eager"), ("resident", "staged-eager"), ("cpu-prefill-graph-control", "staged-eager"), ("staged-eager", "staged-capture"), ("staged-eager", "staged-replay")):
                rows = []
                for step, (a, b) in enumerate(zip(scores_by_path[left], scores_by_path[right])):
                    av, ai = a.topk(2)
                    bv, bi = b.topk(2)
                    rounded = av[0].to(torch.bfloat16)
                    ulp = torch.nextafter(rounded, torch.tensor(float("inf"), dtype=torch.bfloat16)).float() - rounded.float()
                    rows.append({"step": step, "logits_exact": torch.equal(a, b), "max_abs": (a - b).abs().max().item(), "argmax_equal": a.argmax().item() == b.argmax().item(), "left_argmax": a.argmax().item(), "right_argmax": b.argmax().item(), "left_top2": ai.tolist(), "left_scores": av.tolist(), "left_margin": (av[0] - av[1]).item(), "left_top1_bf16_ulp": ulp.item(), "right_top2": bi.tolist(), "right_scores": bv.tolist(), "right_margin": (bv[0] - bv[1]).item()})
                first_argmax = next((row["step"] for row in rows if not row["argmax_equal"]), None)
                first_logits = next((row["step"] for row in rows if not row["logits_exact"]), None)
                selected_steps = set(checkpoints)
                for divergence in (first_logits, first_argmax):
                    if divergence is not None:
                        selected_steps.update(range(max(0, divergence - 1), min(args.tokens, divergence + 2)))
                        divergence_logits[f"{left} vs {right}/{divergence}"] = {"left": scores_by_path[left][divergence], "right": scores_by_path[right][divergence]}
                kv_rows = []
                for step in sorted(selected_steps):
                    position = len(prompt) + step
                    for layer_index, (a, b) in enumerate(zip(caches_by_path[left], caches_by_path[right])):
                        assert a[2] == b[2]
                        ak, av = a[0][:, :, :position], a[1][:, :, :position]
                        bk, bv = b[0][:, :, :position], b[1][:, :, :position]
                        kv_rows.append({"step": step, "layer": layer_index, "position": position, "key_exact": torch.equal(ak, bk), "value_exact": torch.equal(av, bv), "key_max_abs": (ak.float() - bk.float()).abs().max().item(), "value_max_abs": (av.float() - bv.float()).abs().max().item()})
                case_data["comparisons"][left + " vs " + right] = {"first_different_logits": first_logits, "first_different_argmax": first_argmax, "logits": rows, "kv": kv_rows}
            logits_path = args.output.with_name(args.output.stem + f"-{case}-divergence-logits.pt")
            torch.save(divergence_logits, logits_path)
            case_data["full_divergence_logits"] = str(logits_path)
            if case in ("original", "restored"):
                case_data["resident_matches_saved_history"] = case_data["paths"]["resident"]["argmax_tokens"] == history
            if case == "original":
                original_scores = scores_by_path
            elif case == "restored":
                case_data["restored_original_logit_max_abs"] = {path: max((a - b).abs().max().item() for a, b in zip(original_scores[path], values)) for path, values in scores_by_path.items()}
            else:
                case_data["changed_first_logit_max_abs"] = {path: (original_scores[path][0] - values[0]).abs().max().item() for path, values in scores_by_path.items()}
            data["fidelity"].append(case_data)
            args.output.write_text(json.dumps(data, indent=2) + "\n")
        return

    def generate(n):
        state.update(cpu_ms=0.0, boundary_ms=0.0, h2d_activation_bytes=0, h2d_aux_bytes=0, captures=0, replays=0, capture_ms=0.0, h2d_prefix_weight_bytes=0, d2h_prefix_kv_bytes=0, gpu_prefix_prefill_ms=0.0)
        callbacks, callback_times = [], []
        torch.cuda.synchronize()
        start = time.perf_counter()

        def callback(tokens):
            callbacks.append(list(tokens))
            callback_times.append((time.perf_counter() - start) * 1000)

        with stream_generated_tokens(callback):
            embeds = model.model.embed_tokens(torch.tensor([ids]))
            tokens = model.generate(embeds=embeds, max_length=n, do_sample=False, stop_tokens=[], execution_dtype=cpu_dtype)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - start) * 1000
        return {"wall_ms": wall_ms, "first_token_ms": callback_times[0], "decode_ms": callback_times[-1] - callback_times[0], "tokens": tokens, "callbacks_exact": callbacks == [tokens[:i + 1] for i in range(len(tokens))], "callback_times_ms": callback_times, "cpu_prefix_ms": state["cpu_ms"], "boundary_ms": state["boundary_ms"], "h2d_activation_bytes": state["h2d_activation_bytes"], "h2d_aux_bytes": state["h2d_aux_bytes"], "d2h_token_bytes": 8 * len(tokens), "rss": psutil.Process().memory_info().rss, "cuda_allocated": torch.cuda.memory_allocated(), "cuda_peak_reserved": torch.cuda.max_memory_reserved(), "exact_original_python": tokens == reference["128"]["tokens"][-1][:n], "captures": state["captures"], "replays": state["replays"], "capture_ms": state["capture_ms"], "h2d_prefix_weight_bytes": state["h2d_prefix_weight_bytes"], "d2h_prefix_kv_bytes": state["d2h_prefix_kv_bytes"], "gpu_prefix_prefill_ms": state["gpu_prefix_prefill_ms"]}

    for n in dict.fromkeys((1, args.tokens)):
        rows = []
        for _ in range(args.runs):
            row = generate(n)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k not in ("tokens", "callback_times_ms")}), flush=True)  # noqa: T201
            data[str(n)] = {"runs": rows, "warm_median_ms": statistics.median(r["wall_ms"] for r in rows[1:]) if len(rows) > 1 else None}
            data["host_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            data["matvec_checks"] = checked
            args.output.write_text(json.dumps(data, indent=2))
    if args.trace:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
            generate(args.tokens)
        prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
    if args.validate_extra:
        changed = list(reference["prompt"])
        changed[-1] = 151644
        data["validation"] = []
        for label, ids in (("short-prompt", reference["prompt"][:256]), ("changed-prompt", changed), ("original-after-changed", reference["prompt"])):
            args.suffix_graphs = False
            eager = generate(8)
            args.suffix_graphs = True
            captured = generate(8)
            replayed = generate(8)
            assert eager["tokens"] == captured["tokens"] == replayed["tokens"]
            assert eager["callbacks_exact"] and captured["callbacks_exact"] and replayed["callbacks_exact"]
            data["validation"].append({"case": label, "prompt": ids, "eager": eager, "captured": captured, "replayed": replayed, "exact_eager": True})
            args.output.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
