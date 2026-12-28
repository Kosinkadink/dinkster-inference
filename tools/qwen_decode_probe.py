"""Isolated Qwen3 experiment using the actual inference modules and matched prompt.

No library defaults change. The graph session owns request buffers and must not
outlive a resident, unpatched model. Dynamic placement uses the library path.
"""

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "fixed", "graph", "position-graphs", "torch-graph", "aimdo", "aimdo-block"])
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--budget-gib", type=float)
    parser.add_argument("--force-fallback", action="store_true")
    parser.add_argument("--validate-extra", action="store_true")
    parser.add_argument("--torch-rope", action="store_true")
    parser.add_argument("--logit-check", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--disable-graphs", action="store_true")
    parser.add_argument("--attribute-transfers", action="store_true")
    parser.add_argument("--host-embedding", action="store_true")
    parser.add_argument("--head-chunk-rows", type=int, default=0)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must include at least one warmup and one measured run")
    dynamic = args.mode.startswith("aimdo")
    if dynamic:
        os.environ["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"

    import torch
    import torch.nn.functional as F
    import safetensors.torch as st
    import comfy_kitchen as ck

    if dynamic:
        import comfy_aimdo.control as aimdo
        assert aimdo.init("cuda") and aimdo.init_device(0)
        import dinkster_inference.ldm.wan.model_animate2  # noqa: F401
        from dinkster_inference import memory_management, model_management as mm, model_patcher
    from dinkster_inference import ops, utils, model_prefetch
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    if args.disable_graphs:
        model_prefetch.args.disable_cuda_graphs = True
    torch.set_grad_enabled(False)
    utils.set_progress_bar_enabled(False)
    llama.tqdm = lambda it, **kwargs: it
    controls = json.loads((args.controls / "torch-8B-BF16-quiet.json").read_text())
    ids = controls["prompt"]
    assert len(ids) == 512
    config = {"lm_head": True, "fixed_kv": args.mode not in ("baseline", "aimdo", "position-graphs")}
    started = time.perf_counter()
    model = llama.Qwen3_8B(config, torch.bfloat16, "cpu" if dynamic else "cuda", ops.manual_cast if dynamic else ops.disable_weight_init).eval()
    if args.mode == "aimdo-block":
        model.model.graph_dynamic_vbar_blocks = True
        model.model.prefetch_dynamic_vbars = True
        model.get_dynamic_vram__units = model.model.get_dynamic_vram__units
    weights = {}
    for f in glob.glob(str(args.controls / "models/hf/Qwen3-8B/*.safetensors")):
        weights.update(st.load_file(f))
    weights["model.lm_head.weight"] = weights.pop("lm_head.weight")
    model.load_state_dict(weights, strict=True)
    del weights
    transfer_bytes = {}
    transfer_scope = ["other"]
    if args.attribute_transfers and dynamic:
        original_cast = ops.cast_modules_with_vbar
        original_gather = mm.cast_to_gathered
        names = {id(m): name for name, m in model.named_modules()}
        def attributed_cast(modules, *a, **kw):
            previous = transfer_scope[0]
            transfer_scope[0] = ",".join(names[id(m)] for m in modules)
            try:
                return original_cast(modules, *a, **kw)
            finally:
                transfer_scope[0] = previous
        def attributed_gather(tensors, r, *a, r2=None, **kw):
            if any(dest is not None and dest.device.type == "cuda" for dest in (r, r2)):
                size = sum(t.numel() * t.element_size() for t in tensors if t is not None and t.device.type == "cpu")
                key = transfer_scope[0]
                transfer_bytes[key] = transfer_bytes.get(key, 0) + size
            return original_gather(tensors, r, *a, r2=r2, **kw)
        ops.cast_modules_with_vbar = attributed_cast
        mm.cast_to_gathered = attributed_gather
    if args.host_embedding:
        if not dynamic:
            parser.error("--host-embedding requires a dynamic placement mode")
        original_host_rows = model.model.embed_tokens.host_rows
        def host_rows(input, out_dtype=None):
            size = input.numel() * model.model.embed_tokens.weight.shape[1] * model.model.embed_tokens.weight.element_size()
            transfer_bytes["embedding_rows"] = transfer_bytes.get("embedding_rows", 0) + size
            return original_host_rows(input, out_dtype=out_dtype)
        model.model.embed_tokens.host_rows = host_rows
        model.model.embed_tokens.forward = host_rows
    if args.head_chunk_rows:
        if not dynamic or not args.host_embedding or args.head_chunk_rows < 1:
            parser.error("--head-chunk-rows requires dynamic placement, --host-embedding and positive rows")
        # Keep only a bounded transfer buffer on device. The immutable BF16 head
        # stays pinned on host; the model still computes every output logit.
        head = model.model.lm_head
        original_logits = model.logits
        host_head = head.weight.detach().pin_memory()
        head_buffer = torch.empty((min(args.head_chunk_rows, host_head.shape[0]), host_head.shape[1]), dtype=host_head.dtype, device="cuda")
        def chunked_logits(x):
            x = x[:, -1:]
            chunks = []
            for begin in range(0, host_head.shape[0], head_buffer.shape[0]):
                rows = host_head[begin:begin + head_buffer.shape[0]]
                weight = head_buffer[:rows.shape[0]]
                weight.copy_(rows, non_blocking=True)
                transfer_bytes["chunked_head"] = transfer_bytes.get("chunked_head", 0) + rows.numel() * rows.element_size()
                chunks.append(F.linear(x, weight))
            return torch.cat(chunks, dim=-1)
        model.logits = chunked_logits
        model.get_dynamic_vram__modules = lambda: [*model.model.layers, model.model.norm]
    if dynamic:
        memory_management.aimdo_enabled = True
        patcher = model_patcher.ModelPatcherDynamic(model, torch.device("cuda", 0), torch.device("cpu"))
        if args.budget_gib is not None:
            # AIMDO's test budget changes this process's device, never the host.
            aimdo.set_simple_vram_headroom(torch.cuda.get_device_properties(0).total_memory - int(args.budget_gib * 1024**3))
        mm.load_models_gpu([patcher])
        patcher.acquire_prompt_ref()
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - started) * 1000
    prompt = torch.tensor([ids], device="cuda")
    native_flash = ck.flash_attention_decode
    native_rope = ck.apply_rope_split_half
    if args.torch_rope:
        from comfy_kitchen.backends.eager.rope import apply_rope_split_half
        ck.apply_rope_split_half = apply_rope_split_half
    if args.force_fallback:
        ck.flash_attention_decode_is_available = lambda device: False
    if args.mode == "torch-graph":
        # Same FixedKV storage/write path, replacing CK's variable-length decode
        # attention with masked, full-capacity PyTorch SDPA. Zero unused values
        # prevent NaNs in an implementation that loads masked slots.
        def torch_attention(q, k, v, lengths):
            slots = torch.arange(k.shape[1], device=q.device)
            mask = slots.view(1, 1, 1, -1) < lengths.view(-1, 1, 1, 1)
            return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, enable_gqa=True).transpose(1, 2).contiguous()
        ck.flash_attention_decode = torch_attention
        original_init_cache = model.model.init_kv_cache
        def zero_cache(*a, **kw):
            caches = original_init_cache(*a, **kw)
            for kv in caches:
                if isinstance(kv, llama.FixedKV):
                    kv.key.zero_()
                    kv.value.zero_()
            return caches
        model.model.init_kv_cache = zero_cache

    stage_events = []
    original_prefill = model.prefill
    original_forward = model.model.forward
    if args.profile:
        def timed(call, stage):
            def wrapper(*a, **kw):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                result = call(*a, **kw)
                end.record()
                stage_events.append((stage, begin, end))
                return result
            return wrapper
        # prefill calls model.forward too; count forward by sequence length.
        def profiled_forward(*a, **kw):
            stage = "prefill" if kw["embeds"].shape[1] > 1 else "decode"
            return timed(original_forward, stage)(*a, **kw)
        model.model.forward = profiled_forward

    class GraphSession:
        def __init__(self):
            if dynamic or any(getattr(m, "_v", None) is not None for m in model.modules()):
                raise ValueError("whole-model capture requires stable resident weights")
            self.caches = model.init_kv_cache(1, 640, prompt.device, torch.bfloat16)
            if not all(type(kv) is llama.FixedKV for kv in self.caches):
                raise ValueError("fixed KV unavailable; use the normal generate fallback")
            for kv in self.caches:
                kv.key.zero_()
                kv.value.zero_()
            self.tokens = torch.empty((128, 1), dtype=torch.long, device="cuda")
            self.token = torch.empty((1, 1), dtype=torch.long, device="cuda")
            self.step = torch.ones((1,), dtype=torch.long, device="cuda")
            self.rope = llama.rope_matrix(model.model.compute_freqs_cis(torch.arange(640, device="cuda").unsqueeze(0), "cuda"))
            self.graph = torch.cuda.CUDAGraph()
            self.prefill(128)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.decode()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.prefill(128)
            with torch.cuda.graph(self.graph, stream=stream):
                self.decode()
            torch.cuda.synchronize()
            self.graphs = [self.graph] * 127
            self.prompt_length = None

        def prefill(self, n):
            for kv in self.caches:
                kv.index = 0
            self.caches[0].seqlen.zero_()
            self.step.fill_(1)
            x, _, _ = model.prefill(model.model.embed_tokens(prompt), self.caches)
            self.token.copy_(model.logits(x)[:, -1].argmax(-1, keepdim=True))
            self.tokens[0].copy_(self.token[0])

        def decode(self):
            # Device-side seqlen selects RoPE before forward advances the cache.
            rotary = self.rope.index_select(2, self.caches[0].seqlen.long())
            x, _, _ = model.model.forward(None, embeds=model.model.embed_tokens(self.token), past_key_values=self.caches, freqs_cis=rotary)
            self.token.copy_(model.logits(x)[:, -1].argmax(-1, keepdim=True))
            self.tokens.index_copy_(0, self.step, self.token)
            self.step.add_(1)

        def generate(self, n, streaming=False):
            if not 1 <= n <= 128 or prompt.shape[1] + n > 640 or (self.prompt_length is not None and prompt.shape[1] != self.prompt_length):
                return normal(n)
            self.prefill(n)
            observed = []
            if streaming:
                observed.append(int(self.token.item()))
                llama.report_generated_tokens(observed)
            if args.profile:
                decode_begin, decode_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                decode_begin.record()
            for graph in self.graphs[:n - 1]:
                graph.replay()
                if streaming:
                    observed.append(int(self.token.item()))
                    llama.report_generated_tokens(observed)
            if args.profile:
                decode_end.record()
                stage_events.append(("decode", decode_begin, decode_end))
            output = self.tokens[:n, 0].tolist()
            if streaming:
                assert observed == output
            return output

    class PositionGraphSession(GraphSession):
        """Keep the original sliced-cache SDPA geometry, one graph per position."""
        def __init__(self):
            self.caches = model.init_kv_cache(1, 640, prompt.device, torch.bfloat16)
            self.tokens = torch.empty((128, 1), dtype=torch.long, device="cuda")
            self.token = torch.empty((1, 1), dtype=torch.long, device="cuda")
            self.prompt_length = 512
            # Warm all shapes through the unchanged model before capturing them.
            normal(128)
            self.prefill(128)
            self.graphs = []
            stream = torch.cuda.Stream()
            pool = torch.cuda.graph_pool_handle()
            stream.wait_stream(torch.cuda.current_stream())
            for step in range(1, 128):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, pool=pool):
                    x, _, self.caches = model.model.forward(None, embeds=model.model.embed_tokens(self.token), past_key_values=self.caches)
                    self.token.copy_(model.logits(x)[:, -1].argmax(-1, keepdim=True))
                    self.tokens[step].copy_(self.token[0])
                    del x
                graph.replay()
                self.graphs.append(graph)
            torch.cuda.synchronize()

        def prefill(self, n):
            self.caches = [(key, value, 0) for key, value, _ in self.caches]
            x, _, self.caches = model.prefill(model.model.embed_tokens(prompt), self.caches)
            self.token.copy_(model.logits(x)[:, -1].argmax(-1, keepdim=True))
            self.tokens[0].copy_(self.token[0])

    def normal(n):
        return model.generate(embeds=model.model.embed_tokens(prompt), do_sample=False, max_length=n, stop_tokens=[], execution_dtype=torch.bfloat16)

    setup_ms = 0
    session = None
    fallback_reason = None
    if args.mode in ("graph", "torch-graph", "position-graphs"):
        begin = time.perf_counter()
        try:
            session = PositionGraphSession() if args.mode == "position-graphs" else GraphSession()
        except ValueError as error:
            fallback_reason = str(error)
        setup_ms = (time.perf_counter() - begin) * 1000
    graph_counts = {"capture": 0, "replay": 0}
    # Count the existing block-level graph path, including capture and cleanup.
    original_graph = torch.cuda.CUDAGraph
    if args.mode == "aimdo-block":
        class CountGraph(original_graph):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                graph_counts["capture"] += 1

            def replay(self):
                graph_counts["replay"] += 1
                return super().replay()
        torch.cuda.CUDAGraph = CountGraph

    data = {"mode": args.mode, "stream": args.stream, "load_ms": load_ms, "graph_setup_ms": setup_ms, "fallback_reason": fallback_reason, "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(), "prompt": ids, "config": config, "profile": args.profile, "torch_rope": args.torch_rope, "budget_gib": args.budget_gib}
    data["arguments"] = sys.argv[1:]
    if dynamic:
        data["dynamic_config"] = {"blocks": sum(getattr(layer, "_v_block", None) is not None for layer in model.model.layers), "streams": mm.NUM_STREAMS, "malloc_graph": model_prefetch.malloc_graph_enabled(prompt.device)}
    for n in (1, 128):
        rows = []
        for run in range(args.runs):
            stage_events.clear()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            callbacks = []
            previous_graph_counts = graph_counts.copy()
            transfer_bytes.clear()
            with stream_generated_tokens(lambda tokens: callbacks.append(tokens[-1])):
                out = session.generate(n, args.stream) if session else normal(n)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - begin) * 1000
            stages = {name: sum(b.elapsed_time(e) for s, b, e in stage_events if s == name) for name in ("prefill", "decode")}
            expected = controls[str(n)]["tokens"][-1]
            mismatch = next((i for i, (a, b) in enumerate(zip(out, expected)) if a != b), None)
            row = {"wall_ms": elapsed, "tokens": out, "exact_control": out == expected, "first_mismatch": mismatch, "stage_gpu_ms": stages, "allocated": torch.cuda.memory_allocated(), "peak_allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.memory_reserved(), "callbacks": callbacks}
            row["block_graphs"] = {key: graph_counts[key] - previous_graph_counts[key] for key in graph_counts}
            row["host_to_device_weight_bytes"] = transfer_bytes.copy()
            if dynamic:
                row["cast_buffer_bytes"] = [buffer.size() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values()]
            rows.append(row)
            print(json.dumps({"n": n, "run": run, **{k: v for k, v in row.items() if k not in ("tokens", "callbacks", "host_to_device_weight_bytes")}}), flush=True)  # noqa: T201
        data[str(n)] = {"runs": rows, "warm_median_ms": statistics.median(r["wall_ms"] for r in rows[1:])}
    if args.validate_extra and session:
        checks = []
        original_prompt = prompt.clone()
        for label, length, output_length in (("short-output", 512, 7), ("output-fallback", 512, 129), ("short-prompt", 256, 128), ("changed-prompt", 512, 128)):
            prompt = original_prompt[:, :length].clone()
            if label == "changed-prompt":
                prompt[0, 10] = ids[11]
            reference = normal(output_length)
            observed = []
            with stream_generated_tokens(lambda tokens: observed.append(tokens[-1])):
                actual = session.generate(output_length, True)
            checks.append({"case": label, "tokens": actual, "reference": reference, "exact": actual == reference, "stream_exact": actual == observed})
        data["extra_checks"] = checks
        prompt = original_prompt
    if args.validate_extra and args.head_chunk_rows:
        checks = []
        original_prompt = prompt.clone()
        chunked = model.logits
        for label, length, n in (("short-output", 512, 7), ("short-prompt", 256, 7), ("changed-prompt", 512, 128)):
            prompt = original_prompt[:, :length].clone()
            if label == "changed-prompt":
                prompt[0, 10] = ids[11]
            model.logits = original_logits
            reference = normal(n)
            model.logits = chunked
            observed = []
            with stream_generated_tokens(lambda tokens: observed.append(tokens[-1])):
                actual = normal(n)
            checks.append({"case": label, "reference": reference, "tokens": actual, "exact": actual == reference, "stream_exact": actual == observed})
        data["extra_checks"] = checks
        prompt = original_prompt
    if args.logit_check:
        logits_by_cache = {}
        for fixed in (False, True):
            model.model.fixed_kv = fixed
            caches = model.init_kv_cache(1, 640, prompt.device, torch.bfloat16)
            x, _, caches = model.prefill(model.model.embed_tokens(prompt), caches)
            for token in controls["128"]["tokens"][-1][:101]:
                x, _, caches = model.model.forward(None, embeds=model.model.embed_tokens(torch.tensor([[token]], device=prompt.device)), past_key_values=caches)
            logits = model.logits(x)[0, -1].float()
            logits_by_cache[str(fixed)] = logits.clone()
        data["teacher_forced_102"] = {"max_abs_logits": (logits_by_cache["False"] - logits_by_cache["True"]).abs().max().item(), "paths": {key: {"ids": val.topk(8).indices.tolist(), "logits": val.topk(8).values.tolist()} for key, val in logits_by_cache.items()}}
    if dynamic:
        vbars = {id(m._v[0]): m._v[0] for m in model.modules() if getattr(m, "_v", None) is not None}
        data["vbars"] = [{"max_size": v.max_size, "loaded_size": v.loaded_size(), "watermark": v.get_watermark()} for v in vbars.values()]
    if args.trace:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            traced_tokens = normal(128)
        data["trace_tokens"] = traced_tokens
        prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
        args.output.with_suffix(".profile.txt").write_text(prof.key_averages().table(sort_by="self_device_time_total", row_limit=40))
        data["memcpy_events"] = [{"name": event.name, "duration_us": event.device_time_total} for event in prof.events() if event.device_type.name == "CUDA" and "memcpy" in event.name.lower()]
        data["profile_ops"] = [{"name": event.key, "count": event.count, "self_cpu_us": event.self_cpu_time_total, "cpu_us": event.cpu_time_total, "self_device_us": event.self_device_time_total} for event in prof.key_averages()]
    data["block_graphs"] = graph_counts
    data["thermal"] = subprocess.check_output(["nvidia-smi", "--id=GPU-66e690fe-c321-d3f3-5192-17a757c711f5", "--query-gpu=temperature.gpu,temperature.memory,power.draw,clocks.sm,clocks.mem,memory.used", "--format=csv"], text=True)
    args.output.write_text(json.dumps(data, indent=2))
    ck.flash_attention_decode = native_flash
    ck.apply_rope_split_half = native_rope
    torch.cuda.CUDAGraph = original_graph
    model.model.forward = original_forward
    model.prefill = original_prefill
    model_prefetch.cleanup_prefetch_queues()


if __name__ == "__main__":
    main()
