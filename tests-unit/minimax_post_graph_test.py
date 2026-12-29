"""CPU replay controls; these do not qualify CUDA allocation or peer ordering."""

import asyncio
import contextlib
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode

from dinkster_inference.cli_args import args as cli_args

cli_args.cpu = True

from dinkster_inference import graph_memory, model_management, model_prefetch, patcher_extension, sampler_helpers
from dinkster_inference.ldm.minimax import model, sequence_split
from dinkster_inference.model_patcher import ModelPatcher


class _CudaRows(torch.Tensor):
    @property
    def device(self):
        return torch.device("cuda", 0)


@pytest.mark.parametrize("failure", [None, "capture", "replay"])
def test_post_exchange_refreshes_live_inputs_and_retires_changed_graphs(monkeypatch, failure):
    """A real block's tail sees new values, weights, segments and row counts."""
    captures = []
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    state = graph_memory.GraphState()
    state.job = SimpleNamespace(queues_on=lambda stream: None)
    token = graph_memory.EXECUTION.set(state)
    residency = [0]

    class Tape(TorchFunctionMode):
        def __init__(self, graph):
            self.graph = graph

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = func(*args, **kwargs)
            if isinstance(result, torch.Tensor):
                self.graph.tape.append((func, args, kwargs, result))
            return result

    class Graph:
        def __init__(self):
            self.tape = []
            self.resets = 0
            self.replays = 0
            captures.append(self)

        def replay(self):
            self.replays += 1
            for func, args, kwargs, destination in self.tape:
                destination.copy_(func(*args, **kwargs))

        def reset(self):
            self.resets += 1
            self.tape.clear()

    @contextlib.contextmanager
    def capture(graph, **kwargs):
        fixed = state.resources.h3_post_bindings[torch.device("cuda", 0)]["inputs"][0]
        saved = fixed.clone()
        with Tape(graph):
            yield
        # Native capture records the writes; it does not execute the tail yet.
        fixed.copy_(saved)

    def attend(q, k, v, heads, **kwargs):
        q, k, v = (item.tensor for item in (q, k, v))
        result = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return result.transpose(1, 2).flatten(2)

    monkeypatch.setattr(model, "optimized_attention", attend)
    monkeypatch.setattr(model_prefetch, "diffusion_graphs_enabled", lambda: True)
    monkeypatch.setattr(model_prefetch, "diffusion_graph_layout_compatible", lambda blocks: True)
    monkeypatch.setattr(sequence_split.sequence_split, "_on_device", lambda blocks, device: True)
    monkeypatch.setattr(model_prefetch, "fault_graph_blocks", lambda *args: list(residency))
    monkeypatch.setattr(model_prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(model_management, "current_stream", lambda device: stream)
    monkeypatch.setattr(model_management, "synchronize", lambda: None)
    monkeypatch.setattr(model_management, "in_training", False)
    monkeypatch.setattr(model_prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    block = model.DiTBlock(8, 2, 4, 12, 8, 1e-6, 1e-6,
                           dtype=torch.float32, device="cpu", operations=torch.nn)
    block._v_block = "resident"
    root = torch.nn.Module()
    root.diffusion_model = torch.nn.Module()
    root.diffusion_model.blocks = torch.nn.ModuleList([block])
    cpu = torch.device("cpu")
    split = sequence_split.SequenceSplit("ring", torch.add, None)
    patcher, _ = split.install(ModelPatcher(root, cpu, cpu), {"double_block": [block]})
    sampler_helpers.prepare_model_patcher(patcher, {}, patcher.model_options)
    run_context = sequence_split.sequence_split.SequenceRun(split, {cpu: patcher}, None)
    options = {**patcher.model_options["transformer_options"], sequence_split.RUN: run_context,
               "_h3_post_exchange": sequence_split._post_exchange}
    generator = torch.Generator().manual_seed(91)

    def run(rows=5, segment_row=1, root=block):
        x = torch.randn(rows, 8, generator=generator)
        t = torch.randn(1, 8, generator=generator)
        segments = [(0, rows, segment_row)]
        expected = root(x.clone(), t, segments, None)
        actual = root(x.clone().as_subclass(_CudaRows), t, segments, None, options)
        torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)

    try:
        with torch.no_grad():
            run()
            first = state.resources.h3_post_bindings[torch.device("cuda", 0)]
            run()
            assert len(captures) == 1
            assert state.resources.h3_post_bindings[torch.device("cuda", 0)] is first
            block.attn.out_proj.weight.add_(0.2)
            run()
            assert len(captures) == 2 and captures[0].resets == 1
            residency[0] += 1
            run()
            assert len(captures) == 3 and captures[1].resets == 1
            run(segment_row=2)
            assert len(captures) == 4 and captures[2].resets == 1
            run(rows=7)
            assert len(captures) == 5 and captures[3].resets == 1
            assert len(state.resources.h3_post_bindings) == 1
            # Runtime hooks keep the ordinary forward and cannot replay the tail.
            calls = []
            with block.attn.out_proj.register_forward_hook(lambda *args: calls.append(1)):
                run()
            assert len(captures) == 5 and calls == [1, 1]
            owned_wrappers = options["wrappers"]
            kind = patcher_extension.WrappersMP.CALC_COND_BATCH
            other_split = sequence_split.SequenceSplit("ring", torch.add, None)
            replays = sum(graph.replays for graph in captures)
            for foreign in (
                {kind: {sequence_split.RUN: [other_split.calc_cond_batch]}},
                {kind: {sequence_split.RUN: [torch.add]}},
                {kind: {sequence_split.RUN: [split.calc_cond_batch, torch.add]}},
                {kind: {sequence_split.RUN: [split.calc_cond_batch], "foreign": [torch.add]}},
                {kind: {sequence_split.RUN: [split.calc_cond_batch]}, "apply_model": {"foreign": [torch.add]}},
            ):
                options["wrappers"] = foreign
                run(rows=7)
                assert len(captures) == 5
                assert sum(graph.replays for graph in captures) == replays
            options["wrappers"] = owned_wrappers
            second = model.DiTBlock(8, 2, 4, 12, 8, 1e-6, 1e-6,
                                    dtype=torch.float32, device="cpu", operations=torch.nn)
            second._v_block = "other resident block"
            shared = state.resources.h3_post_bindings[torch.device("cuda", 0)]
            run(rows=7, root=second)
            run(rows=7)
            assert len(captures) == 6
            assert state.resources.h3_post_bindings[torch.device("cuda", 0)] is shared
            state.job = None
            run()
            assert len(captures) == 6
            if failure is not None:
                state.job = SimpleNamespace(queues_on=lambda stream: None)
                if failure == "capture":
                    block.attn.out_proj.weight.add_(0.1)

                    @contextlib.contextmanager
                    def cancelled_capture(*args, **kwargs):
                        raise asyncio.CancelledError("capture cancelled")
                        yield

                    monkeypatch.setattr(torch.cuda, "graph", cancelled_capture)
                else:
                    def cancelled_replay():
                        raise asyncio.CancelledError("replay cancelled")

                    monkeypatch.setattr(state.graphs[block]["graph"], "replay", cancelled_replay)
                with pytest.raises(asyncio.CancelledError, match="cancelled"):
                    run(rows=7)
                assert state.resources.h3_post_bindings
    finally:
        model_prefetch.cleanup_prefetch_queues(streams_done=True)
        assert not state.resources.h3_post_bindings
        assert all(graph.resets == 1 for graph in captures)
        graph_memory.EXECUTION.reset(token)


@pytest.mark.parametrize("chunk", [2, 100])
def test_split_compute_preserves_custom_attention_and_modulation(monkeypatch, chunk):
    monkeypatch.setattr(model, "MLP_CHUNK_TOKENS", chunk)
    block = model.DiTBlock(8, 2, 4, 12, 8, 1e-6, 1e-6,
                           dtype=torch.float32, device="cpu", operations=torch.nn)
    x = torch.randn(5, 8)
    t = torch.randn(2, 8)
    segments = [(0, 2, 1), (2, 5, torch.tensor([0, 4, 5]))]
    attended = torch.randn_like(x)
    with torch.no_grad():
        shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t)
        h = model._mod_scale_shift(block.norm1(x), shift, scale, segments)
        expected = model._mod_gate(x.clone(), gate, attended, segments)
        h_mlp = model._mod_scale_shift(block.norm2(expected), shift_mlp, scale_mlp, segments)
        expected = model._mod_gate(expected, gate_mlp, block.mlp(h_mlp), segments)
        observed = []

        def attention(value, **kwargs):
            torch.testing.assert_close(value, h)
            observed.append(value)
            return attended

        actual = block(x.clone(), t, segments, None,
                       {"_h3_post_exchange": lambda *args: pytest.fail("custom attention bypassed")},
                       attention=attention)
        torch.testing.assert_close(actual, expected)
        assert len(observed) == 1


@pytest.mark.parametrize("completed", [False, True])
def test_post_bindings_leave_only_after_proven_completion(monkeypatch, completed):
    state = graph_memory.GraphState()
    device = torch.device("cuda", 0)
    state.devices.add(device)
    buffer = torch.ones(3)
    reference = weakref.ref(buffer)
    state.resources.h3_post_bindings[device] = {"inputs": (buffer,)}
    del buffer

    def wait():
        if not completed:
            raise RuntimeError("completion unproven")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(model_management, "current_stream", lambda device: SimpleNamespace(synchronize=wait))
    monkeypatch.setattr(model_management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(model_management, "completion_fallback", lambda *args, **kwargs: False)
    token = graph_memory.EXECUTION.set(state)
    try:
        if completed:
            model_prefetch.cleanup_prefetch_queues()
            assert reference() is None
        else:
            with pytest.raises(RuntimeError, match="completion unproven"):
                model_prefetch.cleanup_prefetch_queues()
            assert reference() is not None
            assert device in state.resources.h3_post_bindings
    finally:
        graph_memory.EXECUTION.reset(token)
