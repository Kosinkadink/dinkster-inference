"""Grouped diffusion preserves eager execution boundaries and live outputs."""

from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_base, model_management, model_patcher, model_prefetch, ops
from dinkster_inference.ldm.flux.model import Flux
from dinkster_inference.ldm.minimax.model import MiniMaxH3Model


@pytest.mark.parametrize("kind", ["h3", "flux"])
def test_forward_keeps_python_boundaries_and_outputs(kind, monkeypatch):
    torch.manual_seed(2374)
    monkeypatch.setattr(model_management, "in_training", True)
    common = {"dtype": torch.float32, "operations": ops.disable_weight_init}
    if kind == "h3":
        model = MiniMaxH3Model(
            hidden_size=24, num_layers=3, token_refiner_num_layers=0,
            num_attention_heads=1, attention_head_dim=24, ffn_hidden_size=32,
            text_dim=24, timestep_input_dim=8, time_embed_hidden_size=24,
            time_embed_dim=12, rope_inv_freq_len=2, **common,
        )
        x = [torch.randn(1, 24, 1, 4, 6), torch.randn(1, 32, 2, 3)]
        inputs = (x, torch.tensor([700.0]), torch.randn(1, 2, 24))
        extra = {}
    else:
        model = Flux(
            in_channels=4, out_channels=4, vec_in_dim=8, context_in_dim=12,
            hidden_size=24, mlp_ratio=2, num_heads=1, depth=3,
            depth_single_blocks=2, axes_dim=[8, 8, 8], theta=10000,
            patch_size=2, qkv_bias=True, guidance_embed=False, txt_ids_dims=[], **common,
        )
        inputs = (torch.randn(1, 4, 4, 6), torch.tensor([0.7]), torch.randn(1, 2, 12))
        extra = {"y": torch.randn(1, 8), "control": {
            "input": [None, torch.full((1, 6, 24), 0.13), None],
            "output": [None, torch.full((1, 6, 24), -0.07)],
        }}
    model.load_state_dict({k: torch.randn_like(v) * 0.02 for k, v in model.state_dict().items()})
    calls = []

    def replacement(inputs, original):
        calls.append(inputs["transformer_options"]["block_index"])
        out = original["original_block"](inputs)
        out["img"] = out["img"] + 0.25
        return out

    options = {"patches_replace": {"dit": {("double_block", 1): replacement}}}
    expected = model(*inputs, transformer_options=options, **extra)
    actual = model(*inputs, transformer_options={**options, "diffusion_graph_group_size": 3}, **extra)
    for a, b in zip(actual if isinstance(actual, list) else [actual], expected if isinstance(expected, list) else [expected]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert calls == [1, 1]

    class AllocationGraph:
        rogue_count = 0

        def push(self):
            assert not self._comfy_active, "cannot push an active allocation recorder"

        def pop(self):
            return False

        def abort(self):
            pass

        def iterate(self, scope):
            return False

    monkeypatch.setattr(model_prefetch, "MALLOC_GRAPHS", {})
    monkeypatch.setattr(model_prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(model_prefetch, "diffusion_graph_group_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(model_prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(model_management, "current_stream", lambda device: None)
    monkeypatch.setattr(model_management, "synchronize", lambda: None)
    monkeypatch.setattr(model_prefetch.comfy_aimdo.malloc_graph, "record", lambda *args: AllocationGraph())
    monkeypatch.setattr(model_prefetch.ck, "set_allocation_context", lambda context: None, raising=False)

    def fail(module, inputs):
        raise MemoryError("rank zero failed")

    first = model.blocks[0] if kind == "h3" else model.double_blocks[0]
    hook = first.register_forward_pre_hook(fail)
    try:
        with pytest.raises(MemoryError, match="rank zero failed"):
            model(*inputs, transformer_options=dict(options), **extra)
        hook.remove()
        actual = model(*inputs, transformer_options=dict(options), **extra)
        for a, b in zip(actual if isinstance(actual, list) else [actual], expected if isinstance(expected, list) else [expected]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        hook.remove()
        model_prefetch.cleanup_malloc_graph()


@pytest.mark.parametrize("cancel_at", [1, 2])
def test_cancellation_stops_between_blocks_and_after_final_block(cancel_at):
    blocks = [torch.nn.Identity() for _ in range(3)]
    output = torch.tensor(0)

    def core(i, block, graph):
        output.add_(i + 1)
        if i == cancel_at:
            model_management.interrupt_current_processing()

    try:
        with pytest.raises(model_management.InterruptProcessingException):
            model_prefetch.run_prefetch_blocks(blocks, torch.device("cpu"), torch.float32, {}, core)
        assert output.item() == (3 if cancel_at == 1 else 6)
        assert not model_management.processing_interrupted()
        model_prefetch.run_prefetch_blocks(blocks, torch.device("cpu"), torch.float32, {},
                                          lambda i, block, graph: output.add_(i + 1))
        assert output.item() == (9 if cancel_at == 1 else 12)
    finally:
        model_management.interrupt_current_processing(False)


@pytest.mark.parametrize("enabled", [False, True])
def test_unit_discovery_does_not_change_default_or_inherited_layouts(monkeypatch, enabled):
    monkeypatch.setattr(model_prefetch, "diffusion_graphs_enabled", lambda: enabled)
    blocks = [torch.nn.Identity(), torch.nn.Identity()]
    for cls in (model_base.Flux, model_base.Flux2, model_base.MiniMaxH3, model_base.MiniMaxH3Image):
        model = object.__new__(cls)
        torch.nn.Module.__init__(model)
        model.diffusion_model = SimpleNamespace(blocks=blocks, double_blocks=blocks[:1], single_blocks=blocks[1:])
        assert not hasattr(model, "get_dynamic_vram__units")
        assert model.get_dynamic_vram__graph_units() == ((blocks, []) if enabled and cls in (model_base.Flux, model_base.MiniMaxH3) else ([], []))


@pytest.mark.parametrize("initial", [None, 0])
def test_shared_clone_layout_switch_preserves_storage_and_declines_stale_spans(monkeypatch, initial):
    class VBAR:
        base_addr = 4096

        def __init__(self):
            self.end = self.base_addr
            self.closed = False

        def alloc(self, size):
            address = self.end
            self.end += size
            return self, address, size

        def prioritize(self):
            pass

        def loaded_size(self):
            return 0

        def close(self):
            self.closed = True

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([
                ops.disable_weight_init.Linear(a, b, bias=False)
                for a, b in ((128, 96), (96, 80), (80, 128))
            ])
            for block in self.blocks:
                torch.nn.init.normal_(block.weight, std=0.02)

        def get_dynamic_vram__graph_units(self):
            return list(self.blocks), []

        def forward(self, x):
            for block in self.blocks:
                x = torch.nn.functional.linear(x, block.weight)
            return x

    def get_vbar(patcher, create=False):
        bars = patcher.model.dynamic_vbars
        if create and patcher.load_device not in bars:
            bars[patcher.load_device] = VBAR()
        return bars.get(patcher.load_device)

    monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "_vbar_get", get_vbar)
    monkeypatch.setattr(model_patcher.comfy_aimdo.host_buffer, "HostBuffer", lambda *args: SimpleNamespace(size=0))
    monkeypatch.setattr(model_management, "in_training", False)
    monkeypatch.setattr(model_management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(model_management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(model_prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(model_prefetch, "diffusion_graphs_enabled", lambda: True)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)
    model = Model()
    device = torch.device("cpu")
    base = model_patcher.ModelPatcherDynamic(model, device, device)
    model.dynamic_pins[device]["hostbufs_initialized"] = True
    if initial is not None:
        base.model_options["transformer_options"]["diffusion_graph_group_size"] = initial
    positive = base.clone()
    positive.model_options["transformer_options"]["diffusion_graph_group_size"] = 4
    absent = base.clone()
    absent.model_options["transformer_options"].pop("diffusion_graph_group_size", None)
    x = torch.randn(2, 128)
    expected = model(x)
    layout = None
    with torch.inference_mode():
        for patcher in (base, positive, absent):
            patcher.partially_load(device)
            slots = [block._v for block in model.blocks]
            if layout is None:
                layout = slots
            assert slots == layout
            assert not get_vbar(patcher).closed
            # Even stale spans must not make a clone loaded on the wrong layout eligible.
            for block in model.blocks:
                if not hasattr(block, "_v_block"):
                    block._v_block = block._v
            size = model_prefetch.diffusion_graph_group_size(model.blocks, device, patcher.model_options["transformer_options"])
            assert size == (4 if patcher is positive and initial == 0 else 0)
            torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
    assert base.model_options["transformer_options"].get("diffusion_graph_group_size") == initial


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize("boundary", ["hook", "patches_replace", "context_window_mapping", "torus", "distributed", "callback", "minimax_h3_sequence_split", "flux_sequence_split"])
def test_capture_never_skips_python_execution_boundaries(monkeypatch, boundary, size):
    monkeypatch.setattr(model_management, "in_training", False)
    monkeypatch.setattr(model_management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(model_prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(model_prefetch, "diffusion_graphs_enabled", lambda: True)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)
    block = torch.nn.Linear(2, 2)
    vbar = object()
    block._v_block = (vbar, 0, 0)
    block._comfy_diffusion_layout = id(vbar)
    options = {"diffusion_graph_group_size": size}
    with torch.inference_mode():
        assert model_prefetch.diffusion_graph_group_size([block], torch.device("cpu"), options) == size
        if boundary == "hook":
            block.register_forward_pre_hook(lambda module, inputs: inputs)
        elif boundary == "distributed":
            monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        elif boundary == "callback":
            options["caller_state"] = {"nested_callback": lambda: None}
        elif boundary in ("minimax_h3_sequence_split", "flux_sequence_split"):
            options[boundary] = object()
            monkeypatch.setattr(model_prefetch, "diffusion_graph_layout_compatible", lambda blocks: pytest.fail("Sequence dispatch must bypass layout inspection"))
            assert model_prefetch.diffusion_graph_group_size([object()], torch.device("cpu"), options) == 0
        else:
            options[boundary] = {"boundary": object()}
        assert model_prefetch.diffusion_graph_group_size([block], torch.device("cpu"), options) == 0
