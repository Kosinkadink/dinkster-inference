"""Interleaved CPU casts with deterministic stand-ins for VBAR and file IO."""

import asyncio
import contextlib
import gc
import threading
from types import SimpleNamespace
import weakref

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management as memory
from dinkster_inference import model_management as management
from dinkster_inference import model_prefetch as prefetch
from dinkster_inference import ops
from dinkster_inference import graph_memory, hook_bypass, memory_reservations
from dinkster_inference.model_patcher import LowVramPatch
from dinkster_inference.weight_adapter.lora import LoRAAdapter


def test_demand_cast_hint_keeps_live_identity_without_owning_weights(monkeypatch):
    device = torch.device("cpu")
    streams = [SimpleNamespace(device=device), SimpleNamespace(device=device)]
    choices = iter(())
    monkeypatch.setattr(management, "LARGEST_AIMDO_CASTED_WEIGHT", (None, 0))
    monkeypatch.setattr(management, "get_offload_stream", lambda device: next(choices))
    monkeypatch.setattr(management, "allocate_private_cast", lambda size, *a: torch.empty(size, dtype=torch.uint8))
    monkeypatch.setattr(management, "cast_to_gathered", lambda *a, **kw: None)
    monkeypatch.setattr(management, "record_cast_completion", lambda *a, **kw: None)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_fault", lambda allocation: "signature")
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda *a: False)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_unpin", lambda *a: None)
    monkeypatch.setattr(ops.dinkster_aimdo.torch, "aimdo_to_tensor", lambda *a: torch.empty(8192, dtype=torch.uint8))
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "get_pin", lambda *a, **kw: None)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "pin_memory", lambda *a, **kw: None)

    class Bar:
        pass

    def layer(width, height):
        result = ops.manual_cast.Linear(width, height, bias=False, dtype=torch.float16, device=device)
        result.weight._model_dtype = torch.float32
        result._v = (Bar(), 0, 8192)
        result._v_signature = None
        result._pin_state = {"fast_disk": False}
        return result

    def cast(module):
        nonlocal choices
        choices = iter(streams)
        with memory_reservations.job(), prefetch.graph_execution():
            stream = ops.cast_modules_with_vbar([module], torch.float32, device, torch.float32, True, scratch=False)
            management.cleanup_cast_module(module)
            assert not management.PREFETCHED_CASTS
        return stream

    large, peer, small = layer(37, 19), layer(37, 19), layer(3, 2)
    model = torch.nn.Sequential(large)
    model_ref, layer_ref, bar_ref = weakref.ref(model), weakref.ref(large), weakref.ref(large._v[0])
    assert cast(large) is streams[0]
    assert cast(large) is streams[1]
    assert cast(peer) is streams[0]  # Equal geometry is not the same owner.
    assert cast(small) is streams[0]
    assert cast(large) is streams[1]  # A smaller live peer does not replace it.
    assert bar_ref() is not None
    del model, large, peer
    gc.collect()
    assert model_ref() is layer_ref() is bar_ref() is None
    # A dead large hint must not prevent a smaller live weight from becoming the hint.
    assert cast(small) is streams[0]
    assert cast(small) is streams[1]
    small_ref, small_bar = weakref.ref(small), weakref.ref(small._v[0])
    del small
    gc.collect()
    assert small_ref() is small_bar() is None


@pytest.mark.parametrize("kind", ["linear", "group", "writable", "patched", "hooked"])
@pytest.mark.parametrize("cancel", [False, True])
def test_shared_layers_keep_each_invocations_transfer_and_cleanup(monkeypatch, kind, cancel):
    local = threading.local()
    first_staged = threading.Event()
    second_staged = threading.Event()
    first_ended = threading.Event()
    second_ended = threading.Event()
    pins, errors, outputs = [], [], {}
    device = torch.device("cpu")
    source = torch.tensor([[2.0, -3.0, 7.0], [-5.0, 11.0, 13.0]])
    bias = torch.tensor([17.0, -19.0])
    x = torch.tensor([[3.0, -2.0, 5.0]])

    if kind == "writable":
        layers = [ops.WritableWeight((2, 3), torch.float32)]
        layers[0].comfy_cast_weights = True
        layers[0].read_before_write = False
    else:
        layers = [ops.manual_cast.Linear(3, 2, device="meta") for _ in range(2 if kind == "group" else 1)]
        for layer in layers:
            layer.weight = torch.nn.Parameter(source.to("meta"), requires_grad=False)
            layer.bias = torch.nn.Parameter(bias.to("meta"), requires_grad=False)
    for index, layer in enumerate(layers):
        # A writable weight's allocation names its VBAR, which is told what saves the weight.
        layer._v = (SimpleNamespace(set_writeback_complete=lambda complete: None), index, 0) if kind == "writable" else index
        layer._v_signature = None
        layer._pin_state = {"fast_disk": False}
    if kind == "group":
        group = ops.CombinedLinear(layers)
        group._v_weight = object()  # A combined residency that misses as a unit.
    if kind == "patched":
        layers[0].seed_key = "weight"
        layers[0].weight_lowvram_function = LowVramPatch("weight", {
            "weight": [(1.0, (source.to("meta"),), 1.0, None, None)],
        })
    if kind == "hooked":
        model = torch.nn.Sequential(*layers)
        adapters = hook_bypass.HookAdapters()
        adapter = LoRAAdapter(set(), (
            torch.tensor([[2.0], [-1.0]]), torch.tensor([[1.0, -2.0, 3.0]]),
            1.0, None, None, None,
        ))
        monkeypatch.setattr(ops, "_fp16_linear_wanted", lambda x: True)

    def fault(allocation):
        pins.append((local.tag, allocation))
        return "signature"

    def unpin(allocation):
        pins.remove((local.tag, allocation))

    def gather(tensors, destination, **kwargs):
        destination = destination if destination is not None else kwargs.get("r2")
        if destination is None:
            return
        for index, value in enumerate(memory.interpret_gathered_like(tensors, destination)):
            if value is not None:
                value.copy_((source if index == 0 else bias) * local.tag)

    # Only allocation, file transfer and device classification are replaced. The
    # prefetch, cast, group, writable access and scope cleanup paths run unchanged.
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_unpin", unpin)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(ops.dinkster_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: torch.empty(2048, dtype=torch.uint8))
    monkeypatch.setattr(ops, "materialize_meta_param", lambda *a: None)
    monkeypatch.setattr(management, "cast_to_gathered", gather)
    monkeypatch.setattr(management, "get_offload_stream", lambda device: None)
    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "get_pin", lambda *a, **kw: None)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "pin_memory", lambda *a, **kw: None)

    def stage():
        prefetch.PREFETCH_QUEUES.append([(None, (None, layers))])
        prefetch.pin_modules(layers, device)
        if kind == "hooked":
            adapters.apply(model, {"0.weight": [(local.tag, adapter, 1.0, None, None)]})

    def consume():
        values = []
        for layer in layers:
            if kind == "writable":
                with layer.access(device) as (weight, _):
                    weight.fill_(local.tag)
                    values.append(weight.clone())
            elif kind == "hooked":
                values.append(ops.linear_input_act(layer, x, None))
            else:
                values.append(layer(x))
        return values

    def run_body(tag):
        local.tag = tag
        try:
            try:
                with prefetch.graph_execution():
                    if tag == 2:
                        assert first_staged.wait(5)
                    stage()
                    (first_staged if tag == 1 else second_staged).set()
                    assert (second_staged if tag == 1 else first_ended).wait(5)
                    if tag == 1 and cancel:
                        raise asyncio.CancelledError()
                    outputs[tag] = consume()
            except asyncio.CancelledError:
                assert tag == 1 and cancel
            if kind == "hooked":
                adapters.release()
            if tag == 1:
                first_ended.set()
                assert second_ended.wait(5)
                # Retry on the same worker must not reuse either ended scope.
                with prefetch.graph_execution():
                    stage()
                    outputs[3] = consume()
                if kind == "hooked":
                    adapters.release()
            else:
                second_ended.set()
        except BaseException as error:
            errors.append(error)
        finally:
            (first_ended if tag == 1 else second_ended).set()

    def run(tag):
        with memory_reservations.job():
            run_body(tag)

    threads = [threading.Thread(target=run, args=(tag,)) for tag in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
        assert not thread.is_alive()
    if errors:
        raise errors[0]
    for tag in ([2, 3] if cancel else [1, 2, 3]):
        if kind == "writable":
            expected = torch.full((2, 3), 2.0 if tag == 2 else 1.0)
        elif kind == "hooked":
            expected = torch.tensor([[108.0, -13.0]]) * (2 if tag == 2 else 1)
        else:
            expected = torch.tensor([[111.0, 37.0]] if kind == "patched" else [[64.0, 9.0]]) * (2 if tag == 2 else 1)
        for value in outputs[tag]:
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert not pins
    assert all(layer.weight.device.type == "meta" for layer in layers)


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("boundary", ["demand_copy", "direct_copy", "direct_wait", "direct_resolve", "direct_prepared", "buffered_wait"])
def test_unpublished_cast_failure_releases_only_after_completion(monkeypatch, completed, boundary):
    state = graph_memory.GraphState()
    monkeypatch.setattr(graph_memory._THREAD, "graphs", state, raising=False)
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    device = torch.device("cuda:0")
    layer = ops.manual_cast.Linear(3, 2, device="cpu" if boundary == "buffered_wait" else "meta")
    if boundary == "buffered_wait":
        layer.weight.data.fill_(2)
        layer.bias.data.fill_(3)
    if boundary != "buffered_wait":
        layer._v = object()
        layer._v_signature = None
        layer._pin_state = {"fast_disk": False}
    original_allocation = getattr(layer, "_v", None)
    released, completions = [], []
    error = RuntimeError("cast wait failed")
    failing = [True]

    def transfer(*args, **kwargs):
        if failing[0] and boundary.endswith("copy"):
            raise error

    def wait(*args):
        if failing[0] and boundary.endswith("wait"):
            # Placement may change while the original transfer is in flight.
            if hasattr(layer, "_v"):
                layer._v = object()
            raise error

    def resolve(*args):
        if failing[0] and boundary == "direct_resolve":
            raise error
        if failing[0] and boundary == "direct_prepared":
            layer.weight_lowvram_function = SimpleNamespace(clear_prepared=lambda: (_ for _ in ()).throw(error))
        return torch.ones(2, 3), torch.ones(2)

    def synchronize(affected):
        assert not memory_reservations.LOCK._is_owned()
        completions.append(affected)
        if not completed:
            raise RuntimeError("device completion failed")

    stream = SimpleNamespace(device=device, wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(management, "get_offload_stream", lambda device: stream)
    monkeypatch.setattr(management, "current_stream", lambda device: object())
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(management, "get_cast_buffer", lambda *args: torch.empty(2048, dtype=torch.uint8))
    monkeypatch.setattr(management, "cast_to", lambda source, *args, **kwargs: source.clone())
    monkeypatch.setattr(management, "cast_to_gathered", transfer)
    monkeypatch.setattr(management, "sync_stream", wait)
    monkeypatch.setattr(ops, "resolve_cast_module_with_vbar", resolve)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_fault", lambda allocation: "pinned")
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_unpin", released.append)
    monkeypatch.setattr(ops.dinkster_aimdo.torch, "aimdo_to_tensor", lambda *args: torch.empty(2048, dtype=torch.uint8))
    monkeypatch.setattr(ops, "materialize_meta_param", lambda *args: None)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "get_pin", lambda *args, **kwargs: None)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "pin_memory", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError) as raised:
        if boundary == "demand_copy":
            ops.cast_modules_with_vbar([layer], torch.float32, device, torch.float32, True)
        else:
            ops.cast_bias_weight(layer, dtype=torch.float32, bias_dtype=torch.float32,
                                 device=device, offloadable=True)
    assert raised.value is error
    assert completions == [device]
    if completed:
        if boundary == "demand_copy":
            management.cleanup_cast_module(layer)
        assert released == ([] if boundary == "buffered_wait" else [original_allocation])
        assert layer not in state.prefetches
        graph_memory.ensure_device_available(device)
        failing[0] = False
        if hasattr(layer, "weight_lowvram_function"):
            del layer.weight_lowvram_function
        if boundary == "demand_copy":
            ops.cast_modules_with_vbar([layer], torch.float32, device, torch.float32, True)
            management.cleanup_cast_module(layer)
        else:
            result = ops.cast_bias_weight(layer, dtype=torch.float32, bias_dtype=torch.float32,
                                          device=device, offloadable=True)
            output = torch.nn.functional.linear(torch.tensor([[1.0, 2.0, 3.0]]), *result[:2])
            torch.testing.assert_close(output, torch.full((1, 2), 15.0 if boundary == "buffered_wait" else 7.0), rtol=0, atol=0)
            ops.uncast_bias_weight(layer, *result)
        assert not state.prefetches and not state.casts
        assert len(released) == (0 if boundary == "buffered_wait" else 2)
    else:
        assert not released and layer in state.prefetches
        with pytest.raises(RuntimeError, match="unproven completion"):
            management.cleanup_vbar_casts()
        # A fresh invocation's orphan sweep cannot detach the old record either.
        peer = graph_memory.GraphState()
        monkeypatch.setattr(graph_memory._THREAD, "graphs", peer)
        management.cleanup_cast_module(layer)
        prefetch._drop_graph(layer)
        peer_allocation = object()
        layer._v = peer_allocation
        if hasattr(layer, "weight_lowvram_function"):
            del layer.weight_lowvram_function
        peer.prefetches[layer] = {"signature": "peer", "allocation": peer_allocation}
        management.cleanup_cast_module(layer)
        assert not peer.prefetches and released == [peer_allocation]
        assert layer in state.prefetches
        for destination in (device, str(device)):
            with pytest.raises(RuntimeError, match="unproven completion"):
                ops.cast_bias_weight(layer, dtype=torch.float32, device=destination)
        with memory_reservations.job() as job:
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                job.place({device: 1})
            assert refused.value.reason == memory_reservations.DEVICE_UNPROVEN
        assert released == [peer_allocation] and layer in state.prefetches


def test_direct_success_handoff_releases_acquired_allocation_after_placement_changes(monkeypatch):
    state = graph_memory.GraphState()
    monkeypatch.setattr(graph_memory._THREAD, "graphs", state, raising=False)
    layer = ops.manual_cast.Linear(3, 2, device="meta")
    initial, acquired, replacement = object(), object(), object()
    layer._v = initial
    released = []

    def cast(*args, **kwargs):
        state.prefetches[layer] = {"signature": "pinned", "allocation": acquired}

    def resolve(*args, **kwargs):
        layer._v = replacement
        return torch.tensor([[2., 3., 5.], [7., 11., 13.]]), torch.tensor([17., 19.])

    monkeypatch.setattr(ops, "cast_modules_with_vbar", cast)
    monkeypatch.setattr(ops, "resolve_cast_module_with_vbar", resolve)
    monkeypatch.setattr(management, "sync_stream", lambda *args: None)
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_unpin", released.append)
    result = ops.cast_bias_weight(layer, dtype=torch.float32, device=torch.device("cuda:0"), offloadable=True)
    output = torch.nn.functional.linear(torch.tensor([[1., 2., 3.]]), *result[:2])
    torch.testing.assert_close(output, torch.tensor([[40., 87.]]), rtol=0, atol=0)
    assert not state.prefetches and not released
    ops.uncast_bias_weight(layer, *result)
    ops.uncast_bias_weight(layer, *result)
    assert released == [acquired]
    assert not state.casts and layer._v is replacement
