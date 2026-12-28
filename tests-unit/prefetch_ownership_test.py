"""Interleaved CPU casts with deterministic stand-ins for VBAR and file IO."""

import asyncio
import threading

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management as memory
from dinkster_inference import model_management as management
from dinkster_inference import model_prefetch as prefetch
from dinkster_inference import ops
from dinkster_inference import hook_bypass, memory_reservations
from dinkster_inference.model_patcher import LowVramPatch
from dinkster_inference.weight_adapter.lora import LoRAAdapter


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
        layer._v = index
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
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_unpin", unpin)
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: torch.empty(2048, dtype=torch.uint8))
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
