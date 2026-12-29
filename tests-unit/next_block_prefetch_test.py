"""CPU transport controls for the public prefetch queue contract, not GPU timing evidence."""

import asyncio
from contextlib import nullcontext
from dataclasses import replace
import gc
import json
from types import SimpleNamespace
import threading
import weakref

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_management as mm, model_prefetch as prefetch  # noqa: E402
from dinkster_inference import memory_reservations as reservations  # noqa: E402
from dinkster_inference import hook_bypass, ops  # noqa: E402
from dinkster_inference.weight_adapter.lora import LoRAAdapter  # noqa: E402


def test_admission_pin_inspection_does_not_register_storage(monkeypatch):
    pin = torch.ones(3)
    entry = {"pin": pin, "registered": False}
    module = SimpleNamespace(_pins={"weights": entry})
    monkeypatch.setattr(mm, "DISABLE_PINNED_MEMORY", False)
    assert prefetch.dinkster_inference.pinned_memory.get_pin(module, register=False) is pin
    assert not entry["registered"]


def test_deterministic_streaming_requires_explicit_nonblocking_override(monkeypatch):
    monkeypatch.setattr(args, "deterministic", True)
    monkeypatch.setattr(args, "force_non_blocking", False)
    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_mps", lambda device: False)
    monkeypatch.setattr(mm, "is_intel_xpu", lambda: False)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    options = {"prefetch_dynamic_vbars": True}
    device = torch.device("cuda:0")
    assert prefetch.make_prefetch_queue([], device, options) is None
    monkeypatch.setattr(args, "force_non_blocking", True)
    queue = prefetch.make_prefetch_queue([], device, options)
    assert queue is not None
    prefetch.PREFETCH_QUEUES.clear()


@pytest.mark.parametrize("stop", [None, "default", "copy", "core", "completion", "capacity", "resident_capacity", "cast_capacity", "single_stream", "patched", "graph_transition", "graph_to_eager", "hooked", "hooked_cancel", "repeated_layer", "resident_inference_weight", "resident_inference_scales", "versionless_weight", "versionless_bias", "mixed_versionless", "stale_weight", "stale_signature", "stale_dtype", "stale_patch", "stale_placement"])
def test_queue_reads_each_transfer_once_and_releases_both_slots(monkeypatch, stop):
    device = torch.device("cuda:0")
    pending = {}
    copied = []
    output = []
    computed = set()
    completed = set()
    completion_failures = []
    consumer_waits = []
    ordinary = stop in ("default", "versionless_weight", "versionless_bias")

    class ComputeStream:
        def synchronize(self):
            consumer_waits.append(set(computed))
            if stop == "completion" and computed and not completion_failures:
                completion_failures.append(True)
                raise RuntimeError("completion failed")
            completed.update(computed)

    compute_stream = ComputeStream()

    if ordinary:
        class Completion:
            def __init__(self):
                self.readers = set(computed)

            def query(self):
                return self.readers <= completed

            def synchronize(self):
                completed.update(self.readers)

        compute_stream.record_event = Completion

    class Stream:
        def __init__(self):
            self.device = device

        def wait_stream(self, other):
            # Reusing a slot must follow submission of its last consumer.
            assert all(s in computed for s in pending.get(self, ()))

        def synchronize(self):
            for s in pending.get(self, ()):
                mm.PREFETCHED_CASTS[s]["ready"] = True

    streams = [Stream(), Stream()]
    cursor = iter(streams * 20)

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 4

        def get_residency(self):
            return [1] * 4

    vbar = VBar()
    modules = [ops.manual_cast.Linear(n, 1, bias=stop == "versionless_bias") for n in (3, 7, 5, 9)]
    for i, s in enumerate(modules):
        s.weight.data.fill_(i + 1)
        s._v = (vbar, i * (32 << 20), 1024)
        s._v_signature = "new" if stop == "graph_transition" else None
        s._pin_state = {"fast_disk": False}
    if stop in ("versionless_weight", "versionless_bias", "mixed_versionless"):
        with torch.inference_mode():
            for s in (modules[1:2] if stop == "mixed_versionless" else modules):
                key = "bias" if stop == "versionless_bias" else "weight"
                setattr(s, key, torch.nn.Parameter(getattr(s, key).clone(), requires_grad=False))
                assert getattr(s, key).is_inference()
    if stop == "resident_inference_weight":
        # Tiny norm weights are loaded directly on the device during ordinary
        # sampling's inference-mode load. They are not part of the staged copy.
        with torch.inference_mode():
            modules[1].add_module("q_norm", torch.nn.RMSNorm(7))
    if stop == "resident_inference_scales":
        from dinkster_inference.model_patcher import ModelPatcher
        for name in ("input_scale", "pre_quant_scale"):
            modules[1].register_parameter(name, torch.nn.Parameter(torch.tensor(1.0), requires_grad=False))
        patcher = ModelPatcher(modules[1], torch.device("cpu"), torch.device("cpu"))
        with torch.inference_mode():
            for name in ("input_scale", "pre_quant_scale"):
                patcher.patch_weight_to_device(name, device_to=torch.device("cpu"), force_cast=True)
    if stop == "cast_capacity":
        modules[1].weight._model_dtype = torch.float64
    hooked = stop in ("hooked", "hooked_cancel")
    if hooked:
        adapters = hook_bypass.HookAdapters()
        model = torch.nn.Sequential(*modules)
        adapters.apply(model, {
            f"{index}.weight": [(index + 1, LoRAAdapter(set(), (
                torch.tensor([[2.0]]), torch.ones(1, module.in_features),
                1.0, None, None, None,
            )), 1.0, None, None)] for index, module in enumerate(modules)
        })
    if stop == "capacity":
        for s in modules:
            s.weight._model_dtype = torch.float64

    def stream(device):
        return next(cursor)

    def cast(unit, dtype, device, bias_dtype, non_blocking, return_faulted=False, offload_stream=None, prefaulted=False, scratch_hold=None):
        if ordinary and copied:
            assert copied[-1] not in completed, "demand copy waited for the previous block's compute"
        selected = offload_stream or mm.get_offload_stream(device)
        assert all(s in computed or s not in mm.PREFETCHED_CASTS for s in pending.get(selected, ()))
        pending[selected] = list(unit)
        for s in unit:
            assert (s not in copied or (stop == "repeated_layer" and s is modules[0] and copied.count(s) == 1)
                    or stop and stop.startswith("stale_") and s is modules[1])
            copied.append(s)
            record = mm.PREFETCHED_CASTS[s] if prefaulted else {}
            record.update(signature=None, ready=False, value=s.weight.clone())
            mm.PREFETCHED_CASTS[s] = record
        if stop == "copy" and unit[0] is modules[1]:
            raise RuntimeError("copy failed")
        return selected, False

    monkeypatch.setattr(mm, "NUM_STREAMS", 1 if stop == "single_stream" else 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute_stream)
    original_get_stream = mm.get_offload_stream
    monkeypatch.setattr(mm, "get_offload_stream", original_get_stream if stop == "capacity" else stream)
    if stop == "capacity":
        monkeypatch.setattr(mm, "STREAMS", {device: streams})
        monkeypatch.setattr(mm, "stream_counters", {device: 0})
    monkeypatch.setattr(mm, "sync_stream", lambda device, selected: selected.synchronize() if selected is not None else None)
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda size: None)
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {
        s: SimpleNamespace(size=lambda: 1 if stop in ("capacity", "resident_capacity", "cast_capacity") else 4096) for s in streams
    })
    monkeypatch.setattr(prefetch.dinkster_inference.ops, "cast_modules_with_vbar", cast)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", lambda allocation: "new")
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "get_pin", lambda *args, **kwargs: None)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})

    options = {"prefetch_dynamic_vbars": True}
    if stop != "default":
        options["block_streaming"] = True
    if stop == "patched":
        options["patches_replace"] = {"dit": {("double_block", 0): object()}}
    queued_modules = [modules[0]] + modules if stop == "repeated_layer" else modules
    queue = prefetch.make_prefetch_queue(queued_modules, device, options)
    cleanup_cast = mm.cleanup_cast_module

    def release(s):
        if isinstance(queue, prefetch._PrefetchQueue) and s in computed:
            assert s in completed, "host unpin preceded compute completion"
        cleanup_cast(s)

    monkeypatch.setattr(mm, "cleanup_cast_module", release)
    released = []
    if stop == "graph_to_eager":
        previous = torch.nn.Module()
        prefetch._graph_state().block_pins[previous] = [["previous_graph_block"]]
        queue[0] = (None, (previous, []))
        queue.consumer_stream = compute_stream
        monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", released.append)

    def run(s):
        assert mm.PREFETCHED_CASTS[s]["ready"]
        if stop == "capacity":
            assert mm.stream_counters[device] == (modules.index(s) + 1) % 2
        if stop == "graph_to_eager":
            assert released == ["previous_graph_block"]
            assert previous not in prefetch._graph_state().block_pins
        computed.add(s)
        value = mm.PREFETCHED_CASTS[s]["value"]
        result = s(value).item() if hooked else value.sum().item()
        if stop == "resident_inference_scales":
            if s is modules[0]:
                with torch.inference_mode():
                    modules[1].input_scale.fill_(4)
                    modules[1].pre_quant_scale.fill_(6)
            elif s is modules[1]:
                result *= s.input_scale.item() * s.pre_quant_scale.item()
        output.append(result)
        if stop == "resident_inference_weight":
            if s is modules[0]:
                with torch.inference_mode():
                    modules[1].q_norm.weight.fill_(4)
            elif s is modules[1]:
                assert torch.equal(s.q_norm.weight, torch.full((7,), 4.0))
        if ordinary:
            assert copied == modules[:len(output)]
            assert not consumer_waits, "ineligible lookahead forced a consumer wait"
        elif s is modules[0] and stop == "repeated_layer" and copied.count(s) == 1:
            assert modules[1] not in copied
        elif s is modules[0] and stop not in ("capacity", "cast_capacity", "single_stream", "patched", "mixed_versionless"):
            # Lookahead is submitted before compute, but compute does not wait for it.
            assert modules[1] in copied and not mm.PREFETCHED_CASTS[modules[1]]["ready"]
        if s is modules[0] and stop == "cast_capacity":
            assert modules[1] not in copied
        if stop == "mixed_versionless":
            if s is modules[0]:
                assert copied == modules[:1], "invalid future weight was copied speculatively"
            elif s is modules[1]:
                assert copied == modules[:3], "valid staging after an ineligible block was lost"
        if s is modules[0] and stop and stop.startswith("stale_"):
            if stop == "stale_weight":
                modules[1].weight.data.fill_(17)
                modules[1].weight = torch.nn.Parameter(modules[1].weight.detach().clone())
            elif stop == "stale_signature":
                modules[1]._v_signature = "changed"
            elif stop == "stale_dtype":
                modules[1].weight._model_dtype = torch.float64
            elif stop == "stale_patch":
                modules[1].weight_function = [lambda weight: weight]
            else:
                vbar, address, size = modules[1]._v
                modules[1]._v = (vbar, address + 1, size)
        if stop == "core":
            raise RuntimeError("cancelled")
        if stop == "hooked_cancel":
            raise asyncio.CancelledError()

    try:
        if stop in ("copy", "core", "hooked_cancel"):
            with pytest.raises(asyncio.CancelledError) if stop == "hooked_cancel" else pytest.raises(RuntimeError, match="copy failed|cancelled"):
                prefetch.prefetch_queue_pop(queue, device, modules[0], core=lambda: run(modules[0]))
            if hooked:
                assert output == [9]
        elif stop == "completion":
            prefetch.prefetch_queue_pop(queue, device, modules[0], core=lambda: run(modules[0]))
            with pytest.raises(RuntimeError, match="completion failed"):
                prefetch.prefetch_queue_pop(queue, device, modules[1], core=lambda: run(modules[1]))
            assert output == [3]
        else:
            for s in queued_modules:
                graph_requested = stop == "graph_transition" and s is modules[1]
                if graph_requested:
                    assert queue.staged is not None
                    s._v_block = object()
                    s._comfy_graph = {"graph": SimpleNamespace(replay=lambda: pytest.fail("staged unit replayed")),
                                      "key": (), "signatures": ["new"], "weight_signatures": ("new",),
                                      "weights": prefetch._graph_weights((s,))}
                    monkeypatch.setattr(args, "disable_cuda_graphs", False)
                    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: compute_stream})
                    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", lambda allocation: None)
                    prefetch.MALLOC_GRAPHS[threading.get_ident()] = SimpleNamespace(_comfy_active=True)
                prefetch.prefetch_queue_pop(queue, device, s, core=lambda: run(s), enable_graph=graph_requested,
                                            graph_key=() if graph_requested else None)
                prefetch.MALLOC_GRAPHS.clear()
            prefetch.prefetch_queue_pop(queue, device, None)
            expected = [3, 119 if stop == "stale_weight" else 14, 15, 36]
            if stop == "resident_inference_scales":
                expected[1] = 336
            if hooked:
                expected = [9, 84, 135, 432]
            elif stop == "repeated_layer":
                expected.insert(0, 3)
            assert output == expected
            assert copied == (modules[:2] + modules[1:] if stop and stop.startswith("stale_") else queued_modules)
    finally:
        prefetch.MALLOC_GRAPHS.clear()
        prefetch.cleanup_prefetch_queues()
        if hooked:
            adapters.release()
    assert all(s not in mm.PREFETCHED_CASTS for s in modules)
    assert prefetch.PREFETCH_QUEUES == []


@pytest.mark.parametrize("changed", [None, "input_scale", "pre_quant_scale", "weight_data", "weight_scale", "bias", "versionless_weight", "versionless_weight_data", "versionless_weight_scale", "versionless_bias"])
def test_quantized_staging_reuses_only_unchanged_copied_payload(monkeypatch, changed):
    from dinkster_inference import memory_management as memory
    from dinkster_inference.quant_ops import QuantizedTensor

    device = torch.device("cuda:0")
    head = torch.nn.Linear(4, 2)
    layer = ops.mixed_precision_ops({}, compute_dtype=torch.float32).Linear(4, 2, dtype=torch.float32, device="cpu")
    layer.load_state_dict({
        "weight": torch.tensor([[1.0, -2.0, 0.5, 3.0], [-0.25, 2.0, 4.0, -1.0]]).to(torch.float8_e4m3fn),
        "bias": torch.tensor([0.5, -1.25]), "weight_scale": torch.tensor(0.75),
        "input_scale": torch.tensor(0.25),
        "comfy_quant": torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8),
    }, strict=False)
    layer.register_parameter("pre_quant_scale", torch.nn.Parameter(torch.ones(4), requires_grad=False))
    versionless = changed is not None and changed.startswith("versionless_")
    if versionless:
        with torch.inference_mode():
            if changed == "versionless_weight":
                layer.weight = torch.nn.Parameter(layer.weight.clone(), requires_grad=False)
            elif changed == "versionless_weight_data":
                layer.weight._qdata = layer.weight._qdata.clone()
            elif changed == "versionless_weight_scale":
                layer.weight._params = replace(layer.weight._params, scale=layer.weight._params.scale.clone())
            else:
                layer.bias = torch.nn.Parameter(layer.bias.clone(), requires_grad=False)
    # A versionless child rejects the entire speculative block, including its
    # earlier eligible peer, before any copy in that block.
    peer = torch.nn.Linear(4, 2) if versionless else None
    candidate = torch.nn.Sequential(peer, layer) if versionless else layer
    inputs = torch.tensor([[1.13, -2.31, 3.77, -4.93], [-5.17, 6.27, 7.39, 8.41]])

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 4

        def get_residency(self):
            return [1] * 4

    class Stream:
        def __init__(self):
            self.device = device

        def wait_stream(self, other):
            pass

        def synchronize(self):
            pass

        def as_context(self, other):
            return nullcontext()

    vbar = VBar()
    destinations = {}
    for index, module in enumerate((head, peer, layer) if versionless else (head, layer)):
        module._v = (vbar, index * 1024, 1024)
        module._v_signature = None
        module._pin_state = {"fast_disk": False}
        module._combined_linear = None
        destinations[id(module._v)] = torch.zeros(memory.vram_aligned_size([module.weight, module.bias]), dtype=torch.uint8)
    compute, demand, staging = Stream(), Stream(), Stream()
    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute)
    monkeypatch.setattr(mm, "get_offload_stream", lambda device: demand)
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: stream.synchronize() if stream else None)
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: nullcontext())
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {staging: SimpleNamespace(size=lambda: 4096)})
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "get_pin", lambda *a, **kw: None)
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "pin_memory", lambda *a, **kw: None)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", lambda allocation: b"new")
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", lambda allocation: None)
    monkeypatch.setattr(prefetch.dinkster_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: destinations[id(allocation)])
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    copies = []
    gather = mm.cast_to_gathered

    def copy(sources, destination, **kwargs):
        copies.append(sources[0] is layer.weight)
        return gather(sources, destination, **kwargs)

    monkeypatch.setattr(mm, "cast_to_gathered", copy)
    # CPU storage stands in for CUDA transport. Resolve the real staged bytes
    # inside the real mixed-precision Linear instead of its CPU bypass path.
    def cast(module, input=None, **kwargs):
        weight, bias = ops.resolve_cast_module_with_vbar(module, input.dtype, torch.device("cpu"), torch.float32,
                                                       kwargs.get("compute_dtype"), kwargs.get("want_requant", False))
        return weight, bias, (None, None, None)

    monkeypatch.setattr(ops, "cast_bias_weight", cast)

    def expected():
        activation = QuantizedTensor.from_float(inputs * layer.pre_quant_scale, layer.layout_type, scale=layer.input_scale)
        return torch.nn.functional.linear(activation.dequantize(), layer.weight.dequantize(), layer.bias)

    before = expected()

    def change_after_staging():
        if versionless:
            assert copies == [False], "ineligible quantized payload was copied before demand"
            assert queue.staged is None
            return
        assert copies == [False, True]
        assert queue.staged is not None
        graph_before = prefetch._graph_weights((layer,))
        with torch.no_grad():
            if changed == "input_scale":
                layer.input_scale.fill_(0.3)
            elif changed == "pre_quant_scale":
                layer.pre_quant_scale.copy_(torch.tensor([1.0, 2.0, 0.5, 3.0]))
            elif changed == "weight_data":
                layer.weight._qdata.copy_(torch.full((2, 4), 2.0, dtype=torch.float8_e4m3fn))
            elif changed == "weight_scale":
                layer.weight._params.scale.mul_(2)
            elif changed == "bias":
                layer.bias.add_(3)
        assert (prefetch._graph_weights((layer,)) != graph_before) == (changed is not None)

    with prefetch.graph_execution(), torch.inference_mode():
        queue = prefetch.make_prefetch_queue([head, candidate], device, {"prefetch_dynamic_vbars": True, "block_streaming": True})
        prefetch.prefetch_queue_pop(queue, device, head, core=change_after_staging)
        after = expected()
        outputs = []
        prefetch.prefetch_queue_pop(queue, device, candidate, core=lambda: outputs.append(layer(inputs)))
        prefetch.prefetch_queue_pop(queue, device, None)
        torch.testing.assert_close(outputs[0], after, rtol=1e-6, atol=1e-6)
        assert copies == ([False, False, True] if versionless else
                          [False, True, True] if changed in ("weight_data", "weight_scale", "bias") else [False, True])
        if changed and not versionless:
            assert not torch.equal(before, after)
    assert not mm.PREFETCHED_CASTS


@pytest.mark.parametrize("jobbed", [False, True])
@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
def test_job_turnover_releases_partial_staging_and_pending_casts(monkeypatch, failure, jobbed):
    device = torch.device("cuda:0")
    transfers, released = [], []
    copied = []
    completed = set()
    computed = set()
    modules = [torch.nn.Linear(3, 1, bias=False), torch.nn.Linear(7, 1, bias=False)]

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 1

        def get_residency(self):
            return [1]

    vbar = VBar()
    for index, module in enumerate(modules):
        module._v = (vbar, index * 1024, 1024)
        module._v_signature = None
        module._pin_state = {"fast_disk": False}

    class Stream:
        def __init__(self, number):
            self.device = device
            self.cuda_stream = number
            self.done = False

        def wait_stream(self, other):
            pass

        def synchronize(self):
            self.done = True
            if self is compute:
                completed.update(computed)

    compute, demand, staged = (Stream(index) for index in range(3))

    def cast(unit, *args, offload_stream=None, **kwargs):
        stream = offload_stream or demand
        if stream is staged:
            job = reservations.current()
            if jobbed:
                assert job.streams[device, stream.cuda_stream] is stream
            else:
                assert job is None
        for module in unit:
            copied.append(module)
            transfer = torch.empty(17)
            transfers.append(weakref.ref(transfer))
            mm.PREFETCHED_CASTS[module] = {"signature": "pinned", "xfer_dest": transfer}
        if stream is staged and failure is RuntimeError:
            raise RuntimeError("partial staged copy failed")
        return stream, False

    def unpin(allocation):
        if allocation is modules[0]._v and modules[0] in computed:
            assert modules[0] in completed, "unpin preceded host compute completion"
        if allocation is modules[1]._v:
            assert staged.done, "unpin preceded staged copy completion"
        released.append(allocation)

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute)
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: nullcontext())
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: stream.synchronize())
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda size: None)
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {stream: SimpleNamespace(size=lambda: 4096) for stream in (demand, staged)})
    monkeypatch.setattr(prefetch.dinkster_inference.ops, "cast_modules_with_vbar", cast)
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "get_pin", lambda *args, **kwargs: None)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", lambda allocation: "pinned")
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", unpin)
    monkeypatch.setattr(reservations, "marked", lambda streams: [])

    def core():
        computed.add(modules[0])
        if failure is asyncio.CancelledError:
            raise asyncio.CancelledError()

    with reservations.job() if jobbed else nullcontext() as job:
        with pytest.raises(failure) if failure else nullcontext():
            with prefetch.graph_execution():
                queue = prefetch.make_prefetch_queue(modules, device, {"prefetch_dynamic_vbars": True, "block_streaming": True})
                mm.PENDING_VBAR_CASTS[37] = ("pending", (None, device, 37))
                prefetch.prefetch_queue_pop(queue, device, modules[0], core=core)
                assert queue.staged is not None
        assert queue.staged is None and queue[0] is None and queue.consumer_stream is None
        assert not prefetch.PREFETCH_QUEUES and not mm.PENDING_VBAR_CASTS
        assert all(module not in mm.PREFETCHED_CASTS for module in modules)
        gc.collect()  # Exception tracebacks can keep the transport's locals in cycles.
        assert all(transfer() is None for transfer in transfers)
        assert "pending" in released
        assert modules[0]._v in released and modules[1]._v in released
        assert isinstance(queue, prefetch._PrefetchQueue)
        assert queue == [None, modules[1], None]
        with prefetch.graph_execution():
            assert not prefetch.PREFETCH_QUEUES
            prefetch.prefetch_queue_pop(queue, device, modules[1], core=lambda: computed.add(modules[1]))
            assert prefetch.PREFETCH_QUEUES[0] is queue
            prefetch.prefetch_queue_pop(queue, device, None)
        assert queue == [None] and queue.staged is None
        # Invocation exit discarded the lookahead; resuming demands a fresh copy.
        assert copied == [modules[0], modules[1], modules[1]]
        assert not prefetch.PREFETCH_QUEUES and not mm.PENDING_VBAR_CASTS
        assert all(transfer() is None for transfer in transfers)
    if jobbed:
        assert not job.active() and not job.streams and not job._graph_resources
    with reservations.job() as next_job, prefetch.graph_execution():
        assert next_job is not job
        assert not prefetch.PREFETCH_QUEUES and not mm.PENDING_VBAR_CASTS
        assert all(transfer() is None for transfer in transfers)


@pytest.mark.parametrize("boundary", [None, "finalizer", "finalizer_first", "finalizer_wait_failed", "finalizer_unproven", "finalizer_cancel", "unpin_failure", "unpin_released", "refused", "error", "cancel", "watermark", "watermark_all", "watermark_cast", "watermark_cast_capacity", "watermark_capacity", "watermark_refused", "watermark_cancel", "watermark_copy", "group_miss", "placement", "signature_contents",
                                     "scratch", "scratch_busy", "scratch_capacity", "scratch_stale", "scratch_cancel", "scratch_copy", "scratch_replaced"])
def test_candidate_admits_every_span_before_real_cast_and_releases_original_pins(monkeypatch, boundary):
    device = torch.device("cuda:0")
    faults, pins, copies, released = [], [], [], []
    retained = []
    finalized = []
    unpins = []
    computing, completed = set(), set()
    failed_unpin = boundary in ("unpin_failure", "unpin_released")
    failed_wait = boundary in ("finalizer_wait_failed", "finalizer_unproven")
    finalizer = boundary in ("finalizer", "finalizer_cancel") or failed_unpin or failed_wait
    # Every member of the candidate is below the watermark and copies out of a host pin
    # of its own; no scratch reader keeps the model busy beside them.
    pinned_sources = finalizer or boundary == "finalizer_first"
    wait_failures = []
    if failed_unpin or boundary == "finalizer_unproven":
        monkeypatch.setattr(reservations, "_QUARANTINED", {})
        monkeypatch.setattr(reservations, "_LEFT", [])
        monkeypatch.setattr(ops.dinkster_inference.graph_memory, "_QUARANTINED", [])

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 1

        def get_residency(self):
            return [1]

    class Stream:
        def __init__(self):
            self.device = device

        def wait_stream(self, other):
            pass

        def synchronize(self):
            if self is compute:
                completed.update(computing)
            if failed_wait and self is staging and computing and not wait_failures:
                wait_failures.append(self)
                raise RuntimeError("staged transfer wait failed")

        def as_context(self, stream):
            return nullcontext()

    current = torch.nn.Linear(3, 1, bias=False)
    candidate = torch.nn.Sequential(*(torch.nn.Linear(n, 1, bias=False) for n in (5, 7, 9)))
    modules = [current, *candidate]
    vbar = VBar()
    for index, module in enumerate(modules):
        module.weight.data.fill_(index + 2)
        module._v = (vbar, index * 1024, 1024)
        module._v_signature = bytearray(b"old")
        module._pin_state = {"fast_disk": False}
        module._combined_linear = None
    if pinned_sources:
        pin_state = {"fast_disk": False}
        candidate.dynamic_pins = {device: pin_state}
        for module in candidate:
            module._pin_state = pin_state
    planned = boundary is not None and boundary.startswith("watermark")
    scratch = boundary is not None and boundary.startswith("scratch") or planned
    if scratch:
        # The admission reader needs no scratch; the other members do. Its
        # lifetime must transfer to those actual readers rather than leak.
        if not planned or boundary in ("watermark_cast", "watermark_cast_capacity"):
            for module in list(candidate)[1:]:
                module.weight._model_dtype = torch.float64
    original_allocations = [module._v for module in modules]
    if planned:
        for index, module in enumerate(list(candidate)[0 if boundary == "watermark_all" else 1:]):
            module._v = (vbar, (32 << 20) + index * 1024, 1024)
        if boundary in ("watermark_refused", "watermark_cancel"):
            # Refuse or cancel after a scratch-only record and a real pin were
            # admitted, before any member of the candidate starts copying.
            candidate[-1]._v = original_allocations[-1]
    if boundary == "group_miss":
        group = SimpleNamespace(linears=list(candidate), _v_weight=object())
        for module in candidate:
            module._combined_linear = group

    packed = {}
    if planned or pinned_sources:
        for module in candidate:
            pin = torch.zeros(prefetch.dinkster_inference.memory_management.vram_aligned_size([module.weight]), dtype=torch.uint8)
            mm.cast_to_gathered([module.weight], pin)
            module._pins = {"weights": {"pin": pin, "registered": True}}
            packed[module] = pin

    def fault(allocation):
        assert not planned or allocation[1] < 32 << 20, "planned scratch must never fault VBAR"
        faults.append(allocation)
        if boundary == "watermark_cancel" and allocation is candidate[-1]._v:
            raise asyncio.CancelledError()
        if allocation is candidate[-1]._v:
            if boundary in ("refused", "watermark_refused"):
                return None
            if boundary == "error":
                raise RuntimeError("candidate fault failed")
            if boundary == "cancel":
                raise asyncio.CancelledError()
            if boundary == "scratch_cancel":
                raise asyncio.CancelledError()
            if boundary == "scratch_stale":
                held = mm.scratch_hold(staging, candidate[0])
                mm.release_scratch(held, candidate[0])
                assert mm.claim_scratch(staging, device, other_reader) is not held
        pins.append(allocation)
        return bytearray(b"old" if boundary == "group_miss" and allocation is candidate[0]._v else b"new")

    def unpin(allocation):
        assert allocation in pins
        unpins.append(allocation)
        if finalizer and allocation is candidate[0]._v:
            assert candidate in completed, "native release preceded consumer completion"
        if finalizer:
            # Another observer may look while this native cleanup is underway.
            reservations.settle()
            assert not finalized, "finalizer cleanup raced a native unpin"
        if boundary == "unpin_failure" and allocation is candidate[0]._v:
            raise RuntimeError("native unpin failed")
        pins.remove(allocation)
        released.append(allocation)
        if boundary == "unpin_released" and allocation is candidate[0]._v:
            raise RuntimeError("native unpin result unavailable")

    real_gather = mm.cast_to_gathered

    def gather(sources, dest, **kwargs):
        owner = next(module for module in modules if sources[0] is module.weight or sources[0] is packed.get(module))
        if owner is not current:
            assert current._v in pins
            assert all(module._v in pins or mm.PREFETCHED_CASTS[module].get("planned_scratch") for module in candidate)
            if pinned_sources:
                assert sources[0] is packed[owner], "the staged copy did not read the host pin"
                assert pin_state["staging_readers"] == len(candidate), "a staged pin copy was queued without its reader"
        if boundary in ("scratch_copy", "watermark_copy") and owner is candidate[-1]:
            raise RuntimeError("scratch copy failed")
        copies.append(owner)
        real_gather(sources, dest, **kwargs)

    compute, demand, staging = Stream(), Stream(), Stream()
    other_reader = object()

    if boundary == "watermark_cast":
        # The transport uses fake CUDA streams over CPU storage. Keep the real
        # private-allocation admission and retirement on that storage's device.
        allocate_private = reservations.allocate_private
        monkeypatch.setattr(reservations, "allocate_private", lambda size, device: allocate_private(size, torch.device("cpu")))

    class Scratch:
        def __init__(self, stream):
            self.stream = stream
            self.bytes = torch.empty(4096, dtype=torch.uint8)

        def size(self):
            if scratch and self.stream is staging:
                assert any(mm.scratch_hold(staging, module) is not None for module in candidate), "capacity read before claim"
                assert boundary != "scratch_busy", "inspected another reader's buffer"
            if boundary == "watermark_cast_capacity":
                # Raw transfers alone fit; the converted destinations do not.
                return 4095
            return 1 if boundary in ("scratch_capacity", "watermark_capacity") else self.bytes.numel()

        def get(self, size, offset):
            hold = next((mm.scratch_hold(self.stream, module) for module in candidate if mm.scratch_hold(self.stream, module) is not None), None)
            assert hold is not None and hold.current() and hold.submitted
            return self.bytes[offset:offset + size]

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute)
    monkeypatch.setattr(mm, "get_offload_stream", lambda device: demand)
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: stream.synchronize())
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda size: None)
    monkeypatch.setattr(mm, "cast_to_gathered", gather)
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {stream: Scratch(stream) for stream in (demand, staging)})
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "get_pin",
                        lambda module, subset="weights", **kw: packed.get(module) if pinned_sources and subset == "weights" else None)
    def pin_host(module, *a, **kw):
        assert not mm.PREFETCHED_CASTS.get(module, {}).get("planned_scratch"), "planned scratch must not grow host pins"

    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "pin_memory", pin_host)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", unpin)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.dinkster_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: allocation if isinstance(allocation, torch.Tensor) else torch.empty(1024, dtype=torch.uint8))
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})

    def run_current():
        assert torch.equal(prefetch.dinkster_inference.memory_management.interpret_gathered_like([current.weight], mm.PREFETCHED_CASTS[current]["xfer_dest"])[0], current.weight)
        if boundary in ("finalizer_first", "refused", "error", "watermark_capacity", "watermark_cast_capacity", "watermark_refused", "scratch_busy", "scratch_capacity", "scratch_stale"):
            assert copies == [current] and pins == [current._v]
            assert queue.staged is None
            if boundary == "finalizer_first":
                # Staging read no pin beside the finalizer; the demand casts follow it.
                assert not finalized and not pin_state.get("staging_readers", 0)
                finalizer_may_end.set()
                finalizing.join(10)
                assert not finalizing.is_alive() and len(finalized) == 1
        else:
            assert copies == modules
            if finalizer:
                patcher = SimpleNamespace(model=candidate, load_device=device)
                reservations.leaving(patcher, lambda: finalized.append(tuple(pins)))
                assert not finalized, "the finalizer ran while a future block was staged"
                # Retirement belongs to the original state, not a mutable layer.
                for module in candidate:
                    module._pin_state = {"fast_disk": False}
            if scratch:
                hold = mm.scratch_hold(staging, candidate[1])
                assert hold is not None and hold.current()
                assert hold.submitted
                assert (id(candidate[0]) in hold.readers) == (boundary == "watermark_all")
                assert all(mm.PREFETCHED_CASTS[module]["scratch"] is hold for module in list(candidate)[1:])
                assert mm.claim_scratch(staging, device, other_reader) is None
                if planned:
                    with pytest.raises(RuntimeError, match="admitted fixed-stream destination"):
                        ops.cast_modules_with_vbar(list(candidate), None, device, None, True,
                                                   offload_stream=staging, prefaulted=True, scratch_hold=hold)
                    assert copies == modules
                if boundary == "scratch_replaced":
                    for module in list(candidate)[1:]:
                        mm.release_scratch(hold, module, ordered=True)
                    replacement = mm.claim_scratch(staging, device, other_reader)
                    assert replacement is not hold
                    mm.STREAM_AIMDO_CAST_BUFFERS[staging].bytes.zero_()
            if boundary == "placement":
                candidate[0]._v = (vbar, 8192, 1024)
            elif boundary == "signature_contents":
                candidate[0]._v_signature[0] = 42

    expected_error = asyncio.CancelledError if boundary in ("cancel", "scratch_cancel", "watermark_cancel", "finalizer_cancel") else RuntimeError if boundary in ("scratch_copy", "watermark_copy") or failed_unpin or failed_wait else None
    if boundary == "finalizer_unproven":

        def device_wait(device):
            if wait_failures:
                raise RuntimeError("device completion failed")

        monkeypatch.setattr(torch.cuda, "synchronize", device_wait)
    if boundary == "finalizer_first":
        # The finalizer of the model's last patcher is at work when staging asks.
        finalizer_at_work, finalizer_may_end = threading.Event(), threading.Event()

        def finalize():
            finalizer_at_work.set()
            assert finalizer_may_end.wait(10)
            finalized.append(tuple(pins))

        finalizing = threading.Thread(target=reservations.leaving, args=(SimpleNamespace(model=candidate, load_device=device), finalize))
        finalizing.start()
        assert finalizer_at_work.wait(10)
    with pytest.raises(expected_error) if expected_error else nullcontext():
        with prefetch.graph_execution():
            if boundary == "scratch_busy":
                mm.claim_scratch(staging, device, other_reader)
            queue = prefetch.make_prefetch_queue([current, candidate], device, {"prefetch_dynamic_vbars": True, "block_streaming": True})
            prefetch.prefetch_queue_pop(queue, device, current, core=run_current)
            if boundary in (None, "finalizer", "finalizer_first", "finalizer_wait_failed", "finalizer_unproven", "finalizer_cancel", "unpin_failure", "unpin_released", "group_miss", "placement", "signature_contents", "scratch", "scratch_replaced", "watermark", "watermark_all", "watermark_cast"):
                # The current pin retires before demand casting after a discard.

                def gather_candidate(sources, dest, **kwargs):
                    copies.append(next(module for module in candidate if sources[0] is module.weight or sources[0] is packed.get(module)))
                    real_gather(sources, dest, **kwargs)

                monkeypatch.setattr(mm, "cast_to_gathered", gather_candidate)

                def run_candidate():
                    if finalizer:
                        assert not finalized, "the finalizer ran before the staged consumer"
                    computing.add(candidate)
                    if boundary == "finalizer_cancel":
                        raise asyncio.CancelledError()
                    for module in candidate:
                        value = prefetch.dinkster_inference.memory_management.interpret_gathered_like([module.weight], mm.PREFETCHED_CASTS[module]["xfer_dest"])[0]
                        assert torch.equal(value, module.weight)
                        if planned:
                            weight, _ = ops.resolve_cast_module_with_vbar(module, torch.float64, device, torch.float64, None, False)
                            assert torch.equal(weight, module.weight.to(torch.float64))
                            if boundary == "watermark_cast" and module is not candidate[0]:
                                assert mm.PREFETCHED_CASTS[module]["cast_dest"] is not None
                                assert weight.untyped_storage().data_ptr() == mm.STREAM_AIMDO_CAST_BUFFERS[staging].bytes.untyped_storage().data_ptr()
                                record = mm.PREFETCHED_CASTS[module]
                                destination, record["cast_dest"] = record["cast_dest"], None
                                try:
                                    with pytest.raises(RuntimeError, match="missing its admitted destination"):
                                        ops.resolve_cast_module_with_vbar(module, torch.float64, device, torch.float64, None, False)
                                finally:
                                    record["cast_dest"] = destination
                                kept, _ = ops.cast_bias_weight(module, dtype=torch.float64, device=device, bias_dtype=torch.float64, offloadable=False)
                                retained.append((kept, module.weight.to(torch.float64)))

                prefetch.prefetch_queue_pop(queue, device, candidate, core=run_candidate)
                expected = modules + list(candidate) if boundary in ("placement", "signature_contents", "scratch_replaced") else modules
                assert copies == expected
    if failed_unpin:
        reservations.settle()
        assert not finalized, "failed native unpin must not release the model's owner"
        assert pin_state["staging_readers"] > 0
        states = ops.dinkster_inference.graph_memory._QUARANTINED
        assert states and candidate[0] in states[0][0].prefetches
        assert states[0][0].prefetches[candidate[0]]["staging_pin_state"] is pin_state
        attempted = list(unpins)
        monkeypatch.setattr(ops.dinkster_inference.graph_memory._THREAD, "graphs", states[0][0])
        for _ in range(2):
            with pytest.raises(RuntimeError, match="unproven completion"):
                mm.cleanup_cast_module(candidate[0])
        assert unpins == attempted, "an ambiguous native unpin must never be retried"
        with pytest.raises(RuntimeError, match="restart the process"):
            prefetch.ensure_device_available(device)
        return
    if boundary == "finalizer_unproven":
        # Nothing shows the staged copies over: every reader stays, and the work of the
        # patcher that has gone keeps waiting, whoever looks.
        reservations.settle()
        assert wait_failures and not finalized and pin_state["staging_readers"] == len(candidate)
        assert all(module._v in pins for module in candidate)
        assert reservations.quarantined(device) is not None
        return
    assert not pins
    if failed_wait:
        assert wait_failures, "the wait for the staged transfer was never made"
    if boundary == "finalizer_first":
        assert len(finalized) == 1 and not pin_state.get("staging_readers", 0)
    if finalizer:
        assert finalized == [()], "finalizer cleanup must follow every native unpin"
        assert not pin_state["staging_readers"]
        assert unpins == original_allocations, "successful native release must run once per allocation"
    assert all(module not in mm.PREFETCHED_CASTS for module in modules)
    assert not mm.SCRATCH_HOLDS
    assert all(module._pins["weights"].get("staging_readers", 0) == 0 for module in packed)
    mm.STREAM_AIMDO_CAST_BUFFERS[staging].bytes.zero_()
    for kept, expected in retained:
        assert torch.equal(kept, expected)
    if boundary == "watermark_cast":
        assert len(reservations._PRIVATE_ALLOCATIONS) == len(retained) == 2
        assert all(allocation.retired for allocation in reservations._PRIVATE_ALLOCATIONS)
    if boundary in ("cancel", "scratch_cancel", "watermark_cancel"):
        assert copies == [current]
    if boundary == "placement":
        assert original_allocations[1] in released
    if boundary in ("watermark_capacity", "watermark_cast_capacity"):
        assert faults == [current._v]
    elif boundary == "watermark_all":
        assert faults == [current._v]
    elif boundary in ("watermark_refused", "watermark_cancel"):
        assert faults == [current._v, candidate[0]._v, candidate[-1]._v]
    elif planned:
        assert faults == [current._v, candidate[0]._v]
    if boundary in (None, "group_miss", "refused", "error", "cancel"):
        assert faults == original_allocations


@pytest.mark.parametrize("mode", ["cold", "pressure", "unregistered", "short", "selection_replace",
                                  "consume_loss", "consume_replace", "cancel", "copy_error", "loaded", "fast",
                                  "steal_race", "unregister_race", "truncate_race", "late_loss", "late_unproven"])
@pytest.mark.parametrize("convert", [False, True])
def test_planned_staging_requires_retained_packed_sources_and_recovers(monkeypatch, mode, convert):
    """Demand can warm a mixed unit; a refused source never disables future lookahead."""
    from dinkster_inference import pinned_memory, model_patcher

    device = torch.device("cuda:0")
    pass_index = 0
    copies, entries, faults, staged_passes = [], [], [], []
    speculative_registrations = []
    injected = False
    eviction = None
    real_pin_memory = pinned_memory.pin_memory
    reclaim_started, reclaim_finish = threading.Event(), threading.Event()
    reclaim_worker = None
    reclaim_errors = []
    in_flight = []

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 1

        def get_residency(self):
            return [1]

    vbar = VBar()
    current = torch.nn.Linear(3, 1, bias=False)
    candidate = torch.nn.Sequential(*(torch.nn.Linear(n, 1, bias=True) for n in (5, 7, 9)))
    modules = [current, *candidate]
    for index, module in enumerate(modules):
        module.weight.data.fill_(index + 2)
        if module.bias is not None:
            module.bias.data.fill_(-index - 3)
        # Mixed unit: its first member uses VBAR, the last two require scratch.
        module._v = (vbar, (index - 1) * (32 << 20) if index >= 2 else index * 4096, 4096)
        module._v_signature = None
        module._combined_linear = None
        module._pin_state = {"fast_disk": mode == "fast", "writable": False}
        if convert:
            module.weight._model_dtype = torch.float64
            if module.bias is not None:
                module.bias._model_dtype = torch.float64

    scratch_modules = list(candidate)[1:]
    target = scratch_modules[-1]

    def start_reclaim():
        nonlocal reclaim_worker, injected
        entry = target._pins["weights"]
        size = entry["pin"].nbytes
        host = SimpleNamespace(size=size, truncate=lambda *a, **kw: None)
        bucket_entry = [-1, 1, target]
        pool = (host, [(target, 0)], [0], [size], [0], {size: [bucket_entry]})
        entry.update(stack_index=0, balancer_entry=bucket_entry)
        requester = torch.nn.Linear(1, 1, bias=False)
        requester._pin_state = {"writable": False, "weights": pool}
        requester._pins = {"weights": {"balancer_priority": 2}}
        patcher = object.__new__(model_patcher.ModelPatcherDynamic)
        patcher.model = SimpleNamespace(dynamic_pins={device: {"weights": pool}})
        patcher.load_device = device
        patcher.get_all_callbacks = lambda callback: []

        def pause(*args):
            reclaim_started.set()
            assert reclaim_finish.wait(10), "reclaim was not released"
            return 0

        monkeypatch.setattr(mm, "sync_all_offload_streams", pause)
        monkeypatch.setattr(torch.cuda, "cudart", lambda: SimpleNamespace(cudaHostUnregister=pause))
        monkeypatch.setattr(pinned_memory, "flush_pin", pause)

        def reclaim():
            try:
                if mode == "steal_race":
                    pinned_memory._steal_pin(requester, pool[1], pool[5], size, 2, "weights")
                elif mode == "unregister_race":
                    patcher.unregister_inactive_pins(size, subsets=["weights"])
                else:
                    patcher.partially_unload_ram(size, subsets=["weights"])
            except BaseException as error:
                reclaim_errors.append(error)

        reclaim_worker = threading.Thread(target=reclaim)
        reclaim_worker.start()
        assert reclaim_started.wait(10), "reclaim did not reach its native boundary"
        injected = True

    def invalidate():
        nonlocal injected
        entry = target._pins["weights"]
        if mode.endswith("replace"):
            target._pins["weights"] = {"pin": entry["pin"].clone(), "registered": True}
            entries.append(target._pins["weights"])
        else:
            del entry["pin"]
        injected = True

    class Stream:
        def __init__(self):
            self.device = device

        def wait_stream(self, other):
            if self is staging and pass_index == 1 and mode in ("consume_loss", "consume_replace") and not injected:
                invalidate()

        def synchronize(self):
            pass

        def as_context(self, stream):
            return nullcontext()

    compute, demand, staging = Stream(), Stream(), Stream()

    class Scratch:
        def __init__(self, stream):
            self.stream = stream
            self.bytes = torch.zeros(16384, dtype=torch.uint8)

        def size(self):
            if self.stream is staging and pass_index == 1 and mode == "selection_replace" and not injected:
                invalidate()
            if self.stream is staging and pass_index == 1 and mode.endswith("_race") and not injected:
                start_reclaim()
            return self.bytes.numel()

        def get(self, size, offset):
            return self.bytes[offset:offset + size]

    def fault(allocation):
        if current in mm.PREFETCHED_CASTS and allocation is not current._v:
            assert allocation[1] < 32 << 20, "speculation faulted a scratch-only span"
        faults.append(allocation)
        return "new" if allocation[1] < 32 << 20 else None

    def pin_host(module, subset="weights", size=None):
        assert not mm.PREFETCHED_CASTS[module].get("planned_scratch"), "speculation packed a new source"
        if mode == "pressure" and pass_index < 2:
            return
        pin = torch.zeros(size, dtype=torch.uint8)
        entry = {"pin": pin, "registered": True}
        module.__dict__.setdefault("_pins", {})[subset] = entry
        entries.append(entry)

    def get_pin(module, subset="weights", *, register=True):
        record = mm.PREFETCHED_CASTS.get(module, {})
        if register and record.get("planned_scratch"):
            speculative_registrations.append(module)
        entry = module.__dict__.get("_pins", {}).get(subset, {})
        pin = entry.get("pin")
        if pin is not None and pin.nbytes != prefetch.dinkster_inference.memory_management.vram_aligned_size([module.weight, module.bias]):
            return None
        if register and pin is not None:
            entry["registered"] = True
        return pin

    real_gather = mm.cast_to_gathered

    def gather(sources, dest, **kwargs):
        records = [mm.PREFETCHED_CASTS.get(module, {}) for module in modules]
        planned = next((record for record in records if record.get("packed_source") is not None
                        and sources[0] is record["packed_source"][2]), None)
        if kwargs.get("stream") is staging:
            if planned is not None:
                assert planned["packed_source"][1]["staging_readers"] == 1
                if mode == "copy_error" and pass_index == 1:
                    raise RuntimeError("packed copy failed")
            copies.append((pass_index, "stage", sum(source.nbytes for source in sources if source is not None)))
        else:
            copies.append((pass_index, "demand", sum(source.nbytes for source in sources if source is not None)))
        real_gather(sources, dest, **kwargs)
        if (kwargs.get("stream") is staging and planned is not None and pass_index == 1
                and mode in ("late_loss", "late_unproven") and not injected):
            in_flight.append((mm.graph_state(), planned))
            invalidate()

    def synchronize(device):
        if in_flight:
            assert in_flight[0][1]["packed_source"][1]["staging_readers"] == 1
            if mode == "late_unproven":
                raise RuntimeError("device completion failed")

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "DISABLE_PINNED_MEMORY", False)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute)
    monkeypatch.setattr(mm, "get_offload_stream", lambda device: demand)
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: stream.synchronize())
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda size: None)
    monkeypatch.setattr(mm, "cast_to_gathered", gather)
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    if mode == "late_unproven":
        monkeypatch.setattr(reservations, "_QUARANTINED", {})
        monkeypatch.setattr(ops.dinkster_inference.graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {stream: Scratch(stream) for stream in (demand, staging)})
    monkeypatch.setattr(pinned_memory, "get_pin", get_pin)
    monkeypatch.setattr(pinned_memory, "pin_memory", pin_host)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", lambda allocation: None)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(prefetch.dinkster_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: allocation if isinstance(allocation, torch.Tensor) else torch.empty(4096, dtype=torch.uint8))

    def run_candidate():
        for module in candidate:
            dtype = torch.float64 if convert else torch.float32
            weight, bias = ops.resolve_cast_module_with_vbar(module, dtype, torch.device("cpu"), dtype, None, False)
            assert torch.equal(weight, module.weight.to(dtype))
            assert torch.equal(bias, module.bias.to(dtype))

    for pass_index in range(4):
        if pass_index == 1 and mode in ("unregistered", "short"):
            entry = target._pins["weights"]
            if mode == "unregistered":
                entry["registered"] = False
            else:
                entry["pin"] = entry["pin"][:-1]
        expected_stage = pass_index > (2 if mode == "pressure" else 0)
        if pass_index == 1 and mode in ("unregistered", "short", "selection_replace", "consume_loss", "consume_replace", "steal_race", "unregister_race", "truncate_race", "late_loss"):
            expected_stage = False
        expected_error = asyncio.CancelledError if mode == "cancel" and pass_index == 1 else RuntimeError if mode in ("copy_error", "late_unproven") and pass_index == 1 else None
        with pytest.raises(expected_error) if expected_error else nullcontext():
            with prefetch.graph_execution():
                queue = prefetch.make_prefetch_queue([current, candidate], device, {"prefetch_dynamic_vbars": True, "block_streaming": True})

                def run_current():
                    nonlocal eviction
                    if reclaim_worker is not None:
                        reclaim_finish.set()
                        reclaim_worker.join(10)
                        assert not reclaim_worker.is_alive() and not reclaim_errors
                    assert (queue.staged is not None) == expected_stage
                    if expected_stage:
                        staged_passes.append(pass_index)
                        transfers = [size for p, kind, size in copies if p == pass_index and kind == "stage"]
                        assert len(transfers) == len(candidate)
                        packed_bytes = sum(prefetch.dinkster_inference.memory_management.vram_aligned_size([m.weight, m.bias]) for m in scratch_modules)
                        # Fast-disk demand leaves the VBAR member unpacked; only
                        # the scratch members must transfer complete packed pins.
                        resident_bytes = candidate[0].weight.nbytes + candidate[0].bias.nbytes if mode == "fast" else prefetch.dinkster_inference.memory_management.vram_aligned_size([candidate[0].weight, candidate[0].bias])
                        assert sum(transfers) == packed_bytes + resident_bytes
                    else:
                        assert sum(p == pass_index and kind == "stage" for p, kind, _ in copies) == (2 if mode == "late_loss" and pass_index == 1 else 0)
                        assert all(module not in mm.PREFETCHED_CASTS for module in candidate)
                    if mode == "cold" and not convert and pass_index == 3:
                        # Exercise the real three eviction paths while the packed
                        # source belongs to an outstanding staged transfer.
                        entry = target._pins["weights"]
                        size = entry["pin"].nbytes
                        idle = SimpleNamespace(_pins={"weights": {"pin": torch.zeros(size, dtype=torch.uint8), "registered": True}})
                        truncated = []
                        host = SimpleNamespace(size=2 * size, truncate=lambda *a, **kw: truncated.append(a))
                        bucket_entry = [-1, 1, target]
                        pool = (host, [(idle, 0), (target, size)], [1], [2 * size], [0], {size: [bucket_entry]})
                        entry.update(stack_index=1, balancer_entry=bucket_entry)
                        requester = torch.nn.Linear(1, 1, bias=False)
                        requester._pin_state = {"writable": False, "weights": pool}
                        requester._pins = {"weights": {"balancer_priority": 2}}
                        patcher = object.__new__(model_patcher.ModelPatcherDynamic)
                        patcher.model = SimpleNamespace(dynamic_pins={device: {"weights": pool}})
                        patcher.load_device = device
                        patcher.get_all_callbacks = lambda callback: []
                        monkeypatch.setattr(torch.cuda, "cudart", lambda: SimpleNamespace(cudaHostUnregister=lambda pointer: 0))
                        monkeypatch.setattr(mm, "ensure_pin_budget", lambda *a, **kw: False)
                        monkeypatch.setattr(mm, "sync_all_offload_streams", lambda: None)
                        monkeypatch.setattr(prefetch.dinkster_inference.memory_management, "extra_ram_release", lambda *a: None)
                        assert patcher.unregister_inactive_pins(2 * size, subsets=["weights"]) == size
                        assert entry["registered"] and pool[2][0] == 1
                        assert patcher.partially_unload_ram(size, subsets=["weights"]) == 0
                        assert real_pin_memory(requester, subset="weights", size=size) is False
                        assert entry["registered"] and not truncated
                        eviction = patcher, requester, size, truncated
                    if mode == "cancel" and pass_index == 1:
                        raise asyncio.CancelledError()

                prefetch.prefetch_queue_pop(queue, device, current, core=run_current)
                prefetch.prefetch_queue_pop(queue, device, candidate, core=run_candidate)
        if mode == "late_unproven" and pass_index == 1:
            state, record = in_flight[0]
            assert state.resources.completion_error is not None
            assert record["packed_source"][1]["staging_readers"] == 1
            assert state.prefetches[scratch_modules[0]] is record
            assert mm.SCRATCH_HOLDS
            assert reservations.quarantined(device) is not None
            return
        assert not mm.PREFETCHED_CASTS and not mm.SCRATCH_HOLDS
        assert all(entry.get("staging_readers", 0) == 0 for entry in entries)
        if pass_index == 0 and mode == "loaded":
            for module in scratch_modules:
                module._pins["weights-loaded"] = module._pins.pop("weights")
    assert 3 in staged_passes, "a cold/refused unit permanently lost lookahead"
    assert not speculative_registrations
    if eviction is not None:
        patcher, requester, size, truncated = eviction
        assert real_pin_memory(requester, subset="weights", size=size) is True
        assert patcher.unregister_inactive_pins(size, subsets=["weights"]) == size
        assert patcher.partially_unload_ram(size, subsets=["weights"]) == size
        assert truncated


@pytest.mark.parametrize("boundary", [None, "completed", "consumer_switch", "private", "cancel", "mutation", "wait_failed", "wait_unproven"])
def test_staged_handoff_reuses_two_slots_without_releasing_live_readers(monkeypatch, boundary):
    device = torch.device("cuda:0")
    copies, reads, waits, outcomes, pins = [], [], [], [], []
    submitted = set()
    injected = False
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(reservations, "_LEFT", [])
    monkeypatch.setattr(ops.dinkster_inference.graph_memory, "_QUARANTINED", [])

    class Event:
        def __init__(self, stream):
            self.stream, self.end = stream, len(stream.work)

        def query(self):
            return self.stream.done >= self.end

        def synchronize(self):
            waits.append("event")
            self.stream.run(self.end)

    class Stream:
        def __init__(self, name):
            self.device, self.name = device, name
            self.work, self.done = [], 0

        def run(self, end):
            while self.done < end:
                self.work[self.done]()
                self.done += 1

        def wait_stream(self, other):
            nonlocal injected
            if (boundary in ("wait_failed", "wait_unproven") and not injected
                    and self is streams[0] and other is compute
                    and prefetch._graph_state().retired_prefetches):
                injected = True
                raise RuntimeError("scratch handoff wait failed")
            end = len(other.work)
            self.work.append(lambda: other.run(end))

        def record_event(self):
            return Event(self)

        def synchronize(self):
            waits.append(self.name)
            if boundary == "wait_unproven" and injected:
                raise RuntimeError("stream completion unproven")
            self.run(len(self.work))

        def as_context(self, stream):
            return nullcontext()

    compute = Stream("compute")
    switched = Stream("switched")
    active = [compute]
    streams = [Stream("slot0"), Stream("slot1")]

    class Scratch:
        def __init__(self):
            self.bytes = torch.empty(4096, dtype=torch.uint8)

        def size(self):
            return self.bytes.numel()

        def get(self, size, offset):
            return self.bytes[offset:offset + size]

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 1

        def get_residency(self):
            return [1]

    vbar = VBar()
    modules = [torch.nn.Linear(n, 1, bias=False) for n in (3, 7, 5, 9)]
    storage = {}
    for index, module in enumerate(modules):
        module.weight.data.copy_(torch.arange(module.weight.numel()).reshape_as(module.weight) + 11 * index)
        module.weight._model_dtype = torch.float64
        module._v = (vbar, index * 1024, 1024)
        module._v_signature = bytearray(b"old")
        module._pin_state = {"fast_disk": False}
        module._combined_linear = None
        storage[module._v] = torch.empty(1024, dtype=torch.uint8)

    def fault(allocation):
        pins.append(allocation)
        return bytearray(b"new")

    def unpin(allocation):
        index = next(i for i, module in enumerate(modules) if module._v == allocation)
        assert index not in submitted or index in reads, "native source released before its consumer"
        pins.remove(allocation)

    real_gather = mm.cast_to_gathered

    def gather(sources, destination, **kwargs):
        index = next(i for i, module in enumerate(modules) if sources[0] is module.weight)
        copies.append(index)
        # The DMA remains pending until its producer runs, including its source
        # references. Actual byte copies and consumer reads use the two buffers.
        kwargs["stream"].work.append(lambda: real_gather(sources, destination, **kwargs))

    real_stage = prefetch._stage_next

    def stage(queue, target):
        result = real_stage(queue, target)
        outcomes.append(result)
        return result

    def device_completion(device):
        if boundary == "wait_unproven" and injected:
            raise RuntimeError("device completion unproven")
        compute.run(len(compute.work))
        switched.run(len(switched.work))
        for stream in streams:
            stream.run(len(stream.work))

    monkeypatch.setattr(mm, "NUM_STREAMS", 2)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: active[0])
    demand_streams = iter(streams * 5)
    monkeypatch.setattr(mm, "get_offload_stream", lambda device: next(demand_streams))
    monkeypatch.setattr(mm, "sync_stream", lambda device, stream: active[0].wait_stream(stream))
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: nullcontext())
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda size: None)
    monkeypatch.setattr(mm, "cast_to_gathered", gather)
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {stream: Scratch() for stream in streams})
    monkeypatch.setattr(mm, "LARGEST_AIMDO_CASTED_WEIGHT", (None, 0))
    monkeypatch.setattr(prefetch, "_stage_next", stage)
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "get_pin", lambda *a, **kw: None)
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "pin_memory", lambda *a, **kw: None)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", unpin)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.dinkster_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: allocation if isinstance(allocation, torch.Tensor) else storage[allocation])
    monkeypatch.setattr(torch.cuda, "synchronize", device_completion)
    pointers = [buffer.bytes.data_ptr() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values()]
    private = []
    finalized = []

    expected_error = (asyncio.CancelledError if boundary == "cancel" else
                      RuntimeError if boundary in ("wait_failed", "wait_unproven") else None)
    with pytest.raises(expected_error) if expected_error else nullcontext():
        with prefetch.graph_execution():
            state = prefetch._graph_state()
            queue = prefetch.make_prefetch_queue(modules, device, {"prefetch_dynamic_vbars": True, "block_streaming": True})
            for index, module in enumerate(modules):
                def core(index=index, module=module):
                    record = mm.PREFETCHED_CASTS[module]
                    assert record["scratch"].current()
                    assert not record.get("private_allocations")
                    value = prefetch.dinkster_inference.memory_management.interpret_gathered_like([module.weight], record["xfer_dest"])[0]
                    assert value.untyped_storage().data_ptr() in pointers
                    expected = module.weight.detach().clone()
                    source_state = record.get("staging_pin_state")
                    if boundary == "private" and index == 0:
                        private.append(mm.allocate_private_cast(64, torch.device("cpu"), record))
                        private.append(record["private_allocations"][0])

                    def consume():
                        assert torch.equal(value, expected), "slot overwritten before its last consumer"
                        assert module._v in pins
                        if private:
                            assert not private[1].retired
                        if source_state is not None:
                            assert source_state["staging_readers"] > 0
                        reads.append(index)

                    active[0].work.append(consume)
                    submitted.add(index)
                    if boundary == "cancel" and index == 2:
                        raise asyncio.CancelledError()

                prefetch.prefetch_queue_pop(queue, device, module, core=core)
                if index == 1 and boundary == "mutation":
                    modules[2].weight = torch.nn.Parameter(modules[2].weight.detach().clone() + 17)
                    modules[2].weight._model_dtype = torch.float64
                if index == 0 and boundary == "consumer_switch":
                    active[0] = switched
                if index == 1 and boundary == "completed":
                    completion = state.retired_prefetches[0][0]
                    compute.run(completion.end)
                if index == 2 and boundary == "consumer_switch":
                    switched.run(len(switched.work))
                    assert sorted(reads) == [0, 1, 2]
                    assert reads.index(0) < reads.index(2)
                if index == 2 and boundary == "completed":
                    assert modules[0] not in state.prefetches
            if boundary is None:
                assert outcomes == ["staged", "staged", "staged", "end_of_queue"]
                assert copies == [0, 1, 2, 3]
                assert not waits, "host wait moved into handoff or scratch acquisition"
                assert not reads, "the test must leave all compute pending until cleanup"
                assert len(state.retired_prefetches) == 3
                assert len(mm.STREAM_AIMDO_CAST_BUFFERS) == 2
                assert [buffer.bytes.data_ptr() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values()] == pointers
                modules[1].dynamic_pins = {device: modules[1]._pin_state}

                def finalize():
                    assert 1 in reads and modules[1]._v not in pins
                    finalized.append(True)

                reservations.leaving(SimpleNamespace(model=modules[1], load_device=device), finalize)
                assert not finalized, "model source finalized while a retired reader was live"
    if boundary == "wait_unproven":
        assert state.resources.completion_error is not None
        assert pins and mm.SCRATCH_HOLDS
        assert state.retired_prefetches and state.prefetches
        assert reservations.quarantined(device) is not None
        assert not reads
    else:
        assert sorted(reads) == ([0] if boundary == "wait_failed" else [0, 1, 2] if boundary == "cancel" else [0, 1, 2, 3])
        assert not pins and not mm.SCRATCH_HOLDS and not mm.PREFETCHED_CASTS
        assert all(not module._pin_state.get("staging_readers", 0) for module in modules)
        if private:
            assert private[1].retired
        if boundary is None:
            assert finalized == [True]
