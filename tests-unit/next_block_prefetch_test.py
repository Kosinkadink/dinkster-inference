"""CPU transport controls for the public prefetch queue contract, not GPU timing evidence."""

import asyncio
from contextlib import nullcontext
import gc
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


@pytest.mark.parametrize("stop", [None, "copy", "core", "completion", "capacity", "resident_capacity", "cast_capacity", "single_stream", "patched", "graph_transition", "graph_to_eager", "hooked", "hooked_cancel", "repeated_layer", "resident_inference_weight", "stale_weight", "stale_signature", "stale_dtype", "stale_patch", "stale_placement"])
def test_queue_reads_each_transfer_once_and_releases_both_slots(monkeypatch, stop):
    device = torch.device("cuda:0")
    pending = {}
    copied = []
    output = []
    computed = set()
    completed = set()
    completion_failures = []

    class ComputeStream:
        def synchronize(self):
            if stop == "completion" and computed and not completion_failures:
                completion_failures.append(True)
                raise RuntimeError("completion failed")
            completed.update(computed)

    compute_stream = ComputeStream()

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
    modules = [ops.manual_cast.Linear(n, 1, bias=False) for n in (3, 7, 5, 9)]
    for i, s in enumerate(modules):
        s.weight.data.fill_(i + 1)
        s._v = (vbar, i * (32 << 20), 1024)
        s._v_signature = "new" if stop == "graph_transition" else None
        s._pin_state = {"fast_disk": False}
    if stop == "resident_inference_weight":
        # Tiny norm weights are loaded directly on the device during ordinary
        # sampling's inference-mode load. They are not part of the staged copy.
        with torch.inference_mode():
            modules[1].add_module("q_norm", torch.nn.RMSNorm(7))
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
        output.append(s(value).item() if hooked else value.sum().item())
        if stop == "resident_inference_weight":
            if s is modules[0]:
                with torch.inference_mode():
                    modules[1].q_norm.weight.fill_(4)
            elif s is modules[1]:
                assert torch.equal(s.q_norm.weight, torch.full((7,), 4.0))
        if s is modules[0] and stop == "repeated_layer" and copied.count(s) == 1:
            assert modules[1] not in copied
        elif s is modules[0] and stop not in ("capacity", "cast_capacity", "single_stream", "patched"):
            # Lookahead is submitted before compute, but compute does not wait for it.
            assert modules[1] in copied and not mm.PREFETCHED_CASTS[modules[1]]["ready"]
        if s is modules[0] and stop == "cast_capacity":
            assert modules[1] not in copied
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
                queue = prefetch.make_prefetch_queue(modules, device, {"prefetch_dynamic_vbars": True})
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


@pytest.mark.parametrize("boundary", [None, "refused", "error", "cancel", "watermark", "watermark_all", "watermark_cast", "watermark_cast_capacity", "watermark_capacity", "watermark_refused", "watermark_cancel", "watermark_copy", "group_miss", "placement", "signature_contents",
                                     "scratch", "scratch_busy", "scratch_capacity", "scratch_stale", "scratch_cancel", "scratch_copy", "scratch_replaced"])
def test_candidate_admits_every_span_before_real_cast_and_releases_original_pins(monkeypatch, boundary):
    device = torch.device("cuda:0")
    faults, pins, copies, released = [], [], [], []
    retained = []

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
            pass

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
    if planned:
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
        pins.remove(allocation)
        released.append(allocation)

    real_gather = mm.cast_to_gathered

    def gather(sources, dest, **kwargs):
        owner = next(module for module in modules if sources[0] is module.weight or sources[0] is packed.get(module))
        if owner is not current:
            assert current._v in pins
            assert all(module._v in pins or mm.PREFETCHED_CASTS[module].get("planned_scratch") for module in candidate)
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
    monkeypatch.setattr(prefetch.dinkster_inference.pinned_memory, "get_pin", lambda *a, **kw: None)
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
        if boundary in ("refused", "error", "watermark_capacity", "watermark_cast_capacity", "watermark_refused", "scratch_busy", "scratch_capacity", "scratch_stale"):
            assert copies == [current] and pins == [current._v]
            assert queue.staged is None
        else:
            assert copies == modules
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

    expected_error = asyncio.CancelledError if boundary in ("cancel", "scratch_cancel", "watermark_cancel") else RuntimeError if boundary in ("scratch_copy", "watermark_copy") else None
    with pytest.raises(expected_error) if expected_error else nullcontext():
        with prefetch.graph_execution():
            if boundary == "scratch_busy":
                mm.claim_scratch(staging, device, other_reader)
            queue = prefetch.make_prefetch_queue([current, candidate], device, {"prefetch_dynamic_vbars": True})
            prefetch.prefetch_queue_pop(queue, device, current, core=run_current)
            if boundary in (None, "group_miss", "placement", "signature_contents", "scratch", "scratch_replaced", "watermark", "watermark_all", "watermark_cast"):
                # The current pin retires before demand casting after a discard.

                def gather_candidate(sources, dest, **kwargs):
                    copies.append(next(module for module in candidate if sources[0] is module.weight or sources[0] is packed.get(module)))
                    real_gather(sources, dest, **kwargs)

                monkeypatch.setattr(mm, "cast_to_gathered", gather_candidate)

                def run_candidate():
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
    assert not pins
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
                                  "steal_race", "unregister_race", "truncate_race", "late_loss", "late_unproven", "diagnostics"])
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

    diagnostics = None
    if mode == "diagnostics":
        from tools.compare_block_streaming import SourceDiagnostics

        diagnostics = SourceDiagnostics(torch.nn.ModuleList([current, candidate]), [current, candidate])
        stage_next = prefetch._stage_next

        def observe_stage(queue, device):
            roots = queue[1] if len(queue) > 1 else None
            selected = [module for module in roots.modules() if hasattr(module, "_v")] if roots is not None else []
            with diagnostics.scope("stage", 1, selected) as row:
                reason = stage_next(queue, device)
                row.update(has_next=roots is not None, admitted=queue.staged is not None, reason=reason)
                return reason

        monkeypatch.setattr(prefetch, "_stage_next", observe_stage)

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
            with prefetch.graph_execution(), diagnostics.install() if diagnostics is not None else nullcontext():
                queue = prefetch.make_prefetch_queue([current, candidate], device, {"prefetch_dynamic_vbars": True})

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
    if diagnostics is not None:
        report = diagnostics.report()
        assert report["lookahead"]["admitted_units"] == len(staged_passes) == 3
        for phase in ("stage", "demand"):
            totals = report["totals"][phase]
            assert sum(totals["source_bytes"].values()) == sum(size for _, kind, size in copies if kind == phase)
            assert totals["source_components"]["existing_registered_packed"] > 0
        assert report["totals"]["stage"]["source_components"] == {"existing_registered_packed": 9}
    if eviction is not None:
        patcher, requester, size, truncated = eviction
        assert real_pin_memory(requester, subset="weights", size=size) is True
        assert patcher.unregister_inactive_pins(size, subsets=["weights"]) == size
        assert patcher.partially_unload_ram(size, subsets=["weights"]) == size
        assert truncated


@pytest.mark.parametrize("fail", [False, True])
def test_source_diagnostics_preserve_calls_and_separate_stage_from_demand(monkeypatch, fail):
    from tools.compare_block_streaming import SourceDiagnostics
    from dinkster_inference import memory_management as memory, model_patcher

    class Quantized:
        device = torch.device("cpu")
        nbytes = 12

        def __init__(self):
            self.codes = torch.tensor([2, 3, 5], dtype=torch.uint8)
            self.codes.file_backed = True
            self.scale = torch.tensor([7.0])

        def __tensor_flatten__(self):
            return ["codes", "scale"], None

    modules = torch.nn.ModuleList([torch.nn.Module() for _ in range(7)])
    for module in modules:
        module.weight = torch.tensor([11.0, -13.0])
    modules[0]._pins = {"weights": {"pin": torch.tensor([17, 19], dtype=torch.uint8), "registered": True}}
    modules[1]._pins = {"weights": {"pin": torch.tensor([23, 29, 31], dtype=torch.uint8), "registered": False}}
    modules[3].weight.file_backed = True
    modules[4].weight = torch.empty(5, device="meta")
    modules[5].weight = Quantized()
    modules[6]._pins = {"weights": {"pin": torch.zeros(17, dtype=torch.uint8), "registered": True}}
    runtime_calls = []
    runtime = SimpleNamespace(cudaHostRegister=lambda *args: runtime_calls.append(("register", args)) or 0,
                              cudaHostUnregister=lambda *args: runtime_calls.append(("unregister", args)) or 0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(memory, "QuantizedTensor", Quantized)
    monkeypatch.setattr(memory, "read_tensor_file_slice_into", lambda tensor, *args, **kwargs: getattr(tensor, "file_backed", False))

    copied = []

    def gather(tensors, dest, **kwargs):
        for tensor in tensors:
            for part in (getattr(tensor, name) for name in tensor.__tensor_flatten__()[0]) if isinstance(tensor, Quantized) else [tensor]:
                memory.read_tensor_file_slice_into(part, dest)
                if part.device.type == "cpu":
                    copied.append(part.clone())
        return "gathered"

    def unregister(patcher, *args, **kwargs):
        torch.cuda.cudart().cudaHostUnregister(modules[6]._pins["weights"]["pin"].data_ptr())
        modules[6]._pins["weights"]["registered"] = False
        return 17

    def unload(patcher, *args, **kwargs):
        del modules[6]._pins["weights"]["pin"]
        return 17

    def cast(selected, *args, **kwargs):
        if selected == [modules[2]]:
            return mm.cast_to_gathered([modules[2].weight], torch.empty(8, dtype=torch.uint8))
        pin = modules[1]._pins["weights"]["pin"]
        torch.cuda.cudart().cudaHostRegister(pin.data_ptr(), pin.nbytes, 1)
        modules[1]._pins["weights"]["registered"] = True
        for module in selected[:6]:
            source = module._pins["weights"]["pin"] if hasattr(module, "_pins") else module.weight
            assert mm.cast_to_gathered([source], torch.empty(32, dtype=torch.uint8)) == "gathered"
        patcher = SimpleNamespace(model=modules)
        model_patcher.ModelPatcherDynamic.unregister_inactive_pins(patcher, 17)
        model_patcher.ModelPatcherDynamic.partially_unload_ram(patcher, 17)
        if fail:
            raise RuntimeError("diagnostic control")
        return "cast"

    monkeypatch.setattr(mm, "cast_to_gathered", gather)
    monkeypatch.setattr(ops, "cast_modules_with_vbar", cast)
    monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "unregister_inactive_pins", unregister)
    monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "partially_unload_ram", unload)
    diagnostics = SourceDiagnostics(modules, list(modules))
    with diagnostics.install():
        with pytest.raises(RuntimeError, match="diagnostic control") if fail else nullcontext():
            with diagnostics.scope("stage", 1, list(modules)) as row:
                row.update(has_next=True, admitted=not fail, reason="copy_error" if fail else "staged")
                assert ops.cast_modules_with_vbar(list(modules)) == "cast"
        assert ops.cast_modules_with_vbar([modules[2]]) == "gathered"
    assert ops.cast_modules_with_vbar is cast and mm.cast_to_gathered is gather
    assert torch.cuda.cudart() is runtime
    assert [kind for kind, _ in runtime_calls] == ["register", "unregister"]
    assert len(copied) == 7
    assert torch.equal(copied[0], torch.tensor([17, 19], dtype=torch.uint8))
    report = diagnostics.report()
    stage, demand = report["totals"]["stage"], report["totals"]["demand"]
    assert stage["source_components"] == {"existing_registered_packed": 1, "new_registered_packed": 1,
                                           "pageable": 2, "file": 2, "unknown": 1}
    assert stage["pin_events"]["registration_successes"] == 1
    assert stage["pin_events"]["registration_bytes"] == 3
    assert stage["pin_events"]["unregister_inactive_pins_bytes"] == 17
    assert stage["pin_events"]["partially_unload_ram_bytes"] == 17
    assert demand == {"source_components": {"pageable": 1}, "source_bytes": {"pageable": 8}, "pin_events": {}}
    assert report["lookahead"]["lost_lookahead_units"] == int(fail)


def test_source_trace_reports_unlinked_copies_without_changing_byte_totals(tmp_path):
    import json
    from tools.compare_block_streaming import trace_summary

    events = [
        {"cat": "user_annotation", "name": "next_block_transfer_1", "pid": 1, "tid": 2, "ts": 4, "dur": 8},
        {"cat": "user_annotation", "name": "source_gather_3_0", "pid": 1, "tid": 2, "ts": 5, "dur": 5},
        {"cat": "cuda_runtime", "pid": 1, "tid": 2, "ts": 6, "args": {"correlation": 10}},
        {"cat": "gpu_memcpy", "name": "Memcpy HtoD", "ts": 20, "dur": 3, "args": {"correlation": 10, "bytes": 11}},
        {"cat": "gpu_memcpy", "name": "Memcpy HtoD", "ts": 22, "dur": 4, "args": {"correlation": 99, "bytes": 7}},
        {"cat": "kernel", "ts": 20, "dur": 10},
    ]
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    summary = trace_summary(path)
    assert summary["h2d_events"] == 2 and summary["h2d_bytes"] == 18
    assert summary["staged_h2d_bytes"] == 11
    assert summary["source_gather_h2d"] == [{"scope_id": 3, "gather_id": 0, "h2d_events": 1, "h2d_bytes": 11}]
    assert summary["h2d_without_launch_events"] == 1 and summary["h2d_without_launch_bytes"] == 7
