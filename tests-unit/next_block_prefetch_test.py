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


@pytest.mark.parametrize("stop", [None, "copy", "core", "completion", "capacity", "resident_capacity", "cast_capacity", "single_stream", "patched", "graph_transition", "graph_to_eager", "hooked", "hooked_cancel", "repeated_layer"])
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
            return 4 if stop in ("resident_capacity", "cast_capacity") else 0

        def get_residency(self):
            return [1] * 4

    vbar = VBar()
    modules = [ops.manual_cast.Linear(n, 1, bias=False) for n in (3, 7, 5, 9)]
    for i, s in enumerate(modules):
        s.weight.data.fill_(i + 1)
        s._v = (vbar, i * (32 << 20), 1024)
        s._v_signature = None
        s._pin_state = {"fast_disk": False}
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

    def stream(device):
        return next(cursor)

    def cast(unit, dtype, device, bias_dtype, non_blocking, return_faulted=False, offload_stream=None):
        selected = offload_stream or mm.get_offload_stream(device)
        assert all(s in computed for s in pending.get(selected, ()))
        pending[selected] = list(unit)
        for s in unit:
            assert s not in copied or (stop == "repeated_layer" and s is modules[0] and copied.count(s) == 1)
            copied.append(s)
            mm.PREFETCHED_CASTS[s] = {"signature": None, "ready": False, "value": s.weight.clone()}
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
        previous._v_blocks_faulted = ["previous_graph_block"]
        queue[0] = (None, (previous, []))
        queue.consumer_stream = compute_stream
        monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", released.append)

    def run(s):
        assert mm.PREFETCHED_CASTS[s]["ready"]
        if stop == "capacity":
            assert mm.stream_counters[device] == (modules.index(s) + 1) % 2
        if stop == "graph_to_eager":
            assert released == ["previous_graph_block"]
            assert not hasattr(previous, "_v_blocks_faulted")
        computed.add(s)
        value = mm.PREFETCHED_CASTS[s]["value"]
        output.append(s(value).item() if hooked else value.sum().item())
        if s is modules[0] and stop == "repeated_layer" and copied.count(s) == 1:
            assert modules[1] not in copied
        elif s is modules[0] and stop not in ("capacity", "cast_capacity", "single_stream", "patched"):
            # Lookahead is submitted before compute, but compute does not wait for it.
            assert modules[1] in copied and not mm.PREFETCHED_CASTS[modules[1]]["ready"]
        if s is modules[0] and stop == "cast_capacity":
            assert modules[1] not in copied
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
                    s._comfy_graph = {"graph": SimpleNamespace(replay=lambda: pytest.fail("staged unit replayed"))}
                    monkeypatch.setattr(args, "disable_cuda_graphs", False)
                    prefetch.MALLOC_GRAPHS[threading.get_ident()] = SimpleNamespace(_comfy_active=True)
                prefetch.prefetch_queue_pop(queue, device, s, core=lambda: run(s), enable_graph=graph_requested)
                prefetch.MALLOC_GRAPHS.clear()
            prefetch.prefetch_queue_pop(queue, device, None)
            assert output == ([9, 84, 135, 432] if hooked else [3, 3, 14, 15, 36] if stop == "repeated_layer" else [3, 14, 15, 36])
            assert copied == queued_modules
    finally:
        prefetch.MALLOC_GRAPHS.clear()
        prefetch.cleanup_prefetch_queues()
        if hooked:
            adapters.release()
    assert all(s not in mm.PREFETCHED_CASTS for s in modules)
    assert prefetch.PREFETCH_QUEUES == []


@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
def test_job_turnover_releases_partial_staging_and_pending_casts(monkeypatch, failure):
    device = torch.device("cuda:0")
    transfers, released = [], []
    completed = set()
    computed = set()
    modules = [torch.nn.Linear(3, 1, bias=False), torch.nn.Linear(7, 1, bias=False)]
    vbar = SimpleNamespace(base_addr=0, get_watermark=lambda: 0)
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
            assert job.streams[device, stream.cuda_stream] is stream
        for module in unit:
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
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", unpin)
    monkeypatch.setattr(reservations, "marked", lambda streams: [])

    def core():
        computed.add(modules[0])
        if failure is asyncio.CancelledError:
            raise asyncio.CancelledError()

    with reservations.job() as job:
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
    assert not job.active() and not job.streams and not job._graph_resources
    with reservations.job() as next_job, prefetch.graph_execution():
        assert next_job is not job
        assert not prefetch.PREFETCH_QUEUES and not mm.PENDING_VBAR_CASTS
        assert all(transfer() is None for transfer in transfers)
