"""CPU transport controls for the public prefetch queue contract, not GPU timing evidence."""

from types import SimpleNamespace
import threading

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_management as mm, model_prefetch as prefetch  # noqa: E402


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


@pytest.mark.parametrize("stop", [None, "copy", "core", "completion", "capacity", "resident_capacity", "cast_capacity", "single_stream", "patched", "graph_transition", "graph_to_eager"])
def test_queue_reads_each_transfer_once_and_releases_both_slots(monkeypatch, stop):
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
        device = "device"

        def wait_stream(self, other):
            # Reusing a slot must follow submission of its last consumer.
            assert all(s in computed for s in pending.get(self, ()))

        def synchronize(self):
            for s in pending.get(self, ()):
                s._prefetch["ready"] = True

    streams = [Stream(), Stream()]
    cursor = iter(streams * 20)

    class VBar:
        base_addr = 0

        def get_watermark(self):
            return 4 if stop in ("resident_capacity", "cast_capacity") else 0

        def get_residency(self):
            return [1] * 4

    vbar = VBar()
    modules = [torch.nn.Linear(n, 1, bias=False) for n in (3, 7, 5, 9)]
    for i, s in enumerate(modules):
        s.weight.data.fill_(i + 1)
        s._v = (vbar, i * (32 << 20), 1024)
        s._v_signature = None
        s._pin_state = {"fast_disk": False}
    if stop == "cast_capacity":
        modules[1].weight._model_dtype = torch.float64

    def stream(device):
        return next(cursor)

    def cast(unit, dtype, device, bias_dtype, non_blocking, return_faulted=False, offload_stream=None):
        selected = offload_stream or mm.get_offload_stream(device)
        assert all(s in computed for s in pending.get(selected, ()))
        pending[selected] = list(unit)
        for s in unit:
            assert s not in copied
            copied.append(s)
            s._prefetch = {"signature": None, "ready": False, "value": s.weight.clone()}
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
        monkeypatch.setattr(mm, "STREAMS", {"device": streams})
        monkeypatch.setattr(mm, "stream_counters", {"device": 0})
    monkeypatch.setattr(mm, "sync_stream", lambda device, selected: selected.synchronize())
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
    queue = prefetch.make_prefetch_queue(modules, "device", options)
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
        assert s._prefetch["ready"]
        if stop == "capacity":
            assert mm.stream_counters["device"] == (modules.index(s) + 1) % 2
        if stop == "graph_to_eager":
            assert released == ["previous_graph_block"]
            assert not hasattr(previous, "_v_blocks_faulted")
        computed.add(s)
        output.append(s._prefetch["value"].sum().item())
        if s is modules[0] and stop not in ("capacity", "cast_capacity", "single_stream", "patched"):
            # Lookahead is submitted before compute, but compute does not wait for it.
            assert modules[1] in copied and not modules[1]._prefetch["ready"]
        if s is modules[0] and stop == "cast_capacity":
            assert modules[1] not in copied
        if stop == "core":
            raise RuntimeError("cancelled")

    try:
        if stop in ("copy", "core"):
            with pytest.raises(RuntimeError, match="copy failed|cancelled"):
                prefetch.prefetch_queue_pop(queue, "device", modules[0], core=lambda: run(modules[0]))
        elif stop == "completion":
            prefetch.prefetch_queue_pop(queue, "device", modules[0], core=lambda: run(modules[0]))
            with pytest.raises(RuntimeError, match="completion failed"):
                prefetch.prefetch_queue_pop(queue, "device", modules[1], core=lambda: run(modules[1]))
            assert output == [3]
        else:
            for s in modules:
                graph_requested = stop == "graph_transition" and s is modules[1]
                if graph_requested:
                    assert queue.staged is not None
                    s._v_block = object()
                    s._comfy_graph = {"graph": SimpleNamespace(replay=lambda: pytest.fail("staged unit replayed"))}
                    monkeypatch.setattr(args, "disable_cuda_graphs", False)
                    prefetch.MALLOC_GRAPHS[threading.get_ident()] = SimpleNamespace(_comfy_active=True)
                prefetch.prefetch_queue_pop(queue, "device", s, core=lambda: run(s), enable_graph=graph_requested)
                prefetch.MALLOC_GRAPHS.clear()
            prefetch.prefetch_queue_pop(queue, "device", None)
            assert output == [3, 14, 15, 36]
            assert copied == modules
    finally:
        prefetch.MALLOC_GRAPHS.clear()
        prefetch.cleanup_prefetch_queues()
    assert all(not hasattr(s, "_prefetch") for s in modules)
    assert prefetch.PREFETCH_QUEUES == []
