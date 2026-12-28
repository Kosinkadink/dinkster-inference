"""CPU proofs of execution ownership; CUDA calls are deterministic test doubles."""

import asyncio
import contextlib
import contextvars
import threading
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_management as management
from dinkster_inference import model_prefetch as prefetch
from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.graph_memory import LocalResources


@pytest.fixture(autouse=True)
def local_resources(monkeypatch):
    # Upstream fixtures replace these containers directly. Exercise the real
    # ownership implementation even when running after those fixtures.
    for name, resource in (("PREFETCH_QUEUES", "queues"), ("GRAPH_WARMED_MODULES", "warmed"),
                           ("GRAPH_CAPTURE_STREAMS", "streams"), ("MALLOC_GRAPHS", "allocations")):
        monkeypatch.setattr(prefetch, name, LocalResources(resource))
    monkeypatch.setattr(management, "PENDING_VBAR_CASTS", LocalResources("casts"))


def test_cleanup_does_not_release_another_threads_queue(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)
    first_done = threading.Event()
    released, errors = [], []
    modules = [torch.nn.Module(), torch.nn.Module()]
    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(management, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(management, "NUM_STREAMS", 1)
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda module: released.append(module))
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", lambda module, _: released.append(module))

    def run(index):
        try:
            with prefetch.graph_execution():
                queue = prefetch.make_prefetch_queue([modules[index]], torch.device("cpu"), {"prefetch_dynamic_vbars": True})
                queue[0] = (None, (modules[index], []))
                state = (None, torch.device("cpu"), index)
                management.PENDING_VBAR_CASTS[index] = (index, state)
                barrier.wait()
                if index:
                    assert first_done.wait(5)
                    assert released == [modules[0], 0]
            if not index:
                first_done.set()
        except BaseException as error:
            errors.append(error)
            first_done.set()

    threads = [threading.Thread(target=run, args=(index,)) for index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    assert not errors
    assert released == [modules[0], 0, modules[1], 1]


@pytest.mark.parametrize("failure", [None, RuntimeError, management.InterruptProcessingException])
def test_persistent_worker_releases_each_submission_before_return(monkeypatch, failure):
    released = []
    monkeypatch.setattr(management, "set_torch_device", lambda device: None)
    monkeypatch.setattr(management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", lambda module, _: released.append(module))
    device = torch.device("cpu")
    pool = MultiGPUThreadPool([device])

    def work():
        prefetch.PREFETCH_QUEUES.append([(None, ("first", []))])
        if failure:
            raise failure()
        return 37

    try:
        pool.submit(device, work)
        result, error = pool.get_result(device)
        assert released == ["first"]
        assert result == (37 if failure is None else None)
        assert error is None if failure is None else isinstance(error, failure)
        pool.submit(device, lambda: len(prefetch.PREFETCH_QUEUES))
        assert pool.get_result(device) == (0, None)
    finally:
        pool.shutdown()


def test_cancelled_scope_releases_pins_and_copied_context_cannot_revive_it(monkeypatch):
    released = []
    monkeypatch.setattr(management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", lambda module, _: released.append(module))
    with pytest.raises(asyncio.CancelledError):
        with prefetch.graph_execution():
            copied = contextvars.copy_context()
            prefetch.PREFETCH_QUEUES.append([(None, ("cancelled", []))])
            raise asyncio.CancelledError()
    assert released == ["cancelled"]

    def next_call():
        with prefetch.graph_execution():
            assert not prefetch.PREFETCH_QUEUES
            prefetch.PREFETCH_QUEUES.append([(None, ("next", []))])

    copied.run(next_call)
    assert released == ["cancelled", "next"]


def test_replay_reuses_only_unchanged_weights_and_releases_after_last_use(monkeypatch):
    captured, recorders = [], []
    stream = SimpleNamespace(wait_stream=lambda other: None)
    device = torch.device("cuda")
    residency = ["resident"]

    def recorder(*unused):
        graph = SimpleNamespace(
            rogue_count=0, push=lambda: None, pop=lambda: False, abort=lambda: None,
            pause=lambda **kw: None, resume=lambda **kw: None, iterate=lambda scope: False,
            use_stream=lambda stream: contextlib.nullcontext())
        recorders.append(graph)
        return graph

    def capture():
        graph = SimpleNamespace(replays=0, resets=0)
        def replay():
            graph.replays += 1
        def reset():
            graph.resets += 1
        graph.replay, graph.reset = replay, reset
        captured.append(graph)
        return graph

    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *args: (None, True))
    monkeypatch.setattr(prefetch.comfy_aimdo.malloc_graph, "record", recorder)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda block: residency[0])
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", lambda block: None)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(management, "current_stream", lambda device: stream)
    monkeypatch.setattr(management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(management, "synchronize", lambda: None)
    monkeypatch.setattr(management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kw: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", capture)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)
    module = torch.nn.Linear(1, 1)
    module.weight.requires_grad_(False)
    module.register_buffer("scale", torch.ones(1))
    module._v_block = "weights"
    executed = []

    fail = False

    def core():
        executed.append(1)
        if fail:
            raise RuntimeError("capture failed")

    def run():
        with prefetch.malloc_graph_scope(device):
            queue = [None, module, None]
            prefetch.PREFETCH_QUEUES.append(queue)
            prefetch.prefetch_queue_pop(queue, device, module, core=core, enable_graph=True)
            prefetch.prefetch_queue_pop(queue, device, None)

    with prefetch.graph_execution():
        run()  # eager warmup
        with prefetch.graph_execution():
            run()  # capture
        run()  # replay, without calling the Python core
        assert len(executed) == 2
        assert captured[0].replays == 2 and captured[0].resets == 0
        module.weight.add_(1)
        run()
        assert captured[0].resets == 1 and len(captured) == 2
        residency[0] = "moved"
        run()
        assert captured[1].resets == 1 and len(captured) == 3
        module.scale.add_(2)
        run()
        assert captured[2].resets == 1 and len(captured) == 4
        module.weight.data = module.weight.clone()
        run()
        assert captured[3].resets == 1 and len(captured) == 5
    assert all(graph.resets == 1 for graph in captured)
    assert not hasattr(module, "_comfy_graph")
    assert not prefetch.GRAPH_CAPTURE_STREAMS
    with prefetch.graph_execution():
        run()
        assert len(captured) == 5  # a new job warms up instead of replaying
    assert len(recorders) == 2
    with pytest.raises(RuntimeError, match="capture failed"):
        with prefetch.graph_execution():
            run()
            fail = True
            run()
    assert captured[-1].resets == 1
    assert not hasattr(module, "_comfy_graph")
    assert not hasattr(module, "_v_blocks_faulted")
