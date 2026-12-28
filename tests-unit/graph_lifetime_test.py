"""CPU proofs of execution ownership; CUDA calls are deterministic test doubles."""

import asyncio
import contextlib
import contextvars
import gc
import logging
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_management as management
from dinkster_inference import model_prefetch as prefetch
from dinkster_inference import memory_reservations as reservations
from dinkster_inference import hook_bypass, ops
from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.weight_adapter.lora import LoRAAdapter


def test_cleanup_does_not_release_another_threads_queue(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)
    first_done = threading.Event()
    released, errors = [], []
    modules = [torch.nn.Module(), torch.nn.Module()]
    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(management, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(management, "NUM_STREAMS", 1)
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", lambda module: released.append(module))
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


@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize("queued", [False, True])
def test_shared_graph_root_keeps_each_invocations_block_pins(monkeypatch, failure, queued):
    pins = {"first": 0, "second": 0}
    module = torch.nn.Module()

    def fault(block):
        if block == "unavailable":
            return None
        pins[block] += 1
        return block

    def unpin(block):
        pins[block] -= 1
        assert pins[block] >= 0

    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", unpin)
    contexts = [contextvars.Context(), contextvars.Context()]
    scopes = [prefetch.graph_execution(), prefetch.graph_execution()]
    closed = [False, False]
    for context, scope, block in zip(contexts, scopes, pins):
        context.run(scope.__enter__)
        assert context.run(prefetch.fault_graph_blocks, module, [block]) == [block]
        if queued:
            context.run(lambda: prefetch.PREFETCH_QUEUES.append([(None, (module, []))]))
    try:
        assert contexts[0].run(prefetch.fault_graph_blocks, module, ["first"]) == ["first"]
        assert pins == {"first": 2, "second": 1}
        assert contexts[0].run(prefetch.fault_graph_blocks, module, ["first", "unavailable"]) is None
        assert pins == {"first": 2, "second": 1}
        contexts[0].run(prefetch.cleanup_prefetched_modules, module, [])
        assert pins == {"first": 1, "second": 1}
        error = failure("forward failed") if failure is not None else None
        contexts[0].run(scopes[0].__exit__, failure, error, None)
        closed[0] = True
        assert pins == {"first": 0, "second": 1}
        contexts[1].run(scopes[1].__exit__, None, None, None)
        closed[1] = True
        assert pins == {"first": 0, "second": 0}
    finally:
        for context, scope, done in zip(contexts, scopes, closed):
            if not done:
                context.run(scope.__exit__, None, None, None)


@pytest.mark.parametrize("failure", [None, RuntimeError, management.InterruptProcessingException])
@pytest.mark.parametrize("memory_job", [False, True])
def test_persistent_worker_releases_each_submission_before_return(monkeypatch, failure, memory_job):
    released = []
    monkeypatch.setattr(management, "set_torch_device", lambda device: None)
    monkeypatch.setattr(management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", lambda module, _: released.append(module))
    device = torch.device("cpu")
    pool = MultiGPUThreadPool([device])
    queue = prefetch._PrefetchQueue([(None, ("first", [])), "next", None])
    queue.staged = (SimpleNamespace(synchronize=lambda: released.append("staged_complete")), ("next", []), False)

    def work():
        prefetch.PREFETCH_QUEUES.append(queue)
        if failure:
            raise failure()
        return 37

    try:
        with reservations.job() if memory_job else contextlib.nullcontext():
            pool.submit(device, work)
            result, error = pool.get_result(device)
            assert released == ["staged_complete", "next", "first"]
            assert queue == [None, "next", None] and queue.staged is None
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


@pytest.mark.parametrize("failed_wait", ["consumer", "staged", "pending"])
@pytest.mark.parametrize("fallback_fails", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
def test_failed_completion_keeps_pins_until_all_devices_are_proven(monkeypatch, failed_wait, fallback_fails, error_type):
    from dinkster_inference import graph_memory

    state = graph_memory.GraphState()
    prepared_patch = object()
    state.patches[prepared_patch] = "prepared transfer views"
    monkeypatch.setattr(graph_memory._THREAD, "graphs", state, raising=False)
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    order = []
    error = error_type("original completion failure")
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]

    def wait(name):
        order.append(name)
        if name == failed_wait:
            raise error

    def fallback(device):
        order.append(device)
        if fallback_fails and device == devices[1]:
            raise RuntimeError("device completion unproven")

    consumer = SimpleNamespace(device=devices[0], synchronize=lambda: wait("consumer"))
    staged = SimpleNamespace(device=devices[1], synchronize=lambda: wait("staged"))
    current, candidate = torch.nn.Module(), torch.nn.Module()
    for module, allocation in ((current, "current"), (candidate, "candidate")):
        module._v = allocation
        management.PREFETCHED_CASTS[module] = {"signature": "pinned", "allocation": allocation}
    queue = prefetch._PrefetchQueue([(None, (current, [current])), "tail", None])
    queue.consumer_stream = consumer
    queue.staged = (staged, (candidate, [candidate]), False)
    prefetch.PREFETCH_QUEUES.append(queue)
    state = prefetch._graph_state()
    graph_root = torch.nn.Module()
    state.graphs[graph_root] = {"device": devices[0], "graph": SimpleNamespace(reset=lambda: order.append("reset"))}
    management.PENDING_VBAR_CASTS[987] = ("orphan", (None, devices[0], 987))
    monkeypatch.setattr(torch.cuda, "synchronize", fallback)
    monkeypatch.setattr(management.dinkster_aimdo.model_vbar, "vbar_unpin", order.append)
    monkeypatch.setattr(management.dinkster_aimdo.model_vbar, "vbar_fault", lambda block: block)
    for block in ("published-first", "published-second"):
        assert prefetch.fault_graph_blocks(graph_root, [block]) == [block]
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(management, "current_stream", lambda device: object())
    if failed_wait == "pending":
        prefetch.PREFETCH_QUEUES.clear()
        stream = SimpleNamespace(device=devices[1], wait_stream=lambda other: wait("pending"))
        offload_state = (stream, devices[0], 123)
        management.PENDING_VBAR_CASTS[123] = ("pending-pin", offload_state)
        def release():
            management.uncast_weights(offload_state)
    else:
        release = prefetch.cleanup_prefetch_queues
    with pytest.raises(error_type) as caught:
        release()
    assert caught.value is error
    assert set(item for item in order if isinstance(item, torch.device)) == set(devices)
    if fallback_fails:
        assert state.patches[prepared_patch] == "prepared transfer views"
        for module in (current, candidate):
            assert state.prefetches[module]["completion_error"] is error
        for _ in range(2):
            with pytest.raises(RuntimeError) as retry:
                release()
            assert retry.value.__cause__ is error
            with pytest.raises(RuntimeError):
                management.cleanup_vbar_casts()
        assert not {"current", "candidate", "pending-pin", "orphan", "reset"}.intersection(order)
        assert 987 in management.PENDING_VBAR_CASTS and graph_root in state.graphs
        for attempt in (
            lambda: prefetch.fault_graph_blocks(graph_root, ["third"]),
            lambda: prefetch.cleanup_prefetched_modules(graph_root, []),
        ):
            with pytest.raises(RuntimeError, match="unproven completion"):
                attempt()
        assert state.block_pins[graph_root] == [["published-first"], ["published-second"]]
        assert not {"published-first", "published-second"}.intersection(order)
        if failed_wait == "pending":
            assert 123 in management.PENDING_VBAR_CASTS
            with pytest.raises(RuntimeError):
                management.cleanup_vbar_casts()
        else:
            assert queue.consumer_stream is consumer and queue.staged is not None and queue[0] is not None
            assert queue in prefetch.PREFETCH_QUEUES
            for module in (current, candidate):
                with pytest.raises(RuntimeError):
                    management.cleanup_cast_module(module)
                assert module in management.PREFETCHED_CASTS
        with pytest.raises(RuntimeError):
            prefetch.cleanup_prefetch_queues(streams_done=True)
        with pytest.raises(RuntimeError):
            prefetch.make_prefetch_queue([], devices[1], {"prefetch_dynamic_vbars": True})
        assert reservations.quarantined(devices[0]) is None
        graph_memory.ensure_device_available(devices[0])
        graph_memory.ensure_device_available(torch.device("cuda:2"))
        assert not {"current", "candidate", "pending-pin", "orphan", "reset"}.intersection(order)
        cached = torch.empty(8, dtype=torch.int8)
        native, stream = object(), object()
        untouched = torch.nn.Module()
        untouched._v = "untouched"
        record = {"signature": "pinned"}
        state.prefetches[untouched] = record
        with monkeypatch.context() as guards:
            guards.setattr(management, "STREAM_CAST_BUFFERS", {stream: cached})
            guards.setattr(management, "STREAM_AIMDO_CAST_BUFFERS", {stream: native})
            guards.setattr(management, "STREAMS", {devices[1]: [consumer, staged]})
            guards.setattr(management, "stream_counters", {devices[1]: 0})
            guards.setattr(management, "NUM_STREAMS", 2)
            guards.setattr(consumer, "wait_stream", lambda other: order.append("reused-stream"), raising=False)
            guards.setattr(state, "casts", {})
            for acquire in (
                lambda: management.get_cast_buffer(stream, devices[1], 4, None),
                lambda: management.get_aimdo_cast_buffer(stream, devices[1]),
                lambda: management.get_offload_stream(devices[1]),
                lambda: management.cleanup_cast_module(untouched),
                lambda: management.cleanup_cast_module(torch.nn.Module()),
                management.cleanup_vbar_casts,
            ):
                with pytest.raises(RuntimeError, match="unproven completion") as blocked:
                    acquire()
                assert blocked.value.__cause__ is error
            assert management.STREAM_CAST_BUFFERS == {stream: cached}
            assert management.STREAM_AIMDO_CAST_BUFFERS == {stream: native}
            assert management.stream_counters == {devices[1]: 0}
            assert state.prefetches[untouched] is record
            assert not {"untouched", "reused-stream"}.intersection(order)
            guards.setattr(management, "NUM_STREAMS", 0)
            assert management.get_offload_stream(devices[1]) is None
            guards.setattr(management, "NUM_STREAMS", 2)
            guards.setattr(torch.compiler, "is_compiling", lambda: True)
            assert management.get_offload_stream(devices[1]) is None
        assert reservations.quarantined(devices[1]) is error
        with reservations.job() as job:
            with pytest.raises(reservations.AdmissionRefused) as refused:
                job.place(working={devices[1]: 1})
            assert refused.value.reason == reservations.DEVICE_UNPROVEN
            assert not refused.value.temporary
        monkeypatch.setattr(reservations, "_room", lambda *args, **kwargs: 1024)
        monkeypatch.setattr(management, "get_total_memory", lambda device: 1024)
        with reservations.job() as independent:
            independent.place(working={devices[0]: 1})
            with prefetch.graph_execution():
                prefetch.make_prefetch_queue([], devices[0], {"prefetch_dynamic_vbars": True})
        # The failed device remains process-owned in production. Isolate the
        # intentionally poisoned CPU double from the tests that follow it.
        graph_memory._QUARANTINED.clear()
        # A device quarantined only by job-end must also reject jobless graph use.
        with pytest.raises(RuntimeError, match="unproven completion"):
            prefetch.make_prefetch_queue([], devices[1], {"prefetch_dynamic_vbars": True})
    else:
        released = ["pending-pin"] if failed_wait == "pending" else ["current", "candidate"]
        for allocation in released:
            assert order.index(allocation) > max(order.index(device) for device in devices)
        if failed_wait == "pending":
            assert 123 not in management.PENDING_VBAR_CASTS
            release()
            assert order.count("pending-pin") == 1
        else:
            assert not state.patches
            assert queue.staged is None and queue == [None, "tail", None]
        prefetch.cleanup_prefetch_queues()
        prefetch.cleanup_prefetch_queues()
        assert order.count("orphan") == order.count("reset") == 1
        assert not state.queues and not state.casts and not state.graphs and not state.block_pins
        assert order.count("published-first") == order.count("published-second") == 1
        if failed_wait != "pending":
            assert order.count("current") == order.count("candidate") == 1
        for allocation in ("orphan", "reset", "published-first", "published-second"):
            assert order.index(allocation) > max(order.index(device) for device in devices)


def test_failed_device_is_closed_before_waiting_for_a_healthy_peer(monkeypatch):
    from dinkster_inference import graph_memory

    failed, healthy = torch.device("cuda:0"), torch.device("cuda:1")
    original = RuntimeError("consumer wait failed")
    waiting, finish = threading.Event(), threading.Event()
    owners, results, errors, attempts = [], [], [], []
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "_room", lambda *args, **kwargs: 1024)
    monkeypatch.setattr(management, "get_total_memory", lambda device: 1024)

    def synchronize(device):
        assert not reservations.LOCK._is_owned()
        attempts.append(device)
        if device == failed:
            raise RuntimeError("device completion unproven")
        waiting.set()
        assert finish.wait(5)

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)

    def run():
        try:
            state = graph_memory._THREAD.graphs = graph_memory.GraphState()
            root = torch.nn.Module()
            state.prefetches[root] = {"signature": "pinned", "allocation": object()}
            state.patches[root] = torch.empty(7)
            owners.append((state, root))
            results.append(management.completion_fallback([failed, healthy], error=original))
            results.append(management.completion_fallback([failed, healthy], error=original))
        except BaseException as error:
            errors.append(error)
            waiting.set()

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert waiting.wait(5) and not errors
        state, root = owners[0]
        assert state.resources.completion_error is original
        assert state.prefetches[root]["completion_error"] is original and root in state.patches
        assert any(owner is state for owner, *_ in graph_memory._QUARANTINED)
        assert not results and reservations.quarantined(failed) is original
        with reservations.job() as independent:
            with pytest.raises(reservations.AdmissionRefused) as caught:
                independent.place(working={failed: 1})
            assert caught.value.__cause__ is original
            independent.place(working={healthy: 1})
        graph_memory.ensure_device_available(healthy)
    finally:
        finish.set()
        worker.join(10)
    assert not worker.is_alive() and not errors and results == [False, False]
    assert attempts == [failed, healthy]
    assert root in state.prefetches and root in state.patches


@pytest.mark.parametrize("jobbed", [False, True])
def test_unproven_worker_storage_survives_exit_without_recovery(monkeypatch, caplog, jobbed):
    from dinkster_inference import graph_memory

    # Expected-error log records must not retain the worker's exception frames.
    caplog.set_level("CRITICAL")
    device = torch.device("cuda:0")
    error = RuntimeError("worker completion failed")
    blocked = [True]
    alive, released = {}, []

    def wait():
        if blocked[0]:
            raise error

    stream = SimpleNamespace(device=device, cuda_stream=29, synchronize=wait)
    mark = SimpleNamespace(query=lambda: False, synchronize=wait)
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(reservations, "_JOBS", [])
    monkeypatch.setattr(reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "marked", lambda streams: [mark] if streams else [])
    monkeypatch.setattr(reservations, "_room", lambda *args, **kwargs: 1024)
    monkeypatch.setattr(management, "get_total_memory", lambda device: 1024)
    monkeypatch.setattr(management, "set_torch_device", lambda device: None)
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(management, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: wait())
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", released.append)

    def forward():
        state = prefetch._graph_state()
        head, candidate = torch.nn.Module(), torch.nn.Module()
        for module, name in ((head, "head"), (candidate, "staged")):
            module._v = name
            state.prefetches[module] = {"signature": "pinned", "allocation": name, "xfer_dest": torch.empty(3)}
            alive[name] = weakref.ref(state.prefetches[module]["xfer_dest"])
        queue = prefetch._PrefetchQueue([(None, (head, [head])), "tail", None])
        queue.consumer_stream = stream
        queue.staged = (stream, (candidate, [candidate]), False)
        state.queues.append(queue)
        state.devices.add(device)
        state.graphs[head] = {"device": device, "graph": SimpleNamespace(reset=lambda: released.append("reset"))}
        orphan = torch.empty(7)
        state.casts[37] = (orphan, (None, device, 37))
        alive["orphan"], alive["state"] = weakref.ref(orphan), weakref.ref(state)
        job = reservations.current()
        if job is not None:
            job.queues_on(stream)

    pool = MultiGPUThreadPool([device])
    try:
        with pytest.raises(RuntimeError, match="worker completion failed") if jobbed else contextlib.nullcontext():
            with reservations.job() if jobbed else contextlib.nullcontext() as job:
                if jobbed:
                    job.place(working={device: 128})
                pool.submit(device, forward)
                result, caught = pool.get_result(device)
                assert result is None and caught is error
    finally:
        pool.shutdown()
    assert all(not worker.is_alive() for worker in pool._workers)
    # Exception tracebacks are not the ownership mechanism being tested.
    error.__traceback__ = error.__context__ = error.__cause__ = None
    gc.collect()
    assert all(reference() is not None for reference in alive.values())
    assert alive["state"]().closed and not released
    assert reservations.current() is None
    if jobbed:
        assert job in reservations._JOBS and job.working == {device: 128}
        assert job._graph_resources and job._release

    # Even a later healthy device cannot implicitly revive permanent quarantine.
    blocked[0] = False
    for _ in range(2):
        with pytest.raises(RuntimeError, match="unproven completion"):
            prefetch._release_graph_resources(alive["state"]().resources, alive["state"]().job)
        with pytest.raises(RuntimeError, match="unproven completion"):
            prefetch.make_prefetch_queue([], device, {"prefetch_dynamic_vbars": True})
    gc.collect()
    assert all(reference() is not None for reference in alive.values())
    assert not released


@pytest.fixture
def graph_backend(monkeypatch):
    captured, recorders = [], []
    device = torch.device("cuda")
    stream = SimpleNamespace(device=device, cuda_stream=17, wait_stream=lambda other: None, synchronize=lambda: None)
    residency = ["resident"]

    def recorder(*unused):
        graph = SimpleNamespace(
            rogue_count=0, recording=True, aborts=0,
            pause=lambda **kw: None, resume=lambda **kw: None, iterate=lambda scope: False,
            use_stream=lambda stream: contextlib.nullcontext())
        def push():
            assert not graph.recording, "cannot push an active allocation recorder"
            graph.recording = True
        def pop():
            assert graph.recording
            graph.recording = False
            return False
        def abort():
            graph.recording = False
            graph.aborts += 1
        graph.push, graph.pop, graph.abort = push, pop, abort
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
    monkeypatch.setattr(prefetch.dinkster_aimdo.malloc_graph, "record", recorder)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_fault", lambda block: residency[0])
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_unpin", lambda block: None)
    monkeypatch.setattr(prefetch.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(management, "current_stream", lambda device: stream)
    monkeypatch.setattr(management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(management, "synchronize", lambda: None)
    monkeypatch.setattr(management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kw: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", capture)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)
    monkeypatch.setattr(management, "set_torch_device", lambda device: None)
    monkeypatch.setattr(reservations, "marked", lambda streams: [])
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    return SimpleNamespace(captured=captured, recorders=recorders, device=device,
                           residency=residency, stream=stream)


@pytest.mark.parametrize("shared_job", [False, True])
@pytest.mark.parametrize("peer_failure", [False, True])
def test_graph_diagnostics_survive_peer_cleanup_and_retained_recorders(graph_backend, monkeypatch, caplog, shared_job, peer_failure):
    role = threading.local()
    errors = []
    record = prefetch.dinkster_aimdo.malloc_graph.record

    def recorder(*args):
        graph = record(*args)
        graph.rogue_count = getattr(role, "rogues", 3)
        pop = graph.pop

        def broken_pop():
            pop()
            return True

        graph.pop = broken_pop
        return graph

    monkeypatch.setattr(prefetch.dinkster_aimdo.malloc_graph, "record", recorder)

    def step():
        with prefetch.malloc_graph_scope(graph_backend.device):
            pass

    def peer(job):
        try:
            role.rogues = 7
            with job.attach() if shared_job else reservations.job():
                with prefetch.graph_execution():
                    step()
                    step()
                    if peer_failure:
                        raise ValueError("peer failed")
        except BaseException as error:
            errors.append(error)

    with caplog.at_level(logging.INFO):
        with reservations.job() as job:
            with prefetch.graph_execution():
                step()
                worker = threading.Thread(target=peer, args=(job,))
                worker.start()
                worker.join(timeout=5)
                assert not worker.is_alive()
            with prefetch.graph_execution():
                step()
        # Repeated cleanup must not log an already-released recorder twice.
        prefetch.cleanup_prefetch_queues()
    assert [str(error) for error in errors] == (["peer failed"] if peer_failure else [])
    summaries = sorted(record.getMessage() for record in caplog.records
                       if record.getMessage().startswith("Comfy model compiler graph breaks:"))
    assert summaries == ["Comfy model compiler graph breaks: 2, rogues: 3",
                         "Comfy model compiler graph breaks: 2, rogues: 7"]


@pytest.mark.parametrize("order", ["capture-first", "trim-first", "capture-error", "capture-cancel"])
def test_torch_capture_excludes_pressure_trim_without_an_allocation_graph_guard(graph_backend, monkeypatch, order):
    import dinkster_aimdo.control as control
    from dinkster_inference import memory_management

    device = torch.device("cuda", 1)
    graph_backend.stream.device = device
    module = torch.nn.Linear(1, 1)
    module._v_block = "weights"
    entered, release, done = (threading.Event() for _ in range(3))
    active = [False]
    trims, errors = [], []

    class Library:
        def get_devctx(self, index):
            assert index == 1
            return 0x1001

        def aimdo_pool_trim(self, context, shortfall, released, cached):
            assert not reservations.LOCK._is_owned()
            trims.append(shortfall)
            if order == "trim-first" and len(trims) == 1:
                entered.set()
                assert done.wait(5)
            assert not active[0], "native device wait raced a non-AIMDO capture"
            return 6  # unsupported: the native wrapper reports zero recovery

    @contextlib.contextmanager
    def capture(*args, **kwargs):
        active[0] = True
        try:
            if order != "trim-first":
                entered.set()
                assert release.wait(5)
            yield
        finally:
            active[0] = False

    monkeypatch.setattr(control, "lib", Library())
    monkeypatch.setattr(memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(management, "current_loaded_models", [])
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(management, "get_free_memory", lambda device, torch_free_too=False: (220, 200) if torch_free_too else 220)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20, 2048))
    monkeypatch.setattr(torch.cuda, "graph", capture)
    failure = asyncio.CancelledError("capture cancelled") if order == "capture-cancel" else RuntimeError("capture failed")

    def core():
        if active[0] and order in ("capture-error", "capture-cancel"):
            raise failure

    def run():
        with prefetch.malloc_graph_scope(device):
            queue = [None, module, None]
            prefetch.PREFETCH_QUEUES.append(queue)
            prefetch.prefetch_queue_pop(queue, device, module, core=core, enable_graph=True, graph_key=())
            prefetch.prefetch_queue_pop(queue, device, None)

    def worker():
        try:
            with prefetch.graph_execution():
                run()
                if order == "trim-first":
                    assert entered.wait(5)
                run()
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        if order != "trim-first":
            assert entered.wait(5)
        assert management.free_memory(95, device) == []
        assert trims == ([75] if order == "trim-first" else [])
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    if order == "trim-first":
        assert len(errors) == 1 and isinstance(errors[0], reservations.AdmissionRefused)
        assert errors[0].reason == reservations.DEVICE_IN_USE
    elif order == "capture-first":
        assert not errors
    else:
        assert errors == [failure]
    # The fence ends on every exit, but a partial capture quarantines its device.
    if order in ("capture-error", "capture-cancel"):
        assert reservations.quarantined(device) is failure
        assert management.free_memory(95, device) == []
        assert trims == []
    else:
        management.free_memory(95, device)
        assert trims == ([75, 75] if order == "trim-first" else [75])


def test_replay_reuses_only_unchanged_weights_and_releases_after_last_use(graph_backend):
    captured, recorders = graph_backend.captured, graph_backend.recorders
    device, residency = graph_backend.device, graph_backend.residency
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
            prefetch.prefetch_queue_pop(queue, device, module, core=core, enable_graph=True, graph_key=())
            prefetch.prefetch_queue_pop(queue, device, None)

    with prefetch.graph_execution():
        run()  # eager warmup
        with reservations.job():
            with prefetch.graph_execution():
                run()  # a nested different job must warm its own resources
                assert not captured
        with prefetch.graph_execution():
            run()  # capture
        run()  # replay, without calling the Python core
        assert len(executed) == 3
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
    assert len(recorders) == 3
    with pytest.raises(RuntimeError, match="capture failed"):
        with prefetch.graph_execution():
            run()
            fail = True
            run()
    assert captured[-1].resets == 0
    assert captured[-1].replays == 0
    assert recorders[-1].aborts == 0
    assert not hasattr(module, "_comfy_graph")


@pytest.mark.parametrize("failure_at", ["eager", "cancel", "core", "entry", "exit", "replay", "admission"])
def test_h3_capture_cancellation_retains_unreplayed_owners(graph_backend, monkeypatch, failure_at):
    from dinkster_inference import graph_memory
    from dinkster_inference.ldm.minimax.model import DiTBlock

    target, peer = torch.device("cuda:0"), torch.device("cuda:1")
    graph_backend.stream.device = target
    block = DiTBlock(8, 2, 4, 16, 4, 1e-6, 1e-6, operations=ops.disable_weight_init)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.fill_(0.1)
    block._v_block = "weights"
    requested, inside, complete, calls = [False], [False], [], [0]
    cancellation = management.InterruptProcessingException()
    failure = cancellation if failure_at in ("eager", "cancel") else RuntimeError(failure_at)
    run_every_op = ops.run_every_op

    def interrupt():
        if requested[0]:
            raise cancellation

    def every_op():
        if inside[0]:
            calls[0] += 1
            if calls[0] == 3:
                if failure_at in ("eager", "cancel"):
                    requested[0] = True
                elif failure_at == "core":
                    raise failure
        run_every_op()

    def core():
        inside[0] = True
        try:
            block(torch.ones(3, 8), torch.ones(1, 4), [(0, 3, 0)], None)
            complete.append(True)
        finally:
            inside[0] = False

    @contextlib.contextmanager
    def capture(*args, **kwargs):
        if failure_at == "entry":
            raise failure
        yield
        if failure_at == "exit":
            raise failure

    @contextlib.contextmanager
    def refused(device):
        raise failure
        yield

    monkeypatch.setattr(management, "throw_exception_if_processing_interrupted", interrupt)
    monkeypatch.setattr(ops, "run_every_op", every_op)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    if failure_at == "admission":
        monkeypatch.setattr(reservations, "cuda_graph_capture", refused)
    if failure_at == "replay":
        create = torch.cuda.CUDAGraph

        def graph():
            result = create()
            def replay():
                raise failure
            result.replay = replay
            return result
        monkeypatch.setattr(torch.cuda, "CUDAGraph", graph)

    def run(callback):
        with prefetch.malloc_graph_scope(target):
            queue = [None, block, None]
            prefetch.prefetch_queue_pop(queue, target, block, core=callback, enable_graph=True, graph_key=())
            prefetch.prefetch_queue_pop(queue, target, None)

    with pytest.raises(type(failure)) as caught:
        with prefetch.graph_execution():
            owner = prefetch._graph_state()
            if failure_at != "eager":
                run(lambda: None)  # Warm without consuming the real H3 operation counter.
            run(core)
    assert caught.value is failure
    assert complete == ([True] if failure_at in ("cancel", "exit", "replay") else [])
    if failure_at == "cancel":
        assert calls[0] > 3
    unsafe = failure_at not in ("eager", "admission")
    assert reservations.quarantined(target) is (failure if unsafe else None)
    assert reservations.quarantined(peer) is None
    assert graph_backend.recorders[0].aborts == (0 if unsafe else 1)
    if failure_at != "eager":
        assert graph_backend.captured[0].replays == 0
        assert graph_backend.captured[0].resets == (0 if unsafe else 1)
    if unsafe:
        assert owner.closed and owner.resources.completion_error is failure
        retained = graph_memory._QUARANTINED[0]
        assert retained[0] is owner and retained[1] == frozenset([target])
        assert block in owner.graphs and block in owner.block_pins
        fresh = None
        if failure_at == "core":
            traceback = failure.__traceback__
            while traceback is not None:
                if traceback.tb_frame.f_code is DiTBlock.forward.__code__:
                    fresh = weakref.ref(traceback.tb_frame.f_locals["h"])
                traceback = traceback.tb_next
            assert fresh is not None and fresh() is not None
        # Even dropping the caller's traceback cannot release the stored owners.
        failure.__traceback__ = None
        gc.collect()
        assert block in owner.graphs and owner.allocations
        if fresh is not None:
            assert fresh() is not None
        with pytest.raises(RuntimeError, match="unproven completion"):
            prefetch._release_graph_resources(owner.resources, owner.job)
    # Deferral never leaks into eager operations after any capture exit.
    requested[0] = True
    with pytest.raises(management.InterruptProcessingException):
        ops.run_every_op()


@pytest.mark.parametrize("shared_job", [False, True])
def test_failed_capture_keeps_target_owners_while_peer_worker_cleans(graph_backend, monkeypatch, shared_job):
    from dinkster_inference import graph_memory

    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    streams = {device: SimpleNamespace(device=device, cuda_stream=index + 71,
               wait_stream=lambda other: None, synchronize=lambda: None)
               for index, device in enumerate(devices)}
    monkeypatch.setattr(management, "current_stream", streams.__getitem__)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: streams[device])
    failure = RuntimeError("partial target capture")
    owners, graphs, recorders, modules = {}, {}, {}, {}

    def forward(device):
        module = modules[device] = torch.nn.Module()
        module._v_block = "weights"
        with prefetch.graph_execution():
            owners[device] = prefetch._graph_state()
            for index in range(2):
                with prefetch.malloc_graph_scope(device):
                    queue = [None, module, None]
                    def core():
                        if device == devices[0] and index == 1:
                            raise failure
                    try:
                        prefetch.prefetch_queue_pop(queue, device, module, core=core, enable_graph=True, graph_key=())
                    finally:
                        recorders[device] = prefetch.MALLOC_GRAPHS[threading.get_ident()]
                        if module in owners[device].graphs:
                            graphs[device] = owners[device].graphs[module]["graph"]
                    prefetch.prefetch_queue_pop(queue, device, None)

    pool = MultiGPUThreadPool(devices)
    try:
        with pytest.raises(RuntimeError, match="unproven completion") if shared_job else contextlib.nullcontext():
            with reservations.job() if shared_job else contextlib.nullcontext():
                pool.submit(devices[0], forward, devices[0])
                assert pool.get_result(devices[0]) == (None, failure)
                pool.submit(devices[1], forward, devices[1])
                assert pool.get_result(devices[1]) == (None, None)
    finally:
        pool.shutdown()
    assert owners[devices[0]].closed and owners[devices[1]].closed
    assert graph_memory._QUARANTINED[0][0] is owners[devices[0]]
    assert reservations.quarantined(devices[0]) is failure
    assert reservations.quarantined(devices[1]) is None
    assert graphs[devices[0]].replays == graphs[devices[0]].resets == recorders[devices[0]].aborts == 0
    assert graphs[devices[1]].replays == graphs[devices[1]].resets == 1
    assert not owners[devices[1]].graphs and not owners[devices[1]].allocations
    assert owners[devices[0]].graphs and owners[devices[0]].allocations


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize("patch_kind", ["weight_function", "forward_adapter"])
def test_job_graph_never_replays_a_runtime_patch_with_unchanged_page_identity(graph_backend, monkeypatch, keyed, patch_kind):
    backend = graph_backend
    modules = [ops.manual_cast.Linear(1, 1, bias=False) for _ in range(3)]
    for index, (module, scale) in enumerate(zip(modules, (2, 3, 5))):
        module.weight.requires_grad_(False)
        module.weight.fill_(scale)
        module._v = object()
        module._v_signature = object()
        module._v_block = index
    page_identity = backend.residency[0]
    resolved = tuple(module._v_signature for module in modules)
    x = torch.tensor([2.0, -5.0])
    out = torch.empty_like(x)
    factor = [2]
    calls = []
    model = torch.nn.Sequential(*modules)
    adapters = hook_bypass.HookAdapters()
    adapter = LoRAAdapter(set(), (torch.ones(1, 1), torch.ones(1, 1), 1.0, None, None, None))

    @contextlib.contextmanager
    def capture(graph, **kwargs):
        yield
        saved = out.clone()
        replay = graph.replay
        def replay_saved():
            replay()
            out.copy_(saved)
        graph.replay = replay_saved

    # Snapshot replay models a CUDA graph's baked effective weights. The backend
    # reports resident storage even with hooks; Python eligibility must reject it.
    monkeypatch.setattr(torch.cuda, "graph", capture)
    pool = MultiGPUThreadPool([backend.device])

    def core():
        calls.append(True)
        value = x
        for module in modules:
            if patch_kind == "forward_adapter":
                value = module(value.unsqueeze(-1)).squeeze(-1)
                continue
            weight = module.weight[0, 0]
            for patch in getattr(module, "weight_function", ()):
                weight = patch(weight)
            value = value * weight
        out.copy_(value)

    def forward():
        with prefetch.malloc_graph_scope(backend.device):
            queue = [None, modules, None]
            key = (tuple(id(module) for module in modules), x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr())
            prefetch.prefetch_queue_pop(queue, backend.device, modules[0], core=core, enable_graph=True, graph_key=key if keyed else None)
            prefetch.prefetch_queue_pop(queue, backend.device, None)
        return out.clone()

    def submit(expected):
        pool.submit(backend.device, forward)
        result, error = pool.get_result(backend.device)
        assert error is None and torch.equal(result, torch.tensor(expected))

    try:
        with reservations.job():
            submit([60.0, -150.0])  # warm
            submit([60.0, -150.0])  # capture in execution-owned storage
            submit([60.0, -150.0])  # reuse across worker submissions
            if keyed:
                assert len(calls) == 2
            if patch_kind == "forward_adapter":
                adapters.apply(model, {"1.weight": [(3.0, adapter, 1.0, None, None)]})
            else:
                modules[1].weight_function = [lambda weight: weight * factor[0]]
            submit([120.0, -300.0])
            factor[0] = 4  # Same callable, weight tensor, resolved signatures and pages.
            if patch_kind == "forward_adapter":
                adapters.apply(model, {"1.weight": [(9.0, adapter, 1.0, None, None)]})
            submit([240.0, -600.0])
            assert backend.residency[0] is page_identity
            assert tuple(module._v_signature for module in modules) == resolved
            if patch_kind == "forward_adapter":
                adapters.remove()
            else:
                del modules[1].weight_function
            calls_before_recovery = len(calls)
            submit([60.0, -150.0])
            if keyed:
                assert len(calls) == calls_before_recovery
                assert len(backend.captured) == 1
                assert backend.captured[0].resets == 0  # removing the wrapper recovers replay
            x = torch.tensor([7.0, -2.0])
            submit([210.0, -60.0])  # matching weights do not validate a changed input address
            if keyed:
                assert backend.captured[0].resets == 1
            calls_before_reuse = len(calls)
            submit([210.0, -60.0])
            assert len(calls) == calls_before_reuse + (0 if keyed else 1)
            assert len(calls) == (5 if keyed else 8)
            assert len(backend.captured) == (2 if keyed else 0)
        assert all(graph.resets == 1 for graph in backend.captured)
    finally:
        pool.shutdown()


@pytest.mark.parametrize("route", ["keyed", "unkeyed", "grouped"])
def test_selected_adapter_without_vbar_slot_never_enters_replay(graph_backend, monkeypatch, route):
    backend = graph_backend
    model = torch.nn.Sequential(ops.manual_cast.Linear(3, 2))
    model.load_state_dict({
        "0.weight": torch.tensor([[0.25, 0.5, -0.25], [-0.5, 0.25, 1.0]]),
        "0.bias": torch.tensor([0.25, -0.5]),
    })
    vbar = SimpleNamespace(get_residency=lambda: [1], base_addr=0)
    model._v_block = (vbar, 0, 1024)
    model._comfy_diffusion_layout = id(vbar)
    x = torch.tensor([[2.0, -1.0, 3.0]])
    out = torch.empty(1, 2)
    addresses = (x.data_ptr(), model[0].weight.data_ptr(), model[0].bias.data_ptr())
    manager = hook_bypass.HookAdapters()
    adapter = LoRAAdapter(set(), (
        torch.tensor([[1.0], [-2.0]]), torch.tensor([[2.0, -1.0, 0.5]]),
        1.0, None, None, None,
    ))
    calls = []

    @contextlib.contextmanager
    def capture(graph, **kwargs):
        yield
        saved = out.clone()
        replay = graph.replay

        def replay_saved():
            replay()
            out.copy_(saved)

        graph.replay = replay_saved

    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(prefetch, "diffusion_graphs_enabled", lambda: True)
    monkeypatch.setattr(management, "NUM_STREAMS", 2)
    monkeypatch.setattr(management, "device_supports_non_blocking", lambda device: True)

    def core():
        calls.append(True)
        out.copy_(model(x))

    def run(expected):
        with prefetch.malloc_graph_scope(backend.device):
            if route == "grouped":
                options = {"prefetch_dynamic_vbars": True, "diffusion_graph_group_size": 1}
                size = prefetch.diffusion_graph_group_size([model], backend.device, options)
                # Stable dispatch remains installed after deselection. The grouped
                # caller deliberately declines capture in either selection state.
                assert size == 0
                prefetch.run_prefetch_blocks([model], backend.device, x.dtype, options,
                                            lambda *args: core(), size, graph_inputs=(x,))
            else:
                queue = [None, model, None]
                prefetch.prefetch_queue_pop(queue, backend.device, model, core=core, enable_graph=True,
                                           graph_key=addresses if route == "keyed" else None)
                prefetch.prefetch_queue_pop(queue, backend.device, None)
        torch.testing.assert_close(out, torch.tensor([expected]), rtol=0, atol=0)

    with torch.no_grad():
        with reservations.job(), prefetch.graph_execution():
            manager.apply(model, {"0.weight": [(0.5, adapter, 1.0, None, None)]})
            for _ in range(3):
                run([2.75, -5.25])
            manager.remove()
            assert model[0]._forward_hooks and not hasattr(model[0], "_v")
            run([-0.5, 1.25])
            before = len(calls)
            run([-0.5, 1.25])
            run([-0.5, 1.25])
            assert len(calls) == before + (0 if route == "keyed" else 2)
            assert len(backend.captured) == (1 if route == "keyed" else 0)
            replays = backend.captured[0].replays if backend.captured else 0
            manager.apply(model, {"0.weight": [(-1.0, adapter, 1.0, None, None)]})
            run([-7.0, 14.25])
            if route == "keyed":
                assert backend.captured[0].replays == replays
            manager.remove()
            run([-0.5, 1.25])
            assert len(backend.captured) == (1 if route == "keyed" else 0)
        # An unselected job can still capture through the retained dispatcher.
        with reservations.job(), prefetch.graph_execution():
            run([-0.5, 1.25])
            run([-0.5, 1.25])
        assert len(backend.captured) == (2 if route == "keyed" else 0)
    assert addresses == (x.data_ptr(), model[0].weight.data_ptr(), model[0].bias.data_ptr())


def test_job_reuses_worker_graphs_and_preserves_a_resumed_multiblock_queue(graph_backend, monkeypatch):
    backend = graph_backend
    modules = [torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)]
    for index, module in enumerate(modules):
        module._v_block = index
    executed = []
    completed = []
    monkeypatch.setattr(reservations, "_room", lambda *a, **kw: 1024)
    monkeypatch.setattr(management, "get_total_memory", lambda device: 1024)
    monkeypatch.setattr(reservations, "work_done", lambda marks: completed.append(True))
    pool = MultiGPUThreadPool([backend.device])

    def block(queue, module):
        prefetch.prefetch_queue_pop(queue, backend.device, module,
                                    core=lambda: executed.append(module), enable_graph=True, graph_key=())

    def forward():
        with prefetch.malloc_graph_scope(backend.device):
            queue = [None, *modules, None]
            for module in modules:
                block(queue, module)
            prefetch.prefetch_queue_pop(queue, backend.device, None)

    def first():
        forward()  # warm both blocks
        forward()  # capture both blocks
        queue = [None, *modules, None]
        with prefetch.malloc_graph_scope(backend.device):
            block(queue, modules[0])
        return queue

    def resume(queue):
        with prefetch.malloc_graph_scope(backend.device):
            block(queue, modules[1])
            prefetch.prefetch_queue_pop(queue, backend.device, None)

    try:
        with reservations.job() as job:
            job.place(working={backend.device: 128})
            pool.submit(backend.device, first)
            queue, error = pool.get_result(backend.device)
            assert error is None
            assert queue == [None, modules[1], None]
            assert len(backend.captured) == 2
            pool.submit(backend.device, resume, queue)
            assert pool.get_result(backend.device) == (None, None)
            assert queue == [None]
            assert executed == modules * 2
            assert [graph.replays for graph in backend.captured] == [2, 2]
            assert all(graph.resets == 0 for graph in backend.captured)
            assert job.streams[backend.device, 17] is backend.stream

            def other_job():
                with reservations.job():
                    pool.submit(backend.device, forward)
                    assert pool.get_result(backend.device) == (None, None)

            contextvars.Context().run(other_job)
            assert executed == modules * 3  # another job warms, never replays ours
            assert all(graph.resets == 0 for graph in backend.captured)
            completed.clear()

            def check_release():
                assert completed and job.working == {backend.device: 128}
                acquired = []
                def acquire_elsewhere():
                    got = reservations.LOCK.acquire(blocking=False)
                    acquired.append(got)
                    if got:
                        reservations.LOCK.release()
                probe = threading.Thread(target=acquire_elsewhere)
                probe.start()
                probe.join(5)
                assert acquired == [True]
                assert all(graph.resets == 1 for graph in backend.captured)

            job.on_release(check_release)
        assert all(graph.resets == 1 for graph in backend.captured)
        assert not job.working and not job.streams
        assert all(not hasattr(module, "_comfy_graph") for module in modules)
    finally:
        pool.shutdown()


@pytest.mark.parametrize("enable_graph", [False, True])
def test_worker_completes_invocation_before_unpinning_retained_resources(graph_backend, monkeypatch, enable_graph):
    backend = graph_backend
    order = []
    backend.stream.synchronize = lambda: order.append("complete")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", lambda *args: order.append("unpin"))
    module = torch.nn.Linear(1, 1)
    module._v_block = "weights"
    pool = MultiGPUThreadPool([backend.device])

    def forward():
        with prefetch.malloc_graph_scope(backend.device):
            queue = [None, module, None]
            prefetch.prefetch_queue_pop(queue, backend.device, module, core=lambda: None, enable_graph=enable_graph, graph_key=())

    try:
        with reservations.job():
            pool.submit(backend.device, forward)
            assert pool.get_result(backend.device) == (None, None)
            assert order == ["complete", "unpin"]
    finally:
        pool.shutdown()


def test_h3_failure_unwinds_recording_before_same_job_worker_retry(graph_backend):
    from dinkster_inference.ldm.minimax.model import MiniMaxH3ImageModel

    # Use H3's actual outer forward and wrapper dispatch. Only model math and the
    # CUDA allocator are replaced; the missing end() on its exception path is real.
    model = MiniMaxH3ImageModel.__new__(MiniMaxH3ImageModel)
    torch.nn.Module.__init__(model)
    failures = [True]
    completed = []

    def core(x, *args, **kwargs):
        if failures:
            failures.pop()
            raise ValueError("H3 failed")
        completed.append(True)
        return x * 2 + 3

    model._forward = core
    pool = MultiGPUThreadPool([graph_backend.device])
    x = torch.tensor([2.0, -5.0])
    try:
        with reservations.job():
            pool.submit(graph_backend.device, model.forward, x, None, None)
            result, error = pool.get_result(graph_backend.device)
            assert result is None and isinstance(error, ValueError) and str(error) == "H3 failed"
            assert not completed and graph_backend.recorders[0].aborts == 1
            pool.submit(graph_backend.device, model.forward, x, None, None)
            result, error = pool.get_result(graph_backend.device)
            assert error is None and torch.equal(result, torch.tensor([7.0, -7.0]))
            assert completed == [True]
            assert not graph_backend.recorders[-1].recording
    finally:
        pool.shutdown()


def test_job_fences_recorder_stream_without_a_working_claim(graph_backend, monkeypatch):
    backend = graph_backend
    completed = []
    mark = SimpleNamespace(query=lambda: False, synchronize=lambda: completed.append("stream"))
    monkeypatch.setattr(reservations, "marked", lambda streams: [mark] if streams else [])
    with reservations.job() as job:
        with prefetch.graph_execution():
            with prefetch.malloc_graph_scope(backend.device):
                pass
        assert not job.working
        assert job.streams[backend.device, backend.stream.cuda_stream] is backend.stream
        assert not completed
        job.on_release(lambda: completed.append("release"))
    assert completed == ["stream", "release"]
    assert not job._graph_resources


@pytest.mark.parametrize("wait_fails", [False, True])
def test_job_release_attempts_all_resources_before_removing_claim(graph_backend, monkeypatch, wait_fails):
    device = graph_backend.device
    released = []
    completed = []
    monkeypatch.setattr(reservations, "_room", lambda *a, **kw: 1024)
    monkeypatch.setattr(management, "get_total_memory", lambda device: 1024)
    # After a wait that failed, every device of the job answers when it is waited for whole.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    def first_stream():
        completed.append("first")
        if wait_fails:
            raise RuntimeError("completion failed")

    def failed_release():
        assert completed == ["first", "last"]
        released.append("failed")
        raise RuntimeError("release failed")

    def next_release():
        assert contextvars.Context().run(reservations.reserved, device) == 128
        released.append("next")

    marks = [SimpleNamespace(synchronize=first_stream),
             SimpleNamespace(synchronize=lambda: completed.append("last"))]
    monkeypatch.setattr(reservations, "marked", lambda streams: marks if streams else [])
    with pytest.raises(RuntimeError, match="completion failed" if wait_fails else "release failed"):
        with reservations.job() as job:
            job.place(working={device: 128})
            job.queues_on(graph_backend.stream)
            job.on_release(failed_release)
            job.on_release(next_release)
    assert released == ["failed", "next"]
    assert reservations.reserved(device) == 0
    with pytest.raises(RuntimeError, match="ended"):
        job.on_release(next_release)


def test_both_prefetch_replay_sites_exclude_reclaim_without_resetting_reusable_graphs(graph_backend, monkeypatch):
    from dinkster_inference import memory_management

    device = torch.device("cuda", 1)
    graph_backend.stream.device = device
    module = torch.nn.Linear(1, 1)
    module._v_block = "weights"
    native_trims, replayed = [], []
    make_graph = torch.cuda.CUDAGraph

    def trim(*args):
        native_trims.append(args)
        return SimpleNamespace(status="unsupported")

    def capture():
        graph = make_graph()
        replay = graph.replay
        def enqueue():
            assert management.free_memory(95, device) == []
            assert not native_trims, "a replay enqueue allowed a device-wide fence"
            replayed.append(graph)
            replay()
        graph.replay = enqueue
        return graph

    monkeypatch.setattr(memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(memory_management, "dinkster_aimdo", SimpleNamespace(control=SimpleNamespace(trim_pool=trim)))
    monkeypatch.setattr(management, "current_loaded_models", [])
    monkeypatch.setattr(management, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(management, "get_free_memory", lambda device, torch_free_too=False: (220, 200) if torch_free_too else 220)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20, 2048))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", capture)

    with prefetch.graph_execution():
        for _ in range(3):  # warmup, immediate post-capture replay, cached replay
            with prefetch.malloc_graph_scope(device):
                queue = [None, module, None]
                prefetch.PREFETCH_QUEUES.append(queue)
                prefetch.prefetch_queue_pop(queue, device, module, core=lambda: None, enable_graph=True, graph_key=())
                prefetch.prefetch_queue_pop(queue, device, None)
        assert len(replayed) == 2 and replayed[0] is replayed[1]
        assert replayed[0].resets == 0
    assert replayed[0].resets == 1
    management.free_memory(95, device)
    assert len(native_trims) == 1
