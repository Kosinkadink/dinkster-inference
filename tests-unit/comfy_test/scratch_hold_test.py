"""Whose bytes are in the scratch of an offload stream, and until when.

A cast that has no place of its own for a weight writes it into scratch memory of an
offload stream: every cast of the ordinary patcher with async offload, and under dynamic
placement a weight whose fault finds no room in its VBAR. Until its last reader gives it
back and the stream has been made to wait for that reader, the bytes stay the reader's,
whatever else is cast on the device meanwhile and from whichever thread.

The cast code is the library's. The device is the CPU under another name, with stand-ins
for the streams and for comfy-aimdo's scratch, so a copy lands at once and what a cast
returns shows whose bytes it holds. A stream stand-in refuses to wait or synchronize
while the lock of the scratch record is held.
"""

import asyncio
import concurrent.futures
import contextlib
import contextvars
import gc
import importlib.util
import json
from pathlib import Path
import threading
import time
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import dinkster_inference.memory_management
import dinkster_inference.model_management as mm
import dinkster_inference.model_prefetch
import dinkster_inference.ops as ops
import dinkster_inference.pinned_memory
from dinkster_inference import graph_memory, memory_reservations as reservations

DEVICE = torch.device("cpu", 0)


class Stream:
    def __init__(self, device):
        self.device = device
        self.waited = []
        self.fails = None

    def wait_stream(self, other):
        assert not mm.SCRATCH_LOCK.locked()
        self.waited.append(other)
        if self.fails is not None:
            raise self.fails

    def synchronize(self):
        assert not mm.SCRATCH_LOCK.locked()

    def as_context(self, stream):
        return contextlib.nullcontext()


class Scratch:
    """comfy-aimdo's per-stream cast buffer: `get` gives a range of it and owns nothing."""

    def __init__(self, size, index):
        self.bytes = torch.zeros(1 << 12, dtype=torch.uint8, device=DEVICE)

    def get(self, size, offset):
        return self.bytes[offset:offset + size]

    def size(self):
        return self.bytes.numel()


class Missed:
    """A layer under dynamic placement whose fault finds no room: it has no place in its
    VBAR, and its weight is cast into scratch for each use."""

    def __init__(self, value):
        self.weight = torch.full((4, 4), float(value))
        self.bias = torch.full((4,), float(value))
        self._v, self._v_signature, self._combined_linear = f"layer {value}", None, None
        self._pin_state = {"fast_disk": False}


def offloaded(value):
    """A layer of the ordinary patcher left on the CPU, cast for each use."""
    layer = ops.disable_weight_init.Linear(4, 4)
    layer.weight = torch.nn.Parameter(torch.full((4, 4), float(value)), requires_grad=False)
    layer.bias = torch.nn.Parameter(torch.full((4,), float(value)), requires_grad=False)
    layer.comfy_cast_weights = True
    return layer


LAYERS = pytest.mark.parametrize("layer", [offloaded, Missed], ids=["ordinary patcher", "dynamic miss"])
STREAMS = pytest.mark.parametrize("streams", [1, 2], indirect=True)
PROVEN = pytest.mark.parametrize("proven", [True, False], ids=["work shown complete", "completion unproven"])


@pytest.fixture
def streams(monkeypatch, request):
    """A device with `request.param` offload streams, and nothing cast on it yet."""
    for name, value in (("NUM_STREAMS", request.param), ("STREAMS", {}), ("stream_counters", {}),
                        ("STREAM_CAST_BUFFERS", {}), ("STREAM_AIMDO_CAST_BUFFERS", {}),
                        ("LARGEST_CASTED_WEIGHT", (None, 0)), ("LARGEST_AIMDO_CASTED_WEIGHT", (None, 0)),
                        ("new_stream", Stream)):
        monkeypatch.setattr(mm, name, value)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm.dinkster_aimdo.vram_buffer, "VRAMBuffer", Scratch)
    monkeypatch.setattr(ops.dinkster_aimdo.torch, "aimdo_to_tensor", lambda range_, device: range_)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_fault", lambda v: None)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(dinkster_inference.pinned_memory, "get_pin", lambda *args, **kwargs: None)
    monkeypatch.setattr(dinkster_inference.pinned_memory, "pin_memory", lambda *args, **kwargs: None)
    return request.param


@pytest.fixture
def failing_wait(monkeypatch, proven):
    """Streams whose wait can be made to fail, with the device's work shown complete
    afterwards or not. Gives the list of quarantines asked for."""
    current = Stream(DEVICE)
    quarantined = []
    monkeypatch.setattr(mm, "current_stream", lambda device: current)
    monkeypatch.setattr(mm.dinkster_inference.memory_reservations, "unfinished",
                        lambda devices: {} if proven else {device: RuntimeError("unproven") for device in devices})
    def quarantine(state, devices, error, modules=()):
        if (state, error) not in quarantined:
            quarantined.append((state, error))
    monkeypatch.setattr(mm, "quarantine", quarantine)
    return quarantined


def cast(layer):
    return ops.cast_bias_weight(layer, dtype=torch.float32, device=DEVICE, bias_dtype=torch.float32, offloadable=True)


@pytest.mark.parametrize("pressure", ["same job", "foreign job"])
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_private_casts_admit_live_bytes_without_spending_working_twice(monkeypatch, pressure, failure):
    streams.__wrapped__(monkeypatch, SimpleNamespace(param=1))
    monkeypatch.setattr(reservations, "_PRIVATE_ALLOCATIONS", [], raising=False)
    monkeypatch.setattr(reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
    monkeypatch.setattr(reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(mm, "current_loaded_models", [])
    allocated, external, attempts = [], [0], []
    empty = torch.empty

    def tracked_empty(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8 and kwargs.get("device") == DEVICE:
            attempts.append(1)
            tensor = empty(*args, **kwargs)
            allocated.append((StorageWeakRef(tensor.untyped_storage()), tensor.untyped_storage().nbytes()))
            return tensor
        return empty(*args, **kwargs)

    def free(device):
        native = sum(buffer.bytes.numel() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values())
        return 18432 - external[0] - native - sum(size for storage, size in allocated if not storage.expired())

    monkeypatch.setattr(torch, "empty", tracked_empty)
    monkeypatch.setattr(mm, "get_free_memory", free)
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 18432)
    peer = contextvars.Context()
    peer_scope = reservations.job()
    peer.run(peer_scope.__enter__)
    try:
        if pressure == "foreign job":
            peer.run(reservations.current).place(working={DEVICE: 1024})
        with reservations.job() as job:
            job.place(working={DEVICE: 6144})
            holder = Missed(1)
            shared = cast(holder)
            live = [cast(Missed(value)) for value in (2, 3, 4)]
            assert len({place(weight) for weight, _, _ in live}) == 3
            for value, (weight, bias, _) in enumerate(live, 2):
                assert torch.equal(weight, torch.full((4, 4), float(value)))
                assert torch.equal(bias, torch.full((4,), float(value)))
            del weight, bias
            # The full 6144 private bytes are admitted beside working. Physical
            # memory cannot prove that any of that estimate is unused coverage.
            assert peer.run(reservations.reserved, DEVICE) == 12288
            assert job.working == {DEVICE: 6144}
            if pressure == "same job":
                external[0] = 1024
            before = len(attempts)
            with pytest.raises(reservations.AdmissionRefused) as refused:
                cast(Missed(5))
            assert refused.value.temporary and refused.value.available == 1024
            assert len(attempts) == before  # admission failed before torch.empty
            refused = None

            # Giving back a reader does not free its still-live dtype alias.
            returned = live.pop(0)
            alias = returned[0].view(torch.uint8)
            ops.uncast_bias_weight(None, *returned)
            del returned
            assert peer.run(reservations.reserved, DEVICE) == 12288
            with pytest.raises(reservations.AdmissionRefused):
                cast(Missed(5))
            del alias
            assert peer.run(reservations.reserved, DEVICE) == 10240
            retried = cast(Missed(5))
            assert torch.equal(retried[0], torch.full((4, 4), 5.0))
            ops.uncast_bias_weight(None, *retried)
            del retried

            # A failed allocation rolls its admission back, including cancellation.
            before = peer.run(reservations.reserved, DEVICE)
            with monkeypatch.context() as patch:
                def fails(*args, **kwargs):
                    raise failure("private allocation failed")
                patch.setattr(torch, "empty", fails)
                with pytest.raises(failure, match="private allocation failed"):
                    cast(Missed(6))
            assert peer.run(reservations.reserved, DEVICE) == before
            retry = cast(Missed(6))
            assert torch.equal(retry[0], torch.full((4, 4), 6.0))
            ops.uncast_bias_weight(None, *retry)
            del retry
            for result in live:
                ops.uncast_bias_weight(None, *result)
            del result, live
            ops.uncast_bias_weight(holder, *shared)
            del shared
        assert peer.run(reservations.reserved, DEVICE) == 0
    finally:
        peer.run(peer_scope.__exit__, None, None, None)


def test_private_storage_and_completion_must_both_release_capacity(monkeypatch):
    monkeypatch.setattr(reservations, "_PRIVATE_ALLOCATIONS", [])
    monkeypatch.setattr(reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
    monkeypatch.setattr(reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 8192)
    # This backend reports storage free before queued readers have completed.
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 8192)
    device = torch.device("cuda", 0)
    completed = [False, False]
    producer, consumer = [SimpleNamespace(device=device, record_event=lambda i=i: SimpleNamespace(
        query=lambda: completed[i])) for i in range(2)]
    monkeypatch.setattr(mm, "current_stream", lambda device: consumer)
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: contextlib.nullcontext())
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda size, dtype, device: empty(size, dtype=dtype))
    foreign = contextvars.Context()
    with reservations.job() as job:
        job.place(working={device: 2048})
        prefetch = {}
        tensor = mm.allocate_private_cast(2048, device, prefetch, producer)
        mm.retire_private_casts(prefetch["private_allocations"])
        del tensor
        with pytest.raises(reservations.AdmissionRefused) as refused:
            reservations.allocate_private(4097, device)
        assert refused.value.available == 4096 and refused.value.temporary
        completed[0] = True
        with pytest.raises(reservations.AdmissionRefused):
            reservations.allocate_private(4097, device)
        completed[1] = True
        tensor, allocation = reservations.allocate_private(4097, device)
        alias = tensor[:1].view(torch.int8)
        del tensor
        # Job completion proves the read, but its surviving alias still owns all
        # 4097 bytes after the working claim ends.
    assert foreign.run(reservations.reserved, device) == 4097
    del alias
    assert foreign.run(reservations.reserved, device) == 0


def test_apparent_working_headroom_is_not_allocation_coverage(monkeypatch):
    monkeypatch.setattr(reservations, "_PRIVATE_ALLOCATIONS", [])
    monkeypatch.setattr(reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 16384)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 8192)
    # Two logical resident weights can alias storage. Their sizes cannot identify
    # which of the physical bytes are activations, pooled memory or weights.
    loaded = [SimpleNamespace(device=DEVICE, model=SimpleNamespace(
        model=object(), loaded_size=lambda: 6144, is_dynamic=lambda: False)) for _ in range(2)]
    monkeypatch.setattr(mm, "current_loaded_models", loaded)
    with reservations.job() as job:
        job.place(working={DEVICE: 6144})
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", lambda *a, **k: pytest.fail("allocation preceded admission"))
            with pytest.raises(reservations.AdmissionRefused) as refused:
                reservations.allocate_private(4096, DEVICE)
        assert refused.value.available == 2048 and not refused.value.temporary
        assert job.working == {DEVICE: 6144}
    tensor, allocation = reservations.allocate_private(4096, DEVICE)
    assert tensor.numel() == 4096
    allocation.retire()
    del tensor
    assert reservations.reserved(DEVICE) == 0


def test_retired_private_allocations_do_not_accumulate_until_job_exit(monkeypatch):
    monkeypatch.setattr(reservations, "_PRIVATE_ALLOCATIONS", [])
    references = []
    peer = contextvars.Context()
    with reservations.job():
        for _ in range(64):
            tensor, allocation = reservations.allocate_private(64, DEVICE)
            references.append(weakref.ref(allocation))
            allocation.retire()
            del tensor, allocation
            assert peer.run(reservations.reserved, DEVICE) == 0
        gc.collect()
        assert sum(reference() is not None for reference in references) == 0


@pytest.fixture
def private_capacity(monkeypatch, request):
    device = torch.device("cuda", 0)
    allocated = []
    empty = torch.empty

    def tracked_empty(size, dtype, device):
        tensor = empty(size, dtype=dtype)
        allocated.append((StorageWeakRef(tensor.untyped_storage()), tensor.untyped_storage().nbytes()))
        return tensor

    monkeypatch.setattr(reservations, "_PRIVATE_ALLOCATIONS", [])
    monkeypatch.setattr(reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
    monkeypatch.setattr(reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "get_total_memory", lambda device: request.param)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: request.param - sum(
        size for storage, size in allocated if not storage.expired()))
    monkeypatch.setattr(torch, "empty", tracked_empty)
    return device


@pytest.mark.parametrize("private_capacity", [8192], indirect=True)
def test_private_retry_requires_capacity_beyond_the_jobs_working_share(private_capacity):
    device = private_capacity
    with reservations.job() as job:
        job.place(working={device: 2048})
        with pytest.raises(reservations.AdmissionRefused) as refused:
            reservations.allocate_private(6145, device)
        assert refused.value.available == 6144 and not refused.value.temporary
        tensor, allocation = reservations.allocate_private(1024, device)
        with pytest.raises(reservations.AdmissionRefused) as refused:
            reservations.allocate_private(6145, device)
        assert refused.value.available == 5120 and not refused.value.temporary
        with pytest.raises(reservations.AdmissionRefused) as refused:
            reservations.allocate_private(6144, device)
        assert refused.value.available == 5120 and refused.value.temporary
        allocation.retire()
        del tensor
        retry, allocation = reservations.allocate_private(6144, device)
        assert retry.numel() == 6144
        allocation.retire()
        del retry


@PROVEN
@pytest.mark.parametrize("private_capacity", [8192], indirect=True)
def test_private_job_cleanup_keeps_aliases_and_unproven_readers(monkeypatch, private_capacity, proven):
    device = private_capacity
    monkeypatch.setattr(reservations, "_JOBS", [])
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    error = RuntimeError("job wait failed")

    def failed_wait(marks):
        raise error

    monkeypatch.setattr(reservations, "work_done", failed_wait)
    monkeypatch.setattr(reservations, "unfinished", lambda devices: {} if proven else {device: error})
    peer = contextvars.Context()
    with pytest.raises(RuntimeError, match="job wait failed"):
        with reservations.job():
            tensor, allocation = reservations.allocate_private(1024, device)
            alias = tensor.view(torch.int8)
            del tensor
    assert peer.run(reservations.reserved, device) == 1024
    del alias
    assert peer.run(reservations.reserved, device) == (0 if proven else 1024)
    assert bool(reservations.quarantined(device)) is not proven


@pytest.mark.parametrize("private_capacity", [12288], indirect=True)
def test_private_admission_preserves_the_clipped_working_share(private_capacity):
    device = private_capacity
    peer = contextvars.Context()
    scope = reservations.job()
    peer.run(scope.__enter__)
    try:
        peer.run(reservations.current).place(working={device: 4096})
        with reservations.job() as job:
            reservations.reserve_loaded([device], 12288, [], minimum=2048)
            assert job.working == {device: 8192}
            with pytest.raises(reservations.AdmissionRefused) as refused:
                reservations.allocate_private(1, device)
            assert refused.value.available == 0 and refused.value.temporary
            peer.run(scope.__exit__, None, None, None)
            tensor, allocation = reservations.allocate_private(4096, device)
            assert tensor.numel() == 4096
            assert peer.run(reservations.reserved, device) == 12288
            with pytest.raises(reservations.AdmissionRefused) as refused:
                reservations.allocate_private(1, device)
            assert refused.value.available == 0
            allocation.retire()
            del tensor
            assert peer.run(reservations.reserved, device) == 8192
            assert job.working == {device: 8192}
        assert peer.run(reservations.reserved, device) == 0
    finally:
        if peer.run(reservations.current) is not None:
            peer.run(scope.__exit__, None, None, None)


@pytest.mark.parametrize("private_capacity", [8192], indirect=True)
def test_private_admission_debits_pending_but_not_measured_storage_twice(monkeypatch, private_capacity):
    device = private_capacity
    empty = torch.empty
    nested = []

    def interleaved_empty(size, dtype, device):
        # The outer 2048-byte claim exists, but none of its storage does yet.
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", empty)
            with pytest.raises(reservations.AdmissionRefused) as refused:
                reservations.allocate_private(4097, device)
            assert refused.value.available == 4096
            # Its traceback points back into the still-running outer allocation.
            del refused
            nested.append(reservations.allocate_private(4096, device))
        return empty(size, dtype=dtype, device=device)

    peer = contextvars.Context()
    with reservations.job() as job:
        job.place(working={device: 2048})
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", interleaved_empty)
            tensor, allocation = reservations.allocate_private(2048, device)
        assert peer.run(reservations.reserved, device) == 8192
        with pytest.raises(reservations.AdmissionRefused) as refused:
            reservations.allocate_private(1, device)
        assert refused.value.available == 0
        nested_tensor, nested_allocation = nested.pop()
        nested_allocation.retire()
        del nested_tensor
        # The surviving outer buffer already reduced physical free memory.
        # Charging it again would incorrectly refuse this exact-fit retry.
        retry, retry_allocation = reservations.allocate_private(4096, device)
        assert retry.numel() == 4096
        assert peer.run(reservations.reserved, device) == 8192
        allocation.retire()
        retry_allocation.retire()
        del tensor, retry
        # Reentrant refusal tracebacks can retain the outer allocation frame.
        gc.collect()
        assert peer.run(reservations.reserved, device) == 2048
    assert peer.run(reservations.reserved, device) == 0


def used(layer):
    """Casts `layer`, checks that it was given its own weight, and gives the cast back."""
    weight, bias, state = cast(layer)
    assert torch.equal(weight, layer.weight) and torch.equal(bias, layer.bias)
    ops.uncast_bias_weight(layer, weight, bias, state)


def intact(layer, weight, bias):
    return torch.equal(weight, layer.weight) and torch.equal(bias, layer.bias)


def staged(module):
    """The weight and bias a prefetch staged for `module`, where it staged them."""
    return dinkster_inference.memory_management.interpret_gathered_like(
        [module.weight, module.bias], mm.PREFETCHED_CASTS[module]["xfer_dest"])


def place(tensor):
    return tensor.untyped_storage().data_ptr()


def scratch_places(layer, count=6):
    """Where `count` casts in a row put their weights, each given back before the next."""
    places = set()
    for value in range(10, 10 + count):
        made = layer(value)
        weight, bias, state = cast(made)
        assert intact(made, weight, bias)
        places.add(place(weight))
        ops.uncast_bias_weight(made, weight, bias, state)
    return places


def in_another_thread(call, *given):
    failed = []

    def run():
        try:
            call(*given)
        except BaseException as error:
            failed.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if failed:
        raise failed[0]


@LAYERS
@STREAMS
def test_a_cast_one_thread_holds_keeps_its_bytes_while_it_casts_other_layers(streams, layer):
    held = [(made, *cast(made)) for made in (layer(1), layer(2), layer(3))]
    for made, weight, bias, _ in held:
        assert intact(made, weight, bias)
    for made, weight, bias, state in held:
        ops.uncast_bias_weight(made, weight, bias, state)
    assert not mm.SCRATCH_HOLDS


@LAYERS
@STREAMS
def test_a_cast_one_job_holds_keeps_its_bytes_while_another_job_casts_its_own_layers(streams, layer):
    mine = layer(1)
    weight, bias, state = cast(mine)
    # The job has its weight and has not used it yet. Another job, in a thread of its own,
    # uses two layers of another model on the device meanwhile.
    in_another_thread(lambda: [used(layer(value)) for value in (2, 3)])
    assert intact(mine, weight, bias)
    ops.uncast_bias_weight(mine, weight, bias, state)


@LAYERS
@STREAMS
def test_a_cast_that_fails_in_another_job_leaves_a_held_cast_and_the_scratch_as_they_were(streams, layer, monkeypatch):
    mine = layer(1)
    weight, bias, state = cast(mine)

    def fails():
        with monkeypatch.context() as patch:
            patch.setattr(mm, "cast_to", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("copy failed")))
            patch.setattr(mm, "cast_to_gathered", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("copy failed")))
            with pytest.raises(RuntimeError, match="copy failed"):
                cast(layer(2))
        # The job goes on after its failure.
        used(layer(3))
        used(layer(4))

    in_another_thread(fails)
    assert intact(mine, weight, bias)
    mine_at = place(weight)
    ops.uncast_bias_weight(mine, weight, bias, state)
    # The failed cast kept no scratch: every stream's is in use again, the held one's too.
    assert not mm.SCRATCH_HOLDS
    places = scratch_places(layer)
    assert mine_at in places and len(places) == streams


@LAYERS
@STREAMS
def test_scratch_is_used_again_once_its_cast_is_given_back(streams, layer):
    first = layer(1)
    weight, bias, state = cast(first)
    scratch = place(weight)
    # While the cast is held, a reset of the cast buffers leaves its scratch in place.
    mm.reset_cast_buffers()
    assert intact(first, weight, bias)
    assert len(mm.STREAM_CAST_BUFFERS) + len(mm.STREAM_AIMDO_CAST_BUFFERS) == 1
    ops.uncast_bias_weight(first, weight, bias, state)
    del weight, bias
    # With nothing held, every later cast is into scratch of a stream, as the first was.
    places = scratch_places(layer)
    assert scratch in places and len(places) == streams
    mm.reset_cast_buffers()
    assert len(mm.STREAM_CAST_BUFFERS) + len(mm.STREAM_AIMDO_CAST_BUFFERS) == 0


@LAYERS
@STREAMS
def test_reset_leaves_a_live_jobs_pins_scratch_and_registered_state_alone(streams, layer, monkeypatch):
    released, waited, errors = [], [], []
    ready, finish = threading.Event(), threading.Event()
    held = {}

    def patcher(name):
        module = torch.nn.Module()
        state = {"active": True}
        for subset in ("weights", "weights-loaded", "weights-fast", "patches", "patches-loaded", "patches-fast"):
            state[subset] = (object(), [], [-1], [0], [0], {4: [[name, None], [name, "kept"]]})
        module.dynamic_pins = {DEVICE: state}
        return SimpleNamespace(model=module, load_device=DEVICE, is_dynamic=lambda: True, model_size=lambda: 16,
                               partially_unload_ram=lambda *a, **kw: released.append(name))

    live, idle = patcher("live"), patcher("idle")
    mmap = SimpleNamespace(bounces=0)
    class Mapping:
        def bounce(self):
            mmap.bounces += 1

    mapping = Mapping()
    monkeypatch.setattr(mm, "current_loaded_models", [SimpleNamespace(model=live), SimpleNamespace(model=idle)])
    monkeypatch.setattr(mm.dinkster_aimdo.host_buffer, "HostBuffer", lambda *args: object())
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: None)
    def sync(stream=None):
        assert not reservations.LOCK._is_owned()
        assert not mm.SCRATCH_LOCK.locked()
        waited.append(stream)
        if stream is not None:
            claims = []
            contender = threading.Thread(target=lambda: claims.append(mm.claim_scratch(stream, DEVICE, object())))
            contender.start()
            contender.join(5)
            assert not contender.is_alive() and claims == [None]
    monkeypatch.setattr(mm, "synchronize", sync)
    monkeypatch.setattr(Stream, "synchronize", sync)

    def worker():
        try:
            with reservations.executing([live]), dinkster_inference.model_prefetch.graph_execution():
                made = layer(7)
                weight, bias, state = cast(made)
                held["stream"] = state[0]
                live.model._comfy_cross_step_state = object()
                mm._register_cross_step(live.model)
                mm.mark_mmap_dirty(SimpleNamespace(_comfy_tensor_mmap_refs=[mapping]))
                ready.set()
                assert finish.wait(5)
                assert intact(made, weight, bias)
                assert hasattr(live.model, "_comfy_cross_step_state") and mmap.bounces == 0
                ops.uncast_bias_weight(made, weight, bias, state)
                mm.reset_cast_buffers()
        except BaseException as error:
            errors.append(error)
            ready.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert ready.wait(5) and not errors
        with reservations.job():
            mm.reset_cast_buffers()
        assert released == ["idle"]
        assert held["stream"] not in waited
        assert len(live.model.dynamic_pins[DEVICE]["weights"][-1][4]) == 2
        assert len(idle.model.dynamic_pins[DEVICE]["weights"][-1][4]) == 1
        assert hasattr(live.model, "_comfy_cross_step_state") and mmap.bounces == 0
        assert len(mm.STREAM_CAST_BUFFERS) + len(mm.STREAM_AIMDO_CAST_BUFFERS) == 1
    finally:
        finish.set()
        thread.join(10)
    assert not thread.is_alive() and not errors
    assert "live" in released and mmap.bounces == 1
    assert not hasattr(live.model, "_comfy_cross_step_state")
    mm.reset_cast_buffers()
    assert not mm.STREAM_CAST_BUFFERS and not mm.STREAM_AIMDO_CAST_BUFFERS


@PROVEN
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
def test_reset_retains_unproven_scratch_without_a_later_recovery(monkeypatch, proven, error_type):
    device = torch.device("cuda:0")
    stream = Stream(device)
    error = stream.fails = error_type("reset wait failed")
    regular, native = torch.empty(16, dtype=torch.uint8), Scratch(16, 0)
    calls = []
    def wait():
        assert not reservations.LOCK._is_owned() and not mm.SCRATCH_LOCK.locked()
        if stream.fails is not None:
            raise stream.fails
    def unfinished(devices):
        calls.extend(devices)
        return {} if proven else {device: error}
    monkeypatch.setattr(stream, "synchronize", wait)
    monkeypatch.setattr(mm, "STREAM_CAST_BUFFERS", {stream: regular})
    monkeypatch.setattr(mm, "STREAM_AIMDO_CAST_BUFFERS", {stream: native})
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "synchronize", lambda: None)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda: None)
    monkeypatch.setattr(reservations, "unfinished", unfinished)
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    with pytest.raises(error_type) as caught:
        mm.reset_cast_buffers()
    assert caught.value is error and calls == [device]
    assert mm.STREAM_CAST_BUFFERS[stream] is regular and mm.STREAM_AIMDO_CAST_BUFFERS[stream] is native
    stream.fails = None
    if proven:
        assert not mm.SCRATCH_HOLDS and not reservations.quarantined(device)
        mm.reset_cast_buffers()
        assert not mm.STREAM_CAST_BUFFERS and not mm.STREAM_AIMDO_CAST_BUFFERS
    else:
        with pytest.raises(RuntimeError, match="unproven completion") as retry:
            mm.reset_cast_buffers()
        assert retry.value.__cause__ is error and calls == [device]
        assert reservations.quarantined(device) is error
        assert mm.SCRATCH_HOLDS[id(stream)].error is error
        assert mm.STREAM_CAST_BUFFERS[stream] is regular and mm.STREAM_AIMDO_CAST_BUFFERS[stream] is native
        graph_memory.ensure_device_available(DEVICE)


@LAYERS
@STREAMS
def test_scratch_nobody_gives_back_stays_its_casts_until_the_invocation_is_cleaned_up(streams, layer):
    made = layer(1)
    weight, bias, state = cast(made)
    scratch = place(weight)
    # The forward fails with the cast in its hands and drops what it knew of it.
    del state
    gc.collect()
    assert scratch not in scratch_places(layer)
    in_another_thread(lambda: [used(layer(value)) for value in (2, 3)])
    assert intact(made, weight, bias)
    mm.cleanup_vbar_casts()
    assert not mm.SCRATCH_HOLDS
    places = scratch_places(layer)
    assert scratch in places and len(places) == streams


@LAYERS
@STREAMS
def test_scratch_given_back_waits_for_the_work_of_the_thread_that_used_it(streams, layer, monkeypatch):
    # Each thread works on a stream of its own, as jobs with their own streams do.
    own = {}
    monkeypatch.setattr(mm, "current_stream", lambda device: own.setdefault(threading.get_ident(), Stream(device)))
    waited = []

    def job():
        made = layer(1)
        weight, bias, state = cast(made)
        stream = state[0]
        before = len(stream.waited)
        ops.uncast_bias_weight(made, weight, bias, state)
        waited.append((stream.waited[before:], mm.current_stream(DEVICE)))

    in_another_thread(job)
    job()
    # What is written into the scratch next is queued behind what its user had queued.
    assert all(len(after) == 1 and after[0] is current for after, current in waited)
    assert waited[0][1] is not waited[1][1]
    assert not mm.SCRATCH_HOLDS


@LAYERS
@STREAMS
@PROVEN
def test_scratch_whose_wait_fails_is_used_again_only_when_its_work_is_shown_complete(streams, layer, failing_wait, proven):
    made = layer(1)
    weight, bias, state = cast(made)
    stream, scratch = state[0], place(weight)
    stream.fails = RuntimeError("wait failed")
    with pytest.raises(RuntimeError, match="wait failed"):
        ops.uncast_bias_weight(made, weight, bias, state)
    error, stream.fails = stream.fails, None
    if proven:
        assert not failing_wait and not mm.SCRATCH_HOLDS
        places = scratch_places(layer)
        assert scratch in places and len(places) == streams
        return
    hold = mm.SCRATCH_HOLDS[id(stream)]
    assert failing_wait == [(graph_memory.graph_state(), error)] and hold.error is error
    # Nothing frees it: not a second uncast, the invocation's cleanup or another claim.
    ops.uncast_bias_weight(made, weight, bias, state)
    mm.cleanup_vbar_casts()
    assert hold.current() and mm.claim_scratch(stream, DEVICE, object()) is None
    assert scratch not in scratch_places(layer)
    in_another_thread(lambda: [used(layer(value)) for value in (2, 3)])
    assert intact(made, weight, bias)

    # Nor does the reset of another invocation, which has nothing unproven of its own. It
    # ends without an error, leaves the hold and the buffers of its stream where they are,
    # and casts of its own afterwards are given other memory.
    def buffers():
        return [cache[stream] for cache in (mm.STREAM_CAST_BUFFERS, mm.STREAM_AIMDO_CAST_BUFFERS) if stream in cache]

    kept, theirs = buffers(), {}

    def another_invocation():
        with dinkster_inference.model_prefetch.graph_execution():
            state = graph_memory.graph_state()
            theirs.update(owner=state, unproven=state.resources.completion_error)
            mm.reset_cast_buffers()
            theirs.update(reset=True, places=scratch_places(layer))

    in_another_thread(another_invocation)
    assert theirs["owner"] is not hold.owner and theirs["unproven"] is None and theirs["reset"]
    assert mm.SCRATCH_HOLDS.get(id(stream)) is hold and hold.error is error and hold.readers
    assert kept and len(buffers()) == len(kept) and all(now is before for now, before in zip(buffers(), kept))
    assert failing_wait == [(hold.owner, error)]
    assert scratch not in theirs["places"] and mm.claim_scratch(stream, DEVICE, object()) is None
    assert scratch not in scratch_places(layer) and intact(made, weight, bias)


@pytest.mark.parametrize("streams", [1], indirect=True)
@pytest.mark.parametrize("route", ["uncast", "release", "release-record"])
@PROVEN
def test_a_foreign_scratch_release_retains_the_owner_when_completion_is_unproven(streams, monkeypatch, route, proven):
    monkeypatch.setattr(mm, "SCRATCH_HOLDS", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(mm, "current_stream", lambda device: Stream(device))
    monkeypatch.setattr(reservations, "unfinished", lambda devices: {} if proven else {
        device: RuntimeError("device lost") for device in devices})
    owner_context, consumer_context = contextvars.copy_context(), contextvars.Context()
    owner_run = dinkster_inference.model_prefetch.graph_execution()
    consumer_run = dinkster_inference.model_prefetch.graph_execution()
    owner_context.run(owner_run.__enter__)
    consumer_context.run(consumer_run.__enter__)
    try:
        made = offloaded(1)
        weight, bias, state = owner_context.run(cast, made)
        owner = owner_context.run(graph_memory.graph_state)
        consumer = consumer_context.run(graph_memory.graph_state)
        hold = mm.scratch_hold(state[0], state[1])
        assert hold.owner is owner and consumer is not owner
        error = RuntimeError("reader wait failed")
        if route == "release-record":
            def failed_record():
                raise error
            monkeypatch.setattr(state[0], "record_event", failed_record, raising=False)
        else:
            state[0].fails = error
        with pytest.raises(RuntimeError, match="reader wait failed") as caught:
            if route == "uncast":
                consumer_context.run(ops.uncast_bias_weight, made, weight, bias, state)
            else:
                consumer_context.run(mm.release_scratch, hold, state[1])
        assert caught.value is error and consumer.resources.completion_error is None
        if proven:
            assert owner.resources.completion_error is None and not hold.current()
        else:
            assert owner.resources.completion_error is error and hold.error is error and hold.current()
            assert any(kept is owner for kept, *_ in graph_memory._QUARANTINED)
            assert intact(made, weight, bias)
    finally:
        for context, run in ((consumer_context, consumer_run), (owner_context, owner_run)):
            try:
                context.run(run.__exit__, None, None, None)
            except RuntimeError:
                pass


@STREAMS
@PROVEN
def test_a_group_whose_last_wait_fails_keeps_its_scratch_unless_its_work_is_shown_complete(streams, failing_wait, proven):
    group = [Missed(1), Missed(2)]
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False)
    hold = mm.PREFETCHED_CASTS[group[0]]["scratch"]
    stream, kept = hold.stream, [staged(module) for module in group]
    stream.fails = RuntimeError("wait failed")
    with pytest.raises(RuntimeError, match="wait failed"):
        dinkster_inference.model_prefetch.cleanup_prefetched_modules(None, group)
    error, stream.fails = stream.fails, None
    if proven:
        assert not failing_wait and not mm.SCRATCH_HOLDS
        return
    assert failing_wait == [(hold.owner, error)] and hold.owner is graph_memory.graph_state()
    assert hold.current() and hold.error is error
    assert mm.claim_scratch(stream, DEVICE, object()) is None
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5)])
    assert all(intact(module, *bytes_) for module, bytes_ in zip(group, kept))


@STREAMS
def test_scratch_given_back_before_anything_is_written_is_free_without_a_wait(streams):
    stream = mm.get_offload_stream(DEVICE)
    reader = object()
    hold = mm.claim_scratch(stream, DEVICE, reader)
    assert hold is not None and mm.claim_scratch(stream, DEVICE, object()) is None
    waited = len(stream.waited)
    mm.release_scratch(hold, reader)
    assert len(stream.waited) == waited and not mm.SCRATCH_HOLDS
    # What is left of an old hold frees nothing of the next one, nor does a stranger.
    again = mm.claim_scratch(stream, DEVICE, reader)
    mm.release_scratch(hold, reader)
    mm.release_scratch(again, object())
    assert again.current() and not hold.current()
    with pytest.raises(RuntimeError, match="not current"):
        hold.add(object())
    mm.release_scratch(again, reader)
    assert not mm.SCRATCH_HOLDS


@STREAMS
def test_a_caller_that_does_not_give_a_dynamic_cast_back_gets_memory_of_its_own(streams):
    mine = Missed(1)
    weight, bias = ops.cast_bias_weight(mine, dtype=torch.float32, device=DEVICE, bias_dtype=torch.float32, offloadable=False)
    assert not mm.SCRATCH_HOLDS
    in_another_thread(lambda: [used(Missed(value)) for value in (2, 3)])
    assert intact(mine, weight, bias)
    assert place(weight) not in scratch_places(Missed)


@STREAMS
def test_a_caller_that_keeps_a_prefetched_weight_gets_memory_of_its_own(streams):
    group = [Missed(1), Missed(2)]
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False)
    scratch = place(mm.PREFETCHED_CASTS[group[0]]["xfer_dest"])
    kept = [ops.cast_bias_weight(module, dtype=torch.float32, device=DEVICE, bias_dtype=torch.float32, offloadable=False)
            for module in group]
    assert all(place(tensor) != scratch for pair in kept for tensor in pair)
    # A caller that gives the cast back reads the staged bytes where they are.
    weight, bias, state = cast(group[0])
    assert place(weight) == scratch and intact(group[0], weight, bias)
    ops.uncast_bias_weight(group[0], weight, bias, state)
    dinkster_inference.model_prefetch.cleanup_prefetched_modules(None, group)
    assert not mm.SCRATCH_HOLDS
    # The scratch is written again, by this thread and another; what was kept is not.
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5)])
    assert scratch in scratch_places(Missed)
    assert all(intact(module, *pair) for module, pair in zip(group, kept))


@STREAMS
def test_a_prefetched_group_keeps_its_scratch_until_its_last_module_is_cleaned_up(streams, monkeypatch):
    group = [Missed(1), Missed(2)]
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False)
    hold = mm.PREFETCHED_CASTS[group[0]]["scratch"]
    assert mm.PREFETCHED_CASTS[group[1]]["scratch"] is hold and hold.current()
    stream, kept = hold.stream, [staged(module) for module in group]
    scratch = place(kept[0][0])
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5)])
    assert all(intact(module, *bytes_) for module, bytes_ in zip(group, kept))
    cleaner = Stream(DEVICE)
    with monkeypatch.context() as patch:
        patch.setattr(mm, "current_stream", lambda device: cleaner)
        mm.cleanup_cast_module(group[0])
    # One module is over. The other's bytes are still in the scratch, and nothing waited.
    assert hold.current() and cleaner not in stream.waited
    in_another_thread(lambda: [used(Missed(value)) for value in (6, 7)])
    assert intact(group[1], *kept[1])
    with monkeypatch.context() as patch:
        patch.setattr(mm, "current_stream", lambda device: cleaner)
        dinkster_inference.model_prefetch.cleanup_prefetched_modules(None, [group[1]])
    # The group gives its scratch back once, behind the work of the thread that used it.
    assert stream.waited.count(cleaner) == 1
    assert not mm.SCRATCH_HOLDS and scratch in scratch_places(Missed)


@STREAMS
def test_a_group_staged_on_a_given_stream_writes_under_the_hold_its_caller_claimed(streams):
    stream = mm.get_offload_stream(DEVICE)
    # The slot a caller that names its stream reuses is one a cast has sized before.
    mm.get_aimdo_cast_buffer(stream, DEVICE)
    group = [Missed(1), Missed(2)]
    for module in group:
        mm.PREFETCHED_CASTS[module] = {"signature": None, "resident": False, "allocation": module._v}
    hold = mm.claim_scratch(stream, DEVICE, group[0])
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False, offload_stream=stream, prefaulted=True, scratch_hold=hold)
    assert hold.submitted and all(mm.PREFETCHED_CASTS[module]["scratch"] is hold for module in group)
    kept = [staged(module) for module in group]
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5)])
    assert all(intact(module, *bytes_) for module, bytes_ in zip(group, kept))
    dinkster_inference.model_prefetch.cleanup_prefetched_modules(None, group)
    assert not mm.SCRATCH_HOLDS


@STREAMS
@PROVEN
def test_scratch_cleanup_proves_completion_before_retiring_invocation_records(streams, monkeypatch, proven):
    module = Missed(1)
    ops.cast_modules_with_vbar([module], None, DEVICE, None, False)
    state = graph_memory.graph_state()
    record = mm.PREFETCHED_CASTS[module]
    hold = record["scratch"]
    failed, healthy = torch.device("cuda:1"), torch.device("cuda:0")
    hold.device, hold.stream.device = failed, healthy
    record["signature"] = "acquired pin"
    state.block_pins[module] = [["block pin"]]
    patch, cleared, unpinned, waited = object(), [], [], []
    state.patches[patch] = {"prepared": record["xfer_dest"]}

    class Prepared:
        def clear_prepared(self):
            cleared.append(module)

    module.weight_lowvram_function = Prepared()
    original = hold.stream.fails = RuntimeError("reader wait failed")
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: contextlib.nullcontext())
    current = Stream(healthy)
    monkeypatch.setattr(mm, "current_stream", lambda device: current)
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(mm.dinkster_inference.memory_reservations, "_QUARANTINED", {})
    monkeypatch.setattr(mm.dinkster_aimdo.model_vbar, "vbar_unpin", unpinned.append)

    def unfinished(devices):
        waited.extend(devices)
        return {device: RuntimeError("device failed") for device in devices if device == failed and not proven}

    monkeypatch.setattr(mm.dinkster_inference.memory_reservations, "unfinished", unfinished)
    with pytest.raises(RuntimeError) as raised:
        dinkster_inference.model_prefetch.cleanup_prefetched_modules(module, [module])
    assert raised.value is original
    assert set(waited) == {failed, healthy}
    if proven:
        assert unpinned == [module._v, "block pin"] and cleared == [module]
        assert not state.prefetches and not state.block_pins and not hold.current()
        mm.cleanup_vbar_casts()
        dinkster_inference.model_prefetch.cleanup_prefetched_modules(module, [module])
        assert unpinned == [module._v, "block pin"] and not state.patches
        return

    assert state.prefetches[module] is record and state.block_pins[module] == [["block pin"]]
    assert patch in state.patches and not cleared and not unpinned
    assert hold.current() and hold.error is original
    assert state.resources.completion_error is original
    graph_memory.ensure_device_available(healthy)
    with pytest.raises(RuntimeError) as refused:
        graph_memory.ensure_device_available(failed)
    assert refused.value.__cause__ is original
    before = list(hold.stream.waited), list(waited)
    hold.stream.fails = None
    monkeypatch.setattr(mm.dinkster_inference.memory_reservations, "unfinished", lambda devices: {})
    for cleanup in (mm.cleanup_vbar_casts, lambda: dinkster_inference.model_prefetch.cleanup_prefetched_modules(module, [module])):
        with pytest.raises(RuntimeError):
            cleanup()
    mm.release_scratch(hold, module, ordered=True)
    assert before == (hold.stream.waited, waited)
    assert hold.current() and state.prefetches[module] is record and patch in state.patches
    assert not cleared and not unpinned


class Tick(int):
    """A mark of `Ticks`: its place in the order, and a thing of its own."""


class Ticks:
    """The device's time for the two-job device script's trace: the order of the marks,
    each at the time of this process it was made at, as the work is done at once. Asked
    without waiting, the device has got to the marks up to `got_to`."""

    compute, device, got_to = -1, DEVICE, float("inf")

    def __init__(self):
        self.began, self.made = time.perf_counter(), [None]

    def key(self, stream):
        return None if stream is None else id(stream)

    def mark(self, stream):
        self.made.append(time.perf_counter())
        return Tick(len(self.made) - 1)

    def settle(self):
        pass

    def at(self, mark):
        return float(mark)

    def done(self, mark):
        if mark == self.got_to:
            raise RuntimeError("the device did not say")
        return mark < self.got_to

    def when(self, milliseconds):
        return self.made[int(milliseconds)]


def device_script():
    path = Path(__file__).parents[1] / "memory_reservations_concurrent_cuda.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize("streams", [1], indirect=True)
@pytest.mark.parametrize("torn", [False, True], ids=["overwritten", "torn"])
def test_the_two_job_device_scripts_trace_tells_whose_weight_a_layer_computed_with(streams, monkeypatch, torn):
    script = device_script()
    trace = script.Trace(Ticks())
    trace.install(monkeypatch.setattr)

    def model(*values):
        layers = [Missed(value) for value in values]
        for layer in layers:
            layer.bias = None
        return SimpleNamespace(model=layers)

    first, second, given = model(1, 2), model(5, 6), torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    threads = {}

    def forward(patcher, name=None, before_the_second_layer_computes=None):
        threads[name] = threading.get_ident()
        trace.forward(patcher)
        entered = given
        for index, layer in enumerate(patcher.model):
            trace.begins(index)
            weight, bias, state = cast(layer)
            if index and before_the_second_layer_computes is not None:
                before_the_second_layer_computes(weight)
            entered = torch.nn.functional.linear(entered, weight, bias)
            ops.uncast_bias_weight(layer, weight, bias, state)
            trace.ended(index, entered)
            del weight
        return entered

    # Another thread holds the one stream's scratch, so every layer of both jobs takes
    # memory of its own. Each model alone, then the first job's forward; before its second
    # layer computes, the allocator gives that layer's memory to the first layer of the
    # second job, which copies its weight there and is done.
    holder = Missed(9)
    held = cast(holder)
    alone = forward(first), forward(second)
    since, empty = time.perf_counter(), torch.empty

    def the_other_job_gets_this_memory(weight):
        block = [torch.empty(0, dtype=torch.uint8).set_(weight.untyped_storage())]
        with monkeypatch.context() as patch:
            patch.setattr(torch, "empty", lambda *given, **named: block.pop() if block and named.get("dtype") == torch.uint8 else empty(*given, **named))
            in_another_thread(forward, second, "second")
        if torn:
            weight[2:] = first.model[1].weight[2:]

    outputs = []
    in_another_thread(lambda: outputs.append(forward(first, "first", the_other_job_gets_this_memory)))
    assert not torch.equal(outputs[0], alone[0])
    told = trace.told([(threads["first"], first), (threads["second"], second)], [("the first job's model", first), ("the second job's model", second)],
                      given, since, time.perf_counter(), [], [[0], []])
    ops.uncast_bias_weight(holder, *held)

    assert told["errors"] == [] and json.loads(json.dumps(told)) == told
    for job in told["jobs"]:
        assert job["forwards"] == 1 and job["layers_left"] == 2 and job["weights_copied_to"] == {"private memory": 2}
        assert job["scratch_claims"] == {"given": 0, "refused_held_by_another_thread": 2, "refused_held_by_this_thread": 0, "refused_held_by_nobody_seen": 0}
    again = told["memory_written_again"]
    assert again["between_jobs"]["not_in_order"] == 1 and again["within_a_job"]["not_in_order"] == 0
    assert [(each["first"]["by"], each["then"]["by"]) for each in again["not_in_order_first"]] == [("the first job, round 0, layer 1", "the second job, round 0, layer 0")]
    (wrong,) = told["wrong"]
    assert (wrong["job"], wrong["round"], wrong["layers_that_differ"]) == ("the first job", 0, [1])
    assert wrong["what_the_first_of_them_did"] == ["fault not placed", "turn", "claim refused", "private", "copy", "sync", "release"]
    (copied,), (meanwhile,) = wrong["its_weight_was_copied"], wrong["written_there_before_it_had_computed"]
    assert copied["to"] == meanwhile["to"] == "private memory" and copied["address"] == meanwhile["address"]
    assert meanwhile["by"] == "the second job, round 0, layer 0" and copied["copy_done_ms"] < meanwhile["copy_begun_ms"] < copied["layer_done_ms"]
    theirs = {"weight": "the second job's model, layer 0", "rows": 2 if torn else 4, "first_row": 0, "last_row": 1 if torn else 3}
    assert wrong["computed_with"] == {"rows": 4, "compared": "exactly", "rows_of_its_own_weight": 2 if torn else 0, "rows_of_another_weight": [theirs], "rows_of_no_weight": 0}

    # A layer of a model says what it gave, and a mark the device refuses is counted and
    # ends the writing after a few; the cast goes on as it would.
    layer = torch.nn.Linear(4, 4)
    broken = script.Trace(Ticks())
    broken.watch([layer])
    broken.forward(None)
    assert broken.local.forward["layers"] == {} and layer(given) is broken.local.forward["layers"][0]["output"]
    broken.clock.mark = lambda stream: (_ for _ in ()).throw(RuntimeError("no mark"))
    broken.install(monkeypatch.setattr)
    for value in range(10, 16):
        used(Missed(value))
    assert not broken.on and broken.errors == ["RuntimeError: no mark"] * 8
    used(Missed(16))
    assert not mm.SCRATCH_HOLDS


@pytest.mark.parametrize("streams", [2], indirect=True)
@pytest.mark.parametrize("lag", [None, "private", "all"])
def test_the_two_job_device_scripts_trace_counts_memory_written_again_by_who_wrote_it_before(streams, monkeypatch, lag, tmp_path):
    script = device_script()
    clock, held_back, meanwhile = Ticks(), [], []

    def work(self, repeats):
        held_back.append(repeats)
        if meanwhile:
            meanwhile.pop()()

    monkeypatch.setattr(script.Lag, "work", work)
    trace = script.Trace(clock, None if lag is None else script.Lag(clock, lag, milliseconds=2, size=4), open(tmp_path / "markers", "w", buffering=1))
    trace.install(monkeypatch.setattr)
    # Another thread holds the scratch of both streams, so a layer takes memory of its own,
    # and the allocator gives each the place this says in a block.
    block, places, empty = torch.zeros(16 * 1024, dtype=torch.uint8), {}, torch.empty

    def given_its_place(*given, **named):
        mine = places.get(threading.get_ident())
        if mine and named.get("dtype") == torch.uint8:
            at = mine.pop(0)
            return block[at:at + given[0][0]]
        return empty(*given, **named)

    monkeypatch.setattr(torch, "empty", given_its_place)
    holders = [Missed(8), Missed(9)]
    held = [cast(holder) for holder in holders]

    def model(*values):
        layers = [Missed(value) for value in values]
        for layer in layers:
            layer.bias = None
        return SimpleNamespace(model=layers)

    first, second, given = model(1, 2), model(5, 6), torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    def forward(patcher, at, before_the_second_layer_is_cast=None, before_the_second_layer_computes=None):
        places[threading.get_ident()] = list(at)
        trace.forward(patcher)
        entered = given
        for index, layer in enumerate(patcher.model):
            trace.begins(index)
            if index and before_the_second_layer_is_cast is not None:
                before_the_second_layer_is_cast()
            weight, bias, state = cast(layer)
            if index and before_the_second_layer_computes is not None:
                before_the_second_layer_computes()
            entered = torch.nn.functional.linear(entered, weight, bias)
            ops.uncast_bias_weight(layer, weight, bias, state)
            trace.ended(index, entered)
            del weight
        return entered

    # The streams take turns: a forward's two layers are cast in the first stream and then
    # the second, until one cast outside a forward has taken a turn.
    A, B, C = 0, 1024, 2048
    forward(first, [8192, 9216])
    forward(second, [10240, 9216])
    a, b = (concurrent.futures.ThreadPoolExecutor(1) for _ in range(2))
    since = time.perf_counter()
    # The first job's first round has no round of the other job beside it.
    a.submit(forward, first, [A, B]).result()
    # Its next round: the second job's first round is run before the second layer has
    # computed, is given that layer's memory, and then half of each of two older places.
    # Where the layer is held back, that round is run while it is, before its read begins.
    def the_other_job():
        b.submit(forward, second, [C, 512]).result()

    if lag is None:
        a.submit(forward, first, [A, C], None, the_other_job).result()
    else:
        a.submit(forward, first, [A, C], lambda: meanwhile.append(the_other_job)).result()
    used(Missed(7))
    # Its last, with the second stream's scratch free again: the second job's second round
    # is run between its two layers, and each job casts one layer into that scratch.
    ops.uncast_bias_weight(holders.pop(), *held.pop())
    a.submit(forward, first, [C], lambda: b.submit(forward, second, [C]).result()).result()
    threads = [worker.submit(threading.get_ident).result() for worker in (a, b)]

    # The markers have all of it before anything is read, a line for each thing as it was
    # made. A process that stalls says how far the device got, mark by mark, whatever
    # asking gives, and says it again below what it said before.
    def lines(name):
        return [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]

    written = lines("markers")
    marks = {line[1]: line for line in written if line[0] == "m"}
    assert sorted(marks) == list(range(len(marks))) == sorted(trace.marks) and all(trace.numbers[id(mark)] == number for number, mark in trace.marks.items())
    clock.got_to = trace.marks[7]
    for times in (1, 2):
        trace.stalled(tmp_path / "stall")
        said = lines("stall")
        assert len(said) == times * (len(marks) + 2) and lines("markers") == written
        assert said[-len(marks) - 2][0] == "stall" and said[-len(marks) - 2][2:] == [len(marks), len(trace.records)] and said[-1][0] == "end"
        assert said[-len(marks) - 1:-1] == [["q", number, "RuntimeError: the device did not say" if number == 7 else number < 7] for number in range(len(marks))]
    clock.got_to = float("inf")

    told = trace.told(list(zip(threads, (first, second))), [("the first job's model", first), ("the second job's model", second)],
                      given, since, time.perf_counter(), [], [[1], []])
    assert lines("markers") == written
    for worker in (a, b):
        worker.shutdown()
    for holder, each in zip(holders, held):
        ops.uncast_bias_weight(holder, *each)

    assert told["errors"] == [] and json.loads(json.dumps(told)) == told and told["streams"] == ["compute", "offload 0", "offload 1"]
    assert [(job["forwards"], job["weights_copied_to"]) for job in told["jobs"]] == [
        (3, {"a stream's scratch": 1, "private memory": 5}), (2, {"a stream's scratch": 1, "private memory": 3})]
    again = told["memory_written_again"]
    assert again["between_jobs"] == {"in_order": 7, "not_in_order": 1, "not_timed": 0} and again["within_a_job"] == {"in_order": 4, "not_in_order": 0, "not_timed": 0}
    assert again["rounds_in_flight_beside_the_other_job"] == [2, 2]
    private = "private memory then private memory"

    def lines(table):
        # Only the copy that was made while the earlier layer was held back was asked for, and began, before that layer's read could.
        early = {name for name, found in table.items() if found["not_in_order"]} if lag is not None else set()
        assert all((found["asked_before_the_earlier_layer_read"], found["begun_before_the_earlier_layer_read"]) == ((1, 1) if name in early else (0, 0))
                   for name, found in table.items())
        return {name: (found["in_order"], found["not_in_order"], found["not_timed"], found["asked_before_the_earlier_layer_was_done"]) for name, found in table.items()}

    before = {
        f"first then second | rounds in flight together | {private} | offload 1 then offload 0": (0, 1, 0, 1),
        f"first then second | rounds in flight together | {private} | offload 0 then offload 1": (1, 0, 0, 0),
        "first then second | rounds in flight together | a stream's scratch then a stream's scratch | offload 1 then offload 1": (1, 0, 0, 0),
        f"second then first | rounds in flight together | {private} | offload 0 then offload 0": (1, 0, 0, 0),
        f"second then second | another round | {private} | offload 0 then offload 0": (1, 0, 0, 0)}
    assert lines(again["the_copy_before"]) == before
    assert lines(again["every_earlier_copy"]) == {
        **before,
        f"first then second | one round after the other | {private} | offload 1 then offload 0": (1, 0, 0, 0),
        f"second then first | one round after the other | {private} | offload 0 then offload 0": (1, 0, 0, 0),
        f"first then first | another round | {private} | offload 1 then offload 0": (1, 0, 0, 0)}
    assert all((found["least_ms_between"] < 0) == bool(found["not_in_order"]) for found in again["every_earlier_copy"].values())
    assert again["outside_those_rounds"] == {"the_copy_before": {"in_order": 3, "not_in_order": 0, "not_timed": 0},
                                             "every_earlier_copy": {"in_order": 4, "not_in_order": 0, "not_timed": 0}}
    assert again["private_memory_of_one_job_written_next_by_the_other"] == {
        "rounds_in_flight_together": 3, "one_round_after_the_other": 0, "asked_before_the_earlier_layer_was_done": 1,
        "of_them_in_the_same_stream": 0, "of_them_in_another_stream": 1, "asked_before_the_earlier_layer_read": 0 if lag is None else 1, "not_in_order": 1}
    assert [(each["first"]["by"], each["then"]["by"]) for each in again["not_in_order_first"]] == [("the first job, round 1, layer 1", "the second job, round 0, layer 0")]

    evidence = told["evidence"]
    copies = [dict(zip(evidence["copies_are"].split(), copy.split())) for copy in evidence["copies"]]
    assert all(len(copy.split()) == len(evidence["copies_are"].split()) for copy in evidence["copies"])
    scratch = "a_stream's_scratch"
    assert [(copy["job"], copy["round"], copy["layer"], scratch if copy["to"] == scratch else int(copy["address"], 16) - block.data_ptr(), copy["stream"],
             copy["beside_the_other_job"]) for copy in copies] == [
        ("-", "-", "0", 8192, "offload_0", "0"), ("-", "-", "1", 9216, "offload_1", "0"), ("-", "-", "0", 10240, "offload_0", "0"), ("-", "-", "1", 9216, "offload_1", "0"),
        ("first", "0", "0", A, "offload_0", "0"), ("first", "0", "1", B, "offload_1", "0"),
        ("first", "1", "0", A, "offload_0", "1"), ("first", "1", "1", C, "offload_1", "1"),
        ("second", "0", "0", C, "offload_0", "1"), ("second", "0", "1", 512, "offload_1", "1"),
        ("first", "2", "0", scratch, "offload_1", "1"),
        ("second", "1", "0", C, "offload_0", "1"), ("second", "1", "1", scratch, "offload_1", "1"),
        ("first", "2", "1", C, "offload_0", "1")]
    assert all(copy["to"] in (scratch, "private_memory") and copy["bytes"] == "1024" and float(copy["called_s"]) <= float(copy["asked_s"])
               and float(copy["copy_begun_ms"]) < float(copy["copy_done_ms"]) < float(copy["read_begun_ms"]) < float(copy["layer_done_ms"]) for copy in copies)
    # Held back: the layers that took memory of their own, or all of them, each by the
    # work that was asked for, put between two marks ahead of the layer's read.
    slowed = [copy["lag_ms"] != "-" for copy in copies]
    assert slowed == [lag == "all" or (lag == "private" and copy["to"] == "private_memory") for copy in copies]
    if lag is None:
        assert told["lag"] is None and held_back == []
    else:
        assert held_back == [2, 4] + [8] * sum(slowed)
        assert told["lag"] == {"way": lag, "by": "products", "cycles": None, "asked_ms": 2, "one_ms": 0.25, "repeats": 8, "layers": [6, 4] if lag == "all" else [5, 3],
                               "ms": {"least": 1.0, "median": 1.0, "most": 11.0}, "copies_begun_while_another_layer_was_held_back": 2}
    assert [round.split()[:2] + round.split()[-1:] for round in evidence["rounds"]] == [
        ["first", "0", "0"], ["first", "1", "1"], ["first", "2", "1"], ["second", "0", "1"], ["second", "1", "1"]]
    claims = [dict(zip(evidence["claims_are"].split(), claim.split())) for claim in evidence["claims"]]
    assert [(claim["job"], claim["given_or_refused"], claim["held_by"]) for claim in claims if claim["round"] != "-"] == \
        [(copy["job"], *(("given", "-") if copy["to"] == scratch else ("refused", "another_thread"))) for copy in copies if copy["round"] != "-"]
    # The markers again, beside what was read: each thread's forwards by their number, and
    # each copy with the marks of its beginning and end, in the copy's stream and in order.
    me = threading.get_ident()
    assert [(line[1], line[2]) for line in written if line[0] == "f"] == [(me, 0), (me, 1), (threads[0], 0), (threads[0], 1), (threads[1], 0), (threads[0], 2), (threads[1], 1)]
    one, other = threads
    assert [line[1:4] for line in written if line[0] == "l"] == [
        [me, 0, 0], [me, 0, 1], [me, 1, 0], [me, 1, 1], [one, 0, 0], [one, 0, 1], [one, 1, 0], [other, 0, 0], [other, 0, 1], [one, 1, 1],
        [one, 2, 0], [other, 1, 0], [other, 1, 1], [one, 2, 1]]
    records = {line[1]: line for line in written if line[0] == "r"}
    assert sorted(records) == sorted(record["seq"] for record in trace.records) and len(records) == told["records"]
    for index, copy in enumerate(copies):
        _, _, kind, thread, _, number, layer, rest = records[int(copy["seq"])]
        assert (kind, layer, rest["at"][1:]) == ("copy", int(copy["layer"]), [int(copy["address"], 16), 1024])
        assert thread == {"first": threads[0], "second": threads[1], "-": me}[copy["job"]] and number == (index // 2 if copy["round"] == "-" else int(copy["round"]))
        begun, done = rest["begun"]["m"], rest["done"]["m"]
        assert begun < done and marks[begun][2] == marks[done][2] == rest["stream"] and marks[begun][3] == thread
        assert clock.at(trace.marks[begun]) == float(copy["copy_begun_ms"]) and clock.at(trace.marks[done]) == float(copy["copy_done_ms"])
    left = [line for line in written if line[0] == "l"]
    assert all(marks[line[4]["m"]][2] is None and marks[line[4]["m"]][3] == line[1] for line in left)
    assert [clock.at(trace.marks[line[4]["m"]]) for line in left] == [float(copy["layer_done_ms"]) for copy in sorted(copies, key=lambda copy: float(copy["left_s"]))]


@pytest.mark.parametrize("streams", [2], indirect=True)
def test_the_two_job_device_scripts_trace_reads_one_job_alone(streams, monkeypatch):
    script = device_script()
    clock = Ticks()
    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    trace.install(monkeypatch.setattr)
    layers = [Missed(1), Missed(2)]
    for layer in layers:
        layer.bias = None
    model, given = SimpleNamespace(model=layers), torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    def forward():
        trace.forward(model)
        entered = given
        for index, layer in enumerate(layers):
            trace.begins(index)
            weight, bias, state = cast(layer)
            entered = torch.nn.functional.linear(entered, weight, bias)
            ops.uncast_bias_weight(layer, weight, bias, state)
            trace.ended(index, entered)
            del weight
        return entered

    forward()
    since = time.perf_counter()
    in_another_thread(lambda: [forward() for _ in range(3)])
    job = next(forward["thread"] for forward in trace.forwards if forward["thread"] != threading.get_ident())
    told = trace.told([(job, model)], [("the first job's model", model)], given, since, time.perf_counter(), [], [[]])

    # One job's rounds are beside no other job's, so its pairs are all outside the tables:
    # each layer's copy into the scratch of its stream, after the copies there before it.
    assert told["errors"] == [] and json.loads(json.dumps(told)) == told and told["wrong"] == []
    assert told["jobs"] == [{"forwards": 3, "layers_left": 6, "weights_copied_to": {"a stream's scratch": 6}, "bytes_of_private_memory": 0,
                             "copies_in_each_stream": {"offload 0": 3, "offload 1": 3},
                             "scratch_claims": {"given": 6, "refused_held_by_another_thread": 0, "refused_held_by_this_thread": 0, "refused_held_by_nobody_seen": 0}}]
    again = told["memory_written_again"]
    # (Of the twelve, six are with the two copies of the forward before the job's, which another thread made.)
    assert again["between_jobs"] == {"in_order": 6, "not_in_order": 0, "not_timed": 0} and again["within_a_job"] == {"in_order": 6, "not_in_order": 0, "not_timed": 0}
    assert again["rounds_in_flight_beside_the_other_job"] == [0] and again["the_copy_before"] == again["every_earlier_copy"] == {}
    assert again["outside_those_rounds"] == {"the_copy_before": {"in_order": 6, "not_in_order": 0, "not_timed": 0}, "every_earlier_copy": {"in_order": 12, "not_in_order": 0, "not_timed": 0}}
    assert told["lag"]["layers"] == [6, 0] and len(told["evidence"]["rounds"]) == 3


@pytest.mark.parametrize("streams", [2], indirect=True)
@pytest.mark.parametrize("held", [False, True], ids=["a stream's scratch", "memory of the layer's own"])
def test_the_device_scripts_torch_only_way_makes_the_streams_wait_as_the_library_does(streams, monkeypatch, held):
    script = device_script()
    waits = []

    class Told(Stream):
        """A stream that says who is made to wait for whom."""

        def wait_stream(self, other):
            super().wait_stream(other)
            waits.append((self, other))

    def told():
        """The waits since the last asking, with each stream by when it was first seen."""
        seen, said = [], []
        for pair in waits:
            seen.extend(stream for stream in pair if stream is not compute and not any(stream is each for each in seen))
            said.append(tuple("compute" if stream is compute else f"offload {next(index for index, each in enumerate(seen) if each is stream)}" for stream in pair))
        waits.clear()
        return said

    compute = Told(DEVICE)
    monkeypatch.setattr(mm, "new_stream", Told)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute)
    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    layers, given = [Missed(1), Missed(2), Missed(3)], torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    for layer in layers:
        layer.bias = None

    # The library: another layer first, so that its streams are there and the largest
    # weight it has cast, which it takes a second turn for, is none of these; then a forward.
    def forward():
        entered = given
        for layer in layers:
            weight, bias, state = cast(layer)
            entered = torch.nn.functional.linear(entered, weight, bias)
            ops.uncast_bias_weight(layer, weight, bias, state)
        return entered

    first = Missed(7)
    ops.uncast_bias_weight(first, *cast(first))
    holders = [cast(Missed(8)), cast(Missed(9))] if held else []
    waits.clear()
    theirs, library = forward(), told()
    assert holders or len(mm.SCRATCH_HOLDS) == 0

    # PyTorch alone: the same layers, with streams of its own.
    trace = script.Trace(Ticks(), script.Lag(Ticks(), "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Told(DEVICE), Told(DEVICE)], lambda: compute, lambda: None, width=4, layers=3, dtype=torch.float32)
    bench.input = given
    if held:
        bench.held = {id(stream): object() for stream in bench.streams}
    mine = bench.forward([(layer.weight, torch.empty_like(layer.weight)) for layer in layers])

    assert len(library) == 9 and told() == library
    assert torch.equal(mine, theirs)
    assert [record["kind"] for record in trace.records].count("private") == (3 if held else 0)


@pytest.mark.parametrize("each_ms", [1e-9, 3e-6, 4e-4], ids=["a billion cycles a millisecond", "a third of a million", "2500"])
def test_the_device_scripts_lag_by_sleep_takes_what_it_was_asked_to(monkeypatch, each_ms):
    script = device_script()

    class Counted:
        """A device whose time goes on only while it sleeps: a little for each sleep, and so much for each cycle."""

        device, now = DEVICE, 0.0

        def mark(self, stream):
            return self.now

        def settle(self):
            pass

        def at(self, mark):
            return mark

    clock = Counted()
    monkeypatch.setattr(torch.cuda, "_sleep", lambda cycles: setattr(clock, "now", clock.now + 0.02 + cycles * each_ms))
    lag = script.Lag(clock, "all", "sleep", 9.0)
    before = clock.now
    lag.work(lag.repeats)
    assert lag.repeats == 1 and abs(clock.now - before - 9.0) < 0.1 and abs(lag.unit - 9.0) < 0.1

    # A sleep that takes no longer for more cycles cannot be made to take what is asked.
    monkeypatch.setattr(torch.cuda, "_sleep", lambda cycles: setattr(clock, "now", clock.now + 0.5))
    with pytest.raises(AssertionError, match="was to take 9.0 ms took 0.500 ms"):
        script.Lag(clock, "all", "sleep", 9.0)


def test_the_device_scripts_torch_only_way_tells_whose_weight_a_wrong_layer_computed_with(monkeypatch):
    script = device_script()

    class Ordered(Ticks):
        """Ticks for threads that mark at once: no two marks are one."""

        lock = threading.Lock()

        def mark(self, stream):
            with self.lock:
                return super().mark(stream)

    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    clock, compute = Ordered(), Stream(DEVICE)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32)
    first, second = bench.model(1), bench.model(2)

    # The third time the first model's third layer computes, which is its second round
    # beside the other thread, all but three rows of its weight are another weight's.
    linear, times = torch.nn.functional.linear, []

    def torn(entered, weight):
        if torch.equal(weight, first[2][0]):
            times.append(None)
            if len(times) == 3:
                weight = torch.cat([weight[:3], second[1][0][3:]])
        return linear(entered, weight)

    monkeypatch.setattr(torch.nn.functional, "linear", torn)
    report = {}
    with pytest.raises(AssertionError, match=r"forwards \[1\] of the first thread's model differ from the model alone"):
        script.apart(bench, 3, report)

    assert json.loads(json.dumps(report)) == report and report["trace"]["errors"] == []
    (wrong,), none = report["overlap"]["forwards_that_differ_from_the_model_alone"]
    assert none == [] and wrong["round"] == 1 and wrong["values"] == wrong["of"] == 8 and wrong["largest"] > 0
    (told,) = report["trace"]["layers"]
    first_wrong = told.pop("the_first_of_them")
    assert told == {"thread": "first", "round": 1, "layers_that_differ": [2, 3]}
    assert (first_wrong["values"], first_wrong["of"], first_wrong["first"], first_wrong["last"]) == (5, 8, 3, 7) and first_wrong["largest"] > 0
    assert first_wrong["to"] in ("a_stream's_scratch", "private_memory") and first_wrong["stream"] in ("offload_0", "offload_1")
    assert first_wrong["values_as_by_the_weight"] == {"its own": 3, "the second thread's model, layer 1": 5}
    assert first_wrong["runs"] == 2 and first_wrong["the_first_runs"] == [[0, 2, "its own"], [3, 7, "the second thread's model, layer 1"]]
    # Every layer of both threads has its line, and nothing was read or written out of order.
    assert report["trace"]["not_whole"] == 0 and len(report["trace"]["copies"]) == 2 * 3 * 4
    assert all(len(line.split()) == len(report["trace"]["copies_are"].split()) for line in report["trace"]["copies"])
    assert report["trace"]["order"] == {"layers_that_read_before_their_copy_was_done": 0, "copies_begun_before_the_layer_before_them_there_was_done": 0, "the_first_of_them": []}


@pytest.mark.parametrize("early", ["offload", "compute"])
def test_the_device_scripts_torch_only_way_tells_a_device_that_did_not_keep_the_order(monkeypatch, early):
    script = device_script()

    class Skewed(Ticks):
        """A device that got to the marks of its offload streams, or of the stream that
        computes, a thousand marks sooner than they were made: as when a wait was not kept."""

        lock = threading.Lock()

        def __init__(self):
            super().__init__()
            self.sooner = set()

        def mark(self, stream):
            with self.lock:
                made = super().mark(stream)
                if (stream is None) == (early == "compute"):
                    self.sooner.add(int(made))
                return made

        def at(self, mark):
            return float(mark) - (1000 if int(mark) in self.sooner else 0)

    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    clock, compute = Skewed(), Stream(DEVICE)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32)
    order = script.apart(bench, 3, {})["trace"]["order"]

    if early == "offload":
        # A copy into a stream's scratch began before the layer that had the scratch before was done.
        assert order["copies_begun_before_the_layer_before_them_there_was_done"] > 0 and order["layers_that_read_before_their_copy_was_done"] == 0
        assert {"by", "copy_begun_ms", "before", "its_layer_done_ms"} == set(order["the_first_of_them"][0])
    else:
        # Every layer read before its own copy was done.
        assert order["layers_that_read_before_their_copy_was_done"] == 2 * 3 * 4
        assert order["the_first_of_them"][0].keys() >= {"by", "copy_done_ms", "read_from_ms"}


def test_the_device_scripts_torch_only_way_runs_one_thread_alone(monkeypatch):
    script = device_script()
    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    clock, compute = Ticks(), Stream(DEVICE)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32)
    report = script.apart(bench, 3, {}, 1)

    # One thread finds no scratch held, and every layer of its three rounds is there.
    assert report["overlap"]["forwards_each_thread_gave"] == [3] and report["overlap"]["forwards_that_differ_from_the_model_alone"] == [[]]
    assert report["overlap"]["layers_left"] == [12] and report["overlap"]["layers_that_took_memory_of_their_own"] == [0]
    assert report["trace"]["errors"] == [] and report["trace"]["lag"]["layers"] == [12] and len(report["trace"]["copies"]) == 12
    assert report["trace"]["layers"] == [] and not any(report["trace"]["order"].values())


@pytest.mark.parametrize("streams", [2], indirect=True)
def test_the_two_job_device_scripts_one_job_finds_every_scratch_held_where_the_bench_holds_it(streams, monkeypatch):
    script = device_script()
    clock = Ticks()
    trace = script.Trace(clock)
    trace.install(monkeypatch.setattr)
    layers = [Missed(1), Missed(2)]
    for layer in layers:
        layer.bias = None
    model, given = SimpleNamespace(model=layers), torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    def forward():
        trace.forward(model)
        entered = given
        for index, layer in enumerate(layers):
            trace.begins(index)
            weight, bias, state = cast(layer)
            entered = torch.nn.functional.linear(entered, weight, bias)
            ops.uncast_bias_weight(layer, weight, bias, state)
            trace.ended(index, entered)
            del weight
        return entered

    alone = forward()
    holds = script.Device.hold_scratch(SimpleNamespace(device=DEVICE))
    assert len(holds) == 2 and len(mm.SCRATCH_HOLDS) == 2
    since, gave = time.perf_counter(), []
    in_another_thread(lambda: gave.extend(forward() for _ in range(3)))
    until = time.perf_counter()
    for hold, reader in holds:
        mm.release_scratch(hold, reader)
    assert mm.SCRATCH_HOLDS == {} and all(torch.equal(each, alone) for each in gave)
    job = next(forward["thread"] for forward in trace.forwards if forward["thread"] != threading.get_ident())
    told = trace.told([(job, model)], [("the first job's model", model)], given, since, until, [], [[]])

    # Every layer of the job took memory of its own, on the streams in turn, refused by this thread's holds.
    assert told["errors"] == [] and json.loads(json.dumps(told)) == told
    assert told["jobs"][0]["weights_copied_to"] == {"private memory": 6} and told["jobs"][0]["copies_in_each_stream"] == {"offload 0": 3, "offload 1": 3}
    assert told["jobs"][0]["scratch_claims"] == {"given": 0, "refused_held_by_another_thread": 6, "refused_held_by_this_thread": 0, "refused_held_by_nobody_seen": 0}
    assert told["given_again"]["copies_to_memory_of_a_layers_own"] == 6 and told["given_again"]["begun_before_that_layer_had_computed"] == 0
    assert told["ahead"] == {"layers_with_a_layer_before_them": 3, "copies_begun_before_that_layer_had_computed": 0, "copies_done_before_that_layer_had_computed": 0}
    assert sorted(told["rounds_ms"]) == ["first 0", "first 1", "first 2"]


@pytest.mark.parametrize("wait", [False, True], ids=["as the base", "as the candidate"])
def test_the_device_scripts_torch_only_way_makes_the_writer_wait_for_the_stream_that_allocated(monkeypatch, wait):
    script = device_script()
    waits = []

    class Told(Stream):
        def __init__(self, name):
            super().__init__(DEVICE)
            self.name = name

        def wait_stream(self, other):
            waits.append((self.name, other.name))

    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    compute, empty = Told("compute"), torch.empty

    def allocated(*size, **how):
        waits.append("allocated")
        return empty(*size, **how)

    trace = script.Trace(Ticks(), script.Lag(Ticks(), "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Told("offload 0"), Told("offload 1")], lambda: compute, lambda: None, width=4, layers=2, dtype=torch.float32,
                             own=True, wait=wait)
    model = bench.model(1)
    monkeypatch.setattr(torch, "empty", allocated)
    bench.forward(model)
    monkeypatch.setattr(torch, "empty", empty)

    # Each layer: the stream before its own waits for the compute, the memory is allocated,
    # the compute waits for the copy, and the layer's stream waits for the compute. With
    # the wait, the layer's stream waits for the compute between the allocation and the copy.
    def layer(mine, other):
        return [(other, "compute"), "allocated", *([(mine, "compute")] if wait else []), ("compute", mine), (mine, "compute")]

    assert waits == layer("offload 1", "offload 0") + layer("offload 0", "offload 1")
    assert [record["kind"] for record in trace.records].count("private") == 2


class Pool:
    """An allocator that gives the memory it gave before as soon as nobody has it: the
    first of its blocks whose tensor is gone, and a new block where every one is had."""

    def __init__(self):
        self.empty, self.blocks, self.had = torch.empty, [], []

    def __call__(self, *size, dtype=None, device=None):
        index = next((index for index, had in enumerate(self.had) if had() is None), len(self.blocks))
        if index == len(self.blocks):
            self.blocks.append(self.empty(*size, dtype=dtype))
            self.had.append(None)
        given = self.blocks[index].view(*size)
        self.had[index] = weakref.ref(given)
        return given


@pytest.mark.parametrize("early", [False, True], ids=["a device in order", "copies ahead of the compute"])
@pytest.mark.parametrize("drop", [False, True], ids=["kept until the marks answer", "dropped at give-back"])
def test_the_device_scripts_torch_only_way_counts_memory_of_a_layers_own_given_again(monkeypatch, drop, early):
    script = device_script()

    class Skewed(Ticks):
        """A device that got to the marks of its offload streams a thousand marks sooner than they were made."""

        def __init__(self):
            super().__init__()
            self.sooner = set()

        def mark(self, stream):
            made = super().mark(stream)
            if stream is not None and early:
                self.sooner.add(int(made))
            return made

        def at(self, mark):
            return float(mark) - (1000 if int(mark) in self.sooner else 0)

    class Unanswered(Stream):
        """A stream whose marks the device never gets to while the threads run."""

        def record_event(self):
            return SimpleNamespace(query=lambda: False)

    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    clock, compute = Skewed(), Unanswered(DEVICE)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Unanswered(DEVICE), Unanswered(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32,
                             own=True, drop=drop)
    monkeypatch.setattr(torch, "empty", Pool())
    report = script.apart(bench, 3, {}, 1)
    monkeypatch.undo()

    # One thread, three rounds of four layers, each on memory of its own and on the streams in turn.
    assert report["overlap"]["forwards_that_differ_from_the_model_alone"] == [[]] and report["overlap"]["layers_that_took_memory_of_their_own"] == [12]
    # The forwards ahead of the overlap went through scratch and the ones they are compared
    # with had resident weights: no layer but those twelve took memory of its own.
    assert sum(record["kind"] == "private" for record in trace.records) == 12 and len(bench.held) == 2
    assert report["reference"] == {"way": "resident", "weights_read_back_as_the_host_has_them": [True, True],
                                   "forwards_through_scratch_ahead_of_the_overlap_that_differ_from_it": []}
    again, ahead = report["trace"]["given_again"], report["trace"]["ahead"]
    first = again.pop("the_first_begun_before")
    least = again.pop("least_ms_from_that_layers_compute_to_the_copy")
    # Dropped, every block is the one the layer before had, written in the other stream;
    # kept, no layer gets memory an earlier one had while the marks have not answered.
    given = 11 if drop else 0
    assert again == {"copies_to_memory_of_a_layers_own": 12, "to_memory_an_earlier_copy_went_to": given, "in_another_stream_than_that_copy": given,
                     "begun_before_that_layer_had_computed": given if early else 0, "begun_before_that_layer_was_to_read": given if early else 0}
    assert (least is None) == (not drop) and (not drop or (least < 0) == early) and len(first) == (min(given, 4) if early else 0)
    assert not first or first[0].keys() == {"by", "at", "stream", "copy_begun_ms", "after", "its_stream", "its_layer_computed_ms"}
    assert ahead == {"layers_with_a_layer_before_them": 9, "copies_begun_before_that_layer_had_computed": 9 if early else 0,
                     "copies_done_before_that_layer_had_computed": 9 if early else 0}
    back = report["trace"]["rows_read_back"]
    assert sorted(report["trace"]["rounds_ms"]) == ["first 0", "first 1", "first 2"] and (back["layers"], back["lines"], back["differ_from_the_weight"]) == (0, [], [])
    assert json.loads(json.dumps(report)) == report


@pytest.mark.parametrize("wrong_from", ["source", "written", "never written", "before", "after"])
def test_the_device_scripts_torch_only_way_reads_back_the_first_row_of_memory_of_a_layers_own(monkeypatch, wrong_from):
    script = device_script()
    pool, works, linear, copy_ = Pool(), [], torch.nn.functional.linear, torch.Tensor.copy_

    # After the two times the lag is measured and the eight layers of the two models
    # through scratch, the second layer of the first round. The first two values of its
    # weight are zero in the pinned host memory the copy is from (source), in its own
    # memory from the copy on (written), from when it is held back (before), or only once
    # it has computed (after). Or they are right, and the reading behind the copy is never made.
    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    clock, compute = Ticks(), Stream(DEVICE)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32,
                             own=True, drop=True, read_back=True)
    weight = bench.model(1)[1][0]

    def work(self, repeats):
        works.append(None)
        if len(works) == 8 + 2 and wrong_from == "before":
            pool.blocks[0][0, 1:3] = 0

    def copied(self, other, **how):
        mine = len(works) == 8 + 1
        if mine and wrong_from == "never written" and self.shape == (8,):
            return self
        copy_(self, other, **how)
        if mine and torch.equal(other, weight) and wrong_from == ("written" if how.get("non_blocking") else "source"):
            self[0, 1:3] = 0
        return self

    def computed(entered, weight):
        output = linear(entered, weight)
        if len(works) == 8 + 2 and wrong_from == "after" and weight.shape == (8, 8):
            weight[0, 1:3] = 0
        return output

    monkeypatch.setattr(script.Lag, "work", work)
    monkeypatch.setattr(torch, "empty", pool)
    monkeypatch.setattr(torch.Tensor, "copy_", copied)
    monkeypatch.setattr(torch.nn.functional, "linear", computed)
    report = {}
    if wrong_from in ("source", "written", "before"):
        with pytest.raises(AssertionError, match=r"forwards \[0\] of the first thread's model differ from the model alone"):
            script.apart(bench, 3, report, 1)
    else:
        script.apart(bench, 3, report, 1)
    monkeypatch.undo()

    assert len(pool.blocks) == 1 and json.loads(json.dumps(report)) == report and report["trace"]["errors"] == []
    back, whens = report["trace"]["rows_read_back"], ["source", "written", "before", "after"]
    never = wrong_from == "never written"
    wrong = {"by": ["first", 0, 1], "values": 8 if never else 2, "of": 8, "first": 0 if never else 1, "last": 7 if never else 2, "read_as_zero": 0 if never else 2,
             "read_as_not_a_number": 8 if never else 0, "copies_there_before": 1, "other_blocks_of_a_layers_own_taken_before": 0}
    readings = back["differ_from_the_weight"]
    # A reading on the device has the device's time for it: the one behind the copy
    # between the copy's beginning and its end, the two around the compute between the
    # layer's mark for its read and the mark behind its compute.
    copy = next(line.split() for line in report["trace"]["copies"] if line.split()[:3] == ["first", "0", "1"])
    sampled = [(each.pop("when"), each.pop("sampled_ms")) for each in readings]
    told = ["written"] if never else whens[whens.index(wrong_from):]
    assert [when for when, _ in sampled] == told
    for when, at in sampled:
        low, high = {"source": (None, None), "written": (copy[7], copy[8])}.get(when, (copy[-2], copy[-1]))
        assert (at is None) if low is None else float(low) < at < float(high)
    # The address of the first value that differs: the block's, and four bytes on where the second value is the first.
    assert all(each.pop("first_changed_address") == hex(int(copy[5], 16) + (0 if never else 4)) for each in readings)
    assert all(each.pop("stream") == copy[4] and each.pop("address") == copy[5] for each in readings) and readings == [wrong] * len(told)
    assert back["layers"] == 12 and back["readings"] == {when: {"made": 12, "differ": int(when in told)} for when in whens}
    # Every layer has its line: where its weight went, how many copies went there before
    # it, each reading, and the device's times in order.
    assert len(back["lines"]) == 12 and all(len(line.split()) == len(back["lines_are"].split()) for line in back["lines"])
    mine = next(line.split() for line in back["lines"] if line.split()[:3] == ["first", "0", "1"])
    said = "8:0-7:0" if never else "2:1-2:2"
    assert mine[3:6] == [copy[4], copy[5], "1"] and mine[6:10] == [said if when in told else "ok" for when in whens]
    assert [float(each) for each in mine[10:]] == sorted(float(each) for each in mine[10:]) and (mine[10], mine[12], mine[15]) == (copy[7], copy[8], copy[11])
    assert [line.split()[5] for line in back["lines"]] == [str(index) for index in range(12)]
    assert set(back["stream_ids"]) == {"computes", "offload_0", "offload_1"} and back["stream_ids"]["computes"] == [str(id(compute))]
    assert report["reference"] == {"way": "resident", "weights_read_back_as_the_host_has_them": [True, True],
                                   "forwards_through_scratch_ahead_of_the_overlap_that_differ_from_it": []}
    if wrong_from in ("after", "never written"):
        # The layer computed with the weight as it was: nothing differs.
        assert report["trace"]["layers"] == []
        return
    (told,) = report["trace"]["layers"]
    assert told["layers_that_differ"] == [1, 2, 3] and (told["the_first_of_them"]["values"], told["the_first_of_them"]["first"]) == (1, 0)
    assert told["the_first_of_them"]["values_as_by_the_weight"] == {"none": 1, "its own": 7}


@pytest.mark.parametrize("rows", [5, 0], ids=["five rows", "left out"])
def test_the_device_scripts_torch_only_way_reads_behind_the_copy_only_where_it_has_a_row_for_it(monkeypatch, rows):
    script = device_script()
    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    clock, compute, marks = Ticks(), Stream(DEVICE), []
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    monkeypatch.setattr(clock, "mark", lambda stream, mark=clock.mark: marks.append(stream) or mark(stream))
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32,
                             own=True, read_back=True, **({"readings": rows} if rows else {"written": False}))
    back = script.apart(bench, 3, {}, 1)["trace"]["rows_read_back"]

    # Five rows were made for twelve layers, or the reading was left out: a layer without
    # a row has no reading behind the copy, and says so. The other readings are all there.
    assert back["readings"] == {when: {"made": rows if when == "written" else 12, "differ": 0} for when in ("source", "written", "before", "after")}
    assert [line.split()[7] for line in back["lines"]] == ["ok"] * rows + ["none"] * (12 - rows) and [line.split()[11] for line in back["lines"]][rows:] == ["none"] * (12 - rows)
    assert back["differ_from_the_weight"] == [] and (bench.written.isnan().sum() == 0 if rows else bench.written is None)
    # Left out, an offload stream is handed two marks a layer and nothing for a reading:
    # the eight layers through scratch and the twelve of the thread.
    assert sum(stream is not None for stream in marks) == 2 * (8 + 12) + rows


@pytest.mark.parametrize("wrong", ["a forward through scratch", "a resident weight", "a thread's forward"])
def test_the_device_scripts_torch_only_way_compares_with_a_forward_of_resident_weights(monkeypatch, wrong):
    script = device_script()
    linear, calls = torch.nn.functional.linear, []

    # One thread: eight layers of the two models through scratch, twelve of the thread's
    # three rounds, then eight with resident weights. The first layer through scratch
    # gives something else; or the first resident weight changes once its layer has
    # computed; or the thread's first layer gives something else.
    def computed(entered, weight):
        calls.append(None)
        output = linear(entered, weight)
        if len(calls) == 8 + 12 + 1 and wrong == "a resident weight":
            weight[0, 0] += 1
        return output + (len(calls) == {"a forward through scratch": 1, "a thread's forward": 8 + 1}.get(wrong))

    monkeypatch.setattr(script.Lag, "work", lambda self, repeats: None)
    monkeypatch.setattr(torch.nn.functional, "linear", computed)
    clock, compute = Ticks(), Stream(DEVICE)
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: None, width=8, layers=4, dtype=torch.float32)
    report = {}
    with pytest.raises(AssertionError, match={
            "a forward through scratch": "a forward through scratch ahead of the overlap differs from the forward with resident weights",
            "a resident weight": "a resident weight did not read back as the host has it, so there is no reference",
            "a thread's forward": r"forwards \[0\] of the first thread's model differ from the model alone"}[wrong]):
        script.apart(bench, 3, report, 1)

    assert len(calls) >= 8 + 12 + 8 and json.loads(json.dumps(report)) == report and report["trace"]["errors"] == []
    reference = report["reference"]
    ahead = reference.pop("forwards_through_scratch_ahead_of_the_overlap_that_differ_from_it")
    assert reference == {"way": "resident", "weights_read_back_as_the_host_has_them": [wrong != "a resident weight", True]}
    assert [each["model"] for each in ahead] == ([0] if wrong == "a forward through scratch" else [])
    # A forward through scratch that went wrong does not make the thread's forwards wrong, nor hide one that is.
    assert [each["round"] for each in report["overlap"]["forwards_that_differ_from_the_model_alone"][0]] == ([0] if wrong == "a thread's forward" else [])
    assert [(each["thread"], each["round"], each["layers_that_differ"]) for each in report["trace"]["layers"]] == ([("first", 0, [0, 1, 2, 3])] if wrong == "a thread's forward" else [])


def streams_of_threads():
    """Stand-ins for the streams of a device: the one a thread is in where it has entered
    none, a way to enter another for as long as a block lasts, and the one the calling
    thread is in."""
    local, default = threading.local(), Stream(DEVICE)

    @contextlib.contextmanager
    def within(stream):
        before, local.stream = getattr(local, "stream", default), stream
        try:
            yield
        finally:
            local.stream = before

    return default, within, lambda: getattr(local, "stream", default)


class Ordered(Ticks):
    """Ticks for threads that mark at once: no two marks are one."""

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def mark(self, stream):
        with self.lock:
            return super().mark(stream)


@pytest.mark.parametrize("by", ["products", "sleep"])
@pytest.mark.parametrize("way", ["shared", "own", "default"])
def test_the_device_scripts_delays_alone_puts_two_threads_in_the_streams_asked_for(monkeypatch, way, by):
    script = device_script()
    clock, made, slept, entered = Ordered(), [], [], []
    lag = script.Lag(clock, "all", milliseconds=2, size=4)
    if by == "sleep":
        lag.by, lag.cycles, lag.repeats = "sleep", 1000, 1
        monkeypatch.setattr(torch.cuda, "_sleep", lambda cycles: slept.append(current()))
    default, within, current = streams_of_threads()
    clock.compute = clock.key(default)
    empty = torch.empty_like

    def new():
        made.append(Stream(DEVICE))
        return made[-1]

    def like(*given, **named):
        entered.append(threading.current_thread() is threading.main_thread())
        return empty(*given, **named)

    monkeypatch.setattr(torch, "empty_like", like)
    report = script.delays_alone(DEVICE, script.Trace(clock, lag), way, 3, {}, layers=4, new=new, within=within, current=current, settle=lambda: None)

    assert json.loads(json.dumps(report)) == report and report["trace"]["errors"] == []
    ids, usual = [str(id(stream)) for stream in made], str(id(default))
    assert len(made) == {"shared": 1, "own": 2, "default": 0}[way]
    assert report["streams"] == {"default": usual, "made": ids, "ran_in": {"shared": [ids, ids], "own": [ids[:1], ids[1:]], "default": [[usual], [usual]]}[way]}
    assert report["overlap"]["delays_each_thread_handed_over"] == [12, 12] and report["overlap"]["errors_the_threads_ended_by"] == []
    assert report["delays"]["by"] == by and all(0 < each["least"] <= each["median"] <= each["most"] for each in report["delays"]["ms"])
    if by == "sleep":
        # A sleep each delay, in the stream of its thread, and nothing to look at.
        assert report["products"] is None and len(slept) == 24 and {str(id(stream)) for stream in slept} == set(ids or [usual]) and entered == []
        return
    # Every product went to an output made before the threads started, and is the size of the matrices everywhere.
    assert entered == [True] * (2 * lag.repeats) and lag.repeats > 1
    assert report["products"] == {"want": 4.0, "checked": [12 * lag.repeats] * 2, "with_another_value": [0, 0], "the_first_of_them": [[], []],
                                  "outputs_right_at_the_end": [True, True]}


@pytest.mark.parametrize("wrong", ["a value", "never looked at", "another stream", "a delay short"])
def test_the_device_scripts_delays_alone_tells_what_was_not_as_asked(monkeypatch, wrong):
    script = device_script()
    clock, lock, products = Ordered(), threading.Lock(), []
    lag = script.Lag(clock, "all", milliseconds=2, size=4)
    default, within, current = streams_of_threads()
    clock.compute = clock.key(default)
    mm, amax, first, seen = torch.mm, torch.amax, [], []

    # The sixth product of the third delay of the thread that is first to make one is
    # not a product of ones in one value; or its greatest value is never taken.
    def product(one, other, out):
        with lock:
            first.append(threading.get_ident())
            products.append(threading.get_ident() == first[0])
            mine = sum(products)
        mm(one, other, out=out)
        if wrong == "a value" and threading.get_ident() == first[0] and mine == 2 * lag.repeats + 6:
            out[1, 2] = 3.5

    def greatest(given, dims, out):
        with lock:
            mine = threading.get_ident() == first[0]
            seen.append(mine)
            skip = wrong == "never looked at" and mine and sum(seen) == 2 * lag.repeats + 6
        return out if skip else amax(given, dims, out=out)

    monkeypatch.setattr(torch, "mm", product)
    monkeypatch.setattr(torch, "amax", greatest)
    # Or the second thread is in the stream the first is in, where each was to have its own; or a thread leaves a delay out.
    made = []

    def new():
        made.append(Stream(DEVICE))
        return made[0] if wrong == "another stream" else made[-1]

    if wrong == "a delay short":
        begins, begun = script.Trace.begins, []

        def once(self, layer):
            begun.append(None)
            if len(begun) == 5:
                raise RuntimeError("CUDA error: unspecified launch failure")
            begins(self, layer)

        monkeypatch.setattr(script.Trace, "begins", once)
    report = {}
    with pytest.raises((AssertionError, RuntimeError), match={
            "a value": r"1 products of the (first|second) thread have another value than 4\.0",
            "never looked at": r"1 products of the (first|second) thread have another value than 4\.0",
            "another stream": "the threads were in the streams .*, and own was asked for of",
            "a delay short": "CUDA error: unspecified launch failure"}[wrong]):
        script.delays_alone(DEVICE, script.Trace(clock, lag), "own", 3, report, layers=4, new=new, within=within, current=current, settle=lambda: None)

    assert json.loads(json.dumps(report)) == report
    told = report["products"]
    if wrong in ("a value", "never looked at"):
        assert sorted(told["with_another_value"]) == [0, 1] and sorted(told["checked"]) == [12 * lag.repeats - (wrong != "a value"), 12 * lag.repeats]
        (found,) = [each for mine in told["the_first_of_them"] for each in mine]
        assert lag.repeats == 8 and found == {"round": 0, "layer": 2, "product": 5, "least": 3.5 if wrong == "a value" else 4.0, "greatest": 4.0 if wrong == "a value" else None}
        assert sorted(told["outputs_right_at_the_end"]) == [True, True]
    elif wrong == "another stream":
        assert report["streams"]["ran_in"] == [[str(id(made[0]))]] * 2 and told["with_another_value"] == [0, 0]
    else:
        assert min(report["overlap"]["delays_each_thread_handed_over"]) < 12 == max(report["overlap"]["delays_each_thread_handed_over"])
        assert report["overlap"]["errors_the_threads_ended_by"] == ["RuntimeError: CUDA error: unspecified launch failure"]


@pytest.mark.parametrize("ahead", [None, "product", "handle"], ids=["unchanged", "a product each before the barrier", "a handle each before the barrier"])
def test_the_device_scripts_torch_only_way_has_each_thread_make_its_first_product_or_ask_for_its_handle_before_the_barrier(monkeypatch, ahead):
    script = device_script()
    clock, compute, works, settled, asked, handed, lock = Ordered(), Stream(DEVICE), [], [], {}, {}, threading.Lock()
    trace = script.Trace(clock, script.Lag(clock, "all", milliseconds=2, size=4))
    work, wait = script.Lag.work, threading.Barrier.wait

    # Every piece of the delay, with the thread that asked for it (the thread itself: a
    # thread that has ended gives its number to the next), how many products, and how many
    # forwards had begun by then: two through scratch are begun before the threads are.
    def worked(self, repeats, into=None):
        with lock:
            works.append((threading.current_thread(), repeats, len(trace.forwards)))
            asked.setdefault(threading.current_thread(), float(clock.mark(None)))
        work(self, repeats, into)

    # A handle of the calling thread's own, with when it was asked for and how many forwards had begun by then.
    def handle():
        with lock:
            mine = threading.current_thread()
            handed.setdefault(mine, []).append((float(clock.mark(None)), len(trace.forwards)))
            return {"handle": hex(4096 + len(handed)), "device": 0, "stream": "0"}

    # A thread that comes to the barrier says what it had asked for and waited for by then.
    def came(self, timeout=None):
        with lock:
            mine = threading.current_thread()
            settled.append((mine, [made for made in works if made[0] is mine], len(handed.get(mine, [])), sum(each is mine for each in settles)))
        return wait(self, timeout)

    settles = []
    monkeypatch.setattr(script.Lag, "work", worked)
    monkeypatch.setattr(threading.Barrier, "wait", came)
    bench = script.TorchOnly(DEVICE, trace, [Stream(DEVICE), Stream(DEVICE)], lambda: compute, lambda: settles.append(threading.current_thread()), width=8, layers=4, dtype=torch.float32)
    assert trace.lag.repeats > 1
    report = script.apart(bench, 3, {}, 2, first_product=ahead == "product", first_handle=handle if ahead == "handle" else None)

    assert json.loads(json.dumps(report)) == report and report["trace"]["errors"] == []
    jobs = [thread for thread, _, _, _ in settled]
    assert len(set(jobs)) == 2 and threading.main_thread() not in jobs
    # At the barrier each thread has made one product, or asked for its handle once, and waited for the device once; or nothing. Never a layer's delay.
    assert [(made, handles, waited) for _, made, handles, waited in settled] == [
        {None: ([], 0, 0), "product": ([(thread, 1, 2)], 0, 1), "handle": ([], 1, 1)}[ahead] for thread in jobs]
    # The rounds are what they were: a delay of every product for each layer, behind the barrier, and no handle asked for in them.
    rounds = [made for made in works if made[0] in jobs and made[2] > 2]
    assert len(rounds) == 2 * 3 * 4 and {repeats for _, repeats, _ in rounds} == {trace.lag.repeats}
    assert sum(made[0] in jobs for made in works) == len(rounds) + (2 if ahead == "product" else 0)
    assert sorted(handed, key=jobs.index) == (jobs if ahead == "handle" else []) and all(calls == [(calls[0][0], 2)] for calls in handed.values())
    told, handles = report["first_products"], report["first_handles"]["asked_for_ahead"]
    assert [each["thread"] for each in told["made_ahead"]] == (["first", "second"] if ahead == "product" else [])
    assert [each["thread"] for each in handles] == (["first", "second"] if ahead == "handle" else [])
    assert all(each["begun_ms"] < each["done_ms"] < min(told["first_delay_of_the_rounds_begun_ms"]) for each in told["made_ahead"] + handles)
    # The two times it tells of each are around the product: one thread's is asked for between the first's, the other's between the second's.
    spans = [(each["begun_ms"], each["done_ms"]) for each in told["made_ahead"]]
    assert any(all(begun < asked[thread] < done for thread, (begun, done) in zip(order, spans)) for order in (jobs, jobs[::-1]))
    # And around the handle, with what the call gave and how long it took: each thread's own.
    assert any(all(each["begun_ms"] < handed[thread][0][0] < each["done_ms"] for thread, each in zip(order, handles)) for order in (jobs, jobs[::-1]))
    assert all(set(each) == {"thread", "begun_ms", "done_ms", "host_ms", "handle", "device", "stream"} and isinstance(each["host_ms"], float) and 0 <= each["host_ms"] < 1000
               and (each["device"], each["stream"]) == (0, "0") for each in handles)
    assert sorted(each["handle"] for each in handles) == ([hex(4097), hex(4098)] if ahead == "handle" else [])
    assert len(told["first_delay_of_the_rounds_begun_ms"]) == 2 and told["the_delays_output_is_the_product_at_the_end"] is True
    assert report["overlap"]["forwards_each_thread_gave"] == [3, 3] and report["overlap"]["forwards_that_differ_from_the_model_alone"] == [[], []]
