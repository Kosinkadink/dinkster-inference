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
import contextlib
import gc
import threading
from types import SimpleNamespace
import weakref

import pytest
import torch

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
                        ("LARGEST_CASTED_WEIGHT", (None, 0)),
                        ("new_stream", Stream)):
        monkeypatch.setattr(mm, name, value)
    monkeypatch.setattr(mm, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(mm.comfy_aimdo.vram_buffer, "VRAMBuffer", Scratch)
    monkeypatch.setattr(ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda range_, device: range_)
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_fault", lambda v: None)
    monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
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


@pytest.mark.parametrize("streams", [2], indirect=True)
@pytest.mark.parametrize("converted", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_block_queue_warms_two_slots_without_duplicating_embedding(streams, monkeypatch, converted, cancel):
    prefetch = dinkster_inference.model_prefetch

    class Buffer:
        def __init__(self, size, index):
            self.bytes = torch.empty(1 << 16, dtype=torch.uint8)
            self.mapped = 0

        def size(self):
            return self.mapped

        def get(self, size, offset):
            self.mapped = max(self.mapped, (offset + size + 4095) // 4096 * 4096)
            return self.bytes[offset:offset + size]

    class Vbar:
        base_addr = 0

        def get_watermark(self):
            return 0

    vbar = Vbar()
    dtype = torch.float16 if converted else torch.float32
    modules = [torch.nn.Linear(n, m, bias=False, dtype=dtype) for n, m in [(64, 128)] + [(8, 16)] * 6]
    for index, module in enumerate(modules):
        module.weight.data.fill_(index + 1)
        if converted:
            module.weight._model_dtype = torch.float32
        module._v = (vbar, index * (32 << 20), 65536)
        module._v_signature = None
        module._pin_state = {"fast_disk": False}
        module._combined_linear = None
    embedding, *blocks = modules
    compute = Stream(DEVICE)
    monkeypatch.setattr(mm.comfy_aimdo.vram_buffer, "VRAMBuffer", Buffer)
    monkeypatch.setattr(mm, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(mm, "current_stream", lambda device: compute)
    monkeypatch.setattr(mm, "device_supports_non_blocking", lambda device: True)
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda size: None)

    def consume(module):
        weight, bias = ops.resolve_cast_module_with_vbar(module, torch.float32, DEVICE, torch.float32, None, False)
        assert bias is None and torch.equal(weight, module.weight.float())

    for _ in range(3):
        ops.cast_modules_with_vbar([embedding], None, DEVICE, None, True)
        consume(embedding)
        mm.cleanup_cast_module(embedding)

        def core(index, module, graph):
            consume(module)
            if index + 1 < len(blocks):
                assert blocks[index + 1] in mm.PREFETCHED_CASTS, "next block was not staged"
            if cancel and index == 2:
                raise asyncio.CancelledError()

        try:
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    prefetch.run_prefetch_blocks(blocks, DEVICE, None, {"prefetch_dynamic_vbars": True}, core)
            else:
                prefetch.run_prefetch_blocks(blocks, DEVICE, None, {"prefetch_dynamic_vbars": True}, core)
        finally:
            prefetch.cleanup_prefetch_queues()
        capacities = sorted(buffer.size() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values())
        assert capacities == [4096, embedding.weight.numel() * embedding.weight.element_size()]
        assert not mm.PREFETCHED_CASTS and not mm.SCRATCH_HOLDS


@pytest.mark.parametrize("streams", [2], indirect=True)
@pytest.mark.parametrize("large_index", [0, 1])
@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("distinct", [False, True])
def test_cast_reuses_available_capacity_without_growing_a_second_slot(streams, monkeypatch, large_index, busy, distinct):
    mm.get_offload_stream(DEVICE)
    slots = mm.STREAMS[DEVICE]
    large, small = slots[large_index], slots[1 - large_index]
    buffers = {large: Scratch(0, 0), small: Scratch(0, 0)}
    foreign = Stream(torch.device("cpu", 1))
    foreign_buffer = Scratch(0, 1)
    foreign_buffer.bytes.fill_(31)
    buffers[small].bytes = torch.full((1024,), 17, dtype=torch.uint8)
    buffers[large].bytes.fill_(23)
    mm.STREAM_AIMDO_CAST_BUFFERS.update(buffers)
    mm.STREAM_AIMDO_CAST_BUFFERS[foreign] = foreign_buffer
    monkeypatch.setattr(mm, "current_stream", lambda device: None)
    warm = Missed(7)
    mm.stream_counters[DEVICE] = large_index - 1
    used(warm)
    warm_ref = weakref.ref(warm)
    layer = Missed(7) if distinct else warm
    del warm
    # Both possible first selections must converge on the already-large slot.
    retained = object()
    held = mm.claim_scratch(large, DEVICE, retained) if busy else None
    try:
        for selected in (large, small):
            mm.stream_counters[DEVICE] = slots.index(selected) - 1
            before = {slot: buffer.bytes.clone() for slot, buffer in buffers.items()}
            weight, bias, state = cast(layer)
            assert intact(layer, weight, bias)
            assert torch.all(foreign_buffer.bytes == 31)
            assert buffers[small].size() == 1024
            assert torch.equal(buffers[small].bytes, before[small])
            if busy:
                assert torch.equal(buffers[large].bytes, before[large])
                assert place(weight) != place(buffers[large].bytes)
            else:
                assert place(weight) == place(buffers[large].bytes)
            ops.uncast_bias_weight(layer, weight, bias, state)
            assert len(mm.SCRATCH_HOLDS) == int(busy)
    finally:
        mm.release_scratch(held, retained)
    if distinct:
        gc.collect()
        assert warm_ref() is None


@pytest.mark.parametrize("streams", [2], indirect=True)
def test_no_fitting_slot_grows_once_then_reuses_for_a_distinct_module(streams, monkeypatch):
    mm.get_offload_stream(DEVICE)
    slots = mm.STREAMS[DEVICE]
    growth = []

    class GrowingScratch(Scratch):
        def __init__(self, slot):
            self.bytes = torch.zeros(1024, dtype=torch.uint8)
            self.slot = slot

        def get(self, size, offset):
            if offset + size > self.size():
                growth.append(self.slot)
                self.bytes = torch.zeros(offset + size, dtype=torch.uint8)
            return super().get(size, offset)

    mm.STREAM_AIMDO_CAST_BUFFERS.update({slot: GrowingScratch(slot) for slot in slots})
    monkeypatch.setattr(mm, "current_stream", lambda device: None)
    for value in (5, 11):
        mm.stream_counters[DEVICE] = -1
        used(Missed(value))
        assert len(growth) == 1
    assert sorted(buffer.size() for buffer in mm.STREAM_AIMDO_CAST_BUFFERS.values()) == [1024, 2048]
    assert not mm.SCRATCH_HOLDS


@pytest.mark.parametrize("streams", [2], indirect=True)
@pytest.mark.parametrize("boundary", ["capacity_error", "alternate_capacity_error", "native_destination", "empty"])
def test_capacity_admission_without_submission_leaves_no_scratch_reader(streams, monkeypatch, boundary):
    mm.get_offload_stream(DEVICE)
    stream = mm.STREAMS[DEVICE][0]
    mm.stream_counters[DEVICE] = -1
    layer = Missed(9)
    monkeypatch.setattr(mm, "current_stream", lambda device: None)
    claimed = []
    claim = mm.claim_scratch

    def observe_claim(*args):
        hold = claim(*args)
        claimed.append(hold)
        return hold

    monkeypatch.setattr(mm, "claim_scratch", observe_claim)
    if boundary in ("capacity_error", "alternate_capacity_error"):
        def fail_size():
            assert claimed and claimed[-1].current() and not claimed[-1].submitted
            raise RuntimeError("capacity unavailable")

        if boundary == "alternate_capacity_error":
            mm.STREAM_AIMDO_CAST_BUFFERS[stream] = SimpleNamespace(size=lambda: 1024)
            stream = mm.STREAMS[DEVICE][1]
        mm.STREAM_AIMDO_CAST_BUFFERS[stream] = SimpleNamespace(size=fail_size)
        with pytest.raises(RuntimeError, match="capacity unavailable"):
            cast(layer)
        assert len(claimed) == (2 if boundary == "alternate_capacity_error" else 1)
        assert all(not hold.current() for hold in claimed)
    else:
        if boundary == "native_destination":
            monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_fault", lambda v: "signature")
            monkeypatch.setattr(ops.comfy_aimdo.model_vbar, "vbar_unpin", lambda v: None)
            monkeypatch.setattr(ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, device: torch.empty(2048, dtype=torch.uint8))
        else:
            layer.weight, layer.bias = torch.empty(0), None
        ops.cast_modules_with_vbar([layer], None, DEVICE, None, False)
        mm.cleanup_cast_module(layer)
        assert not claimed
    assert not mm.SCRATCH_HOLDS and layer not in mm.PREFETCHED_CASTS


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
    # The failed cast kept no scratch, and the released slot is reusable.
    assert not mm.SCRATCH_HOLDS
    places = scratch_places(layer)
    assert mine_at in places and len(places) == (1 if layer is Missed else streams)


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
    assert scratch in places and len(places) == (1 if layer is Missed else streams)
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
    monkeypatch.setattr(mm.comfy_aimdo.host_buffer, "HostBuffer", lambda *args: object())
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
    assert scratch in places and len(places) == (1 if layer is Missed else streams)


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
        assert scratch in places and len(places) == (1 if layer is Missed else streams)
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
    monkeypatch.setattr(mm.comfy_aimdo.model_vbar, "vbar_unpin", unpinned.append)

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
