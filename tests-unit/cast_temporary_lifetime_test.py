"""How long the device copy of a weight that is cast for one use stays the layer's.

A cast that has no place of its own for the weight writes it into scratch memory of an
offload stream: every cast of the ordinary patcher with async offload, and under dynamic
placement a weight whose fault finds no room in its VBAR. Until the caller gives the cast
back, the bytes are the layer's, whatever else is cast on the device meanwhile and from
whichever thread.

The cast code is the library's. The device is the CPU under another name, with stand-ins
for the streams and for comfy-aimdo's scratch, so a copy lands at once and what a cast
returns shows whose bytes it holds.
"""

import contextlib
import gc
import threading

import pytest
import torch

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import dinkster_inference.model_management as mm
import dinkster_inference.model_prefetch
import dinkster_inference.ops as ops
import dinkster_inference.pinned_memory

DEVICE = torch.device("cpu", 0)


class Stream:
    def __init__(self, device):
        self.waited = []

    def wait_stream(self, other):
        self.waited.append(other)

    def synchronize(self):
        pass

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


@pytest.fixture
def streams(monkeypatch, request):
    """A device with `request.param` offload streams, and nothing cast on it yet."""
    for name, value in (("NUM_STREAMS", request.param), ("STREAMS", {}), ("stream_counters", {}),
                        ("STREAM_CAST_BUFFERS", {}), ("STREAM_AIMDO_CAST_BUFFERS", {}),
                        ("LARGEST_CASTED_WEIGHT", (None, 0)), ("LARGEST_AIMDO_CASTED_WEIGHT", (None, 0)),
                        ("PENDING_VBAR_CASTS", {}), ("HELD_SCRATCH", type(mm.HELD_SCRATCH)()),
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


def cast(layer):
    return ops.cast_bias_weight(layer, dtype=torch.float32, device=DEVICE, bias_dtype=torch.float32, offloadable=True)


def used(layer):
    """Casts `layer`, checks that it was given its own weight, and gives the cast back."""
    weight, bias, state = cast(layer)
    assert torch.equal(weight, layer.weight) and torch.equal(bias, layer.bias)
    ops.uncast_bias_weight(layer, weight, bias, state)


def intact(layer, weight, bias):
    return torch.equal(weight, layer.weight) and torch.equal(bias, layer.bias)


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
        broken = layer(2)
        with monkeypatch.context() as patch:
            patch.setattr(mm, "cast_to", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("copy failed")))
            patch.setattr(mm, "cast_to_gathered", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("copy failed")))
            with pytest.raises(RuntimeError, match="copy failed"):
                cast(broken)
            if hasattr(broken, "_prefetch"):
                mm.cleanup_cast_module(broken)
        # The job goes on after its failure.
        used(layer(3))
        used(layer(4))

    in_another_thread(fails)
    assert intact(mine, weight, bias)
    mine_at = place(weight)
    ops.uncast_bias_weight(mine, weight, bias, state)
    # The failed cast kept no scratch: every stream's is in use again, the held one's too.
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
def test_scratch_of_a_cast_that_is_dropped_without_being_given_back_is_used_again(streams, layer):
    def fails():
        weight, bias, state = cast(layer(1))
        raise RuntimeError("the forward failed")

    with pytest.raises(RuntimeError, match="the forward failed"):
        fails()
    gc.collect()
    assert len(scratch_places(layer)) == streams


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


@STREAMS
def test_a_caller_that_does_not_give_a_dynamic_cast_back_gets_memory_of_its_own(streams):
    mine = Missed(1)
    weight, bias = ops.cast_bias_weight(mine, dtype=torch.float32, device=DEVICE, bias_dtype=torch.float32, offloadable=False)
    in_another_thread(lambda: [used(Missed(value)) for value in (2, 3)])
    assert intact(mine, weight, bias)
    assert place(weight) not in scratch_places(Missed)


@STREAMS
def test_a_prefetched_group_keeps_its_scratch_until_it_is_cleaned_up(streams, monkeypatch):
    group = [Missed(1), Missed(2)]
    ops.cast_modules_with_vbar(group, None, DEVICE, None, False)
    staged = [module._prefetch["xfer_dest"] for module in group]
    in_another_thread(lambda: [used(Missed(value)) for value in (3, 4, 5)])
    for module, bytes_ in zip(group, staged):
        weight, bias = dinkster_inference.memory_management.interpret_gathered_like([module.weight, module.bias], bytes_)
        assert intact(module, weight, bias)
    at = place(staged[0])
    stream = group[0]._prefetch["scratch"].stream
    cleaner = Stream(DEVICE)
    monkeypatch.setattr(mm, "current_stream", lambda device: cleaner)
    before = len(stream.waited)
    dinkster_inference.model_prefetch.cleanup_prefetched_modules(None, group)
    # The group gives its scratch back once, behind the work of the thread that used it.
    assert stream.waited[before:] == [cleaner]
    assert not mm.HELD_SCRATCH and at in scratch_places(Missed)
