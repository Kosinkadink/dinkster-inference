"""The one-thread device script hands the device what it says, in the order it says, and
reports what the device did with it: checked on the CPU with a stand-in for the device
that does everything at once and writes a product's workspace when the product runs."""
import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch


def device_script():
    path = Path(__file__).parent / "cublas_workspace_reuse_cuda.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


class Stream:
    def __init__(self, device, name):
        self.device, self.name = device, name

    def wait_stream(self, other):
        """What this stream is handed from here on runs once the other has run what it has been handed so far."""
        self.device.did.append(("wait", self.name, other.name))
        so_far = len(self.device.queued[other.name])
        self.device.later(self, lambda: self.device.run(other, so_far))


class Device:
    """A device that keeps what it is handed in each stream and runs it when it is waited
    for: the stream that copies first, then the stream that computes, a stream that was
    made to wait for the other running that one first, as far as it had been handed. A
    product that runs writes zeros over the first 2048 bytes of its workspace, which is
    the memory the allocator handed out last before the product was handed over; memory
    given back is handed out again at once. A hold takes its cycles at 2 500 000 a
    millisecond, or `stuck` milliseconds whatever its cycles. A `silent` device's products
    give nothing."""

    def __init__(self, script, reuses=True, warns=False, stuck=None, silent=False):
        self.script, self.reuses, self.warns, self.stuck, self.silent = script, reuses, warns, stuck, silent
        self.computes, self.copies = Stream(self, "computes"), Stream(self, "copies")
        self.out = torch.zeros(4, 4)
        self.did, self.queued, self.ran, self.time = [], {"computes": [], "copies": []}, {"computes": 0, "copies": 0}, 0.0
        self.kept, self.last, self.cycles, self.current = None, None, 10_000_000, self.computes

    def later(self, stream, call):
        self.queued[stream.name].append(call)

    def run(self, stream, so_far=None):
        while self.ran[stream.name] < (len(self.queued[stream.name]) if so_far is None else so_far):
            self.ran[stream.name] += 1
            self.queued[stream.name][self.ran[stream.name] - 1]()

    def takes(self, milliseconds):
        self.time += milliseconds

    def mark(self, stream):
        mark = {}
        self.later(stream, lambda: (self.takes(0.001), mark.setdefault("at", self.time)))
        return mark

    def between(self, since, until):
        return until["at"] - since["at"]

    def reached(self, mark):
        return "at" in mark

    def hold(self):
        self.did.append(("hold", self.cycles))
        self.later(self.computes, lambda cycles=self.cycles: self.takes(cycles / 2_500_000 if self.stuck is None else self.stuck))

    def product(self):
        workspace = self.last
        self.did.append(("product",))

        def runs():
            self.takes(4.5)
            if workspace is not None:
                workspace.view(torch.uint8).flatten()[:2048] = 0
            if not self.silent:
                self.out.fill_(self.script.SIDE)
        self.later(self.computes, runs)

    def take(self):
        self.did.append(("take",))
        if self.kept is not None and self.reuses:
            taken, self.kept = self.kept, None
        else:
            taken = torch.empty(self.script.WIDTH, self.script.WIDTH, dtype=self.script.DTYPE)
        self.last = taken
        return Taken(self, taken)

    @contextmanager
    def within(self, stream):
        self.did.append(("within", stream.name))
        before, self.current = self.current, stream
        yield
        self.current = before

    def settle(self):
        self.did.append(("settle",))
        self.run(self.copies)
        self.run(self.computes)

    @contextmanager
    def watched(self, warned):
        self.did.append(("watched",))
        yield
        if self.warns:
            warned.append("called a synchronizing CUDA operation")


class Taken:
    """Memory from the stand-in's allocator: what is done to it is done when its stream
    runs, and it goes back to the allocator when nothing has it any more."""

    def __init__(self, device, memory):
        self.device, self.memory = device, memory

    def __del__(self):
        self.device.kept = self.memory

    def data_ptr(self):
        return self.memory.data_ptr()

    def copy_(self, other, non_blocking=False):
        self.device.did.append(("copy", self.device.current.name))
        self.device.later(self.device.current, lambda: self.memory.copy_(other))

    def __getitem__(self, index):
        return Row(self, index)

    def view(self, dtype):
        return self.memory.view(dtype)

    def cpu(self):
        return self.memory


class Row:
    def __init__(self, taken, index):
        self.taken, self.index = taken, index


@pytest.fixture
def script(monkeypatch):
    script = device_script()
    monkeypatch.setattr(script, "WIDTH", 2048)
    copy_ = torch.Tensor.copy_

    # A row of the stand-in's memory is read when the stream it was handed to runs.
    def copied(self, other, *given, **named):
        if isinstance(other, Row):
            device = other.taken.device
            device.did.append(("read", device.current.name))
            device.later(device.current, lambda: copy_(self, other.taken.memory[other.index]))
            return self
        return copy_(self, other, *given, **named)

    monkeypatch.setattr(torch.Tensor, "copy_", copied)
    return script


def made(script):
    weight = script.a_weight(3)
    return weight, weight.clone(), torch.full((4, script.WIDTH), float("nan"), dtype=script.DTYPE)


HOLD = ("hold", 10_000_000)
HANDED = {
    "no-wait": [HOLD, ("take",), ("product",), ("product",), ("take",), ("within", "copies"), ("copy", "copies"), ("read", "copies"), ("wait", "computes", "copies"), ("read", "computes")],
    "wait": [HOLD, ("take",), ("product",), ("product",), ("take",), ("wait", "copies", "computes"), ("within", "copies"), ("copy", "copies"), ("read", "copies"),
             ("wait", "computes", "copies"), ("read", "computes")],
    "no-product": [HOLD, ("take",), ("take",), ("within", "copies"), ("copy", "copies"), ("read", "copies"), ("wait", "computes", "copies"), ("read", "computes")],
}
RIGHT = {"differ": 0, "of": 2048}


@pytest.mark.parametrize("condition", ["no-wait", "wait", "no-product"])
def test_a_trial_hands_over_what_its_condition_says_and_reports_what_the_device_did(script, condition):
    device = Device(script)
    weight, right, seen = made(script)
    wait, products = condition == "wait", condition != "no-product"
    told = [script.trial(device, weight, right, seen, number, wait, products) for number in range(2)]

    assert json.loads(json.dumps(told)) == told
    # Between the watch's beginning and the wait for the device, a trial hands over exactly its condition's calls, in order, and waits for nothing.
    first = device.did[device.did.index(("watched",)) + 1:]
    assert first[:first.index(("settle",))] == HANDED[condition]
    for number, trial in enumerate(told):
        host, on_device, values = trial["host_ms"], trial["device_ms"], trial["values"]
        assert trial["number"] == number and trial["synchronizing_calls_warned_of"] == []
        order = ("hold", "probe", "products", "allocation", "wait", "copy", "reading_behind_copy", "join", "reading_before_compute")
        assert set(host) == {name for name in order if (name != "products" or products) and (name != "wait" or wait)}
        spans = [span for name in order for span in host.get(name, [])]
        assert len(host.get("products", [])) == (2 if products else 0) and host["hold"][0][0] == 0.0
        assert all(since <= until for since, until in spans) and all(one[1] <= other[0] for one, other in zip(spans, spans[1:])) and spans[-1][1] <= trial["all_handed_over_ms"]
        assert trial["products_had_returned_before_the_allocation_began"] is (True if products else None)
        # All of it was handed over with the device still at the hold.
        assert trial["hold_done_when_all_was_handed_over"] is False
        assert trial["addresses"]["block_at_the_probes"] is True and trial["addresses"]["block"] == trial["addresses"]["probe"]
        assert values["written"] == RIGHT and values["products_output_right"] is (True if products else None)
        assert 4.0 <= on_device["hold_done"] <= 4.01 and on_device["products_done"] - on_device["hold_done"] == pytest.approx(9.001 if products else 0.001)
        assert on_device["copy_begun"] < on_device["written"] < on_device["before"]
        if condition == "wait":
            # The copy is behind the products, which wrote their workspace before it was the block's.
            assert on_device["products_done"] < on_device["copy_begun"] and trial["copy_written_before_the_hold_was_done"] is False
        else:
            assert on_device["written"] < on_device["hold_done"] and trial["copy_written_before_the_hold_was_done"] is True
        if condition == "no-wait":
            # The copy ran ahead of the products, and the products then wrote their workspace, which is the block.
            assert values["before"] == {"differ": 1024, "of": 2048, "first": 0, "last": 1023, "read_as_zero": 1024, "read_as_not_a_number": 0}
            assert values["block_bytes"] == {"differ": 2048, "of": 2048 * 2048 * 2, "first": 0, "last": 2047, "read_as_zero": 2048, "read_as_not_a_number": 0}
        else:
            assert values["before"] == RIGHT and values["block_bytes"] == {"differ": 0, "of": 2048 * 2048 * 2}


def test_a_trial_says_where_the_block_is_not_at_the_probes_address_what_was_warned_of_and_products_that_gave_nothing(script):
    device = Device(script, reuses=False, warns=True, silent=True)
    weight, right, seen = made(script)
    # What an earlier trial's products gave is not taken for this trial's.
    device.out.fill_(script.SIDE)
    told = script.trial(device, weight, right, seen, 0, False, True)

    assert told["addresses"]["block_at_the_probes"] is False and told["addresses"]["block"] != told["addresses"]["probe"]
    assert told["synchronizing_calls_warned_of"] == ["called a synchronizing CUDA operation"] and told["values"]["products_output_right"] is False
    # The products wrote the probe's memory, not the block.
    assert told["values"]["before"] == RIGHT and told["values"]["block_bytes"]["differ"] == 0


def test_ahead_sets_the_hold_and_asks_the_allocator(script):
    device = Device(script)
    weight, _, _ = made(script)
    told = script.ahead(device, weight, 30.0)

    assert json.loads(json.dumps(told)) == told
    assert told["warm_copy_right"] is True and told["warm_product_right"] is True
    holds = [cycles for name, *cycles in device.did if name == "hold"]
    assert holds == [[10_000_000], [told["hold_cycles"]]] and told["hold_cycles"] == device.cycles
    assert told["hold_ms"] == pytest.approx(30.0, abs=0.01)
    assert told["allocator_check"]["gave_back_what_was_just_given_back"] is True and told["allocator_check"]["taken"] == told["allocator_check"]["taken_next"]
    # Nothing is left for the device to do, and nothing of it was a trial's.
    assert device.ran == {name: len(queued) for name, queued in device.queued.items()}

    other = Device(script, reuses=False)
    assert script.ahead(other, weight, 30.0)["allocator_check"]["gave_back_what_was_just_given_back"] is False
    with pytest.raises(AssertionError, match="the hold is 500"):
        script.ahead(Device(script, stuck=500.0), weight, 30.0)
