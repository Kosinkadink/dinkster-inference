"""Two callers of one weight's writeback never overlap inside the offloader's VBAR wrapper.

`ModelVBAR.set_writeback()`, `clear_writeback()` and `writeback_saved()` each make a native
call and keep a record beside it of what the registration needs alive. The library guards its
own table, not the record: a second caller between the two halves of a clear reads a weight
that is neither registered nor recorded as cleared, and a clear that finishes after a new
registration deletes the new record and leaves the registration standing.

The real wrapper runs here over a stand-in for the library's table. One thread is stopped
inside a native call, before or after it took effect, while a second makes its own call for
the same weight: the thread that frees the weight's pin, or the weight's own thread.
"""
import threading
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

import dinkster_aimdo.control
import dinkster_aimdo.model_vbar
from dinkster_inference import offloader_writeback, ops, utils

SUBSET = "weights"


class Library:
    """The registrations of one VBAR, which the library keeps under a lock of its own."""

    def __init__(self, stop):
        self.table, self.lock, self.stop, self.complete = {}, threading.Lock(), stop, True

    def vbar_allocate(self, devctx, size, device, callback):
        return 1

    def vbar_get(self, devctx, vbar):
        return 0

    def vbar_free(self, devctx, vbar):
        pass

    def vbar_writeback_set(self, devctx, vbar, offset, range_size, size, host_ptr, handle, file_offset):
        self.stop("set", "before")
        with self.lock:
            self.table[offset] = host_ptr
        self.stop("set", "after")
        return True

    def vbar_writeback_clear(self, devctx, vbar, offset):
        self.stop("clear", "before")
        with self.lock:
            self.table.pop(offset, None)
        self.stop("clear", "after")

    def vbar_writeback_pending(self, devctx, vbar, offset):
        with self.lock:
            return offset in self.table

    def vbar_writeback_complete(self, devctx, vbar, complete):
        self.complete = complete


@pytest.mark.parametrize("first, call, second", [
    ("reset", "clear", "free_pin"), ("reset", "clear", "publish"), ("discard", "clear", "free_pin"),
    ("free_pin", "set", "reset"), ("free_pin", "set", "discard"),
])
@pytest.mark.parametrize("effect", ["before", "after"])
def test_callers_of_one_weight_do_not_overlap(monkeypatch, first, call, effect, second):
    paused, resume, second_waits = threading.Event(), threading.Event(), threading.Event()
    errors = []
    armed = False

    class NotifyingRLock:
        def __init__(self):
            self.lock = threading.RLock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                if threading.current_thread().name == "second":
                    second_waits.set()
                self.lock.acquire()
            return self

        def __exit__(self, *exc):
            self.lock.release()

    monkeypatch.setattr(offloader_writeback, "threading", SimpleNamespace(RLock=NotifyingRLock), raising=False)

    def stop(native_call, native_effect):
        if armed and (native_call, native_effect) == (call, effect) and threading.current_thread().name == "first":
            paused.set()
            assert resume.wait(15), "the first caller was not released"

    library = Library(stop)
    monkeypatch.setattr(dinkster_aimdo.model_vbar, "lib", library)
    monkeypatch.setattr(dinkster_aimdo.control, "get_devctx", lambda device: 1)
    vbar = dinkster_aimdo.model_vbar.ModelVBAR(1 << 20, 0, pageout_callback=lambda offset, size: None)

    module = ops.WritableWeight((7,), torch.uint8)
    state, backing = utils.create_safetensors(module.state_dict())
    module.load_state_dict(state, assign=True)
    value = torch.tensor([3, 11, 29, 47, 101, 173, 251], dtype=torch.uint8)
    address = value.data_ptr()
    pin = value.clone()
    module._v_weight = value
    module._v = (vbar, address, 7)
    module._pins = {SUBSET: {"pin": pin, "dirty": False}}
    module._pin_subset = SUBSET
    module._v_signature = object()
    assert library.table == {address: pin.data_ptr()} and vbar._writebacks[address][1] is pin

    def free_pin():
        # What pin eviction does: redirect to the file, then free the pin.
        with getattr(offloader_writeback, "lock", lambda module: threading.RLock())(module):
            offloader_writeback.release_pin(module, SUBSET)
            del module._pins[SUBSET]["pin"]

    def discard():
        # What a new layout does: withdraw, then drop the device copy with its VBAR.
        offloader_writeback.discard([module])
        for name in ("_v", "_v_signature", "_v_weight"):
            module.__dict__.pop(name, None)

    actions = {
        "reset": lambda: setattr(module, "_v_signature", None),
        "publish": lambda: setattr(module, "_v_signature", object()),
        "discard": discard,
        "free_pin": free_pin,
    }

    def run(action):
        try:
            action()
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(actions[name],), name=role, daemon=True)
               for role, name in (("first", first), ("second", second))]
    armed = True
    try:
        threads[0].start()
        assert paused.wait(5), "the first caller did not reach its native call"
        threads[1].start()
        while threads[1].is_alive() and not second_waits.is_set():
            threads[1].join(0.01)
        waited = second_waits.is_set()
    finally:
        armed = False
        resume.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(5)
                assert not thread.is_alive()

    assert waited, "the second caller ran inside the first caller's call"
    assert not errors
    registered = module.__dict__.get("_v_writeback")
    record = vbar._writebacks.get(address)
    assert (address in library.table) == (record is not None) == (registered is not None), "a registration and its records disagree"
    if record is not None:
        current_pin = module._pins[SUBSET].get("pin")
        assert library.table[address] == (None if current_pin is None else current_pin.data_ptr())
        assert record[1] is current_pin, "the registration's host memory is not held"
    assert module.__dict__.get("_v_signature") is None or registered is not None, "a current device copy is not registered"
    assert not module._pins[SUBSET]["dirty"], "nothing was saved, and the pin was marked as holding a save"
    assert library.complete
    vbar.close()
