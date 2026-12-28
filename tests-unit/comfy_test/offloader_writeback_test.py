"""Writeback registration follows the current save and its destination's lifetime."""

import threading
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management, model_patcher, offloader_writeback, ops, utils


@pytest.mark.parametrize("outcome", ["saved", "pending", "vbar", "address"])
def test_pin_release_after_registration_refusal(outcome):
    class VBAR:
        complete = True
        pending = True

        def set_writeback(self, *args, **kwargs):
            if outcome == "saved":
                pin.copy_(latest)
                self.pending = False
            raise RuntimeError("registration refused")

        def clear_writeback(self, address):
            self.pending = False

        def writeback_saved(self, address):
            return not self.pending

        def set_writeback_complete(self, complete):
            self.complete = complete

    module = ops.WritableWeight((7,), torch.uint8)
    state, backing = utils.create_safetensors(module.state_dict())
    module.load_state_dict(state, assign=True)
    pin = torch.zeros(7, dtype=torch.uint8)
    latest = torch.tensor([3, 11, 29, 47, 101, 173, 251], dtype=torch.uint8)
    vbar = VBAR()
    old_vbar = VBAR() if outcome == "vbar" else vbar
    address = latest.data_ptr()
    module._v = (vbar, address, 7)
    module._v_weight = latest
    module.__dict__["_v_signature"] = object()
    module._pins = {"weights": {"pin": pin, "dirty": False}}
    module.__dict__["_pin_subset"] = "weights"
    module.__dict__["_v_writeback"] = (old_vbar, address + (1 if outcome == "address" else 0), "weights")

    offloader_writeback.release_pin(module, "weights")
    if outcome == "saved":
        assert vbar.complete
        assert module._v_signature is None
        assert module._pins["weights"]["dirty"], "the saved pin must be flushed before it is freed"
        assert torch.equal(pin, latest)
    else:
        assert not vbar.complete, "a genuine refusal must protect the current VBAR's pages"
        assert module._v_signature is not None
        assert not module._pins["weights"]["dirty"]


@pytest.mark.parametrize("held_at", ["register", "flush"])
@pytest.mark.parametrize("refuse_file", [False, True])
@pytest.mark.parametrize("publisher", ["signature", "pin"])
def test_registration_cannot_outlive_an_evicted_pin(monkeypatch, held_at, refuse_file, publisher):
    paused, resume, second_scheduled = threading.Event(), threading.Event(), threading.Event()
    errors, at_free = [], []
    armed = False

    class NotifyingRLock:
        """A contending thread acknowledges its arrival without a timing-based assertion."""

        def __init__(self):
            self.lock = threading.RLock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                if threading.current_thread().name == "second":
                    second_scheduled.set()
                self.lock.acquire()
            return self

        def __exit__(self, *exc):
            self.lock.release()

    monkeypatch.setattr(offloader_writeback, "threading", SimpleNamespace(RLock=NotifyingRLock), raising=False)

    def hold():
        paused.set()
        assert resume.wait(15), "the first operation was not released"

    class VBAR:
        complete = True

        def __init__(self):
            self.destinations = {}

        def set_writeback(self, address, *args, host_ptr=None, **kwargs):
            if armed and held_at == "register" and threading.current_thread().name == "first":
                hold()
            if refuse_file and host_ptr is None:
                raise RuntimeError("file registration refused")
            self.destinations[address] = host_ptr

        def clear_writeback(self, address):
            self.destinations.pop(address, None)

        def writeback_saved(self, address):
            return False

        def set_writeback_complete(self, complete):
            self.complete = complete

    def layer():
        module = ops.WritableWeight((7,), torch.uint8)
        state, backing = utils.create_safetensors(module.state_dict())
        module.load_state_dict(state, assign=True)
        value = torch.tensor([3, 11, 29, 47, 101, 173, 251], dtype=torch.uint8)
        module._v_weight = value
        module._v = (VBAR(), value.data_ptr(), 7)
        module._pins = {"weights": {"pin": value.clone(), "dirty": True,
                                    "registered": False, "balancer_entry": [0, 0, module]}}
        module._pin_subset = "weights"
        module._v_signature = object()
        return module

    module, independent = layer(), layer()
    vbar, address, _ = module._v
    pin_ptr = module._pins["weights"]["pin"].data_ptr()
    persisted = torch.zeros(7, dtype=torch.uint8)

    def write_file(weight, value):
        if held_at == "flush" and threading.current_thread().name == "first":
            hold()
        persisted.copy_(value)

    monkeypatch.setattr(memory_management, "write_tensor_file_slice", write_file)

    def truncate(*args, **kwargs):
        at_free.append(vbar.destinations.get(address))

    stack = [(module, 0)]
    root = torch.nn.ModuleList([module, independent])
    root.dynamic_pins = {torch.device("cpu"): {"weights": (SimpleNamespace(truncate=truncate), stack, [0], [0])}}
    patcher = SimpleNamespace(model=root, load_device=torch.device("cpu"), get_all_callbacks=lambda _: [])

    def evict():
        assert model_patcher.ModelPatcherDynamic.partially_unload_ram(patcher, 7, subsets=["weights"]) == 7

    def register():
        if publisher == "signature":
            module._v_signature = object()
        else:
            module._pin_subset = "weights"

    def run(action):
        try:
            action()
        except BaseException as error:
            errors.append(error)
        finally:
            if threading.current_thread().name == "second":
                second_scheduled.set()

    first_action, second_action = (register, evict) if held_at == "register" else (evict, register)
    first = threading.Thread(target=run, args=(first_action,), name="first", daemon=True)
    second = threading.Thread(target=run, args=(second_action,), name="second", daemon=True)
    other = threading.Thread(target=run, args=(lambda: setattr(independent, "_v_signature", object()),), daemon=True)
    armed = True
    try:
        first.start()
        assert paused.wait(5)
        second.start()
        assert second_scheduled.wait(5)
        other.start()
        other.join(5)
        assert not other.is_alive(), "an unrelated module must progress while this pin is held"
    finally:
        resume.set()
        for thread in (first, second, other):
            if thread.ident is not None:
                thread.join(5)
                assert not thread.is_alive()

    assert not errors
    assert at_free and pin_ptr not in at_free, "the pin was freed while still registered"
    assert vbar.destinations.get(address) != pin_ptr, "an in-flight registration restored the freed pointer"
    assert not stack and "pin" not in module._pins["weights"]
    assert torch.equal(persisted, module._v_weight)
    assert vbar.complete == (not refuse_file)
