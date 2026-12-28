"""CPU controls of reset completion and independent job progress."""

import asyncio
import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_reservations as reservations
from dinkster_inference import model_management as mm
from dinkster_inference import model_prefetch as prefetch


@pytest.mark.parametrize("aimdo", [False, True], ids=["torch", "aimdo"])
@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
def test_reset_defers_shared_backing_until_its_last_reader_finishes(monkeypatch, failure, aimdo):
    cpu, device = torch.device("cpu"), torch.device("cuda:0")
    independent = torch.device("cuda:1")
    ready, finish, resumed = threading.Event(), threading.Event(), threading.Event()
    last_use = threading.Event()
    foreign_done = threading.Event()
    own_done = threading.Event()
    own_done.set()
    local = threading.local()
    errors, released, bounces, process_trims = [], [], [], []

    class Fence:
        def __init__(self, done):
            self.done = done

        def synchronize(self):
            assert not mm.SCRATCH_LOCK.locked() and not reservations.LOCK._is_owned()
            assert not mm.RESET_LOCK._is_owned()
            if self.done is foreign_done:
                last_use.set()
            assert self.done.wait(5)

    class Stream(Fence):
        def record_event(self):
            return Fence(self.done)

    class Mapping:
        def bounce(self):
            assert foreign_done.is_set()
            bounces.append(1)

    mapping, module = Mapping(), torch.nn.Module()
    module._comfy_cross_step_state = object()
    pins = {"active": True}
    for subset in ("weights", "weights-loaded", "weights-fast", "patches", "patches-loaded", "patches-fast"):
        pins[subset] = (object(), [], [-1], [0], [0], {})
    module.dynamic_pins = {cpu: pins}
    model = SimpleNamespace(model=module, load_device=cpu, is_dynamic=lambda: True, model_size=lambda: 16,
                            partially_unload_ram=lambda *a, **kw: released.append(module))
    for name in ("STREAM_CAST_BUFFERS", "STREAM_AIMDO_CAST_BUFFERS", "SCRATCH_HOLDS", "SCRATCH_COMPLETIONS", "RESET_READERS", "RESET_PINS"):
        monkeypatch.setattr(mm, name, {})
    monkeypatch.setattr(mm, "current_loaded_models", [SimpleNamespace(model=model, device=cpu)])
    monkeypatch.setattr(mm, "STREAMS", {})
    monkeypatch.setattr(mm, "DATA_STREAMS", {})
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 2 ** 30)
    monkeypatch.setattr(mm.dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(reservations, "ONE_JOB_PER_AIMDO_DEVICE", True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: process_trims.append(1))
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(mm, "current_stream", lambda device: local.stream)
    monkeypatch.setattr(mm.dinkster_aimdo.host_buffer, "HostBuffer", lambda *a: object())
    allocate = torch.empty
    def cpu_allocation(*a, **kw):
        if isinstance(kw.get("device"), torch.device) and kw["device"].type == "cuda":
            kw["device"] = cpu
        return allocate(*a, **kw)
    monkeypatch.setattr(torch, "empty", cpu_allocation)
    monkeypatch.setattr(mm.dinkster_aimdo.vram_buffer, "VRAMBuffer", lambda *a: allocate(16, dtype=torch.int8))
    cache = mm.STREAM_AIMDO_CAST_BUFFERS if aimdo else mm.STREAM_CAST_BUFFERS
    def get_buffer(target):
        return mm.get_aimdo_cast_buffer(None, target) if aimdo else mm.get_cast_buffer(None, target, 16, object())
    def wide_wait():
        pytest.fail("normal reset waited for a whole device")
    monkeypatch.setattr(mm, "synchronize", wide_wait)
    monkeypatch.setattr(mm, "soft_empty_cache", wide_wait)

    def read_shared_backing(target=device):
        mm.mark_mmap_dirty(SimpleNamespace(_comfy_tensor_mmap_refs=[mapping]))
        mm._register_cross_step(module)
        mm.record_cast_completion(target, local.stream)

    def worker():
        local.stream = Stream(own_done)
        try:
            with reservations.executing([model]), prefetch.graph_execution():
                reservations.current().place({device: 0})
                cached = get_buffer(device)
                cached.fill_(7)
                assert get_buffer(device) is cached
                other_device = get_buffer(independent)
                assert other_device.data_ptr() != cached.data_ptr()
                other_device.fill_(9)
                read_shared_backing()
                # Acquisition and the earlier copies completed. A later use on
                # the saved producer is still pending when reset changes streams.
                local.stream.done = foreign_done
                local.stream = Stream(own_done)
                ready.set()
                assert finish.wait(5)
                resumed.set()
                assert cached.tolist() == [7] * 16
                assert not bounces and not released
                if failure is not None:
                    raise failure("forward ended")
        except BaseException as error:
            if failure is None or not isinstance(error, failure) or str(error) != "forward ended":
                errors.append(error)
            ready.set()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert ready.wait(5) and not errors
        local.stream = Stream(own_done)
        with reservations.job() as completing, prefetch.graph_execution():
            completing.place({independent: 0})
            read_shared_backing(independent)
            cached = cache[None]
            private = get_buffer(device)
            assert private.data_ptr() != cached.data_ptr()
            idle = Stream(own_done)
            idle.device = independent
            idle.wait_stream = lambda other: None
            reader = object()
            hold = mm.claim_scratch(idle, independent, reader)
            hold.submitted = True
            mm.STREAM_CAST_BUFFERS[idle] = torch.empty(8)
            mm.release_scratch(hold, reader)
            # Later foreign work on this stream is outside the completed reader's
            # fence. Reset must wait for that fence, not the stream's new tail.
            idle.synchronize = wide_wait
            mm.reset_cast_buffers()
            assert idle not in mm.STREAM_CAST_BUFFERS
            assert cache[None] is cached
            assert not bounces and not released
            assert hasattr(module, "_comfy_cross_step_state")
        # This device's job ended, but another device still has a live reader.
        # empty_cache is process-wide even inside a device context.
        assert not process_trims and not foreign_done.is_set()
        assert cache[None] is cached and not bounces and not released
        finish.set()
        assert resumed.wait(5)
        assert last_use.wait(5)
        assert cache[None] is cached
        assert not bounces and not released
    finally:
        foreign_done.set()
        finish.set()
        thread.join(10)
    assert not thread.is_alive() and not errors
    assert not process_trims
    assert bounces == [1] and released == [module]
    assert not hasattr(module, "_comfy_cross_step_state")
    assert not mm.STREAM_CAST_BUFFERS and not mm.STREAM_AIMDO_CAST_BUFFERS and not mm.SCRATCH_HOLDS
    assert not mm.RESET_READERS and not mm.RESET_PINS
