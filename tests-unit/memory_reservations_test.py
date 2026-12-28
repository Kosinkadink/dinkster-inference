"""Jobs that overlap on one device: what each may load, and what a load leaves alone.

The device is a stand-in with a stated capacity. `memory_reservations_cuda.py` runs the
same rules on a real one.
"""

import contextlib
import contextvars
import math
import threading
import time

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True  # no test here touches a device; a hidden GPU must not fail the import

import dinkster_inference.model_management as mm  # noqa: E402
from dinkster_inference import memory_reservations  # noqa: E402

GIB = 2 ** 30
DEVICE = torch.device("cuda", 0)
OTHER = torch.device("cuda", 1)


class Module:
    """The model that patchers wrap."""

    def __init__(self):
        self.model_loaded_weight_memory = 0
        self.staged = 0  # bytes of a dynamic model on its device, which come as they are used
        self.patched_by = None


class Patcher:
    def __init__(self, world, size, module=None, patches=(), device=DEVICE, dynamic=False):
        self.model = module if module is not None else Module()
        world.modules[self.model] = device
        self.dynamic = dynamic
        self.model.dynamic_pins = {device: {"active": False}}
        self.size = size
        self.patches = patches
        self.object_patches = {}
        self.load_device = device
        self.offload_device = torch.device("cpu")
        self.parent = None
        self.detached = 0
        self.loads = 0

    def is_dynamic(self):
        return self.dynamic

    def loaded_ram_size(self):
        return 0

    def model_size(self):
        return self.size

    def loaded_size(self):
        return self.model.model_loaded_weight_memory + self.model.staged

    def current_loaded_device(self):
        return self.load_device if self.loaded_size() > 0 else self.offload_device

    def model_patches_models(self):
        return []

    def model_patches_to(self, _):
        pass

    def model_dtype(self):
        return torch.float32

    def lowvram_patch_counter(self):
        return 0

    def is_clone(self, other):
        return getattr(other, "model", None) is self.model

    def clone_has_same_weights(self, clone):
        return self.is_clone(clone) and self.patches == clone.patches

    def partially_load(self, device, extra_memory=0, force_patch_weights=False):
        if extra_memory < 0:
            self.partially_unload(self.offload_device, -extra_memory)
            return 0
        self.loads += 1
        self.model.patched_by = self.patches
        if self.dynamic:
            return 0
        added = int(min(extra_memory, self.size - self.loaded_size()))
        time.sleep(0.001)  # a load takes time, and another thread runs meanwhile
        self.model.model_loaded_weight_memory += added
        return added

    def partially_unload(self, device, memory_to_free=0, force_patch_weights=False):
        freed = int(min(math.ceil(memory_to_free), self.model.model_loaded_weight_memory))  # at least what was asked
        self.model.model_loaded_weight_memory -= freed
        return freed

    def detach(self, unpatch_all=True):
        self.detached += 1
        if unpatch_all:
            self.model.model_loaded_weight_memory = 0
        return self.model


class World:
    """Devices of 10 GiB: the free memory of one is what weights and scratch leave. Scratch
    is on the first device."""

    capacity = 10 * GIB

    def __init__(self):
        self.modules = {}
        self.scratch = 0

    def free(self, device=DEVICE, torch_free_too=False):
        free = self.capacity - sum(module.model_loaded_weight_memory + module.staged
                                   for module, on in self.modules.items() if on == device)
        if device == DEVICE:
            free -= self.scratch
        return (free, 0) if torch_free_too else free


class Job:
    """A job whose steps a test runs one at a time, between another job's."""

    def __init__(self):
        self.context = contextvars.copy_context()
        self.stack = contextlib.ExitStack()
        self.context.run(self.stack.enter_context, memory_reservations.job())

    def run(self, function, *arguments, **named):
        return self.context.run(function, *arguments, **named)

    def end(self, error=None):
        self.context.run(self.stack.__exit__, type(error) if error else None, error, None)


@pytest.fixture
def world(monkeypatch):
    world = World()
    monkeypatch.setattr(mm, "get_free_memory", world.free)
    monkeypatch.setattr(mm, "get_total_memory", lambda device=None, torch_total_too=False: world.capacity)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda force=False: None)
    monkeypatch.setattr(mm, "ensure_pin_budget", lambda *a, **k: None)
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda *a, **k: None)
    monkeypatch.setattr(mm, "vram_state", mm.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(mm, "MIN_WEIGHT_MEMORY_RATIO", 0.0)
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(memory_reservations, "allocated_scratch", lambda device: world.scratch if device == DEVICE else 0)
    yield world
    left = list(memory_reservations._JOBS)
    memory_reservations._JOBS.clear()
    assert not left, "a test left a job open"


def test_a_second_job_loads_beside_what_the_first_reserved_and_has_not_allocated(world):
    first, second = Patcher(world, 2 * GIB), Patcher(world, 6 * GIB)

    # Without jobs the second load takes the memory the first was going to allocate.
    mm.load_models_gpu([first], memory_required=4 * GIB)
    mm.load_models_gpu([second], memory_required=1 * GIB)
    assert second.loaded_size() == 6 * GIB and world.free() < 4 * GIB
    mm.free_memory(1e30, DEVICE)

    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [first], memory_required=4 * GIB)
    # A load the first job makes during its forward asks for nothing and takes nothing back.
    control = Patcher(world, GIB // 2)
    a.run(mm.load_models_gpu, [control], memory_required=0)
    assert memory_reservations.reserved(DEVICE) == 4 * GIB

    b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    assert first.loaded_size() == 2 * GIB
    assert 0 < second.loaded_size() < 6 * GIB
    assert world.free() >= 4 * GIB + 1 * GIB, "both jobs can still allocate what they asked for"

    # What the first job has allocated since is not free any more and is not taken out twice.
    world.scratch = 4 * GIB
    assert memory_reservations.reserved(DEVICE) == 1 * GIB
    # The second job cannot tell whose scratch it is and takes its own share to be allocated first.
    assert b.run(memory_reservations.reserved, DEVICE) == 1 * GIB
    assert world.free() >= 1 * GIB
    world.scratch = 5 * GIB
    assert b.run(memory_reservations.reserved, DEVICE) == 0
    a.end()
    b.end()


def test_a_job_whose_minimum_does_not_fit_is_refused_until_the_first_job_ends(world):
    first, second = Patcher(world, 2 * GIB), Patcher(world, 1 * GIB)
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [first], memory_required=7.5 * GIB)
    assert memory_reservations.reserved(DEVICE) == 7.5 * GIB

    with pytest.raises(memory_reservations.DeviceMemoryReserved, match="working memory"):
        b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    assert second.loaded_size() == 0 and first.loaded_size() == 2 * GIB

    # The first job is cancelled: what it reserved is given back whatever ends it.
    a.end(mm.InterruptProcessingException())
    assert memory_reservations.reserved(DEVICE) == 0
    b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    assert second.loaded_size() == 1 * GIB
    b.end()


def test_a_model_a_job_holds_stays_loaded_until_the_job_ends(world):
    first, second = Patcher(world, 6 * GIB), Patcher(world, 6 * GIB)
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [first], memory_required=1 * GIB)

    b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    mm.free_memory(1e30, DEVICE)
    assert first.loaded_size() == 6 * GIB and first.detached == 0
    assert 0 < second.loaded_size() < 6 * GIB and second.detached == 0

    a.end()
    b.end()
    mm.free_memory(1e30, DEVICE)
    assert first.loaded_size() == 0 and second.loaded_size() == 0


def test_jobs_that_load_one_model_load_it_once_and_a_clone_with_other_patches_is_refused(world):
    patcher = Patcher(world, 3 * GIB, patches=("style",))
    same = Patcher(world, 3 * GIB, module=patcher.model, patches=("style",))
    other = Patcher(world, 3 * GIB, module=patcher.model, patches=("other",))
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [patcher], memory_required=1 * GIB)
    free = world.free()

    b.run(mm.load_models_gpu, [patcher], memory_required=1 * GIB)
    b.run(mm.load_models_gpu, [same], memory_required=1 * GIB)
    assert (patcher.loads, patcher.detached, same.loads) == (1, 0, 0)
    assert world.free() == free

    with pytest.raises(memory_reservations.DeviceMemoryReserved, match="other patches"):
        b.run(mm.load_models_gpu, [other], memory_required=1 * GIB)
    assert patcher.model.patched_by == ("style",) and patcher.detached == 0

    # The second job runs the model too: it stays when the job that loaded it ends.
    a.end()
    assert memory_reservations.reserved(DEVICE) == 1 * GIB
    mm.free_memory(1e30, DEVICE)
    assert patcher.loaded_size() == 3 * GIB
    b.end()
    mm.free_memory(1e30, DEVICE)
    assert patcher.loaded_size() == 0


def test_a_placement_reserves_its_share_of_every_device_or_of_none(world):
    near = Patcher(world, 8 * GIB, dynamic=True)
    far = Patcher(world, 8 * GIB, device=OTHER, dynamic=True)
    a, b = Job(), Job()
    a.run(memory_reservations.current).reserve(OTHER, 7 * GIB)
    job = b.run(memory_reservations.current)

    with pytest.raises(memory_reservations.DeviceMemoryReserved, match="cuda:1 has 3072 MiB .* needs 4096 MiB"):
        job.place(working={DEVICE: 2 * GIB, OTHER: 1 * GIB}, weights={near: 3 * GIB, far: 3 * GIB})
    assert memory_reservations.reserved(DEVICE) == 0, "the device that had room is not reserved either"

    job.place(working={DEVICE: 2 * GIB, OTHER: 0}, weights={near: 3 * GIB, far: 3 * GIB})
    assert (memory_reservations.reserved(DEVICE), memory_reservations.reserved(OTHER)) == (5 * GIB, 10 * GIB)
    a.end()
    b.end()


def test_a_part_of_a_model_that_a_job_keeps_on_a_device_is_counted_as_the_part(world):
    bystander = Patcher(world, 6 * GIB)
    mm.load_models_gpu([bystander])
    part = Patcher(world, 8 * GIB, dynamic=True)
    a, b = Job(), Job()

    # A model nobody holds is room for a plan: the load unloads it as far as it must.
    assert world.free() == 4 * GIB and a.run(memory_reservations.unreserved, DEVICE, unloadable=True) == 10 * GIB
    a.run(memory_reservations.current).place(working={DEVICE: 2 * GIB}, weights={part: 3 * GIB})
    assert memory_reservations.reserved(DEVICE) == 5 * GIB
    a.run(mm.load_models_gpu, [part], memory_required=2 * GIB)
    assert bystander.loaded_size() > 4 * GIB, "room was freed for the part, not for the 8 GiB model"

    # What has come to the device is no longer reserved, and a second job that keeps the
    # same bytes adds nothing.
    part.model.staged = 1 * GIB
    assert memory_reservations.reserved(DEVICE) == 4 * GIB
    same = Patcher(world, 8 * GIB, module=part.model, dynamic=True)
    b.run(memory_reservations.current).place(working={DEVICE: 4 * GIB}, weights={same: 3 * GIB})
    assert memory_reservations.reserved(DEVICE) == 4 * GIB + 4 * GIB
    b.end()

    # Of 5 GiB on the device, the 2 GiB beyond the part give way to an allocation.
    part.model.staged = 5 * GIB
    assert memory_reservations.reserved(DEVICE) == 2 * GIB
    assert memory_reservations.unreserved(DEVICE) == world.free() + 2 * GIB - 2 * GIB
    assert a.run(memory_reservations.unreserved, DEVICE) == world.free() + 2 * GIB, "its part stays for the job too"
    a.end()
    assert memory_reservations.unreserved(DEVICE) == world.free() + 5 * GIB


def test_jobs_that_load_at_the_same_moment_do_not_take_the_same_memory(world):
    patchers = [Patcher(world, 3 * GIB) for _ in range(6)]
    start = threading.Barrier(len(patchers))
    settled, done = threading.Semaphore(0), threading.Event()
    admitted = []

    def work(patcher):
        with memory_reservations.job():
            start.wait()
            try:
                mm.load_models_gpu([patcher], memory_required=2 * GIB)
                admitted.append(patcher)
            except memory_reservations.DeviceMemoryReserved:
                pass
            settled.release()
            done.wait()

    threads = [threading.Thread(target=work, args=(patcher,)) for patcher in patchers]
    for thread in threads:
        thread.start()
    for _ in threads:
        settled.acquire()
    try:
        assert 2 <= len(admitted) < len(patchers)
        assert all(patcher.loaded_size() > 0 for patcher in admitted)
        assert world.free() >= len(admitted) * 2 * GIB, "every job that was let in can allocate what it asked for"
    finally:
        done.set()
        for thread in threads:
            thread.join()


def test_another_thread_of_a_job_joins_it(world):
    seen = {}
    with memory_reservations.job() as job:
        job.reserve(DEVICE, 4 * GIB)

        def rank():
            seen["apart"] = memory_reservations.reserved(DEVICE)
            with job.attach():
                seen["joined"] = memory_reservations.reserved(DEVICE)

        thread = threading.Thread(target=rank)
        thread.start()
        thread.join()
    assert seen == {"apart": 4 * GIB, "joined": 0}
    with pytest.raises(RuntimeError, match="ended"):
        job.reserve(DEVICE, GIB)
