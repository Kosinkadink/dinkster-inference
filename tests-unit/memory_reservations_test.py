"""Jobs that overlap on one device: what each may load, and what a load leaves alone.

The device is a stand-in with a stated capacity. `memory_reservations_cuda.py` runs the
same rules on a real one.
"""

import asyncio
import contextlib
import ctypes
import contextvars
import gc
import importlib
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import types
import weakref

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True  # no test here touches a device; a hidden GPU must not fail the import

import dinkster_aimdo.model_vbar  # noqa: E402
import dinkster_inference.controlnet  # noqa: E402
import dinkster_inference.memory_management  # noqa: E402
import dinkster_inference.model_management as mm  # noqa: E402
import dinkster_inference.model_state  # noqa: E402
from dinkster_inference import memory_reservations, model_base, model_patcher, model_prefetch, patcher_extension, sampler_helpers, samplers, supported_models  # noqa: E402
from dinkster_inference.multigpu import MultiGPUThreadPool  # noqa: E402

GIB = 2 ** 30
DEVICE = torch.device("cuda", 0)
OTHER = torch.device("cuda", 1)
SAMPLED = torch.device("meta")  # tensors go to it without a GPU, so sampling runs there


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
        self.model.dynamic_pins = {device: {"active": False, "prompt_refs": 0}}
        # Bytes of pinned host memory, and what a test does while some of it is being taken.
        self.pinned, self.while_pins_are_taken = 0, None
        self.size = size
        self.patches = patches
        self.object_patches, self.callbacks, self.wrappers = {}, {}, {}
        # What a load that joins a loaded model reads of a patcher besides these.
        self.weight_wrapper_patches, self.injections, self.is_injected = {}, {}, False
        self.forced_hooks = self.current_hooks = None
        self.hook_patches, self.attachments, self.additional_models = {}, {}, {}
        self.load_device = device
        self.offload_device = torch.device("cpu")
        self.parent = None
        self.clone_base_uuid = self.model
        self.detached = 0
        self.loads = 0
        # The bytes the device takes of a load before it fails with `error`, when it does.
        self.fits, self.error = None, None

    def is_dynamic(self):
        return self.dynamic

    @property
    def patches_uuid(self):
        return self.patches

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

    def get_nested_additional_models(self):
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
            self.model.dynamic_pins[self.load_device]["active"] = True
            return 0
        added = int(min(extra_memory, self.size - self.loaded_size()))
        time.sleep(0.001)  # a load takes time, and another thread runs meanwhile
        fits = added if self.fits is None else min(added, self.fits)
        self.model.model_loaded_weight_memory += fits
        if fits < added:
            raise self.error
        return added

    def partially_unload(self, device, memory_to_free=0, force_patch_weights=False):
        where = "staged" if self.dynamic else "model_loaded_weight_memory"
        freed = int(min(math.ceil(memory_to_free), getattr(self.model, where)))  # at least what was asked
        setattr(self.model, where, getattr(self.model, where) - freed)
        return freed

    def partially_unload_ram(self, ram_to_unload, subsets=()):
        if self.while_pins_are_taken is not None:
            self.while_pins_are_taken()
        freed = min(self.pinned, ram_to_unload)
        self.pinned -= freed
        return freed

    unregister_inactive_pins = partially_unload_ram

    def detach(self, unpatch_all=True):
        self.detached += 1
        if unpatch_all:
            self.model.model_loaded_weight_memory = self.model.staged = 0
        return self.model


class Scratch:
    """A tensor on a device: allocated until nothing refers to it."""

    def __init__(self, world, size, device=DEVICE):
        self.size, self.device = size, device
        world.tensors.add(self)


class Mark:
    """The end of the work that was queued on `stream` when a block left, which has not run."""

    def __init__(self, stream):
        self.stream = stream

    def query(self):
        return False


class Sampled:
    """A model as sampling runs it, which needs `each` bytes for every cond it runs at once."""

    get_free_memory = model_patcher.ModelPatcher.get_free_memory

    def __init__(self, each):
        self.current_patcher, self.model, self.each, self.ran = self, self, each, []

    def prepare_state(self, timestep, model_options):
        pass

    def apply_hooks(self, hooks):
        return {}

    def memory_required(self, input_shape, cond_shapes={}):
        return input_shape[0] * self.each

    def apply_model(self, x, timestep, **conds):
        self.ran.append(x.shape[0])
        return x


class World:
    """Devices of 10 GiB: the free memory of one is what weights and tensors leave."""

    capacity = 10 * GIB

    def __init__(self):
        self.modules = {}
        self.tensors = weakref.WeakSet()

    def free(self, device=DEVICE, torch_free_too=False):
        free = self.capacity - sum(module.model_loaded_weight_memory + module.staged
                                   for module, on in self.modules.items() if on == device)
        free -= sum(tensor.size for tensor in self.tensors if tensor.device == device)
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


def nowhere():
    raise RuntimeError("no thread of these tests is on a CUDA device, unless a test says which")


@pytest.fixture
def world(monkeypatch):
    world = World()
    monkeypatch.setattr(mm, "get_free_memory", world.free)
    monkeypatch.setattr(mm, "get_total_memory", lambda device=None, torch_total_too=False: world.capacity)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda force=False: None)
    monkeypatch.setattr(mm, "ensure_pin_budget", lambda *a, **k: None)
    monkeypatch.setattr(mm, "ensure_pin_registerable", lambda *a, **k: None)
    if hasattr(mm, "vram_state"):  # one that a process without a GPU sets to load every model whole
        monkeypatch.setattr(mm, "vram_state", mm.VRAMState.NORMAL_VRAM)
    monkeypatch.setattr(mm, "MIN_WEIGHT_MEMORY_RATIO", 0.0)
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(torch.cuda, "current_device", nowhere)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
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

    # What the first job allocates is no longer free, and the second can still allocate its own.
    allocated = Scratch(world, 4 * GIB)
    assert (a.run(memory_reservations.reserved, DEVICE), b.run(memory_reservations.reserved, DEVICE)) == (1 * GIB, 4 * GIB)
    assert world.free() >= 1 * GIB
    del allocated
    a.end()
    b.end()


def test_what_a_job_allocated_stays_reserved_until_the_job_ends(world):
    first, second, third = (Patcher(world, 1 * GIB) for _ in range(3))
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [first], memory_required=4 * GIB)
    b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)

    # The first job allocates all it reserved. Nobody is told whose the tensor is, so the
    # reservation stands beside it: of the 4 GiB that are free, a third load is let into none.
    allocated = Scratch(world, 4 * GIB)
    assert world.free() == 4 * GIB and memory_reservations.reserved(DEVICE) == 4 * GIB + 1 * GIB
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        mm.load_models_gpu([third], memory_required=1 * GIB)
    refusal = refused.value
    assert (refusal.reason, refusal.device) == (memory_reservations.WORKING_MEMORY, DEVICE)
    assert (refusal.requested, refusal.available) == (1 * GIB + mm.extra_reserved_memory(), 0)
    assert refusal.temporary and third.loaded_size() == 0
    # More than the device has is not a matter of waiting.
    with pytest.raises(memory_reservations.AdmissionRefused, match="10240 MiB in all") as refused:
        b.run(memory_reservations.current).place(working={DEVICE: 11 * GIB})
    assert not refused.value.temporary and refused.value.reason == memory_reservations.PLACEMENT

    # A job that fails with its tensor alive reserves nothing more: the tensor is then what
    # the device reports and no more.
    a.end(RuntimeError("the job failed"))
    assert memory_reservations.reserved(DEVICE) == 1 * GIB and world.free() == 4 * GIB
    mm.load_models_gpu([third], memory_required=1 * GIB)
    assert third.loaded_size() == 1 * GIB
    del allocated
    b.end()


def test_a_job_whose_minimum_does_not_fit_is_refused_until_the_first_job_ends(world):
    first, second = Patcher(world, 2 * GIB), Patcher(world, 1 * GIB)
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [first], memory_required=7.5 * GIB)
    assert memory_reservations.reserved(DEVICE) == 7.5 * GIB

    with pytest.raises(memory_reservations.AdmissionRefused, match="working memory; it may fit when other jobs end"):
        b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    assert second.loaded_size() == 0 and first.loaded_size() == 2 * GIB

    # The first job is cancelled: what it reserved is given back whatever ends it.
    a.end(mm.InterruptProcessingException())
    assert memory_reservations.reserved(DEVICE) == 0
    b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    assert second.loaded_size() == 1 * GIB
    b.end()


def test_a_cuda_device_named_without_its_index_is_counted_as_the_one_its_caller_is_on(world, monkeypatch):
    whichever, on = torch.device("cuda"), [0]
    assert whichever != DEVICE, "Torch itself tells the two names apart"
    monkeypatch.setattr(torch.cuda, "current_device", lambda: on[0])
    # The stand-in world resolves the name as a device does.
    monkeypatch.setattr(mm, "get_free_memory", lambda device=DEVICE, torch_free_too=False: world.free(
        torch.device("cuda", on[0]) if device == whichever else device, torch_free_too))
    reserved, claimed = memory_reservations.reserved, memory_reservations.claimed

    def place(job, **shares):
        job.run(job.run(memory_reservations.current).place, **shares)

    # Two jobs that each want 8 GiB of one card of 10 are told so under either name, in either order.
    for first, second in ((DEVICE, whichever), (whichever, DEVICE), (whichever, whichever)):
        a, b, c = Job(), Job(), Job()
        place(a, working={first: 8 * GIB})
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            place(b, working={second: 8 * GIB})
        assert (refused.value.reason, refused.value.device, refused.value.temporary) == (memory_reservations.PLACEMENT, DEVICE, True)
        assert b.run(reserved, DEVICE) == b.run(reserved, whichever) == 8 * GIB
        assert b.run(claimed, whichever) and not b.run(claimed, OTHER)
        # The other card is another card, and has room.
        place(b, working={OTHER: 8 * GIB})
        # The thread goes on to the other card. What was reserved stays where it was reserved,
        # and the name without an index is the other card now.
        on[0] = 1
        assert c.run(reserved, DEVICE) == 8 * GIB and c.run(reserved, whichever) == c.run(reserved, OTHER) == 8 * GIB
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            place(c, working={whichever: 4 * GIB})
        assert refused.value.device == OTHER
        on[0] = 0
        # A job gives back what it reserved where it reserved it.
        a.end()
        assert c.run(reserved, DEVICE) == 0
        place(b, working={second: 8 * GIB})
        b.end()
        c.end()

    # One device has one share in a placement.
    a, b = Job(), Job()
    with pytest.raises(ValueError, match="names cuda:0 twice"):
        place(a, working={whichever: 1 * GIB, DEVICE: 1 * GIB})
    assert not a.run(memory_reservations.current).working

    # A model whose patcher names the card without its index is counted on the card it was placed
    # on and loaded to: its weights are to come until they are there, and then they are there.
    model = Patcher(world, 4 * GIB, device=whichever)
    world.modules[model.model] = DEVICE
    place(a, weights={model: 4 * GIB})
    assert b.run(reserved, DEVICE) == 4 * GIB
    a.run(mm.load_models_gpu, [model], memory_required=2 * GIB)
    assert model.loaded_size() == 4 * GIB and world.free(DEVICE) == 6 * GIB
    assert b.run(reserved, DEVICE) == 2 * GIB and a.run(memory_reservations.current).working == {DEVICE: 2 * GIB}
    # Asked from a thread that is on the other card, it is still on the first.
    on[0] = 1
    assert b.run(reserved, DEVICE) == 2 * GIB and b.run(memory_reservations.unreserved, DEVICE) == 4 * GIB
    assert b.run(reserved, whichever) == 0 and b.run(memory_reservations.unreserved, whichever) == 10 * GIB
    # A job that states the model from there states it where it is: nothing of it is to come.
    place(b, weights={model: 4 * GIB})
    assert a.run(reserved, DEVICE) == 0 and a.run(reserved, OTHER) == 0
    a.end()
    b.end()

    # A thread that cannot say which card it is on: the name is a device of its own, and no
    # card is charged for it.
    monkeypatch.setattr(torch.cuda, "current_device", nowhere)
    a, b = Job(), Job()
    place(a, working={DEVICE: 8 * GIB})
    place(b, working={whichever: 8 * GIB})
    assert b.run(reserved, DEVICE) == 8 * GIB and a.run(reserved, whichever) == 8 * GIB and a.run(reserved, OTHER) == 0
    a.end()
    b.end()


def test_a_load_unloads_what_nobody_holds_before_it_is_refused(world):
    bystander, small = Patcher(world, 8 * GIB), Patcher(world, GIB // 8)
    mm.load_models_gpu([bystander])
    a, b = Job(), Job()
    a.run(memory_reservations.current).place(working={DEVICE: 1 * GIB})

    b.run(mm.load_models_gpu, [small], minimum_memory_required=1.5 * GIB)
    assert world.free() - 1 * GIB >= 1.5 * GIB and 7 * GIB < bystander.loaded_size() < 8 * GIB
    # And as far as the whole of a model needs, beside what is reserved.
    large = Patcher(world, 4 * GIB)
    b.run(mm.load_models_gpu, [large], memory_required=1 * GIB)
    assert large.loaded_size() == 4 * GIB and world.free() >= 1 * GIB + 1 * GIB
    a.end()
    b.end()


def test_weights_a_running_job_has_on_the_device_are_not_what_a_load_frees(world):
    running, bystander = Patcher(world, 4 * GIB, dynamic=True), Patcher(world, 4 * GIB)
    mm.load_models_gpu([bystander])
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [running], memory_required=1 * GIB)
    running.model.staged = 4 * GIB

    # The running model stays, so the room comes from the model nobody holds.
    b.run(mm.load_models_gpu, [Patcher(world, 1 * GIB, dynamic=True)], memory_required=2 * GIB)
    assert running.loaded_size() == 4 * GIB and bystander.loaded_size() < 4 * GIB
    assert world.free() - 1 * GIB >= 2 * GIB + mm.extra_reserved_memory()
    a.end()
    b.end()


def test_a_model_a_job_holds_stays_loaded_until_the_job_ends(world, monkeypatch):
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [DEVICE, OTHER])
    first, second = Patcher(world, 6 * GIB), Patcher(world, 6 * GIB)
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [first], memory_required=1 * GIB)

    b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
    mm.free_memory(1e30, DEVICE)
    assert first.loaded_size() == 6 * GIB and first.detached == 0
    assert 0 < second.loaded_size() < 6 * GIB and second.detached == 0

    # A caller that unloads a model and its clones goes on to change the model or to copy it.
    # It is told that the model is in use, where a free of everything passes the model over.
    clone = Patcher(world, 6 * GIB, module=first.model)
    with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job") as refused:
        b.run(mm.unload_model_and_clones, clone, all_devices=True)
    assert refused.value.reason == memory_reservations.MODEL_IN_USE and refused.value.temporary
    assert first.loaded_size() == 6 * GIB and first.detached == 0

    # A model the caller holds alone is its own to unload, beside the other job's.
    b.run(mm.unload_model_and_clones, second, all_devices=True)
    assert second.loaded_size() == 0 and first.loaded_size() == 6 * GIB

    a.end()
    b.run(mm.unload_model_and_clones, clone, all_devices=True)
    assert first.loaded_size() == 0

    # A model a job has planned for and not loaded yet is as much in use: nothing is loaded to
    # unload, and the caller would go on to change the model the plan was made for.
    planned = Patcher(world, 2 * GIB)
    c = Job()
    c.run(memory_reservations.current).place(weights={planned: 2 * GIB})
    with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job") as refused:
        b.run(mm.unload_model_and_clones, Patcher(world, 2 * GIB, module=planned.model), all_devices=True)
    assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
    c.run(mm.unload_model_and_clones, planned, all_devices=True)
    c.end()
    b.run(mm.unload_model_and_clones, planned, all_devices=True)
    b.end()


class Control(dinkster_inference.controlnet.ControlBase):
    """A control whose model sampling copies for a second device. `before` runs as a copy starts."""

    def __init__(self, world, before=lambda: None, device=DEVICE):
        super().__init__()
        self.world, self.before = world, before
        self.patcher = Patcher(world, 1 * GIB, device=device)
        self.copied_loaded = None  # bytes of the model that were on its device when it was copied

    def get_models(self):
        return super().get_models() + [self.patcher]

    def deepclone_multigpu(self, load_device, autoregister=False):
        self.before()
        copied = Control(self.world, device=load_device)
        copied.copied_loaded = self.patcher.loaded_size()
        if autoregister:
            self.multigpu_clones[load_device] = copied
        return copied


def test_sampling_copies_no_control_of_which_a_model_is_held_and_does_when_the_job_ends(world, monkeypatch):
    monkeypatch.setattr(mm, "get_torch_device", lambda: DEVICE)
    # Three controls in a chain, which sampling asks for their models from the last to the first.
    first, second, third = Control(world), Control(world), Control(world)
    first.set_previous_controlnet(second.set_previous_controlnet(third))
    model = types.SimpleNamespace(get_additional_models_with_key=lambda key: [types.SimpleNamespace(load_device=OTHER)])
    conds = {"positive": [{"control": first}]}
    mm.load_models_gpu([second.patcher, third.patcher])
    a = Job()
    a.run(mm.load_models_gpu, [first.patcher], memory_required=1 * GIB)

    # Another job runs one of the controls. Sampling is told so before it has unloaded or copied
    # any of them, the ones it comes to before that one too.
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        sampler_helpers.preprocess_multigpu_conds(conds, model, {})
    assert refused.value.reason == memory_reservations.MODEL_IN_USE and refused.value.temporary
    assert not first.multigpu_clones and not second.multigpu_clones and not third.multigpu_clones
    assert [control.patcher.loaded_size() for control in (first, second, third)] == [1 * GIB] * 3
    assert [control.patcher.detached for control in (first, second, third)] == [0, 0, 0]

    a.end()
    sampler_helpers.preprocess_multigpu_conds(conds, model, {})
    copies = [control.multigpu_clones[OTHER] for control in (first, second, third)]
    assert [control.copied_loaded for control in copies] == [0, 0, 0]
    assert copies[0].previous_controlnet is copies[1] and copies[1].previous_controlnet is copies[2]
    assert first.patcher.loaded_size() == 0


def test_sampling_reuses_resident_controls_and_only_unloads_missing_copies(world, monkeypatch):
    monkeypatch.setattr(mm, "get_torch_device", lambda: DEVICE)
    replicas = [types.SimpleNamespace(load_device=device) for device in (DEVICE, OTHER)]
    model = types.SimpleNamespace(get_additional_models_with_key=lambda key: replicas)
    first, second, replacement = Control(world), Control(world), Control(world)
    conds = {"positive": [{"control": first}]}
    traffic = {}
    load, detach = Patcher.partially_load, Patcher.detach

    def counted_load(patcher, *args, **kwargs):
        before = patcher.loaded_size()
        result = load(patcher, *args, **kwargs)
        traffic.setdefault(patcher, [0, 0])[0] += patcher.loaded_size() - before
        return result

    def counted_detach(patcher, *args, **kwargs):
        before = patcher.loaded_size()
        result = detach(patcher, *args, **kwargs)
        traffic.setdefault(patcher, [0, 0])[1] += before - patcher.loaded_size()
        return result

    monkeypatch.setattr(Patcher, "partially_load", counted_load)
    monkeypatch.setattr(Patcher, "detach", counted_detach)

    def counters():
        return [tuple(traffic[p]) for p in first.get_models()]

    def sample():
        sampler_helpers.preprocess_multigpu_conds(conds, model, {})
        mm.load_models_gpu(first.get_models())

    # First creation must still copy unloaded, unpatched source weights.
    mm.load_models_gpu([first.patcher])
    sample()
    first_copy = first.multigpu_clones[OTHER]
    assert first_copy.copied_loaded == 0
    assert traffic[first.patcher] == [2 * GIB, GIB]
    counts = counters()
    for _ in range(3):
        sample()
    assert first.multigpu_clones[OTHER] is first_copy
    assert counters() == counts

    # Only the newly attached chain member lacks a copy. The resident first
    # control must not be unloaded just because the chain is partly missing.
    mm.load_models_gpu([second.patcher])
    first.set_previous_controlnet(second)
    sample()
    second_copy = second.multigpu_clones[OTHER]
    assert second_copy.copied_loaded == 0
    assert first_copy.previous_controlnet is second_copy
    assert tuple(traffic[first.patcher]) == counts[-1]
    assert traffic[second.patcher] == [2 * GIB, GIB]
    counts = counters()
    sample()
    assert counters() == counts

    # Refusal must precede any unload, copy or chain mutation, even when some
    # copies already exist. Replacing the control then relinks the reused copy.
    mm.load_models_gpu([replacement.patcher])
    first.set_previous_controlnet(replacement)
    peer = Job()
    try:
        peer.run(mm.load_models_gpu, [replacement.patcher])
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            sample()
        assert refused.value.reason == memory_reservations.MODEL_IN_USE
        assert not replacement.multigpu_clones
        assert traffic[replacement.patcher] == [GIB, 0]
        assert first_copy.previous_controlnet is second_copy
        assert tuple(traffic[first.patcher]) == counts[-1]
    finally:
        peer.end()
    sample()
    replacement_copy = replacement.multigpu_clones[OTHER]
    assert replacement_copy.copied_loaded == 0
    assert first_copy.previous_controlnet is replacement_copy
    assert first.previous_controlnet is replacement
    assert tuple(traffic[first.patcher]) == counts[-1]
    counts = counters()
    sample()
    assert counters() == counts

    # Adding a destination requires fresh unloaded copies, without replacing
    # the existing destination's wrappers or breaking either local chain.
    added = torch.device("cuda", 2)
    replicas.append(types.SimpleNamespace(load_device=added))
    siblings = [control.multigpu_clones[device].patcher
                for control in (first, replacement) for device in (DEVICE, OTHER)]
    sibling_counts = [tuple(traffic[p]) for p in siblings]
    sample()
    assert [tuple(traffic[p]) for p in siblings] == sibling_counts
    assert first.multigpu_clones[OTHER] is first_copy
    assert replacement.multigpu_clones[OTHER] is replacement_copy
    assert first.multigpu_clones[added].copied_loaded == 0
    assert replacement.multigpu_clones[added].copied_loaded == 0
    assert first.multigpu_clones[added].previous_controlnet is replacement.multigpu_clones[added]
    assert first_copy.previous_controlnet is replacement_copy
    counts = counters()
    sample()
    assert counters() == counts


def test_no_other_job_takes_a_control_model_between_its_unload_and_its_copy(world, monkeypatch):
    monkeypatch.setattr(mm, "get_torch_device", lambda: DEVICE)
    model = types.SimpleNamespace(get_additional_models_with_key=lambda key: [types.SimpleNamespace(load_device=OTHER)])
    reached, resume = threading.Event(), threading.Event()

    def held_up():
        reached.set()
        assert resume.wait(10)

    first, second = Control(world, before=held_up), Control(world)
    first.set_previous_controlnet(second)
    conds = {"positive": [{"control": first}]}
    a, b, failed = Job(), Job(), []

    def prepare():
        try:
            a.run(sampler_helpers.preprocess_multigpu_conds, conds, model, {})
        except BaseException as error:
            failed.append(error)

    # One job has unloaded both models and is copying the first. Another job's load of the second
    # would put it on the device, patched, before it is copied.
    preparing = threading.Thread(target=prepare)
    preparing.start()
    assert reached.wait(10)
    refusals = []
    for take in (lambda: mm.unload_model_and_clones(second.patcher),
                 lambda: memory_reservations.current().place(weights={second.patcher: 1 * GIB}),
                 lambda: mm.load_models_gpu([second.patcher], memory_required=1 * GIB)):
        try:
            b.run(take)
        except memory_reservations.AdmissionRefused as refused:
            refusals.append((refused.reason, refused.temporary, "another job's alone" in str(refused)))
    # A model the copy has nothing to do with loads meanwhile.
    b.run(mm.load_models_gpu, [Patcher(world, 1 * GIB)], memory_required=1 * GIB)
    resume.set()
    preparing.join(10)
    assert not failed and not preparing.is_alive()
    assert second.multigpu_clones[OTHER].copied_loaded == 0 and second.patcher.loads == 0
    assert refusals == [(memory_reservations.MODEL_IN_USE, True, True)] * 3

    # Once the copies are made, the model is anyone's to load.
    b.run(mm.load_models_gpu, [second.patcher], memory_required=1 * GIB)
    assert second.patcher.loaded_size() == 1 * GIB
    b.end()

    # A copy that fails leaves the models as free as they were, and the next sampling makes
    # the copies that are missing and links every copy to the one before it.
    def fails():
        raise RuntimeError("the copy does not fit in memory")

    third, fourth = Control(world), Control(world, before=fails)
    third.set_previous_controlnet(fourth)
    conds = {"positive": [{"control": third}]}
    with pytest.raises(RuntimeError, match="the copy does not fit in memory"):
        a.run(sampler_helpers.preprocess_multigpu_conds, conds, model, {})
    c = Job()
    c.run(mm.load_models_gpu, [fourth.patcher], memory_required=1 * GIB)
    c.end()
    fourth.before = lambda: None
    a.run(sampler_helpers.preprocess_multigpu_conds, conds, model, {})
    assert third.multigpu_clones[OTHER].previous_controlnet is fourth.multigpu_clones[OTHER]
    assert fourth.multigpu_clones[OTHER].copied_loaded == 0
    a.end()


def test_a_model_state_leaves_the_values_of_a_model_another_job_runs(world, monkeypatch):
    def write_host_to_file(file, offset, size, pointer):
        file.seek(offset)
        file.write(ctypes.string_at(pointer, size))

    # The state's model is one whose values AIMDO places, backed by a file, with no device behind it.
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(model_patcher.dinkster_aimdo.host_buffer, "HostBuffer", lambda *args: types.SimpleNamespace(size=0))
    monkeypatch.setattr(model_patcher.dinkster_aimdo.host_buffer, "write_host_to_file", write_host_to_file)
    monkeypatch.setattr(mm, "load_models_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(mm, "synchronize", lambda: None)

    class Values(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("k", torch.empty(4, 8))

    state = dinkster_inference.model_state.ModelState()
    model = state.load(Values(), DEVICE)
    earlier = state.copy()
    state.load(Values(), DEVICE)
    a = Job()
    a.run(memory_reservations.current).place(weights={state.patcher: 1})

    # The job runs the model with the later values. Selecting the earlier ones is refused
    # before the later ones are read out of the model, which would end the job's use of them.
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        earlier.load(Values(), DEVICE)
    assert refused.value.reason == memory_reservations.MODEL_IN_USE and refused.value.temporary
    assert state.tensors is None and state.patcher.attachments["model_state"] is state._values
    # So is selecting the values the model has: whoever selects them goes on to write to them.
    same = state.copy()
    with pytest.raises(memory_reservations.AdmissionRefused):
        same.load(Values(), DEVICE)
    assert state.patcher.attachments["model_state"] is state._values

    a.end()
    assert same.load(Values(), DEVICE) is model and earlier.load(Values(), DEVICE) is model
    for selected in (state, same, earlier):
        selected.release()


def test_a_load_the_device_runs_out_of_memory_for_is_refused_with_the_error_as_its_cause(world):
    out_of_memory = torch.OutOfMemoryError("CUDA out of memory")
    for contended in (False, True):
        before, patcher = Patcher(world, 1 * GIB), Patcher(world, 4 * GIB)
        patcher.fits, patcher.error = 1 * GIB, out_of_memory
        a, b = Job(), Job()
        if contended:
            b.run(mm.load_models_gpu, [Patcher(world, 1 * GIB)], memory_required=1 * GIB)
        # The device says 10 GiB are free and has less: the load is admitted, has unloaded what
        # it may, and fails in the middle of the model.
        with pytest.raises(memory_reservations.DeviceExhausted) as refused:
            a.run(mm.load_models_gpu, [patcher, before], memory_required=1 * GIB)
        refusal = refused.value
        assert refusal.__cause__ is out_of_memory and mm.is_oom(refusal)
        assert (refusal.reason, refusal.device, refusal.requested, refusal.temporary) == (memory_reservations.EXHAUSTED, DEVICE, 4 * GIB, contended)
        # The model is off the device again, which is what `available` counts, and the job has
        # reserved nothing for the load. A model the load had loaded before stays, held by nobody.
        assert (patcher.loaded_size(), patcher.detached, refusal.available) == (0, 1, world.free())
        mine = a.run(memory_reservations.current)
        assert not mine.working and not len(mine.models) and before.loaded_size() == 1 * GIB
        assert all(loaded.model is not patcher for loaded in mm.current_loaded_models)
        # It loads once the device has the memory.
        patcher.fits = None
        a.run(mm.load_models_gpu, [patcher], memory_required=1 * GIB)
        assert patcher.loaded_size() == 4 * GIB
        a.end()
        b.end()
        mm.free_memory(1e30, DEVICE)

    # Another error is not read as exhaustion, and a caller with no job gets the error as it was.
    patcher = Patcher(world, 4 * GIB)
    patcher.fits, patcher.error = 1 * GIB, RuntimeError("CUDA error: out of memory")
    a = Job()
    with pytest.raises(RuntimeError) as raised:
        a.run(mm.load_models_gpu, [patcher], memory_required=1 * GIB)
    assert raised.value is patcher.error and patcher.detached == 0
    a.end()
    patcher.error = out_of_memory
    with pytest.raises(torch.OutOfMemoryError) as raised:
        mm.load_models_gpu([patcher], memory_required=1 * GIB)
    assert raised.value is out_of_memory and patcher.detached == 0
    patcher.detach()


@pytest.mark.parametrize("guard", [memory_reservations.exclusive, memory_reservations.executing])
def test_a_module_no_patcher_wraps_is_one_jobs_alone_for_a_block(world, guard):
    module = torch.nn.Linear(2, 2)
    a, b = Job(), Job()

    def alone(then=lambda: None, guard=guard):
        with guard((), places=[module, module]):
            then()

    def fails():
        # Another job, and a caller with no job, is told while the first moves, runs or copies it.
        for use in (b.run, contextvars.Context().run):
            for other_guard in (memory_reservations.exclusive, memory_reservations.executing):
                with pytest.raises(memory_reservations.AdmissionRefused, match="^Linear is") as refused:
                    use(alone, guard=other_guard)
                assert (refused.value.reason, refused.value.device, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, None, True)
        # The job's own blocks are not refused, and a model loads beside it.
        alone()
        b.run(mm.load_models_gpu, [Patcher(world, 1 * GIB)], memory_required=1 * GIB)
        raise RuntimeError("the forward failed")

    with pytest.raises(RuntimeError, match="the forward failed"):
        a.run(alone, fails)
    # The block was left by an error: the module is the next job's, and a caller's with no job.
    b.run(alone)
    alone()
    assert memory_reservations._JOBS == [a.run(memory_reservations.current), b.run(memory_reservations.current)]
    a.end()
    b.end()


class StateOwner:
    """The patcher of the model whose states are selected: what a state is given as its owner."""

    def __init__(self):
        self.model, self.parent, self.attachments = torch.nn.Identity(), None, {}

    def get_attachment(self, key):
        return self.attachments.get(key)

    def set_attachments(self, key, value):
        self.attachments[key] = value


class StateValues(torch.nn.Module):
    def __init__(self, before=lambda: None):
        super().__init__()
        self.register_buffer("k", torch.empty(4))
        self.before = before

    def state_dict(self, *arguments, **named):
        before, self.before = self.before, lambda: None
        before()
        return super().state_dict(*arguments, **named)


@pytest.mark.parametrize("selects", ["the first model", "other values", "the values in the model"])
def test_no_other_job_selects_a_model_state_while_one_is_selected(world, selects):
    cpu = torch.device("cpu")
    owner = StateOwner()

    def state(value):
        made = dinkster_inference.model_state.ModelState({"k": torch.full((4,), float(value))})
        made.owner = owner
        return made

    if selects == "the first model":
        first, second, values = state(1), state(2), (1, 2)
    else:
        start = state(0)
        start.load(StateValues(), cpu)
        first, second, values = (state(1), state(2), (1, 2)) if selects == "other values" else (start.copy(), start.copy(), (0, 0))
    reached, resume = threading.Event(), threading.Event()

    def held_up():
        reached.set()
        assert resume.wait(10)

    a, b, selected, into = Job(), Job(), [], second.patcher
    selecting = threading.Thread(target=lambda: selected.append(a.run(first.load, StateValues(held_up), cpu)))
    selecting.start()
    assert reached.wait(10)
    # One job has looked at what is attached to the owner and is putting its values there. Another
    # that selected now would make a second model, or have its values replaced in the model it runs.
    with pytest.raises(memory_reservations.AdmissionRefused, match="another job's alone") as refused:
        b.run(second.load, StateValues(), cpu)
    assert refused.value.reason == memory_reservations.MODEL_IN_USE and refused.value.temporary
    assert second.patcher is into and second.tensors["k"].tolist() == [values[1]] * 4
    # A model the selection has nothing to do with loads meanwhile.
    b.run(mm.load_models_gpu, [Patcher(world, 1 * GIB)], memory_required=1 * GIB)
    resume.set()
    selecting.join(10)
    model = first.patcher.model
    assert selected == [model] and owner.attachments["model_state_model"][1] is first.patcher
    assert model.k.tolist() == [values[0]] * 4 and first.patcher.attachments["model_state"] is first._values

    # The first job goes on to run the model, and its values stay in it until the job ends.
    with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job"):
        b.run(second.load, StateValues(), cpu)
    assert model.k.tolist() == [values[0]] * 4 and first.patcher.attachments["model_state"] is first._values
    a.end()
    assert b.run(second.load, StateValues(), cpu) is model and model.k.tolist() == [values[1]] * 4
    b.end()

    # A selection that fails gives up what it had to itself, and its job holds nothing by it.
    def fails():
        raise RuntimeError("the values cannot be read")

    other = StateOwner()
    c = Job()
    for value in (3, 4):  # before the owner has a model, and with one attached
        failed, next = state(value), state(value + 2)
        failed.owner = next.owner = other
        with pytest.raises(RuntimeError, match="the values cannot be read"):
            c.run(failed.load, StateValues(fails), cpu)
        d = Job()
        assert d.run(next.load, StateValues(), cpu).k.tolist() == [value + 2] * 4
        d.end()
    c.end()
    for made in (first, second, next):
        made.release()


def test_a_model_state_is_not_selected_under_another_run_of_its_job(world):
    cpu = torch.device("cpu")
    owner = StateOwner()

    def state(value):
        made = dinkster_inference.model_state.ModelState({"k": torch.full((4,), float(value))})
        made.owner = owner
        return made

    start = state(0)
    model = start.load(StateValues(), cpu)
    a = Job()
    beside = a.run(contextvars.copy_context)
    run = contextlib.ExitStack()
    a.run(run.enter_context, memory_reservations.executing([start.patcher]))

    # The job runs the model. Another context of the job, which is not part of that run, would
    # replace the values the run computes with: it is refused before it has read or changed any.
    second = state(2)
    with pytest.raises(memory_reservations.AdmissionRefused, match="another run of this job") as refused:
        beside.run(second.load, StateValues(), cpu)
    assert refused.value.reason == memory_reservations.MODEL_IN_USE and refused.value.temporary
    assert model.k.tolist() == [0] * 4 and start.patcher.attachments["model_state"] is start._values
    assert second.tensors["k"].tolist() == [2] * 4 and owner.attachments["model_state_model"][1] is start.patcher
    # The run selects for itself, from its own context and from one copied from it.
    third = state(3)
    assert a.run(contextvars.copy_context).run(third.load, StateValues(), cpu) is model and model.k.tolist() == [3] * 4
    # Once the run is over, the model is the other context's to select into.
    a.run(run.close)
    assert beside.run(second.load, StateValues(), cpu) is model and model.k.tolist() == [2] * 4
    a.end()
    for made in (start, second, third):
        made.release()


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

    with pytest.raises(memory_reservations.AdmissionRefused, match="other patches") as refused:
        b.run(mm.load_models_gpu, [other], memory_required=1 * GIB)
    assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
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
    job = b.run(memory_reservations.current)

    # A share that does not fit a device on which no other job has a claim is refused for all
    # devices, and not as something to wait for: the caller plans again.
    scratch = Scratch(world, 4 * GIB, device=OTHER)
    with pytest.raises(memory_reservations.AdmissionRefused, match="no other job has a claim") as refused:
        job.place(working={DEVICE: 2 * GIB, OTHER: 7 * GIB})
    assert (refused.value.device, refused.value.available, refused.value.temporary) == (OTHER, 6 * GIB, False)
    assert memory_reservations.reserved(DEVICE) == 0
    del scratch

    a.run(memory_reservations.current).place(working={OTHER: 7 * GIB})
    # A load over both devices that one of them refuses loads and reserves on neither.
    plain = [Patcher(world, 1 * GIB), Patcher(world, 1 * GIB, device=OTHER)]
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        b.run(mm.load_models_gpu, plain, memory_required=4 * GIB)
    assert refused.value.device == OTHER and [patcher.loaded_size() for patcher in plain] == [0, 0]
    assert memory_reservations.reserved(DEVICE) == 0

    with pytest.raises(memory_reservations.AdmissionRefused, match="cuda:1 has 3072 MiB .* needs 4096 MiB"):
        job.place(working={DEVICE: 2 * GIB, OTHER: 1 * GIB}, weights={near: 3 * GIB, far: 3 * GIB})
    assert memory_reservations.reserved(DEVICE) == 0, "the device that had room is not reserved either"

    job.place(working={DEVICE: 2 * GIB, OTHER: 0}, weights={near: 3 * GIB, far: 3 * GIB})
    assert (memory_reservations.reserved(DEVICE), memory_reservations.reserved(OTHER)) == (5 * GIB, 10 * GIB)
    a.end()
    b.end()


def test_a_load_reserves_no_working_memory_where_the_job_said_its_copy_runs_nothing(world):
    # A model spread over two devices whose every block the first device keeps: the copy on the
    # second holds nothing and runs nothing. The load asks for one figure of working memory.
    near, far = Patcher(world, 6 * GIB, dynamic=True), Patcher(world, 6 * GIB, device=OTHER, dynamic=True)

    def reserved_there():
        return memory_reservations.reserved(OTHER)

    # Keeping nothing of a model on a device does not say that nothing runs there: the load
    # reserves its working memory on both devices, as a load that states nothing does.
    unsaid = Job()
    unsaid.run(memory_reservations.current).place(working={DEVICE: 3 * GIB, OTHER: 0}, weights={near: 6 * GIB, far: 0})
    unsaid.run(mm.load_models_gpu, [near, far], memory_required=3 * GIB)
    assert reserved_there() == 3 * GIB
    unsaid.end()

    # Said of the copy, the load takes nothing on the second device: it reserves no working
    # memory there and unloads nothing to have it.
    resting = Patcher(world, 8 * GIB, device=OTHER)
    mm.load_models_gpu([resting])
    a, b = Job(), Job()
    job = a.run(memory_reservations.current)
    job.place(working={DEVICE: 3 * GIB}, weights={near: 6 * GIB, far: 0}, idle=[far])
    a.run(mm.load_models_gpu, [near, far], memory_required=3 * GIB)
    assert reserved_there() == 0 and b.run(memory_reservations.reserved, DEVICE) == 9 * GIB
    assert resting.loaded_size() == 8 * GIB
    # The second device is another job's to fill, and the copy on it is still the first job's.
    busy = Patcher(world, 1 * GIB, device=OTHER)
    b.run(mm.load_models_gpu, [busy], memory_required=8 * GIB)
    assert busy.loaded_size() == 1 * GIB
    with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job"):
        b.run(mm.unload_model_and_clones, far)
    a.run(mm.load_models_gpu, [near, far], memory_required=3 * GIB)  # asks nothing of the full device

    # A model the job said nothing of runs there: a load that brings one needs all its working
    # memory on that device, and does not have it beside the other job.
    also = Patcher(world, 1 * GIB, device=OTHER)
    with pytest.raises(memory_reservations.AdmissionRefused, match="cuda:1 has 1024 MiB .* of working memory") as refused:
        a.run(mm.load_models_gpu, [near, far, also], memory_required=3 * GIB)
    assert (refused.value.device, refused.value.temporary, also.loaded_size()) == (OTHER, True, 0)

    # The job plans again and gives the second device blocks. The share it states there can be
    # no more than is left, and the copy is no longer one that runs nothing: the load asks for
    # all its working memory there and is refused, however little the share said.
    job.place(working={DEVICE: 3 * GIB, OTHER: 1 * GIB}, weights={near: 3 * GIB, far: 0})
    with pytest.raises(memory_reservations.AdmissionRefused, match="cuda:1 has 1024 MiB .* of working memory") as refused:
        a.run(mm.load_models_gpu, [near, far], memory_required=3 * GIB)
    assert (refused.value.device, refused.value.temporary) == (OTHER, True)
    b.end()
    a.run(mm.load_models_gpu, [near, far], memory_required=3 * GIB)
    assert reserved_there() == 3 * GIB
    a.end()


def test_a_device_is_claimed_where_a_job_holds_a_model_and_reserves_nothing(world):
    # A job runs nothing on the second device and has its copy there whole: no byte of the
    # device is reserved, and the model stays. 4 GiB that nobody says are in use as well.
    held, mine = Patcher(world, 4 * GIB, device=OTHER), Patcher(world, 1 * GIB, device=OTHER, dynamic=True)
    a, b = Job(), Job()
    a.run(memory_reservations.current).place(weights={held: 4 * GIB}, idle=[held])
    a.run(mm.load_models_gpu, [held], memory_required=3 * GIB)
    scratch = Scratch(world, 4 * GIB, OTHER)
    assert b.run(memory_reservations.reserved, OTHER) == 0 and b.run(memory_reservations.unreserved, OTHER, True) == 2 * GIB
    assert b.run(memory_reservations.claimed, OTHER) and not b.run(memory_reservations.claimed, DEVICE)
    assert not a.run(memory_reservations.claimed, OTHER), "a job's own claim is not another job's"
    # A load there is checked for its working memory, whatever lesser share the job stated:
    # a caller that plans a share states it whole on a claimed device, and is refused then.
    other = b.run(memory_reservations.current)
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        other.place(working={OTHER: 3 * GIB}, weights={mine: 0})
    assert (refused.value.reason, refused.value.temporary) == (memory_reservations.PLACEMENT, True)
    other.place(working={OTHER: 2 * GIB}, weights={mine: 0})
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        b.run(mm.load_models_gpu, [mine], memory_required=3 * GIB)
    assert (refused.value.reason, refused.value.temporary) == (memory_reservations.WORKING_MEMORY, True)
    a.end()
    # Nobody has a claim: the same load is sized as without jobs and unloads what it needs.
    assert not b.run(memory_reservations.claimed, OTHER)
    b.run(mm.load_models_gpu, [mine], memory_required=3 * GIB)
    assert held.loaded_size() < 4 * GIB
    b.end()
    del scratch


def test_a_job_is_admitted_once_for_a_share_and_checked_whole_for_more(world):
    part, control, larger = Patcher(world, 8 * GIB, dynamic=True), Patcher(world, 1 * GIB), Patcher(world, 1 * GIB)
    a, b, c = Job(), Job(), Job()
    other = b.run(memory_reservations.current)
    other.place(working={DEVICE: 5 * GIB})
    job = a.run(memory_reservations.current)
    job.place(working={DEVICE: 4 * GIB})

    # The job has allocated none of its 4 GiB, and 5 GiB are not the other job's. More working
    # memory is checked whole, and so is the working memory beside weights that are to come:
    # 2 GiB more of either do not fit, though 2 GiB are less than the 5.
    with pytest.raises(memory_reservations.AdmissionRefused, match="has 5120 MiB .* needs 6144 MiB") as refused:
        job.place(working={DEVICE: 6 * GIB})
    assert refused.value.reason == memory_reservations.PLACEMENT and refused.value.temporary
    with pytest.raises(memory_reservations.AdmissionRefused, match="has 5120 MiB .* needs 6144 MiB"):
        job.place(weights={part: 2 * GIB})
    assert b.run(memory_reservations.reserved, DEVICE) == 4 * GIB, "a refusal reserves nothing"
    job.place(weights={part: 1 * GIB})
    assert b.run(memory_reservations.reserved, DEVICE) == 4 * GIB + 1 * GIB

    # The job allocates 3 GiB. What it was admitted for it is not asked again, in a placement
    # or in a load made during its forward, which is sized from what is left.
    allocated = Scratch(world, 3 * GIB)
    assert a.run(memory_reservations.unreserved, DEVICE) == 2 * GIB
    job.place(working={DEVICE: 4 * GIB}, weights={part: 1 * GIB})
    a.run(mm.load_models_gpu, [control], memory_required=2 * GIB)
    assert control.loads == 1 and world.free() >= 5 * GIB, "the other job can still allocate what it reserved"
    # A load that needs more working memory than that is checked for all of it.
    with pytest.raises(memory_reservations.AdmissionRefused, match="has 2048 MiB") as refused:
        a.run(mm.load_models_gpu, [larger], memory_required=5 * GIB)
    assert refused.value.reason == memory_reservations.WORKING_MEMORY and larger.loads == 0

    # The other job allocates all it reserved, which is then counted twice: there is less than
    # no room. The job still has its share, and a job that comes now has none.
    theirs = Scratch(world, 5 * GIB)
    assert world.free() == 2 * GIB and a.run(memory_reservations.unreserved, DEVICE) == 0
    job.place(working={DEVICE: 4 * GIB})
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        c.run(memory_reservations.current).place(working={DEVICE: 1 * GIB})
    assert (refused.value.requested, refused.value.available, refused.value.temporary) == (1 * GIB, 0, True)

    # A placement that one device refuses reserves on none, whichever device is checked first.
    for working in ({DEVICE: 4 * GIB, OTHER: 11 * GIB}, {OTHER: 1 * GIB, DEVICE: 6 * GIB}):
        with pytest.raises(memory_reservations.AdmissionRefused):
            job.place(working=working)
        assert memory_reservations.reserved(OTHER) == 0 and b.run(memory_reservations.reserved, DEVICE) == 4 * GIB + 1 * GIB
    del allocated, theirs
    for ended in (a, b, c):
        ended.end()


@pytest.mark.parametrize("weights_first", [False, True])
def test_a_load_admitted_for_its_minimum_reserves_no_more_than_the_device_has_for_it(world, monkeypatch, weights_first):
    first, second = Job(), Job()
    first.run(lambda: memory_reservations.current().place(working={DEVICE: 6 * GIB}))
    # Sampling asks for the memory of its whole batch and names the least it can run with.
    if not weights_first:
        # 10 GiB, 6 GiB of them the first job's, 1 GiB of weights: 3 GiB of the 5 GiB asked for are there.
        model, share = Patcher(world, GIB), 3 * GIB
    else:
        # A load that gives weights part of the minimum leaves less than it: the job was admitted for the minimum.
        monkeypatch.setattr(mm, "MIN_WEIGHT_MEMORY_RATIO", 0.9)
        model, share = Patcher(world, 8 * GIB), 2 * GIB
    second.run(mm.load_models_gpu, [model], memory_required=5 * GIB, minimum_memory_required=2 * GIB)
    assert first.run(memory_reservations.reserved, DEVICE) == share
    if not weights_first:
        # The first job can still spend what it was admitted for.
        assert model.loaded_size() == GIB and first.run(memory_reservations.spendable, DEVICE, world.free()) == 6 * GIB
    else:
        assert world.free() - 6 * GIB < share
    # The rest of what it asked for was never there, so it is not a share the job was admitted for.
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        second.run(lambda: memory_reservations.current().place(working={DEVICE: 5 * GIB}))
    assert refused.value.reason == memory_reservations.PLACEMENT
    first.end()
    second.end()


def test_a_job_that_plans_again_states_less_of_a_model_for_a_device(world):
    model = Patcher(world, 7 * GIB, dynamic=True)
    a = Job()
    job = a.run(memory_reservations.current)
    job.place(working={DEVICE: 2 * GIB}, weights={model: 7 * GIB})
    assert memory_reservations.reserved(DEVICE) == 2 * GIB + 7 * GIB

    # What a job states for a patcher replaces what it stated before: 4 GiB of working memory
    # beside 6 GiB of the model fit a device of 10, where the 7 GiB it stated first would not.
    job.place(working={DEVICE: 4 * GIB}, weights={model: 6 * GIB})
    assert memory_reservations.reserved(DEVICE) == 4 * GIB + 6 * GIB
    with pytest.raises(memory_reservations.AdmissionRefused, match="has 10240 MiB .* needs 11264 MiB"):
        job.place(weights={model: 7 * GIB})
    assert memory_reservations.reserved(DEVICE) == 4 * GIB + 6 * GIB
    a.end()


def test_pages_an_allocation_leaves_are_room_only_once_a_load_has_unloaded_them(world):
    writable, loading = Patcher(world, 6 * GIB, dynamic=True), Patcher(world, 1 * GIB, dynamic=True)
    mm.load_models_gpu([writable])
    writable.model.staged = 6 * GIB
    a = Job()
    # Pages AIMDO placed give way to an allocation, and a job counts them as room.
    assert world.free() == 4 * GIB and a.run(memory_reservations.unreserved, DEVICE) == 10 * GIB
    assert a.run(memory_reservations.spendable, DEVICE, 4 * GIB, 6 * GIB) == 10 * GIB

    # So are a writable model's, where its library says that it saves them itself when an
    # allocation takes them.
    writable.model.comfy_writable = True
    writable.model.dynamic_vbars = {DEVICE: types.SimpleNamespace(evicted_by_allocations=lambda: True)}
    assert a.run(memory_reservations.unreserved, DEVICE) == 10 * GIB
    assert a.run(memory_reservations.spendable, DEVICE, 4 * GIB, 6 * GIB) == 10 * GIB

    # Those that only the model's page-out callback can save an allocation leaves, and where
    # the library cannot say which it is, nothing confirms that an allocation would get them.
    # Either way they are room for a plan, since a load unloads them, and for nothing else.
    for vbar in (types.SimpleNamespace(evicted_by_allocations=lambda: False), types.SimpleNamespace()):
        writable.model.dynamic_vbars = {DEVICE: vbar}
        assert a.run(memory_reservations.unreserved, DEVICE) == 4 * GIB
        assert a.run(memory_reservations.unreserved, DEVICE, unloadable=True) == 10 * GIB
        # A library that says so leaves those pages out of its count; one that cannot say counts them.
        counted = 0 if hasattr(vbar, "evicted_by_allocations") else 6 * GIB
        assert a.run(memory_reservations.spendable, DEVICE, 4 * GIB, counted) == 4 * GIB

    # A load that needs 5 GiB of working memory is short of what is free, and only those pages
    # can make it up. The load unloads as many as it needs before it counts on them.
    a.run(mm.load_models_gpu, [loading], memory_required=5 * GIB)
    needed = 1.1 * GIB + 5 * GIB + mm.extra_reserved_memory()
    assert world.free() >= needed and writable.model.staged == 10 * GIB - math.ceil(needed)
    a.end()

    # Under another job that runs the writable model they are not unloaded, and the load is refused.
    b, c = Job(), Job()
    b.run(mm.load_models_gpu, [writable], memory_required=1 * GIB)
    placed = writable.model.staged
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        c.run(mm.load_models_gpu, [Patcher(world, 1 * GIB, dynamic=True)], memory_required=7 * GIB)
    assert refused.value.temporary and writable.model.staged == placed
    b.end()
    c.end()


@pytest.mark.parametrize("library_says", [True, False])
def test_weights_that_give_way_are_spent_beside_pages_an_allocation_leaves(world, library_says):
    left, gives = Patcher(world, 3 * GIB, dynamic=True), Patcher(world, 2 * GIB, dynamic=True)
    mm.load_models_gpu([left, gives])
    left.model.staged, gives.model.staged, left.model.comfy_writable = 3 * GIB, 2 * GIB, True
    counted = 5 * GIB  # a library that cannot say which pages an allocation takes counts every page
    if library_says:
        left.model.dynamic_vbars = {DEVICE: types.SimpleNamespace(evicted_by_allocations=lambda: False)}
        gives.model.dynamic_vbars = {DEVICE: types.SimpleNamespace(evicted_by_allocations=lambda: True)}
        counted = 2 * GIB  # and one that says leaves out those it leaves
    # 5 GiB free and 2 GiB that give way, whichever library counted them.
    assert memory_reservations.spendable(DEVICE, world.free(), counted) == 7 * GIB
    # Under another job that holds the model they are that job's, whichever library counted them.
    holder = Job()
    holder.run(mm.load_models_gpu, [gives])
    assert memory_reservations.spendable(DEVICE, world.free(), counted) == 5 * GIB - memory_reservations.reserved(DEVICE)
    holder.end()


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

    # Of 5 GiB on the device, the 2 GiB beyond the part give way to the job's own allocations.
    # To other jobs none of a model in use gives way.
    part.model.staged = 5 * GIB
    assert memory_reservations.reserved(DEVICE) == 2 * GIB
    assert a.run(memory_reservations.unreserved, DEVICE) == world.free() + 2 * GIB
    assert world.free() < 2 * GIB and memory_reservations.unreserved(DEVICE) == 0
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
            except memory_reservations.AdmissionRefused:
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


def test_a_job_lasts_until_its_blocks_are_left_and_its_device_work_has_run(world, monkeypatch):
    seen, waits = {}, []
    joined, leave, draining, finish = (threading.Event() for _ in range(4))
    monkeypatch.setattr(memory_reservations, "thread_streams",
                        lambda devices: {(device, threading.get_ident()): None for device in devices})
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {(device, "library"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Mark(stream) for stream in streams])

    def work_done(marks):
        if marks:
            waits.append((sorted((mark.stream for mark in marks), key=str), memory_reservations.reserved(DEVICE)))
            draining.set()
            finish.wait(10)

    monkeypatch.setattr(memory_reservations, "work_done", work_done)

    def rank(job):
        seen["apart"] = memory_reservations.reserved(DEVICE)
        with job.attach():
            seen["joined"] = memory_reservations.reserved(DEVICE)
            job.queues_on(types.SimpleNamespace(device=DEVICE, cuda_stream="peer"))
            joined.set()
            leave.wait()

    async def stage():
        with memory_reservations.job() as job:
            with memory_reservations.job() as inner:
                assert inner is job
            job.place(working={DEVICE: 4 * GIB})
            await asyncio.sleep(0)
            # After an await, and in a task and a thread that run in a copy of the context.
            assert memory_reservations.current() is job
            assert await asyncio.create_task(asyncio.to_thread(memory_reservations.current)) is job
            thread = threading.Thread(target=rank, args=(job,))
            thread.start()
            joined.wait()
            return job, thread, contextvars.copy_context()

    job, thread, context = asyncio.run(stage())
    try:
        # The block that opened the job is left; a thread that joined it is still in it.
        assert memory_reservations.reserved(DEVICE) == 4 * GIB and not waits
        leave.set()
        assert draining.wait(10)
        # Every block has left. The job waits for what each block queued on its thread's stream, and
        # for the library's streams and the stream it named, and has what it reserved meanwhile.
        streams = [(DEVICE, threading.get_ident()), (DEVICE, thread.ident), (DEVICE, "library"), (DEVICE, "peer")]
        assert waits == [(sorted(streams, key=str), 4 * GIB)]
        assert seen == {"apart": 4 * GIB, "joined": 0}

        # Nothing joins it while it waits, so no work is queued for it that the wait has missed. A
        # context that still carries it opens a job of its own.
        def later():
            with memory_reservations.job() as mine:
                return mine

        with pytest.raises(RuntimeError, match="ended"):
            job.attach().__enter__()
        with pytest.raises(RuntimeError, match="ended"):
            job.place(working={DEVICE: GIB})
        assert context.run(memory_reservations.current) is None and context.run(later) is not job
        assert memory_reservations.reserved(DEVICE) == 4 * GIB
    finally:
        leave.set()
        finish.set()
        thread.join()
    assert memory_reservations.reserved(DEVICE) == 0

    # A job that fails keeps what it reserved until its work has run, too.
    with pytest.raises(RuntimeError, match="failed"):
        with memory_reservations.job() as failing:
            failing.place(working={DEVICE: 2 * GIB})
            raise RuntimeError("failed")
    assert waits[1] == (sorted(streams[::2], key=str), 2 * GIB) and memory_reservations.reserved(DEVICE) == 0


def test_a_job_waits_for_every_block_that_left_on_a_stream_they_share(world, monkeypatch):
    order, waits = itertools.count(), []
    attached, leave, marked_early, go_on = (threading.Event() for _ in range(4))
    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {(device, "shared"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(memory_reservations, "work_done", lambda marks: waits.append(sorted(mark.stream for mark in marks)))

    def marked(streams):
        marks = [Mark(next(order)) for _ in streams]
        if marks and threading.current_thread() is early:
            marked_early.set()
            go_on.wait(10)
        return marks

    monkeypatch.setattr(memory_reservations, "marked", marked)

    def work(job, until=None):
        with job.attach():
            attached.set()
            if until is not None:
                until.wait(10)

    with memory_reservations.job() as job:
        job.place(working={DEVICE: GIB})
        early = threading.Thread(target=work, args=(job, leave))
        early.start()
        attached.wait(10)
    # One thread marks the end of its work and is held up before the job knows of it. Another
    # queues more on the stream after that, marks its end and has left when the first goes on.
    leave.set()
    assert marked_early.wait(10)
    late = threading.Thread(target=work, args=(job,))
    late.start()
    late.join()
    go_on.set()
    early.join()
    # The mark that came to the job last is the earlier one, and the job waited for the later one too.
    assert waits == [[0, 1, 2]]


class Unfinished:
    """The end of work that the device does not get to: asking it, or waiting for it, fails."""

    def __init__(self, asked=False):
        self.asked = asked

    def query(self):
        if self.asked:
            raise RuntimeError("query failed")
        return False

    def synchronize(self):
        raise RuntimeError("wait failed")


@pytest.fixture
def devices(monkeypatch):
    """Devices that are waited for whole, of which those in `lost` do not answer. At the moment
    one is closed, another thread calls `contend` with it, if the lock is free for a thread to
    do that; `admitted` says where it was not refused."""
    devices = types.SimpleNamespace(lost=set(), waited=[], locked=[], contend=None, closed=[], admitted=[])
    close = memory_reservations.quarantine

    def closes(lost, error):
        def contends():
            if devices.contend is not None and memory_reservations.LOCK.acquire(blocking=False):
                try:
                    devices.contend(lost)
                    devices.admitted.extend(lost)
                except memory_reservations.AdmissionRefused:
                    pass
                finally:
                    memory_reservations.LOCK.release()

        other = threading.Thread(target=contends)
        other.start()
        other.join()
        devices.closed.extend(lost)
        close(lost, error)

    def synchronize(device):
        devices.waited.append(device)
        def take():
            # Another thread takes the lock while this one waits.
            free = memory_reservations.LOCK.acquire(timeout=0.2)
            devices.locked.append(not free)
            if free:
                memory_reservations.LOCK.release()

        other = threading.Thread(target=take)
        other.start()
        other.join()
        if device in devices.lost:
            raise RuntimeError("device lost")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(memory_reservations, "quarantine", closes)
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {})
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {(device, "library"): None for device in devices})
    return devices


@pytest.mark.parametrize("lost", [False, True])
def test_a_job_whose_wait_fails_ends_where_every_device_answers_and_never_where_one_does_not(world, devices, monkeypatch, lost):
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Unfinished() for _ in streams])
    devices.lost = {DEVICE} if lost else set()
    devices.contend = lambda closed: mm.load_models_gpu([Patcher(world, GIB, device=closed[0])], memory_required=0)
    model, released = Patcher(world, 2 * GIB), []
    alive = weakref.ref(model)
    with pytest.raises(RuntimeError, match="wait failed"):
        with memory_reservations.job() as job:
            mm.load_models_gpu([model], memory_required=3 * GIB)
            job.place(working={OTHER: GIB})
            job.on_release(lambda: released.append(memory_reservations.reserved(DEVICE)))
            assert not devices.waited, "devices are waited for whole after an error only"
    # Every device of the job was waited for, the second after the first had failed, outside the lock.
    assert devices.waited == [DEVICE, OTHER] and devices.locked == [False, False]
    module = model.model
    newcomer = Patcher(world, GIB)
    if not lost:
        # The work has run after all: the job released what it was to, with its claims still there,
        # and ended as any other. The first error was raised.
        assert released == [3 * GIB] and not memory_reservations._JOBS
        assert memory_reservations.reserved(DEVICE) == 0 and memory_reservations.quarantined(DEVICE) is None
        mm.load_models_gpu([newcomer], memory_required=9 * GIB)
        return
    try:
        # Nothing says the work has run. The job keeps what it reserved and its model, releases nothing
        # and is not joined; the model outlives its caller.
        assert not released and not job.active() and memory_reservations._JOBS == [job]
        assert (memory_reservations.reserved(DEVICE), memory_reservations.reserved(OTHER)) == (3 * GIB, GIB)
        assert memory_reservations.held(module)
        with pytest.raises(memory_reservations.AdmissionRefused):
            mm.unload_model_and_clones(model)
        assert mm.free_memory(1e30, DEVICE) == [] and model.loaded_size() == 2 * GIB
        del model
        gc.collect()
        assert alive() is not None and alive().loaded_size() == 2 * GIB
        # The device that did not answer is closed to jobs and to callers without one. The other is not.
        assert str(memory_reservations.quarantined(DEVICE)) == "device lost" and memory_reservations.quarantined(OTHER) is None
        # It was closed in the step that said the job never ends: nobody loaded there in between.
        assert devices.closed == [DEVICE] and not devices.admitted
        monkeypatch.setattr(memory_reservations, "marked", lambda streams: [])
        for attempt, jobs in ((lambda mine: mm.load_models_gpu([newcomer], memory_required=0), contextlib.nullcontext),
                              (lambda mine: mm.load_models_gpu([newcomer], memory_required=0), memory_reservations.job),
                              (lambda mine: mine.place(working={OTHER: 1, DEVICE: 1}), memory_reservations.job)):
            with pytest.raises(memory_reservations.AdmissionRefused) as refused, jobs() as mine:
                attempt(mine)
            assert (refused.value.reason, refused.value.device, refused.value.temporary) == (
                memory_reservations.DEVICE_UNPROVEN, DEVICE, False)
            assert refused.value.__cause__ is memory_reservations.quarantined(DEVICE)
        assert newcomer.loads == 0 and memory_reservations.reserved(OTHER) == GIB
        with memory_reservations.job() as beside:
            beside.place(working={OTHER: 2 * GIB})
    finally:
        memory_reservations._JOBS.clear()


@pytest.mark.parametrize("cleanup", ["mark", "release"])
@pytest.mark.parametrize("body_fails", [False, True])
@pytest.mark.parametrize("inside_except", [False, True])
def test_job_cleanup_reports_its_own_failure_during_a_handled_exception(world, monkeypatch, cleanup, body_fails, inside_except):
    body_error = ValueError("body failed")
    cleanup_error = RuntimeError("cleanup failed")
    cleaned = []

    def fails(*arguments):
        cleaned.append(True)
        raise cleanup_error

    if cleanup == "mark":
        monkeypatch.setattr(memory_reservations, "marked", fails)

    def attempt():
        with memory_reservations.job() as job:
            if cleanup == "release":
                job.on_release(fails)
            if body_fails:
                raise body_error

    with pytest.raises(ValueError if body_fails else RuntimeError) as raised:
        if inside_except:
            try:
                raise LookupError("previous attempt failed")
            except LookupError:
                attempt()
        else:
            attempt()
    assert raised.value is (body_error if body_fails else cleanup_error)
    assert cleaned and not memory_reservations._JOBS


@pytest.mark.parametrize("failure", [None, "forward", "mark", "event", "device"])
def test_same_model_execution_is_excluded_until_completion_is_proven(world, devices, monkeypatch, request, failure):
    patcher = Patcher(world, 2 * GIB)
    clone = Patcher(world, 2 * GIB, module=patcher.model)
    unrelated = Patcher(world, GIB, device=OTHER)
    waiting, release = threading.Event(), threading.Event()
    owner, errors, runs, waits, failed_forward = [], [], [], [], []
    stream_name = contextvars.ContextVar("test_stream", default="A")
    devices.lost = {DEVICE} if failure == "device" else set()
    if failure == "device":
        request.addfinalizer(memory_reservations._JOBS.clear)
    monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)

    def current_streams(devices):
        name = stream_name.get()
        return {(device, name): types.SimpleNamespace(wait_event=lambda mark: waits.append((name, mark)))
                for device in devices}

    monkeypatch.setattr(memory_reservations, "thread_streams", current_streams)
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {})

    class Completion:
        def __init__(self, key):
            self.key = key

        def query(self):
            return release.is_set() and failure not in ("event", "device")

        def synchronize(self):
            waiting.set()
            assert release.wait(10)
            if failure in ("event", "device"):
                raise RuntimeError("completion wait failed")

    def marked(streams):
        if failure == "mark" and failed_forward and threading.get_ident() in owner:
            raise RuntimeError("mark failed")
        return [Completion(key) for key in streams] if threading.get_ident() in owner else []

    monkeypatch.setattr(memory_reservations, "marked", marked)
    synchronize = torch.cuda.synchronize

    def prove_device(device):
        if failure == "mark":
            waiting.set()
            assert release.wait(10)
        synchronize(device)

    monkeypatch.setattr(torch.cuda, "synchronize", prove_device)

    def work():
        owner.append(threading.get_ident())
        try:
            with memory_reservations.job():
                sibling = contextvars.copy_context()
                # Same-stream scopes add no wait; a sibling on another stream must
                # order both execution and mutation before touching the model.
                for index in range(2):
                    with memory_reservations.executing([patcher]):
                        mm.load_models_gpu([patcher], memory_required=GIB)
                        runs.append(index)
                    assert not waits

                def other_stream():
                    stream_name.set("B")
                    with memory_reservations.exclusive([patcher]):
                        assert any(name == "B" for name, _ in waits)
                    waits.clear()
                    stream_name.set("C")
                    with memory_reservations.executing([patcher]):
                        assert any(name == "C" and mark.key == (DEVICE, "B") for name, mark in waits)
                        runs.append(2)
                        if failure in ("forward", "mark"):
                            failed_forward.append(True)
                            raise RuntimeError("forward failed")

                sibling.run(other_stream)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert waiting.wait(10)
        assert runs == [0, 1, 2]
        # Read-only joins of already loaded weights remain valid, including a clone.
        for selected in (patcher, clone):
            with memory_reservations.job():
                mm.load_models_gpu([selected], memory_required=0)
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                with memory_reservations.executing([selected]):
                    pytest.fail("a second job entered a forward before completion")
            assert refused.value.reason == memory_reservations.MODEL_IN_USE
        assert patcher.loaded_size() == 2 * GIB and patcher.model.patched_by == ()
        with memory_reservations.executing([unrelated]):
            mm.load_models_gpu([unrelated], memory_required=GIB)
        assert unrelated.loaded_size() == GIB
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive()
    assert [str(error) for error in errors] == ([] if failure is None else [
        "forward failed" if failure in ("forward", "mark") else "completion wait failed"])
    if failure == "device":
        try:
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                with memory_reservations.executing([clone]):
                    pytest.fail("unproven work lost same-model exclusion")
            assert refused.value.reason == memory_reservations.MODEL_IN_USE
            assert not refused.value.temporary
        finally:
            memory_reservations._JOBS.clear()
    else:
        with memory_reservations.executing([clone]):
            mm.load_models_gpu([clone], memory_required=0)


def test_work_that_a_block_could_not_mark_or_ask_about_is_proven_by_the_devices(world, devices, monkeypatch):
    released = []

    def unmarkable(streams):
        if streams and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("mark failed")
        return []

    def work(job):
        try:
            with job.attach():
                pass
        except RuntimeError as error:
            released.append(str(error))

    # A thread leaves the job and cannot mark its work. The marks the job waits for at its end leave
    # that work out, so they prove nothing, though the wait for them passes.
    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {(device, "thread"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "marked", unmarkable)
    with memory_reservations.job() as job:
        job.place(working={DEVICE: GIB})
        job.on_release(lambda: released.append("released"))
        thread = threading.Thread(target=work, args=(job,))
        thread.start()
        thread.join()
        assert released == ["mark failed"] and job.active()
    assert devices.waited == [DEVICE] and released == ["mark failed", "released"] and not memory_reservations._JOBS

    # Where the device does not answer either, the block that ends the job raises why.
    devices.lost = {DEVICE}
    with pytest.raises(RuntimeError, match="device lost"):
        with memory_reservations.job() as job:
            job.place(working={OTHER: GIB})
            job.queues_on(types.SimpleNamespace(device=DEVICE, cuda_stream="peer"))
            thread = threading.Thread(target=work, args=(job,))
            thread.start()
            thread.join()
    assert memory_reservations._JOBS == [job] and memory_reservations.quarantined(DEVICE) is not None
    memory_reservations._JOBS.clear()

    # A mark that cannot be asked whether it has happened is kept, and a block still leaves the job.
    devices.lost, devices.waited[:] = set(), []
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Unfinished(asked=True) for _ in streams][:1])
    with pytest.raises(RuntimeError, match="wait failed"):
        with memory_reservations.job() as job:
            job.place(working={OTHER: GIB})
            thread = threading.Thread(target=work, args=(job,))
            thread.start()
            thread.join()
            with job.attach():
                pass
    assert devices.waited == [OTHER] and not memory_reservations._JOBS


def test_a_refusal_that_only_a_job_that_never_ends_causes_is_not_temporary(world, devices, monkeypatch):
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Unfinished() for _ in streams])
    devices.lost = {DEVICE}
    model = Patcher(world, 2 * GIB, device=OTHER)
    with pytest.raises(RuntimeError, match="wait failed"):
        with memory_reservations.job() as kept:
            kept.place(working={DEVICE: GIB})
            mm.load_models_gpu([model], memory_required=3 * GIB)
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [])
    released, called = [], []
    try:
        # The device that answered stays open beside the 3 GiB and the model the job keeps there.
        clone = Patcher(world, 2 * GIB, module=model.model, patches=("other",), device=OTHER)
        large = Patcher(world, 4 * GIB, device=OTHER)
        large.fits, large.error = 1 * GIB, torch.OutOfMemoryError("CUDA out of memory")
        attempts = {memory_reservations.PLACEMENT: lambda: memory_reservations.current().place(working={OTHER: 6 * GIB}),
                    memory_reservations.EXHAUSTED: lambda: mm.load_models_gpu([large]),
                    memory_reservations.MODEL_IN_USE: lambda: mm.load_models_gpu([clone]),
                    "unload": lambda: mm.unload_model_and_clones(model)}

        def refused():
            temporary = {}
            for reason, attempt in attempts.items():
                with pytest.raises(memory_reservations.AdmissionRefused) as refusal:
                    attempt()
                assert refusal.value.reason == (memory_reservations.MODEL_IN_USE if reason == "unload" else reason)
                temporary[reason] = refusal.value.temporary
            return temporary

        ending = Job()
        with memory_reservations.job() as beside:
            beside.place(working={OTHER: 4 * GIB})
            # Waiting gives back nothing of what that job keeps, and a refusal it alone causes says so.
            assert not any(refused().values())
            # A job that ends and has a claim there too may give its share back. The model stays kept.
            ending.run(lambda: memory_reservations.current().place(working={OTHER: GIB}))
            assert refused() == {memory_reservations.PLACEMENT: True, memory_reservations.EXHAUSTED: True,
                                 memory_reservations.MODEL_IN_USE: False, "unload": False}
            ending.end()
    finally:
        memory_reservations._JOBS.clear()

    # Every resource a job was to release is released, also after one fails, before its claims go.
    def fails():
        called.append(memory_reservations.reserved(OTHER))
        raise RuntimeError("release failed")

    with pytest.raises(RuntimeError, match="release failed"):
        with memory_reservations.job() as job:
            job.place(working={OTHER: GIB})
            job.on_release(fails)
            job.on_release(lambda: released.append(memory_reservations.reserved(OTHER)))
    assert (called, released) == ([GIB], [GIB]) and memory_reservations.reserved(OTHER) == 0
    with pytest.raises(RuntimeError, match="ended"):
        job.on_release(fails)


@pytest.mark.parametrize("closed,target_device,neighbor_retained", [
    (DEVICE, DEVICE, False), (torch.device("cuda"), DEVICE, True),
    (None, DEVICE, True), (DEVICE, torch.device("cuda"), False),
])
@pytest.mark.parametrize("unload_all", [False, True])
@pytest.mark.parametrize("same_job", [False, True])
def test_quarantined_models_survive_cleanup_without_job_holds(world, monkeypatch, closed, target_device, neighbor_retained, unload_all, same_job):
    from dinkster_inference import graph_memory

    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    cpu = torch.device("cpu")
    devices = (target_device, OTHER, cpu)
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: devices)
    models = [Patcher(world, GIB, device=device) for device in (target_device, target_device, OTHER, cpu)]
    for model in models:
        loaded = mm.LoadedModel(model)
        loaded.model_load()
        mm.current_loaded_models.append(loaded)
    error = RuntimeError("capture completion unknown")
    graph_memory.quarantine(graph_memory.GraphState(), [closed], error, modules=models[:2])
    scope = memory_reservations.job() if same_job else contextlib.nullcontext()
    with scope:
        assert all(not memory_reservations.held(model.model) for model in models)
        if unload_all:
            mm.unload_all_models()
        else:
            for device in devices:
                mm.free_memory(1e30, device)
    for model, retained in zip(models, (True, True, neighbor_retained, False)):
        assert model.loaded_size() == (GIB if retained else 0)
        assert model.detached == (0 if retained else 1)
        assert any(loaded.model is model for loaded in mm.current_loaded_models) == retained


@pytest.mark.parametrize("source", ["graph", "admission"])
def test_a_device_closed_without_an_index_or_a_name_closes_every_device_it_may_be(world, devices, monkeypatch, source):
    from dinkster_inference import graph_memory

    any_cuda, cpu, other_kind, error = torch.device("cuda"), torch.device("cpu"), torch.device("mps"), RuntimeError("lost")
    closed = memory_reservations.quarantined

    def closes(*entries):
        monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
        monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
        if source == "graph":
            graph_memory.quarantine(graph_memory.GraphState(), entries, error)
        else:
            memory_reservations.quarantine(entries, error)
        for device in (DEVICE, OTHER, any_cuda, other_kind, None, cpu):
            if closed(device) is error:
                with pytest.raises(RuntimeError, match="unproven completion") as caught:
                    graph_memory.ensure_device_available(device)
                assert caught.value.__cause__ is error
            else:
                graph_memory.ensure_device_available(device)
        return [device for device in (DEVICE, OTHER, any_cuda, other_kind, None, cpu) if closed(device) is error]

    # A device closed by its index leaves a named peer open. The device without an index may be
    # it, and so may one nobody can name. The CPU queues nothing and is never closed.
    assert closes(OTHER, cpu) == [OTHER, any_cuda, None]
    mm.load_models_gpu([Patcher(world, GIB)])
    for patcher in (Patcher(world, GIB, device=OTHER), Patcher(world, GIB, device=any_cuda)):
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            mm.load_models_gpu([patcher])
        assert refused.value.reason == memory_reservations.DEVICE_UNPROVEN and refused.value.__cause__ is error
    # Closed without an index, it is every device of its kind.
    assert closes(any_cuda) == [DEVICE, OTHER, any_cuda, None]
    with pytest.raises(memory_reservations.AdmissionRefused, match="never shown"), memory_reservations.job() as mine:
        mine.place(working={DEVICE: GIB})
    # With a device nobody could name, or none named at all, nothing but the CPU is known to be healthy.
    assert closes(None) == closes() == [DEVICE, OTHER, any_cuda, other_kind, None]

    # A device is waited for although CUDA does not look initialized: work was queued, and a wait
    # that cannot be made shows nothing. Nor can a device of another kind, or one without a name.
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    devices.lost = {OTHER}
    assert list(memory_reservations.unfinished([cpu, DEVICE, other_kind, None])) == [other_kind, None]
    # Without an index every CUDA device is waited for, after one has failed too.
    devices.lost = {DEVICE}
    devices.waited.clear()
    assert list(memory_reservations.unfinished([any_cuda])) == [any_cuda] and devices.waited == [any_cuda, DEVICE, OTHER]
    devices.waited.clear()
    assert not mm.completion_fallback([any_cuda]) and devices.waited == [any_cuda, DEVICE, OTHER]
    devices.lost = set()
    assert not memory_reservations.unfinished([any_cuda, DEVICE, cpu])
    assert mm.completion_fallback([any_cuda, DEVICE, cpu])
    assert not mm.completion_fallback([None]) and mm.completion_fallback([cpu])
    # A job whose wait failed and whose device cannot be waited for is kept.
    devices.lost = {DEVICE}
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Unfinished() for _ in streams])
    with pytest.raises(RuntimeError, match="wait failed"):
        with memory_reservations.job() as job:
            job.place(working={DEVICE: GIB})
    assert memory_reservations._JOBS == [job] and str(closed(DEVICE)) == "device lost"
    memory_reservations._JOBS.clear()


def test_sampling_sizes_its_batches_without_what_other_jobs_reserved_and_hold(world, monkeypatch):
    # Dynamic weights are evicted when an allocation needs their place, and a model
    # counts those of its device as memory for its batches.
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    # What is reserved is counted the same where jobs may use a device at the same time.
    monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
    monkeypatch.setattr(dinkster_aimdo.model_vbar, "vbars_analyze", lambda index=None: sum(
        module.staged for module, on in world.modules.items() if on == SAMPLED))
    mine, theirs = (Patcher(world, size, device=SAMPLED, dynamic=True) for size in (4 * GIB, 2 * GIB))
    conds = [[{"model_conds": {}, "uuid": 1}], [{"model_conds": {}, "uuid": 2}]]
    ones = torch.ones(1, device=SAMPLED)
    # Sampling runs two conds at once where half as much again as they need is there:
    # 6 GiB for the model on one device, 3 GiB for the one that runs on several.
    one_device, several_devices = Sampled(2 * GIB), Sampled(1 * GIB)

    def batches():
        ran = []
        for model, options in ((one_device, {}), (several_devices, {
                "multigpu_clones": {SAMPLED: several_devices}, "transformer_options": {"sample_sigmas": ones}})):
            model.ran.clear()
            samplers.calc_cond_batch(model, conds, torch.zeros(1, 4, 8, 8, device=SAMPLED), ones, options)
            ran.append(list(model.ran))
        return ran

    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [mine], memory_required=1 * GIB)
    mine.model.staged = 4 * GIB
    # A job alone has what it had without jobs: all that is free, and the weights that give way.
    assert a.run(one_device.get_free_memory, SAMPLED) == 6 * GIB + 4 * GIB
    assert a.run(batches) == [[2], [2]]

    # Another job holds 2 GiB of weights and has 3 GiB reserved that it has not allocated.
    b.run(mm.load_models_gpu, [theirs], memory_required=3 * GIB)
    theirs.model.staged = 2 * GIB
    assert world.free(SAMPLED) == 4 * GIB
    assert a.run(one_device.get_free_memory, SAMPLED) == 4 * GIB + 4 * GIB - 3 * GIB
    assert a.run(batches) == [[1, 1], [1, 1]]
    # A caller with no job leaves alone what both hold and reserved.
    assert one_device.get_free_memory(SAMPLED) == 0

    # What the other job allocates is no longer free, and what it reserved stands beside it.
    scratch = Scratch(world, 3 * GIB, device=SAMPLED)
    assert a.run(one_device.get_free_memory, SAMPLED) == 1 * GIB + 4 * GIB - 3 * GIB
    assert a.run(batches) == [[1, 1], [1, 1]]

    del scratch
    b.end()
    assert a.run(one_device.get_free_memory, SAMPLED) == 4 * GIB + 6 * GIB
    assert a.run(batches) == [[2], [2]]
    a.end()


def test_work_queued_for_a_device_worker_keeps_its_job_until_it_is_done(world):
    cpu = torch.device("cpu")
    pool = MultiGPUThreadPool([cpu])
    go_on = threading.Event()
    try:
        # The worker is busy when a job queues work for it, fails and leaves without the result.
        pool.submit(cpu, go_on.wait, 10)
        with pytest.raises(RuntimeError, match="failed"):
            with memory_reservations.job() as job:
                job.place(working={DEVICE: 4 * GIB})
                pool.submit(cpu, memory_reservations.current)
                raise RuntimeError("failed")
        # The work has not begun. It is the job's, which has what it reserved until the work is done.
        assert memory_reservations.reserved(DEVICE) == 4 * GIB
        go_on.set()
        assert pool.get_result(cpu) == (True, None)
        assert pool.get_result(cpu) == (job, None)
        assert memory_reservations.reserved(DEVICE) == 0
    finally:
        go_on.set()
        pool.shutdown()


def test_a_device_worker_that_waits_for_work_keeps_no_result(world, monkeypatch):
    cpu = torch.device("cpu")
    pool = MultiGPUThreadPool([cpu])
    made = []

    def make():
        tensor = torch.zeros(4)
        made.append(weakref.ref(tensor))
        return tensor

    def gone(reference):
        # The worker lets go once it has handed the result over, which get_result does not wait for.
        limit = time.monotonic() + 5
        while reference() is not None and time.monotonic() < limit:
            time.sleep(0.01)
        return reference() is None

    class NeverLeaves:
        def __enter__(self):
            pass

        def __exit__(self, *error):
            raise RuntimeError("release failed")

    try:
        pool.submit(cpu, make)
        result, error = pool.get_result(cpu)
        assert error is None and result is made[0]()
        del result
        assert gone(made[0]), "the worker keeps a tensor its consumer dropped"
        # Work that returned and could not leave its job hands over the failure, not the result.
        monkeypatch.setattr(memory_reservations, "current", lambda: types.SimpleNamespace(
            attach=NeverLeaves, on_release=lambda callback: None, at_work={}, models=(), running=()))
        pool.submit(cpu, make)
        result, error = pool.get_result(cpu)
        assert result is None and str(error) == "release failed"
        assert gone(made[1]), "the worker keeps a tensor nobody was given"
    finally:
        pool.shutdown()


def test_retained_worker_error_does_not_keep_released_call_arguments(world):
    device = torch.device('cpu')
    pool = MultiGPUThreadPool([device])
    tensor = torch.ones(1)
    reference = weakref.ref(tensor)

    def fail(payload):
        try:
            raise RuntimeError('evaluation failed')
        finally:
            payload = None

    try:
        pool.submit(device, fail, tensor)
        del tensor
        result, retained = pool.get_result(device)
        assert result is None and str(retained) == 'evaluation failed'
        assert retained.__traceback__ is not None
        # A second call proves the worker finished its own finally, without
        # dropping the first error or clearing the traceback the caller needs.
        pool.submit(device, lambda: 7)
        assert pool.get_result(device) == (7, None)
        assert reference() is None
    finally:
        pool.shutdown()


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")  # a join that only the collector undoes
def test_a_call_is_wrapped_by_the_host_before_its_work_joins_the_job(world, monkeypatch):
    cpu = torch.device("cpu")
    pool = MultiGPUThreadPool([cpu])

    def fails(fn):
        raise RuntimeError("no state to capture")

    try:
        with memory_reservations.job() as job:
            job.place(working={DEVICE: 4 * GIB})
            # The worker runs the call as the host wrapped it, in the caller's job.
            monkeypatch.setattr(mm, "capture_worker_call", lambda fn: lambda *arguments: ("wrapped", fn(*arguments)))
            pool.submit(cpu, memory_reservations.current)
            assert pool.get_result(cpu) == (("wrapped", job), None)
            # A call the host cannot wrap is not queued, and nothing has joined the job for it.
            monkeypatch.setattr(mm, "capture_worker_call", fails)
            with pytest.raises(RuntimeError, match="no state to capture"):
                pool.submit(cpu, memory_reservations.current)
        assert memory_reservations.reserved(DEVICE) == 0
    finally:
        pool.shutdown()


def test_a_step_on_several_devices_waits_for_every_device_before_it_raises(world):
    fails, slow = torch.device("cpu"), SAMPLED
    failed, done = threading.Event(), []

    class Model(Sampled):
        def apply_model(self, x, timestep, **conds):
            if x.device == fails:
                failed.set()
                raise RuntimeError("out of memory")
            # The other device is still at work when the first has failed.
            failed.wait(10)
            time.sleep(0.05)
            done.append(x.shape[0])
            return torch.zeros(x.shape)

    model = Model(0)
    pool = MultiGPUThreadPool([fails, slow])
    ones = torch.ones(1)
    options = {"multigpu_clones": {fails: model, slow: model}, "multigpu_thread_pool": pool,
               "transformer_options": {"sample_sigmas": ones}}
    conds = [[{"model_conds": {}, "uuid": 1}], [{"model_conds": {}, "uuid": 2}]]
    try:
        with pytest.raises(RuntimeError, match="out of memory"):
            samplers.calc_cond_batch(model, conds, torch.zeros(1, 4, 8, 8), ones, options)
        assert done == [1], "the caller cleans up next, and a device was still running the model"
    finally:
        pool.shutdown()


def test_a_step_is_handed_to_every_device_or_to_none(world, monkeypatch):
    here, there = torch.device("cpu"), SAMPLED
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)

    class Output(torch.Tensor):
        def to(self, device, *arguments, **named):
            return self if device == self.device else torch.zeros(self.shape, device=device)

    class Model(Sampled):
        def apply_model(self, x, timestep, **conds):
            self.ran.append(x.device)
            return torch.zeros(x.shape, device=x.device).as_subclass(Output)

    model = Model(0)
    pool = MultiGPUThreadPool([here, there])
    ones = torch.ones(1)
    options = {"multigpu_clones": {here: model, there: model}, "multigpu_thread_pool": pool,
               "transformer_options": {"sample_sigmas": ones}}
    conds = [[{"model_conds": {}, "uuid": 1}], [{"model_conds": {}, "uuid": 2}]]
    a, b = Job(), Job()
    try:
        # Another job uses the second device of the step. The step is refused for it, and the
        # first device, which is free, is given none of it: nothing runs that nobody waits for.
        b.run(memory_reservations.use_devices, [there])
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            a.run(samplers.calc_cond_batch, model, conds, torch.zeros(1, 4, 8, 8), ones, options)
        assert (refused.value.reason, refused.value.device) == (memory_reservations.DEVICE_IN_USE, there)
        b.end()
        # The step that follows gets its own results, one from each device.
        out = a.run(samplers.calc_cond_batch, model, conds, torch.zeros(1, 4, 8, 8), ones, options)
        assert [output.shape for output in out] == [(1, 4, 8, 8)] * 2
    finally:
        pool.shutdown()
        a.end()
    assert sorted(map(str, model.ran)) == sorted(map(str, [here, there]))


@pytest.mark.parametrize("failure", ["a device the pool has no thread for", "a leave that fails as the step is undone",
                                     "work of a patcher that has gone that is cancelled as the step is undone"])
def test_a_step_that_is_not_handed_over_leaves_no_device_with_work_of_it(world, monkeypatch, failure):
    cleanup = Cleanup(monkeypatch) if failure.startswith("work of a patcher") else None
    monkeypatch.setattr(mm, "set_torch_device", lambda device: None)
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    third = torch.device("cuda", 2)
    unknown = failure == "a device the pool has no thread for"
    pool = MultiGPUThreadPool([DEVICE, OTHER] if unknown else [DEVICE, OTHER, third])
    a, b = Job(), Job()
    try:
        if unknown:
            expected = KeyError
        elif failure.startswith("work of a patcher"):
            # A patcher went while a run of its model was not shown to be over, and its work
            # is cancelled where it is done. The run is over when the step is refused for
            # the third device, so whoever looks first as the step is undone finds the work.
            b.run(memory_reservations.use_devices, [third])
            expected, cancelled = memory_reservations.AdmissionRefused, []
            waited_for, running, run_by_a_job = cleanup.model.base.model, [True], memory_reservations._run_by_a_job
            monkeypatch.setattr(memory_reservations, "_run_by_a_job", lambda model: (running[0] and model is waited_for) or run_by_a_job(model))

            def cancel(*arguments):
                cancelled.append(True)
                raise asyncio.CancelledError("the work was cancelled")

            cleanup.loading[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "cancel", cancel)
            dropping = dropped_on_a_thread(cleanup.loading)
            dropping.start()
            dropping.join(10)
            assert not dropping.is_alive() and len(memory_reservations._LEFT) == 1
            hand_over = memory_reservations.hand_over

            def run_is_over_at_the_third(device, pool):
                if device == third:
                    running[0] = False
                return hand_over(device, pool)

            monkeypatch.setattr(memory_reservations, "hand_over", run_is_over_at_the_third)
        else:
            # Another job uses the third device, so the step is refused for it. The work of
            # the first device then fails to leave the job as the step is undone.
            b.run(memory_reservations.use_devices, [third])
            expected, attach, failed = memory_reservations.AdmissionRefused, memory_reservations.MemoryJob.attach, []

            class Leaving:
                def __init__(self, job):
                    self.joined = attach(job)

                def __enter__(self):
                    return self.joined.__enter__()

                def __exit__(self, *error):
                    self.joined.__exit__(*error)
                    if not failed:
                        failed.append(self)
                        raise RuntimeError("the work could not leave its job")

            monkeypatch.setattr(memory_reservations.MemoryJob, "attach", lambda job: Leaving(job))
        with pytest.raises(expected):
            a.run(pool.submit_each, {device: (lambda: "of the step",) for device in (DEVICE, OTHER, third)})
        # No device counts work of the step, and none was given any: what each runs next is
        # what it is handed next.
        assert not any(a.run(memory_reservations.current).at_work.values()) and memory_reservations._HANDED == {}
        if failure.startswith("work of a patcher"):
            # The work was looked for once and is nobody's to do again; the step got its refusal.
            assert cancelled == [True] and not memory_reservations._LEFT
        for device in (DEVICE, OTHER):
            a.run(pool.submit, device, lambda: "next")
            assert pool.get_result(device) == ("next", None)
    finally:
        pool.shutdown()
        b.end()
        a.end()


@pytest.mark.parametrize('wrapped', [False, True])
def test_a_thread_for_one_device_allocates_nothing_on_another(world, monkeypatch, wrapped):
    here, there = torch.device("cpu"), SAMPLED
    caller, made, copies = threading.current_thread(), [], []

    class Input(torch.Tensor):
        """The latent as it comes in. Concatenating it allocates where it is, and so can copying it from there."""

        @classmethod
        def __torch_function__(cls, function, types, arguments=(), named=None):
            result = super().__torch_function__(function, types, arguments, named)
            if function is torch.cat:
                made.append(("concatenated", threading.current_thread()))
                return result
            if function is torch.Tensor.narrow:
                return result
            return result.as_subclass(torch.Tensor) if isinstance(result, torch.Tensor) else result

        def to(self, device, *arguments, **named):
            made.append(("copied", threading.current_thread()))
            return torch.zeros(self.shape, device=device)

    class Output(torch.Tensor):
        def to(self, device, *arguments, **named):
            if device == self.device:
                return self
            copies.append((self.device, device, threading.current_thread(), tuple(self.shape)))
            return torch.zeros(self.shape, device=device)

    class Model(Sampled):
        def apply_model(self, x, timestep, **conds):
            made.append(("ran", threading.current_thread()))
            return torch.zeros(x.shape, device=x.device).as_subclass(Output)

    def cond_cat(conds, device=None):
        made.append(("conds", threading.current_thread()))
        return {}

    monkeypatch.setattr(samplers, "cond_cat", cond_cat)
    model = Model(0)
    pool = MultiGPUThreadPool([here, there])
    ones = torch.ones(1, device=here)
    options = {"multigpu_clones": {here: model, there: model}, "multigpu_thread_pool": pool,
               "transformer_options": {"sample_sigmas": ones}}
    if wrapped:
        options['model_function_wrapper'] = lambda apply, arguments: apply(arguments['input'], arguments['timestep'], **arguments['c'])
    conds = [[{"model_conds": {}, "uuid": i, "area": (2, 2, i % 2, i % 3)}] for i in range(4)]
    try:
        out = samplers.calc_cond_batch(model, conds, torch.zeros(1, 4, 8, 8, device=here).as_subclass(Input), ones, options)
    finally:
        pool.shutdown()
    # The inputs of both devices are concatenated and copied by the thread that called, before
    # either pool thread runs its model: made by the other device's thread, they would allocate on
    # the first device while that device's thread runs the model.
    ran = [step for step, _ in made].index("ran")
    assert sorted(step for step, _ in made[:ran]) == ["concatenated", "concatenated", "conds", "conds", "copied", "copied"]
    assert all(thread is caller for _, thread in made[:ran])
    assert [step for step, _ in made[ran:]] == ["ran", "ran"] and caller not in [thread for _, thread in made[ran:]]
    # The output of the other device comes to the first on the thread that called, after both
    # threads returned, for the same reason.
    assert [output.device for output in out] == [here] * 4
    assert copies == [(there, here, caller, (2, 4, 2, 2))]


def test_a_refused_round_runs_no_worker_and_the_pool_is_reused(world, monkeypatch):
    first, second = torch.device("cpu", 0), torch.device("cpu", 1)
    started = threading.Event()

    class Model(Sampled):
        def apply_model(self, x, timestep, **conds):
            started.set()
            return x

    model = Model(0)
    pool = MultiGPUThreadPool([first, second])
    admit = pool._admit
    failure = RuntimeError("second submission refused")

    def refuse_second(device, *arguments):
        if device == second:
            raise failure
        return admit(device, *arguments)

    ones = torch.ones(1)
    options = {"multigpu_clones": {first: model, second: model}, "multigpu_thread_pool": pool,
               "transformer_options": {"sample_sigmas": ones}}
    conds = [[{"model_conds": {}, "uuid": 1}], [{"model_conds": {}, "uuid": 2}]]
    monkeypatch.setattr(pool, "_admit", refuse_second)
    try:
        with pytest.raises(RuntimeError) as raised:
            samplers.calc_cond_batch(model, conds, torch.zeros(1, 4, 8, 8), ones, options)
        assert raised.value is failure
        assert not started.is_set(), "no worker may start a refused round"
        monkeypatch.setattr(pool, "_admit", admit)
        outputs = samplers.calc_cond_batch(model, conds, torch.full((1, 4, 8, 8), 3.0), ones, options)
        assert all(torch.equal(output, torch.full_like(output, 3.0)) for output in outputs)
    finally:
        pool.shutdown()


@pytest.mark.parametrize('wrapped', [False, True])
def test_cfg_stream_handoffs_cover_prepared_hints_and_nested_worker_outputs(world, monkeypatch, wrapped):
    caller = threading.get_ident()
    devices = (torch.device("cpu", 0), torch.device("cpu", 1))
    streams, records, prepared, produced = {}, [], [], []

    class Stream:
        device = torch.device("cpu")

        def __init__(self):
            self.work = []

        def wait_event(self, event):
            for work in event.work:
                work()

        def synchronize(self):
            pytest.fail("handoff must not synchronize a stream on the host")

    class Event:
        def record(self, stream):
            self.work = tuple(stream.work)

    def current(device):
        return streams.setdefault((device, threading.get_ident()), Stream())

    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {
        (device, threading.get_ident()): current(device) for device in devices
    })
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: records.append((tensor, stream)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: pytest.fail("device-wide synchronization"))

    class Control(dinkster_inference.controlnet.ControlBase):
        def __init__(self, value):
            super().__init__()
            self.value = value
            self.pre_run(None, lambda p: 1 - p)

        def _prepare_inputs(self, x, t, cond, batched_number, options):
            assert threading.get_ident() == caller
            hint = torch.zeros(1)
            device = options['multigpu_thread_device']
            prepared.append((device, hint))
            value = self.value
            current(device).work.append(lambda: hint.fill_(value))
            return {'hint': hint}

        def get_control(self, x, t, cond, batched_number, options):
            return options['control_inputs'][self]['hint']

    class Model(Sampled):
        def apply_model(self, x, timestep, control, transformer_options):
            assert 'control_inputs' not in transformer_options
            assert threading.get_ident() != caller and len(prepared) % 2 == 0
            device = transformer_options['multigpu_thread_device']
            output = torch.zeros_like(x)
            produced.append((device, output))
            value = control.item() * 3
            current(device).work.append(lambda: output.fill_(value))
            return output

    # CPU tensors use the actual CPU device, while cpu:0/cpu:1 identify distinct
    # pool workers. The selected producer streams are not their worker streams.
    controls = (Control(2), Control(5))
    model, pool = Model(0), MultiGPUThreadPool(list(devices))
    options = {'multigpu_clones': dict.fromkeys(devices, model), 'multigpu_thread_pool': pool,
               'transformer_options': {'sample_sigmas': torch.ones(1)}}
    if wrapped:
        def wrapper(apply, arguments):
            assert 'control_inputs' not in arguments['c']['transformer_options']
            return apply(arguments['input'], arguments['timestep'], **arguments['c'])
        options['model_function_wrapper'] = wrapper
    areas = ((2, 2, 0, 0), (2, 2, 1, 2))
    conds = [[{'model_conds': {}, 'uuid': (i, j), 'control': control, 'area': area}
              for j, area in enumerate(areas)] for i, control in enumerate(controls)]
    try:
        for values in ((2, 5), (4, 7)):
            for control, value in zip(controls, values):
                control.value = value
            outputs = samplers.calc_cond_batch(model, conds, torch.zeros(1, 4, 3, 4), torch.tensor([0.5]), options)
            for output, value in zip(outputs, values):
                expected = torch.zeros_like(output)
                expected[..., :2, :2] = value * 3
                expected[..., 1:3, 2:4] = value * 3
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
        for device, hint in prepared:
            assert any(tensor is hint and stream is worker
                       for tensor, stream in records
                       for (stream_device, thread), worker in streams.items()
                       if stream_device == device and thread != caller)
        for device, output in produced:
            # Each real list[thread_result] carries one unsplit two-chunk tensor.
            # Its actual storage needs caller recording before transfer/chunking.
            assert output.device == torch.device('cpu')
            assert output.shape == (2, 4, 2, 2)
            assert any(tensor.data_ptr() == output.data_ptr() and stream is streams[device, caller]
                       for tensor, stream in records)
        assert 'control_inputs' not in options['transformer_options']
    finally:
        pool.shutdown()


def sampled_model():
    """A UNet of two levels on the CPU, with its patcher: a real model for a real sampling."""
    unet = {"image_size": 8, "in_channels": 4, "out_channels": 4, "model_channels": 32, "num_res_blocks": 1, "channel_mult": [1, 2],
            "transformer_depth": [0, 0], "transformer_depth_middle": 0, "transformer_depth_output": [0, 0, 0, 0], "use_spatial_transformer": False,
            "context_dim": None, "num_heads": 1, "num_head_channels": -1, "dtype": torch.float32, "adm_in_channels": None,
            "use_linear_in_transformer": False, "legacy": False, "use_temporal_attention": False, "use_temporal_resblock": False}
    model = model_base.BaseModel(supported_models.SD15(unet), device=torch.device("cpu"))
    values = torch.Generator().manual_seed(1)
    for parameter in model.parameters():
        parameter.data.normal_(0, 0.05, generator=values)
    return model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def sample(patcher, after_step=None, control=None):
    guider = samplers.CFGGuider(patcher)
    options = {} if control is None else {"control": control}
    guider.set_conds([[torch.zeros(1, 4, 8), options]], [[torch.zeros(1, 4, 8), options]])
    guider.set_cfg(2.0)
    noise = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(2))
    return guider.sample(noise, torch.zeros(1, 4, 8, 8), samplers.sampler_object("euler"), torch.tensor([5.0, 2.0, 0.5, 0.0]),
                         callback=after_step, disable_pbar=True, seed=1)


@pytest.mark.parametrize("holder_is", ["about to load the model", "between two steps"])
def test_a_model_one_job_samples_is_sampled_by_no_other_job_until_that_sampling_is_over(world, monkeypatch, holder_is):
    patcher, other = sampled_model(), sampled_model()
    alone = sample(patcher)
    mm.free_memory(1e30, torch.device("cpu"))
    prepared, prepare = [], sampler_helpers.prepare_model_patcher
    reached, resume = threading.Event(), threading.Event()

    def held_up(*arguments):
        if not reached.is_set():
            reached.set()
            assert resume.wait(10)

    def preparing(*arguments):
        # The first thing a sampling changes: it registers the hooks of its conds on the patcher.
        prepared.append(arguments[0])
        if holder_is == "about to load the model":
            held_up()
        return prepare(*arguments)

    monkeypatch.setattr(sampler_helpers, "prepare_model_patcher", preparing)
    a, b, results = Job(), Job(), []
    beside = a.context.copy()
    running = patcher.clone()
    running.add_wrapper_with_key(patcher_extension.WrappersMP.OUTER_SAMPLE, "passes on", lambda run, *arguments, **named: run(*arguments, **named))
    sampling = threading.Thread(target=lambda: results.append(a.run(sample, running, held_up)))
    sampling.start()
    assert reached.wait(10)
    loaded = holder_is == "between two steps"
    assert (patcher.model.current_patcher is running) == loaded and (len(mm.current_loaded_models) == 1) == loaded

    def as_it_was():
        return (prepared == [running], patcher.model.current_patcher is (running if loaded else None), len(mm.current_loaded_models) == int(loaded),
                [(tried.hook_mode, len(tried.hook_patches), tried.is_injected) for tried in (patcher, running, same, patched)])

    # Another job samples the model, through the same patcher, a clone that would leave it as it
    # is, and a clone with a patch of its own, and so does a caller with no job. Each is told
    # before it has registered a hook, loaded or set the model up for its run.
    same, patched = patcher.clone(), patcher.clone()
    patched.add_object_patch("manual_cast_dtype", torch.float32)
    before = as_it_was()
    for sampler, tried in ((b.run, running), (b.run, same), (b.run, patched), (lambda function, *arguments: function(*arguments), same)):
        with pytest.raises(memory_reservations.AdmissionRefused, match="run by another job") as refused:
            sampler(sample, tried)
        assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
    assert as_it_was() == before and before[:3] == (True, True, True)
    theirs = b.run(memory_reservations.current)
    assert not theirs.working and not len(theirs.models) and not len(theirs.running)
    # Loaded weights are shared with a job that only loads the model; before the running job
    # has loaded it, it is that job's to load.
    if loaded:
        b.run(mm.load_models_gpu, [running.clone()])
        assert len(mm.current_loaded_models) == 1 and patcher.model in theirs.models
    else:
        with pytest.raises(memory_reservations.AdmissionRefused, match="has not loaded it yet"):
            b.run(mm.load_models_gpu, [running.clone()])
        # Nor is it unloaded to be changed.
        with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job"):
            b.run(mm.unload_model_and_clones, same)
    # A context of the running job that the run did not start would be a second run of it.
    def runs_it_too():
        with memory_reservations.executing([same]):
            pass

    with pytest.raises(memory_reservations.AdmissionRefused, match="another run of this job"):
        beside.run(runs_it_too)
    # A context copied from the run, as a pool's thread has, is part of it, and the run is not
    # over when that one leaves.
    a.context.copy().run(runs_it_too)
    with pytest.raises(memory_reservations.AdmissionRefused, match="run by another job"):
        b.run(sample, same)
    # Another model is sampled meanwhile: nothing is locked while a model runs.
    assert torch.equal(b.run(sample, other), alone)

    resume.set()
    sampling.join(10)
    assert len(results) == 1 and torch.equal(results[0], alone)
    # The sampling is over and its job is not: the other job samples the loaded model now, through
    # a clone that leaves it as that job loaded it. The wrapper is the sampling patcher's own,
    # so a clone without it does too. One that would put another object on the model does not.
    with pytest.raises(memory_reservations.AdmissionRefused, match="other patches"):
        b.run(sample, patched)
    assert torch.equal(b.run(sample, same), alone)
    assert torch.equal(b.run(sample, running.clone()), alone) and patcher.model.current_patcher is None
    a.end()
    b.end()


def test_a_model_is_run_by_no_other_job_until_the_work_its_last_run_queued_is_shown_to_have_run(world, devices, monkeypatch):
    class Queued(Mark):
        ran = False

        def query(self):
            return self.ran

    queued, waits, on, ordered = [], [], ["default"], []
    monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)

    def marked(streams):
        queued.extend(Queued(key) for key in streams)
        return queued[len(queued) - len(streams):]

    def work_done(marks):
        if marks and waits:
            waits.pop()(marks)
        for mark in marks:
            mark.ran = True

    def has_run(stream=None):
        for mark in queued:
            mark.ran = mark.ran or stream in (None, mark.stream[1])

    def stream(name):
        return types.SimpleNamespace(wait_event=lambda mark: ordered.append((name, mark.stream[1])))

    # A thread is on its device's default stream, as the callers of this library are, unless
    # the test puts it on one of its own.
    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {(device, on[0]): stream(on[0]) for device in devices})
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {(device, "library"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "marked", marked)
    monkeypatch.setattr(memory_reservations, "work_done", work_done)
    model, other = Patcher(world, GIB), Patcher(world, GIB)
    a, b, holder = Job(), Job(), Job()
    holder.run(mm.load_models_gpu, [model], memory_required=GIB)
    has_run()

    def run(patcher, error=None):
        with memory_reservations.executing([patcher]):
            if error is not None:
                raise error

    def refused(job=None, temporary=True):
        with pytest.raises(memory_reservations.AdmissionRefused, match="one model is not run twice at once") as refusal:
            job.run(run, model) if job is not None else run(model)
        assert (refusal.value.reason, refusal.value.temporary) == (memory_reservations.MODEL_IN_USE, temporary)

    a.run(lambda: memory_reservations.current().queues_on(types.SimpleNamespace(device=DEVICE, cuda_stream="handed")))
    # The job reserved nothing on the device. Its run is over, it goes on, and what the run
    # queued has not run.
    a.run(run, model)
    refused(b)
    refused()  # a caller with no job
    # Another model is run, the job that ran the model runs it again, and a load of it is shared.
    b.run(run, other)
    has_run()
    a.run(run, model)
    b.run(mm.load_models_gpu, [model], memory_required=0)
    has_run()
    # The run may have queued on the stream its thread is on, on one its job named and on the
    # library's: each of them keeps the model from the next job until it has run what was queued.
    for kept in ("default", "handed", "library"):
        a.run(run, model)
        for ran in {"default", "handed", "library"} - {kept}:
            has_run(ran)
        refused(b)
        has_run(kept)
    b.run(run, model)
    has_run()
    # A later run of the job, on another stream, is put behind the one before it on the
    # device, and does not stand for it.
    on[0] = "its own"
    a.run(run, model)
    on[0] = "default"
    a.run(run, model)
    assert ("default", "its own") in ordered
    for ran in ("default", "handed", "library"):
        has_run(ran)
    refused(b)
    has_run()

    # A run that an error ended queued work as well.
    with pytest.raises(RuntimeError, match="the forward failed"):
        a.run(run, model, RuntimeError("the forward failed"))
    refused(b)
    has_run()
    b.run(run, model)
    has_run()

    # The job ends, and waits for the work on the device it ran on, where it reserved nothing.
    # Until that wait is over the model is run by nobody else, whatever the marks say: a
    # device without streams has none.
    waiting, proceed, awaited = threading.Event(), threading.Event(), []
    waits.append(lambda marks: (awaited.extend(mark.stream for mark in marks), waiting.set(), proceed.wait(10)))
    ending = threading.Thread(target=a.end)
    ending.start()
    assert waiting.wait(5), "a job ended without a wait for the device it ran on"
    assert set(awaited) == {(DEVICE, "default"), (DEVICE, "handed"), (DEVICE, "library")}
    has_run()
    refused(b)
    b.run(run, other)
    proceed.set()
    ending.join()
    b.run(run, model)
    has_run()

    # Where that wait fails and the device does not answer, the job never ends, though it
    # reserved nothing, and the model is no other job's to run again.
    def fails(marks):
        raise RuntimeError("wait failed")

    devices.lost = {DEVICE}
    c = Job()
    c.run(run, model)
    waits.append(fails)
    with pytest.raises(RuntimeError, match="wait failed"):
        c.end()
    refused(b, temporary=False)
    b.end()
    holder.end()
    memory_reservations._JOBS.clear()


def test_a_caller_with_no_job_samples_a_model_as_a_job_does(world):
    patcher = sampled_model()
    alone = sample(patcher)
    reached, resume, results = threading.Event(), threading.Event(), []

    def held_up(*arguments):
        if not reached.is_set():
            reached.set()
            assert resume.wait(10)

    # A caller with no job is between two steps. A job, and another caller with no job, are
    # told as they would be beside a job; the order in which the two came does not matter.
    sampling = threading.Thread(target=lambda: results.append(contextvars.Context().run(sample, patcher.clone(), held_up)))
    sampling.start()
    assert reached.wait(10)
    b = Job()
    for use in (b.run, contextvars.Context().run):
        with pytest.raises(memory_reservations.AdmissionRefused, match="run by another job") as refused:
            use(sample, patcher.clone())
        assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
    resume.set()
    sampling.join(10)
    assert len(results) == 1 and torch.equal(results[0], alone)
    # Its sampling is over, and it holds nothing: the model is anyone's.
    assert memory_reservations._JOBS == [b.run(memory_reservations.current)]
    assert torch.equal(b.run(sample, patcher.clone()), alone) and torch.equal(sample(patcher.clone()), alone)

    # A sampling that fails is over too, a job's and a caller's with no job: the model is anyone's.
    def fails(*arguments):
        raise RuntimeError("the step failed")

    for use in (b.run, contextvars.Context().run):
        with pytest.raises(RuntimeError, match="the step failed"):
            use(sample, patcher.clone(), fails)
        assert memory_reservations._JOBS == [b.run(memory_reservations.current)] and patcher.model.current_patcher is None
        assert torch.equal(contextvars.Context().run(sample, patcher.clone()), alone)
    b.end()


def test_of_jobs_that_sample_one_model_at_the_same_moment_one_is_admitted(world):
    patcher = sampled_model()
    alone = sample(patcher)
    jobs = [Job() for _ in range(6)]
    together, refused_all, results, refusals = threading.Barrier(len(jobs)), threading.Event(), [], []

    def after_step(*arguments):
        assert refused_all.wait(10)

    def run(job):
        together.wait(10)
        try:
            results.append(job.run(sample, patcher.clone(), after_step))
        except memory_reservations.AdmissionRefused as refused:
            refusals.append(refused)
            if len(refusals) == len(jobs) - 1:
                refused_all.set()

    threads = [threading.Thread(target=run, args=(job,)) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert len(results) == 1 and torch.equal(results[0], alone)
    assert [(refused.reason, refused.temporary) for refused in refusals] == [(memory_reservations.MODEL_IN_USE, True)] * 5
    for job in jobs:
        job.end()


@pytest.mark.parametrize("held_at", ["preparation", "step", "cleanup", "graph cleanup"])
def test_different_denoisers_share_a_control_only_after_sampling_and_error_cleanup(world, monkeypatch, held_at):
    from dinkster_inference.cldm.cldm import ControlNet

    def control():
        model = ControlNet(image_size=8, in_channels=4, model_channels=32, hint_channels=3,
                           num_res_blocks=1, channel_mult=[1, 2], num_heads=1, num_head_channels=-1,
                           use_spatial_transformer=True, context_dim=8, transformer_depth=[0, 0],
                           transformer_depth_middle=0, dtype=torch.float32)
        values = torch.Generator().manual_seed(3)
        for parameter in model.parameters():
            parameter.data.normal_(0, 0.05, generator=values)
        return dinkster_inference.controlnet.ControlNet(model, load_device=torch.device("cpu")).set_cond_hint(
            torch.ones(1, 3, 64, 64), 0.7)

    first, second = sampled_model(), sampled_model()
    shared, independent = control(), control()
    expected = sample(first, control=shared)
    assert not torch.equal(expected, sample(first))
    a, b = Job(), Job()
    reached, resume = threading.Event(), threading.Event()
    errors = []

    def pause():
        reached.set()
        assert resume.wait(10)

    prepare, cleanup = sampler_helpers.prepare_model_patcher, sampler_helpers.cleanup_models
    holder = a.run(memory_reservations.current)

    def preparing(*arguments):
        if held_at == "preparation" and memory_reservations.current() is holder:
            pause()
        return prepare(*arguments)

    def cleaning(*arguments):
        if held_at == "cleanup" and memory_reservations.current() is holder:
            pause()
        return cleanup(*arguments)

    graph_cleanup = model_prefetch.cleanup_prefetch_queues

    def cleaning_graphs(*arguments, **named):
        if held_at == "graph cleanup" and memory_reservations.current() is holder:
            pause()
        return graph_cleanup(*arguments, **named)

    monkeypatch.setattr(sampler_helpers, "prepare_model_patcher", preparing)
    monkeypatch.setattr(sampler_helpers, "cleanup_models", cleaning)
    monkeypatch.setattr(model_prefetch, "cleanup_prefetch_queues", cleaning_graphs)

    def fail_after_step(*arguments):
        if held_at == "step":
            pause()
        raise RuntimeError("sampling interrupted")

    def run():
        try:
            a.run(sample, first, fail_after_step, shared)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert reached.wait(10)
        with pytest.raises(memory_reservations.AdmissionRefused, match="run by another job"):
            b.run(sample, second, control=shared.copy())
        assert (shared.cond_hint is not None) == (held_at in ("step", "cleanup"))
        assert (shared.model_sampling_current is not None) == (held_at in ("step", "cleanup"))
        assert torch.equal(b.run(sample, second, control=independent), expected)
    finally:
        resume.set()
        thread.join(10)
        a.end()
        b.end()
    assert len(errors) == 1 and str(errors[0]) == "sampling interrupted"
    assert shared.cond_hint is None and shared.model_sampling_current is None and shared.timestep_range is None
    with memory_reservations.job():
        assert torch.equal(sample(second, control=shared.copy()), expected)


@pytest.fixture(params=["adapter copy", "shared lora", "chain"])
def bare_controls(world, request):
    from dinkster_inference.cldm.cldm import ControlNet
    from dinkster_inference.controlnet import ControlLora, T2IAdapter

    class Adapter(torch.nn.Module):
        unshuffle_amount = 1

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 64, 16, stride=16)
            self.conv.weight.data.fill_(0.001)
            self.conv.bias.data.fill_(0.01)

        def forward(self, hint):
            return {"middle": [self.conv(hint)]}

    first, second = sampled_model(), sampled_model()
    for patcher in (first, second):
        patcher.model.model_config.unet_config.update(use_spatial_transformer=True, context_dim=8)
    model = ControlNet(image_size=8, in_channels=4, model_channels=32, hint_channels=3,
                       num_res_blocks=1, channel_mult=[1, 2], num_heads=1, num_head_channels=-1,
                       use_spatial_transformer=True, context_dim=8, transformer_depth=[0, 0],
                       transformer_depth_middle=0, dtype=torch.float32)
    values = torch.Generator().manual_seed(4)
    for parameter in model.parameters():
        parameter.data.normal_(0, 0.05, generator=values)
    lora = ControlLora(model.state_dict()).set_cond_hint(torch.ones(1, 3, 64, 64))
    adapter = T2IAdapter(Adapter(), 3, 8, "nearest-exact", device=torch.device("cpu"))
    adapter.set_cond_hint(torch.ones(1, 3, 64, 64))
    shared = lora if request.param == "shared lora" else adapter
    if request.param == "chain":
        shared.set_previous_controlnet(lora)
    competing = shared.copy() if request.param == "adapter copy" else shared
    if request.param == "chain":
        competing = T2IAdapter(Adapter(), 3, 8, "nearest-exact", device=torch.device("cpu"))
        competing.set_cond_hint(torch.ones(1, 3, 64, 64)).set_previous_controlnet(lora)
    independent = lora.copy() if request.param == "shared lora" else T2IAdapter(
        Adapter(), 3, 8, "nearest-exact", device=torch.device("cpu"))
    independent.set_cond_hint(torch.ones(1, 3, 64, 64))
    if request.param == "chain":
        independent.set_previous_controlnet(lora.copy())
    return first, second, shared, competing, independent


def test_bare_controls_refuse_overlap_before_shared_state_changes(bare_controls):
    first, second, shared, competing, independent = bare_controls
    expected = sample(first, control=shared)
    assert not torch.equal(expected, sample(first))
    a, b = Job(), Job()
    holder = a.run(memory_reservations.current)
    reached, resume = threading.Event(), threading.Event()
    results, errors = [], []
    sibling_refused = False

    def pause(*arguments):
        if threading.current_thread() is thread:
            nested_done = []
            places = [shared]
            if hasattr(shared, "t2i_model"):
                places.append(shared.t2i_model)

            def nested():
                with holder.attach(), memory_reservations.exclusive((), places=places):
                    with memory_reservations.executing([first], places=places):
                        nested_done.append(True)

            inherited = contextvars.copy_context()
            worker = threading.Thread(target=lambda: inherited.run(nested))
            worker.start()
            worker.join(10)
            assert not worker.is_alive() and nested_done == [True]
            reached.set()
            assert resume.wait(10)

    hook = shared.t2i_model.register_forward_pre_hook(pause) if hasattr(shared, "t2i_model") else None

    def run():
        try:
            results.append(a.run(sample, first, None if hook is not None else pause, shared))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert reached.wait(10)
        with pytest.raises(memory_reservations.AdmissionRefused, match="another"):
            b.run(sample, second, control=competing)
        with pytest.raises(memory_reservations.AdmissionRefused, match="another"):
            sample(second, control=competing)
        with holder.attach():
            try:
                sample(second, control=competing)
            except memory_reservations.AdmissionRefused as refused:
                assert (refused.reason, refused.temporary) == (memory_reservations.MODEL_IN_USE, True)
                sibling_refused = True
            assert torch.equal(sample(second, control=independent), expected)
        assert torch.equal(b.run(sample, second, control=independent), expected)
    finally:
        resume.set()
        thread.join(10)
        if hook is not None:
            hook.remove()
        a.end()
        b.end()
    assert not errors and len(results) == 1 and torch.equal(results[0], expected)
    assert sibling_refused, "a distinct sample of the same job entered the shared bare control"
    assert torch.equal(sample(first, control=shared), expected)
    assert torch.equal(sample(second, control=competing), expected)


@pytest.mark.parametrize("failed_at", ["preparation", "control"])
def test_bare_control_failure_cleans_partial_state_and_allows_retry(bare_controls, monkeypatch, failed_at):
    first, second, shared, competing, independent = bare_controls
    expected = sample(first, control=independent)

    def fail(*arguments):
        raise RuntimeError("control preparation interrupted")

    with monkeypatch.context() as patch:
        if failed_at == "preparation":
            patch.setattr(sampler_helpers, "prepare_model_patcher", fail)
        elif hasattr(shared, "t2i_model"):
            patch.setattr(shared.t2i_model, "forward", fail)
        else:
            # Fail after constructing the per-run ControlLora model, during weight assignment.
            patch.setitem(shared.control_weights, "missing_layer.weight", torch.ones(1))
        error = AttributeError if failed_at == "control" and not hasattr(shared, "t2i_model") else RuntimeError
        message = "missing_layer" if error is AttributeError else "control preparation interrupted"
        with memory_reservations.job(), pytest.raises(error, match=message):
            sample(first, control=shared)
    current = shared
    while current is not None:
        assert current.cond_hint is None and current.timestep_range is None
        if hasattr(current, "control_model"):
            assert current.control_model is None and current.model_sampling_current is None
        if hasattr(current, "control_input"):
            assert current.control_input is None
        current = current.previous_controlnet
    assert torch.equal(sample(second, control=competing), expected)

def test_a_job_that_never_ends_gives_up_the_devices_that_answered(world, devices, monkeypatch):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Unfinished() for _ in streams])
    third = torch.device("cuda", 2)
    devices.lost = {DEVICE}
    devices.contend = memory_reservations.use_devices
    with pytest.raises(RuntimeError, match="wait failed"):
        with memory_reservations.job() as kept:
            kept.place(working={DEVICE: GIB, OTHER: GIB})
            # A device the job only uses, with nothing reserved there, is waited for as well.
            memory_reservations.use_devices([third])
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [])
    try:
        assert devices.waited == [DEVICE, OTHER, third] and memory_reservations._JOBS == [kept]
        # The job gave its devices up and closed the one that failed in one step: nobody took that one in between.
        assert devices.closed == [DEVICE] and not devices.admitted
        with memory_reservations.job() as next_job:
            # The devices that answered are the next job's to use, beside what is kept there.
            memory_reservations.use_devices([OTHER, third])
            next_job.place(working={OTHER: GIB})
            assert memory_reservations.reserved(OTHER) == GIB
            # The one that did not is closed, which waiting does not change.
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                memory_reservations.use_devices([DEVICE])
            assert (refused.value.reason, refused.value.temporary) == (memory_reservations.DEVICE_UNPROVEN, False)
    finally:
        memory_reservations._JOBS.clear()


def test_one_job_at_a_time_uses_a_device_whose_memory_aimdo_places(world, monkeypatch):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(dinkster_aimdo.model_vbar, "vbars_analyze", lambda index=None: 0)
    resident = Patcher(world, 1 * GIB, dynamic=True)
    mm.load_models_gpu([resident])

    def refused_the_device(use, *arguments, **named):
        with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job") as refused:
            use(*arguments, **named)
        assert (refused.value.reason, refused.value.device, refused.value.temporary) == (memory_reservations.DEVICE_IN_USE, DEVICE, True)

    for ending in (None, RuntimeError("the job failed"), mm.InterruptProcessingException()):
        a, b, detached = Job(), Job(), resident.detached
        first, second, elsewhere = Patcher(world, 2 * GIB, dynamic=True), Patcher(world, 2 * GIB, dynamic=True), Patcher(world, 2 * GIB, device=OTHER, dynamic=True)
        a.run(mm.load_models_gpu, [first], memory_required=1 * GIB)
        # Another job, and a caller with no job, would put a second thread on the device: a load, a
        # placement and an unload there are refused, and nothing is loaded, reserved or unloaded.
        theirs = b.run(memory_reservations.current)
        refused_the_device(b.run, mm.load_models_gpu, [second], memory_required=1 * GIB)
        refused_the_device(b.run, theirs.place, working={DEVICE: 1 * GIB, OTHER: 1 * GIB})
        refused_the_device(b.run, mm.unload_model_and_clones, resident)
        refused_the_device(mm.load_models_gpu, [second], memory_required=1 * GIB)
        b.run(mm.free_memory, 1e30, DEVICE)
        mm.free_memory(1e30, None)
        assert (second.loads, second.loaded_size(), resident.detached, first.detached) == (0, 0, detached, 0)
        assert not theirs.devices and not theirs.working and not len(theirs.models)
        # What the first job reserved is counted as before: the rule is about who runs.
        assert b.run(memory_reservations.reserved, DEVICE) == 1 * GIB
        # The job itself goes on using its device, on a second thread of its own too.
        a.run(mm.load_models_gpu, [Patcher(world, 1 * GIB, dynamic=True)], memory_required=1 * GIB)
        mine = a.run(memory_reservations.current)

        def on_a_thread_of_its_own():
            with mine.attach():
                memory_reservations.use_devices([DEVICE])

        contextvars.copy_context().run(on_a_thread_of_its_own)
        # Another device is another job's to use at the same time, and then not the first job's.
        b.run(mm.load_models_gpu, [elsewhere], memory_required=1 * GIB)
        assert elsewhere.loads == 1
        with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job"):
            a.run(mm.load_models_gpu, [Patcher(world, 1 * GIB, device=OTHER, dynamic=True)])
        # However the job ends, the device is the next job's.
        a.end(ending)
        b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
        assert second.loads == 1
        b.end()
        mm.free_memory(1e30, None)
        mm.load_models_gpu([resident])

    # Without the rule, and without AIMDO, jobs share a device by what they reserved.
    for rule, aimdo in ((False, True), (True, False)):
        monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", rule)
        monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", aimdo)
        a, b = Job(), Job()
        for job in (a, b):
            job.run(mm.load_models_gpu, [Patcher(world, 1 * GIB, dynamic=aimdo)], memory_required=1 * GIB)
        a.end()
        b.end()
        mm.free_memory(1e30, None)


def test_one_pool_thread_at_a_time_works_on_a_device_whose_memory_aimdo_places(world, monkeypatch):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(dinkster_aimdo.model_vbar, "vbars_analyze", lambda index=None: 0)
    monkeypatch.setattr(mm, "set_torch_device", lambda device: None)
    first, second, third = MultiGPUThreadPool([DEVICE, OTHER]), MultiGPUThreadPool([DEVICE, OTHER]), MultiGPUThreadPool([DEVICE])
    go_on = threading.Event()

    def fails():
        raise RuntimeError("the work failed")

    def interrupted():
        raise mm.InterruptProcessingException()

    try:
        a, b = Job(), Job()
        # A job hands work to the thread of a device and has loaded nothing there.
        a.run(first.submit, DEVICE, go_on.wait, 10)
        # Another job's pool, and its own thread, would be a second thread on the device.
        for use in (lambda: third.submit(DEVICE, time.time), lambda: mm.load_models_gpu([Patcher(world, 1 * GIB, dynamic=True)])):
            with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job") as refused:
                b.run(use)
            assert (refused.value.reason, refused.value.temporary) == (memory_reservations.DEVICE_IN_USE, True)
        assert third._work_queues[DEVICE].empty() and b.run(memory_reservations.current).users == 1
        # So would another pool of the same job while the work is unfinished. The pool that
        # has the work queues more for its one thread, and another device is free.
        with pytest.raises(memory_reservations.AdmissionRefused, match="thread of another pool") as refused:
            a.run(second.submit, DEVICE, time.time)
        assert refused.value.reason == memory_reservations.DEVICE_IN_USE and second._work_queues[DEVICE].empty()
        assert a.run(memory_reservations.current).users == 2
        a.run(first.submit, DEVICE, fails)
        a.run(first.submit, DEVICE, interrupted)
        a.run(second.submit, OTHER, lambda: "elsewhere")
        assert second.get_result(OTHER) == ("elsewhere", None)
        go_on.set()
        assert first.get_result(DEVICE) == (True, None)
        assert [type(first.get_result(DEVICE)[1]) for _ in range(2)] == [RuntimeError, mm.InterruptProcessingException]
        # The work is done, by return, error and interruption: the job hands the next to another pool.
        a.run(second.submit, DEVICE, lambda: "next")
        assert second.get_result(DEVICE) == ("next", None)
        # The device is the job's until it ends.
        with pytest.raises(memory_reservations.AdmissionRefused, match="in use by another job"):
            b.run(third.submit, DEVICE, time.time)
        a.end()
        b.run(third.submit, DEVICE, lambda: "theirs")
        assert third.get_result(DEVICE) == ("theirs", None)
        b.end()
        assert memory_reservations._HANDED == {}
    finally:
        go_on.set()
        for pool in (first, second, third):
            pool.shutdown()


def test_a_device_named_without_its_index_is_any_of_its_kind_to_the_rule(world, monkeypatch):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    whichever, first_pool, second_pool = torch.device("cuda"), object(), object()
    assert whichever != DEVICE, "Torch itself tells the two names apart"

    def refused(use, *arguments):
        with pytest.raises(memory_reservations.AdmissionRefused) as refusal:
            use(*arguments)
        assert (refusal.value.reason, refusal.value.temporary) == (memory_reservations.DEVICE_IN_USE, True)

    # One job names the device with its index and the other without, in either order.
    for taken, asked in ((DEVICE, whichever), (whichever, DEVICE), (whichever, whichever)):
        a, b = Job(), Job()
        a.run(memory_reservations.use_devices, [taken])
        refused(b.run, memory_reservations.use_devices, [asked])
        refused(memory_reservations.use_devices, [asked])
        refused(b.run, b.run(memory_reservations.current).place, {asked: GIB})
        assert b.run(memory_reservations.used_elsewhere, asked) and not a.run(memory_reservations.used_elsewhere, asked)
        # A pool's thread for the device under one name is on it under the other. The work
        # refused, the job uses the name it used.
        done = a.run(memory_reservations.hand_over, taken, first_pool)
        with pytest.raises(memory_reservations.AdmissionRefused, match="thread of another pool"):
            a.run(memory_reservations.hand_over, asked, second_pool)
        assert a.run(memory_reservations.current).devices == {taken}
        done()
        assert memory_reservations._HANDED == {}
        # A device of another kind, and with an index one of another index, is another device.
        b.run(memory_reservations.use_devices, [torch.device("xpu", 0)] + ([OTHER] if taken == DEVICE else []))
        a.end()
        b.run(memory_reservations.use_devices, [asked])
        b.end()


def take_pins(registrations=False):
    """Takes all the pinned memory there is to take, as a thread short of it does."""
    return mm.free_model_pins(100 * GIB, mm.PIN_SUBSETS, None, None, registrations=registrations)


@pytest.mark.parametrize("registrations", [False, True])
def test_pinned_memory_is_taken_from_no_model_that_another_job_or_another_run_uses(world, registrations):
    a, b = Job(), Job()
    held, mine, idle = (Patcher(world, GIB, dynamic=True) for _ in range(3))
    a.run(mm.load_models_gpu, [held])
    b.run(mm.load_models_gpu, [mine])
    mm.load_models_gpu([idle])

    def pinned(*amounts):
        held.pinned, mine.pinned, idle.pinned = (amount * GIB for amount in amounts)

    # A caller with no job takes from the model nobody holds, and from neither job's.
    pinned(1, 2, 4)
    assert take_pins(registrations) == 4 * GIB and (held.pinned, mine.pinned) == (1 * GIB, 2 * GIB)
    # A job takes from its own model and from that one, and leaves the other job's alone.
    pinned(1, 2, 4)
    assert b.run(take_pins, registrations) == 6 * GIB and held.pinned == 1 * GIB
    # With nothing to take from, it gets nothing, which is what its caller falls back on.
    assert b.run(take_pins, registrations) == 0
    # A run of the job itself: a context of the job that is not part of the run leaves the
    # model alone, and the run takes from its own model, as a model does from itself.
    beside = b.context.copy()
    b.run(b.stack.enter_context, memory_reservations.executing([mine]))
    pinned(1, 2, 4)
    assert beside.run(take_pins, registrations) == 4 * GIB and mine.pinned == 2 * GIB
    assert b.run(take_pins, registrations) == 2 * GIB
    # A model another job only runs, and one it has to itself, are in use as well.
    b.end()
    b = Job()
    for use in (memory_reservations.executing, memory_reservations.exclusive):
        with contextlib.ExitStack() as block:
            b.run(block.enter_context, use([idle]))
            pinned(1, 2, 4)
            assert take_pins(registrations) == 2 * GIB and idle.pinned == 4 * GIB
            b.run(block.close)
    a.end()
    b.end()
    # The jobs over, every model is idle.
    pinned(1, 2, 4)
    assert take_pins(registrations) == 7 * GIB


def test_nobody_starts_on_a_model_while_its_pinned_memory_is_being_taken(world):
    idle, other = Patcher(world, GIB, dynamic=True), Patcher(world, GIB, dynamic=True)
    mm.load_models_gpu([idle, other])
    idle.pinned = other.pinned = GIB
    b, seen = Job(), {}
    theirs = b.run(memory_reservations.current)

    def meanwhile():
        def others():
            # The lock is free while the pins are taken: another model is loaded and run.
            b.run(mm.load_models_gpu, [other])
            with contextvars.copy_context().run(memory_reservations.executing, [other]):
                pass
            # Whoever would start on the model is told, and has nothing of it.
            for name, use in (("load", lambda: b.run(mm.load_models_gpu, [idle])),
                              ("plan", lambda: b.run(theirs.place, weights={idle: GIB})),
                              ("run", lambda: b.run(b.stack.enter_context, memory_reservations.executing([idle]))),
                              ("unload", lambda: b.run(mm.unload_model_and_clones, idle)),
                              ("change", lambda: b.run(b.stack.enter_context, memory_reservations.exclusive([idle])))):
                try:
                    use()
                    seen[name] = "admitted"
                except memory_reservations.AdmissionRefused as refused:
                    seen[name] = (refused.reason, refused.temporary)
            seen["held"] = idle.model in theirs.models or idle.model in theirs.running or idle.model in theirs.alone
            # Another thread short of pinned memory takes it elsewhere, and from this model none.
            before = idle.pinned
            seen["another thread took"] = (b.run(take_pins), idle.pinned == before)

        idle.while_pins_are_taken = None
        thread = threading.Thread(target=others)
        thread.start()
        thread.join(10)
        seen["finished"] = not thread.is_alive()

    idle.while_pins_are_taken = meanwhile
    assert take_pins() == GIB and idle.pinned == 0
    refused = (memory_reservations.MODEL_IN_USE, True)
    assert seen == {"load": refused, "plan": refused, "run": refused, "unload": refused, "change": refused, "held": False,
                    "another thread took": (GIB, True), "finished": True}
    # The pins taken, the model is anyone's again.
    b.run(mm.load_models_gpu, [idle])
    assert idle.model in theirs.models and memory_reservations._TAKING_PINS == {}
    b.end()


def test_a_thread_short_of_pinned_memory_waits_for_no_lock(world):
    idle = Patcher(world, GIB, dynamic=True)
    mm.load_models_gpu([idle])
    idle.pinned = GIB
    locked, release, taken = threading.Event(), threading.Event(), []

    def loads():
        # A load holds the lock for as long as it takes.
        with memory_reservations.LOCK:
            locked.set()
            release.wait(10)
            # Pins are taken inside a load too, by the thread that holds the lock.
            taken.append(take_pins())

    loading = threading.Thread(target=loads)
    loading.start()
    assert locked.wait(10)
    # Another thread gets nothing while the lock is held, and gets that at once: it may be
    # inside a page-out that the load is waiting for.
    assert take_pins() == 0 and idle.pinned == GIB and loading.is_alive()
    release.set()
    loading.join(10)
    assert taken == [GIB]


def test_a_pool_thread_takes_no_pinned_memory_from_the_model_its_jobs_other_thread_is_on(world, monkeypatch):
    monkeypatch.setattr(mm, "set_torch_device", lambda device: None)
    pool = MultiGPUThreadPool([DEVICE, OTHER])
    here, there, idle = Patcher(world, GIB, dynamic=True), Patcher(world, GIB, device=OTHER, dynamic=True), Patcher(world, GIB, device=OTHER, dynamic=True)
    a, go_on, at_work = Job(), threading.Event(), threading.Event()

    def pinned():
        here.pinned = there.pinned = idle.pinned = GIB

    def works():
        at_work.set()
        return go_on.wait(10)

    try:
        a.run(mm.load_models_gpu, [here, there])
        mm.load_models_gpu([idle])
        # The thread for one device is in the middle of its work on the job's model there.
        a.run(pool.submit, OTHER, works)
        assert at_work.wait(10)
        # The thread for the other device takes pins from the job's model on its own device and
        # from a model nobody uses, wherever that is, and leaves its sibling's model alone.
        pinned()
        a.run(pool.submit, DEVICE, take_pins)
        assert pool.get_result(DEVICE) == (2 * GIB, None) and (here.pinned, there.pinned, idle.pinned) == (0, GIB, 0)
        # So does the thread that handed the work out, which waits for it.
        pinned()
        assert a.run(take_pins) == 2 * GIB and there.pinned == GIB
        # The thread that is on the model takes from it, as a model does from itself.
        pinned()
        there.while_pins_are_taken = None
        go_on.set()
        assert pool.get_result(OTHER) == (True, None)
        a.run(pool.submit, OTHER, take_pins)
        assert pool.get_result(OTHER) == (3 * GIB, None)
        # Its work done, the model is the job's other threads' to take from again.
        pinned()
        assert a.run(take_pins) == 3 * GIB
        a.end()
    finally:
        go_on.set()
        pool.shutdown()


def test_ordered_round_admits_the_next_device_before_the_first_worker_takes_its_pins(world, monkeypatch):
    from dinkster_inference.window_dispatch import ordered_device_jobs

    monkeypatch.setattr(mm, 'set_torch_device', lambda device: None)
    pool = MultiGPUThreadPool([DEVICE, OTHER])
    there = Patcher(world, GIB, device=OTHER, dynamic=True)
    job, attempted = Job(), threading.Event()
    claims = []
    enqueue = pool._work_queues[DEVICE].put

    def first_runs_before_peer_enqueue(item):
        enqueue(item)
        if item is not None:
            assert attempted.wait(10)

    def evaluate(device, value):
        if value == 2:
            with memory_reservations.taking_pins(there) as claimed:
                claims.append(claimed)
            attempted.set()
        return value * 3

    monkeypatch.setattr(pool._work_queues[DEVICE], 'put', first_runs_before_peer_enqueue)
    try:
        job.run(mm.load_models_gpu, [there])
        there.pinned = GIB
        # The second round has only one device. No dispatcher-wide hold or retry
        # is needed after the first round releases its device admissions.
        outputs = job.run(lambda: list(ordered_device_jobs(pool, [DEVICE, OTHER], [2, 5, 7], evaluate)))
        assert claims == [False]
        assert outputs == [6, 15, 21] and there.pinned == GIB
    finally:
        attempted.set()
        pool.shutdown()
        job.end()


def test_no_work_is_on_a_device_while_a_sibling_thread_takes_pins_from_the_jobs_model_there(world, monkeypatch):
    monkeypatch.setattr(mm, "set_torch_device", lambda device: None)
    third = torch.device("cuda", 2)
    pool = MultiGPUThreadPool([DEVICE, OTHER, third])
    here, there = Patcher(world, GIB, dynamic=True), Patcher(world, GIB, device=OTHER, dynamic=True)
    a, taking, handed, seen = Job(), threading.Event(), threading.Event(), {}

    def meanwhile():
        # On the thread for DEVICE, inside its claim on the job's model on OTHER.
        there.while_pins_are_taken = None
        taking.set()
        handed.wait(10)

    def works():
        # On the thread for OTHER, which adds to the stack of the job's model there.
        return id(there.model) in memory_reservations._TAKING_PINS

    try:
        a.run(mm.load_models_gpu, [here, there])
        here.pinned = there.pinned = GIB
        there.while_pins_are_taken = meanwhile
        # The thread for DEVICE is short of pinned memory while OTHER has no work, so it
        # takes from the job's model on OTHER.
        a.run(pool.submit, DEVICE, take_pins)
        assert taking.wait(10)
        # Work handed to OTHER meanwhile is either refused or does not run beside the claim.
        try:
            a.run(pool.submit, OTHER, works)
            seen["work on OTHER ran beside the claim"] = pool.get_result(OTHER)
        except memory_reservations.AdmissionRefused as refused:
            seen["refused"] = (refused.reason, refused.temporary)
        # A device the model is not on is handed work as ever, and runs it beside the claim.
        a.run(pool.submit, third, works)
        assert pool.get_result(third) == (True, None)
        handed.set()
        seen["taken"] = pool.get_result(DEVICE)

        # The thread for OTHER takes from the model there itself. More work for OTHER is handed
        # to that thread, which runs it when it is done taking.
        here.pinned = there.pinned = GIB
        there.while_pins_are_taken = meanwhile
        taking.clear()
        handed.clear()
        a.run(pool.submit, OTHER, take_pins)
        assert taking.wait(10)
        a.run(pool.submit, OTHER, works)
        handed.set()
        assert pool.get_result(OTHER) == (2 * GIB, None) and pool.get_result(OTHER) == (False, None)
        a.end()
    finally:
        handed.set()
        pool.shutdown()
    assert seen.pop("taken") == (2 * GIB, None)
    assert seen in ({"refused": (memory_reservations.MODEL_IN_USE, True)}, {"work on OTHER ran beside the claim": (False, None)})


def test_a_thread_with_its_work_of_a_step_takes_no_pins_from_the_model_of_a_device_yet_to_get_its_own(world, monkeypatch):
    monkeypatch.setattr(mm, "set_torch_device", lambda device: None)
    pool = MultiGPUThreadPool([DEVICE, OTHER])
    here, there = Patcher(world, GIB, dynamic=True), Patcher(world, GIB, device=OTHER, dynamic=True)
    a, tried, hand_over = Job(), threading.Event(), memory_reservations.hand_over

    def short_of_pins():
        # The thread of the first device, the moment it has its work.
        try:
            return take_pins()
        finally:
            tried.set()

    def later(device, pool):
        # A thread that has its work before the next device's is admitted gets its chance.
        if device == OTHER:
            tried.wait(0.2)
        return hand_over(device, pool)

    monkeypatch.setattr(memory_reservations, "hand_over", later)
    try:
        a.run(mm.load_models_gpu, [here, there])
        here.pinned = there.pinned = GIB
        a.run(pool.submit_each, {DEVICE: (short_of_pins,), OTHER: (lambda: tried.wait(10) and there.pinned,)})
        # It took its own model's pins. The other device's work was admitted before any
        # thread had its own, so that device's model kept every pin while its thread worked.
        assert pool.get_result(DEVICE) == (GIB, None) and pool.get_result(OTHER) == (GIB, None)
        assert (here.pinned, there.pinned) == (0, GIB) and not memory_reservations._TAKING_PINS
        # A round of fewer devices follows without a refusal.
        a.run(pool.submit_each, {DEVICE: (lambda: "next",)})
        assert pool.get_result(DEVICE) == ("next", None)
        a.end()
    finally:
        tried.set()
        pool.shutdown()


@pytest.mark.parametrize("alias", [False, True], ids=["indexed", "unindexed"])
@pytest.mark.parametrize("handed_first", [False, True], ids=["reset-first", "handoff-first"])
@pytest.mark.parametrize("error_type", [None, RuntimeError, mm.InterruptProcessingException])
def test_reset_and_handoff_keep_pins_on_the_device_chosen_at_placement(world, monkeypatch, alias, handed_first, error_type):
    local = threading.local()
    local.device = 1
    monkeypatch.setattr(mm, "set_torch_device", lambda device: setattr(local, "device", device.index))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: local.device)
    contexts, waits, trims, available = [], [], [], []
    ensure_available = mm.ensure_device_available

    def check_available(device):
        available.append(device)
        ensure_available(device)

    monkeypatch.setattr(mm, "ensure_device_available", check_available)

    @contextlib.contextmanager
    def device_context(device):
        contexts.append(device)
        yield

    class Ready:
        def __init__(self, device):
            self.device = device

        def synchronize(self):
            waits.append(self.device)

    monkeypatch.setattr(mm, "cuda_device_context", device_context)
    monkeypatch.setattr(mm, "current_stream", Ready)
    monkeypatch.setattr(mm.dinkster_aimdo.host_buffer, "HostBuffer", lambda *args: object())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: trims.append("process"))
    monkeypatch.setattr(mm, "soft_empty_cache", lambda *args, **kw: trims.append("soft"))
    third = torch.device("cuda", 2)
    pool = MultiGPUThreadPool([DEVICE, OTHER, third])
    here = Patcher(world, GIB, dynamic=True)
    there = Patcher(world, GIB, device=torch.device("cuda") if alias else OTHER, dynamic=True)
    job = Job()
    ready, finish = threading.Event(), threading.Event()
    error = error_type("reset interrupted") if error_type else None
    protected = False
    try:
        job.run(mm.load_models_gpu, [here, there])
        # Placement is on device 1; cleanup and final job release run on device 0.
        local.device = 0
        for patcher in (here, there):
            patcher.pinned = GIB
            pins = patcher.model.dynamic_pins[patcher.load_device]
            for subset in ("weights", "weights-loaded", "weights-fast", "patches", "patches-loaded", "patches-fast"):
                pins[subset] = (object(), [], [-1], [0], [0], {})
        if handed_first:
            def work():
                ready.set()
                assert finish.wait(5)
                return "work"
            job.run(pool.submit, OTHER, work)
            assert ready.wait(5)
            if error is not None:
                def fail_once():
                    here.while_pins_are_taken = None
                    raise error
                here.while_pins_are_taken = fail_once
            job.run(pool.submit, DEVICE, mm.reset_cast_buffers)
            _, caught = pool.get_result(DEVICE)
            assert caught is error
            protected = there.pinned == GIB
            finish.set()
            assert pool.get_result(OTHER) == ("work", None)
        else:
            def reset_claim():
                there.while_pins_are_taken = None
                ready.set()
                assert finish.wait(5)
                if error is not None:
                    raise error
            there.while_pins_are_taken = reset_claim
            job.run(pool.submit, DEVICE, mm.reset_cast_buffers)
            assert ready.wait(5)
            try:
                job.run(pool.submit, OTHER, lambda: "admitted")
                assert pool.get_result(OTHER) == ("admitted", None)
            except memory_reservations.AdmissionRefused as refused:
                protected = refused.reason == memory_reservations.MODEL_IN_USE and refused.temporary
            # A claim for device 1 must not block unrelated device 2.
            job.run(pool.submit, third, lambda: "independent")
            assert pool.get_result(third) == ("independent", None)
            finish.set()
            _, caught = pool.get_result(DEVICE)
            assert caught is error
        job.run(pool.submit, DEVICE, mm.reset_cast_buffers)
        assert pool.get_result(DEVICE) == (None, None)
        assert here.pinned == there.pinned == 0
        # Its own worker can reclaim pins, and work queued to that worker resumes.
        there.pinned = GIB
        job.run(pool.submit, OTHER, mm.reset_cast_buffers)
        assert pool.get_result(OTHER) == (None, None) and there.pinned == 0
        job.run(pool.submit_each, {DEVICE: (lambda: "retry-0",), OTHER: (lambda: "retry-1",)})
        assert pool.get_result(DEVICE) == ("retry-0", None)
        assert pool.get_result(OTHER) == ("retry-1", None)
        assert not trims and not memory_reservations._TAKING_PINS
        assert protected, "pin ownership must use the physical device retained at placement"
        assert OTHER in waits and OTHER in contexts
        assert all(device.index is not None for device in waits + contexts)
        # Final deferred cleanup runs after job ownership is dropped. It must not
        # resolve the alias again just because the releasing thread is on device 0.
        there.pinned = GIB
        mm.RESET_PINS[id(there.model)] = there
        available.clear()
        job.end()
        assert there.pinned == 0 and available == [OTHER]
    finally:
        finish.set()
        pool.shutdown()
        job.end()


def refused_in_use(run, *arguments):
    with pytest.raises(memory_reservations.AdmissionRefused, match="other patches") as refused:
        run(*arguments)
    assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)


def count_loads(monkeypatch):
    """How often a patcher has been loaded, in a list of one number."""
    loads, load = [0], model_patcher.ModelPatcher.partially_load

    def counted(patcher, *arguments, **named):
        loads[0] += 1
        return load(patcher, *arguments, **named)

    monkeypatch.setattr(model_patcher.ModelPatcher, "partially_load", counted)
    return loads


def test_a_job_joins_the_weights_that_are_on_a_held_model_and_not_those_of_the_patcher_it_names(world, monkeypatch):
    """A job samples a clone with a weight patch and drops the clone, as a node does that
    patches a model for its own sampling, and goes on holding the model. The loaded model then
    names the clone's parent, and the weights are still the clone's."""
    base, loads = sampled_model(), count_loads(monkeypatch)
    key = "diffusion_model.input_blocks.0.0.weight"

    def patched():
        clone = base.clone()
        assert clone.add_patches({key: ("diff", (torch.full_like(base.model_state_dict()[key], 0.5),))}) == [key]
        return clone

    def alone(patcher):
        result = contextvars.Context().run(sample, patcher)
        mm.free_memory(1e30, torch.device("cpu"))
        return result

    plain, with_patch = alone(base.clone()), alone(patched())
    assert not torch.equal(plain, with_patch)

    a, b = Job(), Job()
    assert torch.equal(a.run(sample, patched()), with_patch)
    gc.collect()
    loaded, there, count = mm.current_loaded_models[0], base.model.current_weight_patches_uuid, loads[0]
    assert loaded.model is base and there != base.patches_uuid
    # The patcher the loaded model names and a plain clone of it would run on the patched
    # weights. Each is told before anything is loaded or changed, and holds nothing.
    for tried in (base, base.clone()):
        refused_in_use(b.run, sample, tried)
        theirs = b.run(memory_reservations.current)
        assert mm.current_loaded_models == [loaded] and loaded.model is base and not theirs.working and not len(theirs.models)
        assert (base.model.current_weight_patches_uuid, loads[0], base.model.current_patcher) == (there, count, None)
    # When the holder has ended the same sampling loads the model with its own weights.
    a.end()
    assert torch.equal(b.run(sample, base.clone()), plain) and loads[0] == count + 1
    b.end()
    mm.free_memory(1e30, torch.device("cpu"))

    # A patcher that applies what is there joins it and is not loaded: the patched clone the
    # holder keeps and a clone of that one. A plain clone does not.
    a, b = Job(), Job()
    kept = patched()
    assert torch.equal(a.run(sample, kept), with_patch)
    count = loads[0]
    assert torch.equal(b.run(sample, kept.clone()), with_patch) and torch.equal(b.run(sample, kept), with_patch)
    refused_in_use(b.run, sample, base.clone())
    assert loads[0] == count and mm.current_loaded_models[0].model is kept
    a.end()
    b.end()
    mm.free_memory(1e30, torch.device("cpu"))

    # So do the parent and a plain clone once a clone without patches that loaded the model is
    # gone: what it left there is what they apply.
    a, b = Job(), Job()
    assert torch.equal(a.run(sample, base.clone()), plain)
    gc.collect()
    count = loads[0]
    assert mm.current_loaded_models[0].model is base
    assert torch.equal(b.run(sample, base.clone()), plain) and torch.equal(b.run(sample, base), plain)
    refused_in_use(b.run, sample, patched())
    assert loads[0] == count
    a.end()
    b.end()


def test_a_patcher_joins_with_the_run_of_its_own_and_with_what_the_load_put_on_the_model(world, monkeypatch):
    """What a load puts on a model is the loading patcher's: object patches, injections and
    the callbacks of a load and an unload. A patcher joins the model with exactly those.
    Wrappers and the callbacks of a run are called for the patcher a sampling runs."""
    callbacks, wrappers = patcher_extension.CallbacksMP, patcher_extension.WrappersMP
    base, loads, ran = sampled_model(), count_loads(monkeypatch), []

    def note(what):
        return lambda *arguments, **named: ran.append(what)

    def passes_on(what):
        def wrapper(executor, *arguments, **named):
            ran.append(what)
            return executor(*arguments, **named)
        return wrapper

    def events():
        seen = sorted(set(ran))
        ran.clear()
        return seen

    shared = base.clone()
    shared.add_callback_with_key(callbacks.ON_LOAD, "probe", note("load"))
    shared.add_callback_with_key(callbacks.ON_DETACH, "probe", note("detach"))
    shared.set_injections("probe", [patcher_extension.PatcherInjection(inject=note("inject"), eject=note("eject"))])
    # Clones made before the model is loaded: none says of itself that it has injected.
    loading, same = shared.clone(), shared.clone()
    own_run = shared.clone()
    own_run.add_wrapper_with_key(wrappers.OUTER_SAMPLE, "mine", passes_on("the wrapper of the patcher that joined"))
    own_run.add_callback_with_key(callbacks.ON_PRE_RUN, "mine", note("the pre_run of the patcher that joined"))
    loads_more, injects_other, patches_object = shared.clone(), shared.clone(), shared.clone()
    # Another callable under the key the loading patcher has one under, and another injection
    # under its key: the kinds and the keys are the same, and what a load would call is not.
    loads_more.add_callback_with_key(callbacks.ON_LOAD, "probe", note("another load"))
    injects_other.set_injections("probe", [patcher_extension.PatcherInjection(inject=note("another inject"), eject=note("another eject"))])
    patches_object.add_object_patch("manual_cast_dtype", torch.float32)

    a, b = Job(), Job()
    alone = a.run(sample, loading)
    assert {"load", "inject"} <= set(events()) and loading.is_injected and mm.current_loaded_models[0].model is loading
    count = loads[0]
    assert torch.equal(b.run(sample, same), alone) and events() == []
    assert torch.equal(b.run(sample, own_run), alone)
    assert events() == ["the pre_run of the patcher that joined", "the wrapper of the patcher that joined"]
    # A clone made of the loading patcher since it loaded has not made the injections itself
    # and takes none off, so it joins as one made before the load does.
    since = loading.clone()
    assert not since.is_injected and torch.equal(b.run(sample, since), alone) and events() == []
    # One that has made the injections itself would take them off around its cleanup, under
    # the job that holds the model, and does not join.
    injected = loading.clone()
    injected.inject_model()
    assert injected.is_injected and events() == ["inject"]
    for tried in (loads_more, injects_other, patches_object, injected):
        refused_in_use(b.run, sample, tried)
    assert (events(), loads[0], loading.is_injected) == ([], count, True) and mm.current_loaded_models[0].model is loading
    a.end()
    b.end()
    mm.free_memory(1e30, torch.device("cpu"))
    assert events() == ["detach", "eject"]

    # A loading patcher that goes takes its injections off, and the model stays loaded under
    # its parent's name. A patcher with those injections does not join what is left: nothing
    # would make them again. With no job on the model it loads, and makes them.
    a, b = Job(), Job()
    a.run(sample, shared.clone())
    gc.collect()
    assert "eject" in events() and mm.current_loaded_models[0].model is shared
    count = loads[0]
    refused_in_use(b.run, sample, same)
    assert (events(), loads[0]) == ([], count)
    a.end()
    assert torch.equal(b.run(sample, same), alone) and "inject" in events()
    b.end()


class Brought:
    """A patch of a patcher's options, which a load takes to the device and the dtype."""

    def __init__(self):
        self.went = []

    def to(self, where):
        self.went.append(where)
        return self


def test_what_the_options_of_a_joining_patcher_bring_to_a_forward_goes_to_the_device(world, monkeypatch):
    base, loads = sampled_model(), count_loads(monkeypatch)
    loading, joining, other = base.clone(), base.clone(), base.clone()
    mine, unmoved = Brought(), Brought()
    joining.set_model_patch(mine, "attn1_patch")
    other.set_model_patch(unmoved, "attn1_patch")
    other.add_object_patch("manual_cast_dtype", torch.float32)
    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [loading])
    b.run(mm.load_models_gpu, [joining])
    assert loads[0] == 1 and mine.went == [torch.device("cpu"), joining.model_dtype()]
    # A patcher that is refused has changed nothing, its own options included.
    refused_in_use(b.run, mm.load_models_gpu, [other])
    assert unmoved.went == [] and loads[0] == 1
    a.end()
    b.end()


@pytest.mark.parametrize("dynamic", [False, True])
def test_a_load_joins_what_a_patcher_that_is_gone_left_loaded_and_not_what_its_parent_would_load(world, dynamic):
    parent = Patcher(world, 3 * GIB, dynamic=dynamic)

    def clone(patches=()):
        patcher = Patcher(world, 3 * GIB, module=parent.model, patches=patches, dynamic=dynamic)
        patcher.parent = parent
        return patcher

    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [clone(("style",))], memory_required=1 * GIB)
    gc.collect()
    assert mm.current_loaded_models[0].model is parent and parent.model.patched_by == ("style",)
    for tried in (parent, clone()):
        refused_in_use(b.run, mm.load_models_gpu, [tried], 1 * GIB)
        assert (tried.loads, parent.detached, parent.model.patched_by) == (0, 0, ("style",))
    same = clone(("style",))
    b.run(mm.load_models_gpu, [same], memory_required=1 * GIB)
    assert (same.loads, parent.detached) == (0, 0) and parent.model in b.run(memory_reservations.current).models
    a.end()
    b.end()
    # With no job on the model the plain clone loads, and its patches are the model's.
    c, plain = Job(), clone()
    c.run(mm.load_models_gpu, [plain], memory_required=1 * GIB)
    assert plain.loads == 1 and parent.model.patched_by == ()
    c.end()


def test_a_dynamic_patcher_joins_by_what_its_load_applied(world, monkeypatch):
    """The patcher class whose weights AIMDO places, its clones and its finalizer, with the
    staging of a load left out: there is no device here to stage on."""
    staged = []

    def stage(patcher, device, extra_memory=0, force_patch_weights=False):
        # What `ModelPatcherDynamic.partially_load` decides and leaves on the model.
        staged.append(patcher.model.current_weight_patches_uuid not in (None, patcher.patches_uuid))
        patcher.model.current_weight_patches_uuid = patcher.patches_uuid

    monkeypatch.setattr(model_patcher.dinkster_aimdo.host_buffer, "HostBuffer", lambda *args: types.SimpleNamespace(size=0))
    monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "partially_load", stage)
    monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "partially_unload_ram", lambda patcher, ram_to_unload: 0)
    layer = torch.nn.Linear(2, 2)
    base = model_patcher.ModelPatcherDynamic(layer, DEVICE, torch.device("cpu"))
    assert base.is_dynamic() and base.clone().is_dynamic()

    def patched():
        clone = base.clone()
        assert clone.add_patches({"weight": ("diff", (torch.ones(2, 2),))}) == ["weight"]
        return clone

    a, b = Job(), Job()
    a.run(mm.load_models_gpu, [patched()])
    gc.collect()
    there = layer.current_weight_patches_uuid
    assert mm.current_loaded_models[0].model is base and there != base.patches_uuid
    for tried in (base, base.clone()):
        refused_in_use(b.run, mm.load_models_gpu, [tried])
    assert staged == [False] and layer.current_weight_patches_uuid == there
    a.end()
    # With no job on the model a plain clone stages it again, over the other patches.
    plain = base.clone()
    b.run(mm.load_models_gpu, [plain])
    assert staged == [False, True] and layer.current_weight_patches_uuid == base.patches_uuid
    # Its clone joins what it staged, in another job, and a patched one does not.
    c = Job()
    c.run(mm.load_models_gpu, [plain.clone()])
    refused_in_use(c.run, mm.load_models_gpu, [patched()])
    assert staged == [False, True]
    b.end()
    c.end()


class Injected:
    """A model with an injection that changes what it computes, which one ejection undoes
    exactly, a callback of an unload and a patch in its options: what the finalizer of a
    patcher touches on the model its clones share."""

    def __init__(self):
        self.base, self.done, self.brought = sampled_model(), [], Brought()
        self.before = lambda what: None
        self.original = self.weight().detach().clone()
        self.shared = self.base.clone()
        self.shared.set_injections("flip", [patcher_extension.PatcherInjection(inject=self.flip("inject"), eject=self.flip("eject"))])
        self.shared.add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", lambda *arguments: self.done.append("detach"))
        self.shared.set_model_patch(self.brought, "attn1_patch")
        self.plain, self.with_injection = self.alone(self.base.clone()), self.alone(self.shared.clone())
        assert not torch.equal(self.plain, self.with_injection) and self.seen()[2:] == ("as loaded", 0)
        self.reached, self.resume = threading.Event(), threading.Event()

    def weight(self):
        return self.base.model.diffusion_model.input_blocks[0][0].weight

    def flip(self, what):
        def flipped(patcher):
            self.before(what)
            self.done.append(what)
            self.weight().data.neg_()
        return flipped

    def alone(self, patcher):
        result = contextvars.Context().run(sample, patcher)
        mm.free_memory(1e30, torch.device("cpu"))
        return result

    def seen(self):
        """What has been done to the model so far, and how it is: the calls, the moves of the
        patch, the weight the injection flips, and the injections made and not taken off."""
        weight = "as loaded" if torch.equal(self.weight(), self.original) else "flipped" if torch.equal(self.weight(), -self.original) else "neither"
        return list(self.done), list(self.brought.went), weight, self.done.count("inject") - self.done.count("eject")

    def held_up(self, *arguments):
        if not self.reached.is_set():
            self.reached.set()
            assert self.resume.wait(10)

    def between_two_steps(self, job, patcher):
        """Starts a sampling of `patcher` in `job` and returns once it is between two steps,
        with the thread and the list its result goes to."""
        results = []
        sampling = threading.Thread(target=lambda: results.append(job.run(sample, patcher, self.held_up)))
        sampling.start()
        assert self.reached.wait(10)
        return sampling, results

    def ended(self, sampling, results):
        self.resume.set()
        sampling.join(10)
        assert not sampling.is_alive() and len(results) == 1
        return results[0]


def test_a_clone_that_goes_while_a_job_runs_the_model_leaves_the_model_to_the_run(world):
    """When a clone of the patcher a job samples goes, between two steps of that sampling,
    its finalizer would call the unload callbacks and take the shared patches off the
    device. The injections are not its own: a clone has made none until it injects."""
    model = Injected()
    a, b = Job(), Job()
    loading = model.shared.clone()
    sampling, results = model.between_two_steps(a, loading)
    before = model.seen()
    assert before[2:] == ("flipped", 1) and loading.is_injected

    def refused_and_dropped():
        # Another job is told that the model is run, and drops the clone it made for it.
        clone = loading.clone()
        try:
            b.run(sample, clone)
        except memory_reservations.AdmissionRefused as refused:
            return refused.reason

    assert refused_and_dropped() == memory_reservations.MODEL_IN_USE
    loading.clone()
    gc.collect()
    # The run has the model as its patcher left it.
    assert model.seen() == before and loading.is_injected
    assert torch.equal(model.ended(sampling, results), model.with_injection)
    # The run is over. The clones have called their callbacks and taken nothing off: the
    # injections are the loading patcher's, which still has them on the model.
    after = model.seen()
    assert after[2:] == ("flipped", 1) and loading.is_injected and after[0].count("detach") == before[0].count("detach") + 2
    assert torch.equal(b.run(sample, loading), model.with_injection)
    a.end()
    b.end()
    mm.free_memory(1e30, torch.device("cpu"))
    # Unloaded, the model is as it was: every injection was taken off once.
    assert model.seen()[2:] == ("as loaded", 0)
    assert torch.equal(model.alone(model.base.clone()), model.plain)


def test_the_patcher_that_loaded_a_model_takes_its_injections_off_once_the_run_of_a_job_that_joined_is_over(world):
    model = Injected()
    a, b = Job(), Job()
    # Made before the model is loaded: it does not say of itself that it has injected.
    joining = model.shared.clone()
    loading = model.shared.clone()
    assert torch.equal(a.run(sample, loading), model.with_injection)
    sampling, results = model.between_two_steps(b, joining)
    before = model.seen()
    assert before[2:] == ("flipped", 1) and len(mm.current_loaded_models) == 1
    # The job that loaded the model drops its patcher and goes on holding the model, while
    # the job that joined is between two steps.
    del loading
    gc.collect()
    assert model.seen() == before
    assert torch.equal(model.ended(sampling, results), model.with_injection)
    gc.collect()
    # The run is over: the patcher has taken its injections off and called its callback,
    # once, and the loaded model names its parent.
    after = model.seen()
    assert after[2:] == ("as loaded", 0) and after[0][len(before[0]):].count("eject") == 1
    assert after[0][len(before[0]):].count("detach") == 1 and mm.current_loaded_models[0].model is model.shared
    # Nothing would make the injections again for a patcher that joins what is left.
    refused_in_use(b.run, sample, joining)
    a.end()
    assert torch.equal(b.run(sample, joining), model.with_injection)
    b.end()
    del joining
    gc.collect()
    mm.free_memory(1e30, torch.device("cpu"))
    assert model.seen()[2:] == ("as loaded", 0)
    assert torch.equal(model.alone(model.base.clone()), model.plain)


def dropped_on_a_thread(patchers):
    """A thread that drops the only reference to the patchers in `patchers` when it is
    started, so that their finalizers run on it."""
    def drop():
        patchers.clear()
        gc.collect()

    return threading.Thread(target=drop)


def test_no_run_of_a_model_starts_while_a_patcher_that_has_gone_does_its_work_on_it(world):
    """The patcher that loaded a model goes while no job runs the model, and its finalizer
    is held up in the first callback it calls, before it takes the injections off."""
    model = Injected()
    at_work, go_on = threading.Event(), threading.Event()

    def held_up(patcher):
        if dropping.is_alive() and not at_work.is_set():
            at_work.set()
            assert go_on.wait(10)

    model.shared.add_callback_with_key(patcher_extension.CallbacksMP.ON_UNLOAD_RAM, "probe", held_up)
    a, b = Job(), Job()
    joining = model.shared.clone()
    loading = [model.shared.clone()]
    dropping = dropped_on_a_thread(loading)
    assert torch.equal(a.run(sample, loading[0]), model.with_injection)
    dropping.start()
    assert at_work.wait(10)
    before = model.seen()
    assert before[2:] == ("flipped", 1)
    # A run that started now would have the injections taken off in the middle of it.
    with pytest.raises(memory_reservations.AdmissionRefused, match="has gone") as refused:
        b.run(sample, joining)
    assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
    assert model.seen() == before and not b.run(memory_reservations.current).running, "a refused run is no run"
    go_on.set()
    dropping.join(10)
    assert not dropping.is_alive()
    after = model.seen()
    done = after[0][len(before[0]):]
    assert after[2:] == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    a.end()
    assert torch.equal(b.run(sample, joining), model.with_injection)
    b.end()
    del joining
    gc.collect()
    mm.free_memory(1e30, torch.device("cpu"))
    assert model.seen()[2:] == ("as loaded", 0)


@pytest.mark.parametrize("the_run_ends", ["before the patcher is put down", "after the finalizer has claimed its work and seen it"])
def test_a_patcher_that_goes_as_the_run_of_its_model_ends_does_its_work_without_a_later_load(world, monkeypatch, the_run_ends):
    """The patcher that loaded a model goes on one thread while the run of a job that
    joined ends on another. Nothing is loaded and no run ends afterwards."""
    model = Injected()
    waiting, ended = threading.Event(), threading.Event()

    def until_the_run_has_ended():
        if threading.current_thread() is dropping and not waiting.is_set():
            waiting.set()
            assert ended.wait(10)

    class Left(list):
        def append(self, left):
            until_the_run_has_ended()
            super().append(left)

    run_by_a_job, looks = memory_reservations._run_by_a_job, []

    def seen_running(module):
        running = run_by_a_job(module)
        if running and threading.current_thread() is dropping:
            looks.append(module)
            if len(looks) == 1:
                # As if the run had started right after this look: the finalizer goes on
                # to claim its work, and sees the run then.
                return False
            until_the_run_has_ended()
        return running

    if the_run_ends == "before the patcher is put down":
        monkeypatch.setattr(memory_reservations, "_LEFT", Left())
    else:
        monkeypatch.setattr(memory_reservations, "_run_by_a_job", seen_running)
    a, b = Job(), Job()
    joining = model.shared.clone()
    loading = [model.shared.clone()]
    dropping = dropped_on_a_thread(loading)
    assert torch.equal(a.run(sample, loading[0]), model.with_injection)
    sampling, results = model.between_two_steps(b, joining)
    before = model.seen()
    assert before[2:] == ("flipped", 1)
    dropping.start()
    assert waiting.wait(10)
    assert model.seen() == before
    assert torch.equal(model.ended(sampling, results), model.with_injection)
    assert model.seen() == before
    ended.set()
    dropping.join(10)
    assert not dropping.is_alive()
    after = model.seen()
    done = after[0][len(before[0]):]
    assert after[2:] == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    refused_in_use(b.run, sample, joining)
    a.end()
    assert torch.equal(b.run(sample, joining), model.with_injection)
    b.end()
    del joining
    gc.collect()
    mm.free_memory(1e30, torch.device("cpu"))
    assert model.seen()[2:] == ("as loaded", 0)


PIN = 8  # the bytes of each pin of `Pinned`


class HostBuffer:
    """A host buffer of which only the size is kept: what is unpinned is cut off its end."""

    def __init__(self, *sizes):
        self.size = 0

    def truncate(self, offset, do_unregister=False):
        self.size = offset


class Pinned:
    """A model whose weights AIMDO places, loaded by its only patcher and used by nobody,
    with each of its four layers pinned in one subset as a forward pins them. The staging
    of a load is left out, there is no device here to stage on, and the pins are taken off
    by `ModelPatcherDynamic.partially_unload_ram` as it is."""

    def __init__(self, monkeypatch, subset="weights"):
        def stage(patcher, device, extra_memory=0, force_patch_weights=False):
            patcher.model.current_weight_patches_uuid = patcher.patches_uuid

        monkeypatch.setattr(model_patcher.dinkster_aimdo.host_buffer, "HostBuffer", HostBuffer)
        monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "partially_load", stage)
        monkeypatch.setattr(mm, "RESET_PINS", {})
        self.subset = subset
        self.model = torch.nn.Sequential(*(torch.nn.Linear(2, 2) for _ in range(4)))
        self.patchers = [model_patcher.ModelPatcherDynamic(self.model, DEVICE, torch.device("cpu"))]
        job = Job()
        job.run(mm.load_models_gpu, [self.patchers[0]])
        job.end()
        hostbuf, stack, split, *_ = self.model.dynamic_pins[DEVICE][subset]
        for layer in self.model:
            layer._pins = {subset: {"pin": torch.zeros(PIN, dtype=torch.uint8), "registered": False,
                                    "balancer_entry": [0, 0, layer], "stack_index": len(stack)}}
            stack.append((layer, hostbuf.size))
            hostbuf.size += PIN
        split[0] = len(stack) - 1

    def pins(self):
        """The layers that are pinned, the pins on the stack, and the layers that are
        pinned with their pin off the stack: nothing takes such a pin off again, and the
        buffer under it is cut when a pin below it goes."""
        stacked = [layer for layer, _ in self.model.dynamic_pins[DEVICE][self.subset][1]]
        pinned = [layer for layer in self.model if "pin" in layer._pins[self.subset]]
        return len(pinned), len(stacked), sum(all(layer is not other for other in stacked) for layer in pinned)

    def named(self):
        """Whether each loaded model names a patcher, which is how a thread that takes
        pins finds a model."""
        return [loaded.model is not None for loaded in mm.current_loaded_models]

    def take(self, kind):
        """What a thread short of pinned memory does for the size of one pin, or what the
        end of a job does after a reset has put down the loaded models for it."""
        if kind == "eviction":
            return mm.free_model_pins(PIN, mm.PIN_SUBSETS, None, None)
        found = [loaded.model for loaded in mm.current_loaded_models]
        with mm.RESET_LOCK:
            mm.RESET_PINS.update({id(patcher.model): patcher for patcher in found if patcher is not None and patcher.is_dynamic()})
        del found
        return mm.reclaim_reset_pins([self.model])


class HeldAtAPin:
    """Holds one thread up where the walk of a pin stack has read the pin on top and has
    not taken it off: in `flush_pin`, the first time the thread `who()` calls it."""

    def __init__(self, monkeypatch, who):
        self.reached, self.resume = threading.Event(), threading.Event()
        pinned_memory = model_patcher.dinkster_inference.pinned_memory
        flush = pinned_memory.flush_pin

        def held_up(module, module_pin):
            if threading.current_thread() is who() and not self.reached.is_set():
                self.reached.set()
                assert self.resume.wait(10)
            return flush(module, module_pin)

        monkeypatch.setattr(pinned_memory, "flush_pin", held_up)


def finalizers_that_failed(caplog):
    return [record.exc_info[0].__name__ for record in caplog.records if "finalizer of a patcher failed" in record.getMessage()]


@pytest.mark.parametrize("taking", ["eviction", "reset"])
def test_no_thread_takes_the_pins_of_a_model_while_its_last_patcher_gives_them_up(world, monkeypatch, caplog, taking):
    """The only patcher of a dynamic model goes while nobody uses the model, and its
    finalizer is held up at the first pin it gives up. The loaded model names the patcher
    until its work is done, so a thread that takes pins finds the model meanwhile."""
    pinned = Pinned(monkeypatch, "weights" if taking == "eviction" else "patches")
    dropping = dropped_on_a_thread(pinned.patchers)
    held = HeldAtAPin(monkeypatch, lambda: dropping)
    dropping.start()
    assert held.reached.wait(10), "the finalizer of the only patcher gave up no pin"
    try:
        named, before = pinned.named(), pinned.pins()
        pinned.take(taking)
        meanwhile = pinned.pins()
    finally:
        held.resume.set()
        dropping.join(10)
    assert not dropping.is_alive() and before == (4, 4, 0)
    assert named == [True], "no thread finds the model while its last patcher does its work"
    # Nothing was taken meanwhile, the finalizer gave up every pin, and none is left off the stack.
    assert (meanwhile, finalizers_that_failed(caplog), pinned.pins()) == (before, [], (0, 0, 0))
    assert memory_reservations._TAKING_PINS == {}


@pytest.mark.parametrize("taking", ["eviction", "reset"])
def test_the_last_patcher_of_a_model_gives_up_no_pin_while_a_thread_takes_pins_of_the_model(world, monkeypatch, caplog, taking):
    """The only patcher of a dynamic model goes while a job runs the model, so its work
    waits. The run is over when what it queued has run, which nobody says. A thread then
    takes pins of the model and is held up at the first, and another thread looks for the
    work of patchers that have gone, as one does that leaves a run."""
    pinned = Pinned(monkeypatch, "weights" if taking == "eviction" else "patches")
    running, run_by_a_job = [True], memory_reservations._run_by_a_job
    monkeypatch.setattr(memory_reservations, "_run_by_a_job", lambda model: running[0] or run_by_a_job(model))
    dropping = dropped_on_a_thread(pinned.patchers)
    dropping.start()
    dropping.join(10)
    assert not dropping.is_alive() and pinned.pins() == (4, 4, 0), "the work did not wait for the run"
    named = pinned.named()
    running[0] = False
    errors = []

    def take():
        try:
            pinned.take(taking)
        except Exception as error:
            errors.append(type(error).__name__)

    taker = threading.Thread(target=take)
    held = HeldAtAPin(monkeypatch, lambda: taker)
    taker.start()
    while taker.is_alive() and not held.reached.wait(0.01):
        pass
    # A thread that was given no pins of the model is at none, and the work goes ahead.
    at_a_pin = held.reached.is_set()
    try:
        before = pinned.pins()
        memory_reservations.settle()
        meanwhile = pinned.pins()
    finally:
        held.resume.set()
        taker.join(10)
    assert not taker.is_alive()
    # Whoever looks next does the work that waited for the pins to be taken.
    memory_reservations.settle()
    assert named == [True], "no thread finds the model while the work of its last patcher waits"
    # The finalizer gave up nothing while the pins were being taken, neither failed, and
    # no pin is left.
    assert (meanwhile if at_a_pin else before, errors, finalizers_that_failed(caplog), pinned.pins()) == (before, [], [], (0, 0, 0))
    assert memory_reservations._TAKING_PINS == {}


@pytest.mark.parametrize("first", ["the finalizer", "the thread that takes pins"])
def test_a_clone_that_goes_beside_another_patcher_leaves_the_pins_of_their_model_alone(world, monkeypatch, caplog, first):
    """A dynamic patcher gives up the pins of its model only when no other dynamic patcher
    of the model is left. One that goes beside another calls the callbacks of a detach and
    touches no pin, so its work and a thread that takes pins have nothing in common."""
    pinned = Pinned(monkeypatch)
    going = [pinned.patchers[0].clone()]
    at_work, go_on = threading.Event(), threading.Event()

    def held_up(*arguments):
        if threading.current_thread() is dropping and not at_work.is_set():
            at_work.set()
            assert go_on.wait(10)

    going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", held_up)
    dropping = dropped_on_a_thread(going)
    taker = threading.Thread(target=pinned.take, args=("eviction",))
    held = HeldAtAPin(monkeypatch, lambda: taker)
    try:
        if first == "the finalizer":
            dropping.start()
            assert at_work.wait(10), "the finalizer of the clone called no callback of a detach"
            pinned.take("eviction")
            meanwhile = pinned.pins()
        else:
            taker.start()
            assert held.reached.wait(10)
            go_on.set()
            dropping.start()
            dropping.join(10)
            meanwhile = pinned.pins()
    finally:
        go_on.set()
        held.resume.set()
        for thread in (dropping, taker):
            if thread.ident is not None:
                thread.join(10)
    assert not dropping.is_alive() and not taker.is_alive()
    memory_reservations.settle()
    # Whether or not the two were let in together, the pins are those that were taken
    # whole: every pinned layer has its pin on the stack.
    assert meanwhile in ((4, 4, 0), (3, 3, 0)) and pinned.pins() in ((4, 4, 0), (3, 3, 0))
    assert finalizers_that_failed(caplog) == [] and memory_reservations._TAKING_PINS == {}


class StagingReaders:
    """Readers of the pins of a `Pinned` model, put down and taken off as the staging of a
    block that has not run yet does: `registered_packed_source` keeps the pin for a copy
    that is queued out of it, and `cleanup_cast_module` gives it back once that copy is
    proven over."""

    def __init__(self, monkeypatch, pinned):
        monkeypatch.setattr(dinkster_inference.memory_management, "vram_aligned_size", lambda tensors: PIN)
        for layer in pinned.model:
            layer._pin_state = pinned.model.dynamic_pins[DEVICE]
            layer._pins[pinned.subset]["registered"] = True

    def start(self, layer):
        source = model_patcher.dinkster_inference.pinned_memory.registered_packed_source(layer, acquire=True)
        if source is not None:
            mm.PREFETCHED_CASTS[layer] = {"signature": None, "resident": False, "allocation": None,
                                          "planned_scratch": True, "packed_source": source}
        return source is not None

    def end(self, layer):
        mm.cleanup_cast_module(layer)


@pytest.mark.parametrize("readers", [1, 2])
def test_the_last_patcher_of_a_model_gives_up_no_pin_while_staging_reads_one(world, monkeypatch, caplog, readers):
    """Staging reads pins of a dynamic model that no job runs, and the only patcher of the
    model goes. Its work waits for the readers: it could not give up a pin that is read,
    nor one under it. Whoever takes the last reader off does the work, with no job and
    with nobody else looking."""
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    read = list(pinned.model)[-readers:]
    assert all(staging.start(layer) for layer in read)
    pinned.patchers.clear()
    gc.collect()
    waiting = (pinned.pins(), len(memory_reservations._LEFT), pinned.named())
    for layer in read[:-1]:
        staging.end(layer)
    with_one_left = (pinned.pins(), len(memory_reservations._LEFT))
    staging.end(read[-1])
    assert waiting == ((4, 4, 0), 1, [True]) and with_one_left == ((4, 4, 0), 1)
    assert (pinned.pins(), list(memory_reservations._LEFT), finalizers_that_failed(caplog)) == ((0, 0, 0), [], [])
    assert not pinned.model.dynamic_pins[DEVICE]["staging_readers"]


def test_the_work_of_a_patcher_keeps_waiting_for_a_staging_reader_whose_copy_is_not_proven_over(world, monkeypatch, caplog):
    """The wait for the copy a reader read for fails, so the reader keeps its pin and is
    not taken off. The only patcher of the model goes: its work keeps waiting, whoever
    looks. Once the copy is proven over, taking the reader off does the work."""
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    top = pinned.model[3]
    assert staging.start(top)
    mm.PREFETCHED_CASTS[top]["completion_error"] = RuntimeError("the device did not answer")
    pinned.patchers.clear()
    gc.collect()
    with pytest.raises(RuntimeError, match="unproven completion"):
        staging.end(top)
    memory_reservations.settle()
    unproven = (pinned.pins(), len(memory_reservations._LEFT), top._pins["weights"]["staging_readers"])
    del mm.PREFETCHED_CASTS[top]["completion_error"]
    staging.end(top)
    assert unproven == ((4, 4, 0), 1, 1)
    assert (pinned.pins(), list(memory_reservations._LEFT), finalizers_that_failed(caplog)) == ((0, 0, 0), [], [])
    assert not pinned.model.dynamic_pins[DEVICE]["staging_readers"]


def test_staging_reads_no_pin_of_a_model_while_its_last_patcher_gives_them_up(world, monkeypatch, caplog):
    """The finalizer of the only patcher of a model is held up at the first pin it gives
    up, the one on top. Staging then asks for the pin at the bottom, which the finalizer
    has not reached: it gets none and casts without it, and every pin is given up."""
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    bottom = pinned.model[0]
    dropping = dropped_on_a_thread(pinned.patchers)
    held = HeldAtAPin(monkeypatch, lambda: dropping)
    dropping.start()
    assert held.reached.wait(10), "the finalizer of the only patcher gave up no pin"
    try:
        admitted, counted = staging.start(bottom), pinned.model.dynamic_pins[DEVICE].get("staging_readers", 0)
    finally:
        held.resume.set()
        dropping.join(10)
    assert not dropping.is_alive()
    assert (admitted, counted, bottom._pins["weights"].get("staging_readers", 0)) == (False, 0, 0)
    assert (pinned.pins(), list(memory_reservations._LEFT), finalizers_that_failed(caplog)) == ((0, 0, 0), [], [])


def test_the_work_of_a_clone_that_goes_waits_for_staging_readers_and_keeps_no_new_clone_out(world, monkeypatch, caplog):
    """A clone goes beside the patcher that stays while staging reads a pin of their model.
    Its work waits for the reader as that of the last patcher does. A clone made meanwhile
    is loaded by a job as ever, and neither that load nor the end of the job does the
    work. It is done once, when the reader is taken off, and touches no pin."""
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    detached = []
    going = [pinned.patchers[0].clone()]
    going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", lambda *arguments: detached.append(1))
    assert staging.start(pinned.model[3])
    going.clear()
    gc.collect()
    waiting = list(detached)
    new = pinned.patchers[0].clone()
    job = Job()
    try:
        job.run(mm.load_models_gpu, [new])
    finally:
        job.end()
    after_the_job = list(detached)
    staging.end(pinned.model[3])
    assert (waiting, after_the_job, detached) == ([], [], [1])
    assert (pinned.pins(), list(memory_reservations._LEFT), finalizers_that_failed(caplog)) == ((4, 4, 0), [], [])
    assert not pinned.model.dynamic_pins[DEVICE]["staging_readers"]


def test_the_work_that_waited_for_a_staging_reader_is_done_after_the_cleanup_of_its_unit(world, monkeypatch, caplog):
    """A staged unit of two modules is cleaned up, and the first of them has the only
    reader of the model, which a clone that has gone waits for. The work of the clone
    calls callbacks: it is done once the cast of the second module is given back as
    well, not between the two."""
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    first, second = pinned.model[3], pinned.model[2]
    still_cast = []
    going = [pinned.patchers[0].clone()]
    going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe",
                                   lambda *arguments: still_cast.append(second in mm.PREFETCHED_CASTS))
    assert staging.start(first)
    mm.PREFETCHED_CASTS[second] = {"signature": None, "resident": False, "allocation": None}
    going.clear()
    gc.collect()
    waiting = list(still_cast)
    model_patcher.dinkster_inference.model_prefetch.cleanup_prefetched_modules(pinned.model, [first, second])
    assert (waiting, still_cast) == ([], [False])
    assert (pinned.pins(), list(memory_reservations._LEFT), finalizers_that_failed(caplog)) == ((4, 4, 0), [], [])


def test_a_staging_reader_whose_cast_the_device_does_not_give_back_stays(world, monkeypatch, caplog):
    """The device fails to give back the cast a staging reader read for, so nothing says
    it is done with the cast. The reader stays, and the work of the only patcher of the
    model, which has gone, keeps waiting for it, whoever looks."""
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    monkeypatch.setattr(mm.dinkster_inference.graph_memory, "_QUARANTINED", [])
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    top = pinned.model[3]
    assert staging.start(top)
    mm.PREFETCHED_CASTS[top]["signature"] = b"faulted"
    monkeypatch.setattr(top, "_v", None, raising=False)

    def unpin(allocation):
        raise RuntimeError("VBAR unpin failed")

    monkeypatch.setattr(mm.dinkster_aimdo.model_vbar, "vbar_unpin", unpin)
    pinned.patchers.clear()
    gc.collect()
    with pytest.raises(RuntimeError, match="VBAR unpin failed"):
        staging.end(top)
    memory_reservations.settle()
    kept = (pinned.pins(), len(memory_reservations._LEFT), top._pins["weights"]["staging_readers"],
            pinned.model.dynamic_pins[DEVICE]["staging_readers"])
    # The work is left to no later test.
    pinned.model.dynamic_pins[DEVICE]["staging_readers"] = 0
    memory_reservations.settle()
    assert kept == ((4, 4, 0), 1, 1, 1) and finalizers_that_failed(caplog) == []


def test_the_cleanup_of_a_cast_that_staging_did_not_make_waits_for_no_load(world, monkeypatch):
    """A load holds the lock of the reservations for as long as it takes. A forward
    beside it gives back the casts it prefetched without staging, which have no reader:
    it does not wait for the load."""
    pinned = Pinned(monkeypatch)
    layer = pinned.model[0]
    mm.PREFETCHED_CASTS[layer] = {"signature": None, "resident": False, "allocation": None}
    loading, given_back, gave_up = threading.Event(), threading.Event(), threading.Event()

    def load():
        with memory_reservations.LOCK:
            loading.set()
            if not given_back.wait(5):
                gave_up.set()

    loader = threading.Thread(target=load)
    loader.start()
    try:
        assert loading.wait(10)
        mm.cleanup_cast_module(layer)
    finally:
        given_back.set()
        loader.join(10)
    assert not gave_up.is_set() and layer not in mm.PREFETCHED_CASTS


def test_a_staging_reader_that_goes_inside_a_run_of_a_job_leaves_the_work_to_the_run(world, monkeypatch, caplog):
    """A job runs a model, staging reads a pin of it inside the run, and a clone goes
    meanwhile. The reader is let in as ever. Taking it off does not do the work of the
    clone: the run is busy with the model, and its work waits for the run as before."""
    pinned = Pinned(monkeypatch)
    staging = StagingReaders(monkeypatch, pinned)
    detached = []
    going = [pinned.patchers[0].clone()]
    going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", lambda *arguments: detached.append(1))

    def run():
        with memory_reservations.executing([pinned.patchers[0]]):
            admitted = staging.start(pinned.model[3])
            going.clear()
            gc.collect()
            staging.end(pinned.model[3])
            return admitted, list(detached)

    job = Job()
    try:
        inside = job.run(run)
    finally:
        job.end()
    assert inside == (True, []) and detached == [1]
    assert (pinned.pins(), list(memory_reservations._LEFT), finalizers_that_failed(caplog)) == ((4, 4, 0), [], [])
    assert not pinned.model.dynamic_pins[DEVICE]["staging_readers"]


@pytest.mark.parametrize("module, owner, operation", [
    ("sd", "CLIP", "encode_from_tokens_scheduled"),
    ("sd", "CLIP", "encode_from_tokens"),
    ("sd", "CLIP", "generate"),
    ("clip_vision", "ClipVisionModel", "encode_image"),
    ("bg_removal_model", "BackgroundRemovalModel", "encode_image"),
    ("ldm.moge.model", "MoGeModel", "infer"),
    ("ldm.hunyuan_video.upsampler", "HunyuanVideo15SRModel", "resample_latent"),
    ("audio_encoders.audio_encoders", "AudioEncoderModel", "encode_audio"),
    ("audio_encoders.audio_encoders", "SheetSage2AudioEncoder", "generate_abc"),
])
def test_an_operation_that_loads_its_model_and_forwards_it_is_a_run_of_the_model(monkeypatch, module, owner, operation):
    """An encoding, a generation or an inference loads the model of its owner's patcher
    and forwards it. It asks for the run of that model before it does anything else, so
    a refusal leaves everything as it was and nothing of a patcher that goes is done on
    the model in the middle of the forward."""
    class Asked(Exception):
        pass

    asked = []

    @contextlib.contextmanager
    def executing(patchers, **options):
        asked.append((patchers, options))
        raise Asked()
        yield

    monkeypatch.setattr(memory_reservations, "executing", executing)
    # Anything else the operation touched would fail on an owner with nothing but a patcher.
    me = types.SimpleNamespace(patcher=object())
    with pytest.raises(Asked):
        getattr(getattr(importlib.import_module("dinkster_inference." + module), owner), operation)(me)
    assert asked == [([me.patcher], {})]


import pin_claims_beside_finalizer_cuda as pin_probe  # noqa: E402

# What a run of the device probe is started on, as its arguments and as each process reads them.
STARTED_ON = ["--head", "0123456789abcdef0123456789abcdef01234567", "--gpu-uuid", "GPU-aaaa", "--gpu-count", "2", "--power-cap-watts", "350",
              "--aimdo-version", "0.6.2.post2", "--aimdo-native-sha256", "ab" * 32]
EXPECT = pin_probe.parse(STARTED_ON)[1]


def reported(case, **changed):
    """What a case of the device probe reports when the two were made to meet and neither
    was at the pins of the model while the other was, with `changed` in its place. A value
    of `...` takes the fact out."""
    whole, less = ({"weights": {"pinned": pinned, "stacked": pinned, "pinned_off_the_stack": 0}} for pinned in (6, 5))
    seen = {"case": case, "finished": True, "pins_after_the_forward": whole, "top_pin_bytes": 8, "pins_before": whole, "pins_meanwhile": whole,
            "threads_unfinished": [], "failures_logged": [], "pin_claims_left": 0, "finalizer_work_left": 0, "evicted_bytes": 0,
            "buffer_bytes_at_the_end": 0, "registered_bytes_at_the_end": 0, "pins_at_the_end": {}, "loaded_models_name": [pin_probe.GONE],
            "waits_that_ran_out": [], "held_pin_dirty": False, "gate": {"ok": True, "problems": [], "expect": EXPECT}}
    if case == "last-finalizer-first":
        seen.update(finalizer_reached_a_pin=True, taker_claims=[False])
    elif case == "last-taker-first":
        seen.update(work_waited_for_the_run=True, taker_reached_a_pin=True, taker_claims=[True], evicted_bytes=8)
    else:
        seen.update(clone_detached=True, loaded_models_name_at_the_end=[pin_probe.STAYS], taker_claims=[True], evicted_bytes=8, pins_at_the_end=less,
                    buffer_bytes_at_the_end=40, finalizer_reached_the_detach=True, taker_reached_a_pin=True)
    seen.update(changed)
    return {name: value for name, value in seen.items() if value is not ...}


def test_the_verdict_of_the_device_probe_of_pin_claims_rejects_what_is_no_proof():
    whole, less, fewer, orphan = ({"weights": {"pinned": pinned, "stacked": stacked, "pinned_off_the_stack": pinned - stacked}}
                                  for pinned, stacked in ((6, 6), (5, 5), (4, 4), (3, 2)))
    for case in pin_probe.JUDGED:
        assert pin_probe.judge(reported(case)) == ("PASS", [])
    # A taker that asked for the pins of a model whose patcher's work waits, and was refused
    # them, was at none: the work then gives up every pin.
    refused = {"taker_reached_a_pin": False, "taker_claims": [False], "evicted_bytes": 0, "pins_meanwhile": {}}
    assert pin_probe.judge(reported("last-taker-first", **refused)) == ("PASS", [])
    # The work of a clone's finalizer may keep a taker out as well, and then no pin goes.
    assert pin_probe.judge(reported("clone-finalizer-first", taker_claims=[False], evicted_bytes=0, pins_at_the_end=whole)) == ("PASS", [])
    assert pin_probe.judge(reported("last-reset", finished=False, failures_logged=["x"])) == ("OBSERVED", [])
    everywhere = [({"finished": False}, "did not reach its end"), ({"probe_failed": "RuntimeError()"}, "the probe failed"),
                  ({"pins_after_the_forward": {}}, "precondition: the forward"), ({"threads_unfinished": ["the taker"]}, "threads did not finish"),
                  ({"threads_unfinished": ...}, "threads did not finish"), ({"failures_logged": [{"error": "KeyError('pin')"}]}, "a finalizer failed"),
                  ({"eviction_failed": "IndexError()"}, "eviction failed"), ({"pin_claims_left": 1}, "claims on pins are left"),
                  ({"pin_claims_left": ...}, "claims on pins are left"), ({"finalizer_work_left": 1}, "never done"),
                  ({"pins_at_the_end": orphan}, "off the stack"), ({"pins_meanwhile": orphan}, "off the stack"), ({"pins_at_the_end": ...}, "not reported"),
                  # An eviction that never asked for the pins of the model, or does not say what it was told.
                  ({"taker_claims": [], "evicted_bytes": 0}, "never asked for the pins"), ({"taker_claims": ...}, "what the taker was told"),
                  ({"taker_claims": [False, True]}, "what the taker was told"), ({"evicted_bytes": ...}, "the eviction did not return"),
                  # A wait that ran out leaves a schedule nobody meant.
                  ({"waits_that_ran_out": ["the release of the thread held at a pin"]}, "a wait ran out"), ({"waits_that_ran_out": ...}, "a wait ran out")]
    # A thread that was held at a pin says that the pin it had in hand was clean.
    held = [({"held_pin_dirty": True}, "not known to be clean"), ({"held_pin_dirty": ...}, "not known to be clean")]
    only = {"last-finalizer-first": [({"finalizer_reached_a_pin": False}, "missing interleaving: the finalizer was not held"),
                                     ({"loaded_models_name": ["nothing"]}, "missing interleaving: the taking thread finds"),
                                     ({"evicted_bytes": 8}, "at once"), ({"pins_meanwhile": less}, "at once"),
                                     # Given the pins under the finalizer, whether or not it took any.
                                     ({"taker_claims": [True]}, "was given them while the finalizer was at a pin"),
                                     ({"pins_at_the_end": less}, "left after its last patcher"), ({"registered_bytes_at_the_end": 8}, "left after its last patcher")],
            "last-taker-first": [({"work_waited_for_the_run": False}, "precondition: the work"), ({"pins_meanwhile": {}}, "at once"),
                                 ({"loaded_models_name": [pin_probe.STAYS]}, "missing interleaving: the taking thread finds"),
                                 # Held at a pin: given the pins, and its eviction ends with the one pin.
                                 ({"taker_claims": [False]}, "at a pin without the pins"), ({"evicted_bytes": 0}, "did not complete"),
                                 ({"top_pin_bytes": 0, "evicted_bytes": 0}, "did not complete"),
                                 # At no pin: refused, nothing taken, and the pins of the start when the work is looked for.
                                 ({"taker_reached_a_pin": ...}, "whether the taker reached a pin was not reported"),
                                 (dict(refused, taker_reached_a_pin=...), "whether the taker reached a pin was not reported"),
                                 (dict(refused, taker_reached_a_pin=None), "whether the taker reached a pin was not reported"),
                                 (dict(refused, taker_claims=[True]), "was given the pins of the model and was at none"),
                                 (dict(refused, taker_claims=[]), "never asked for the pins"),
                                 (dict(refused, evicted_bytes=8), "a taker that was at no pin took pins"),
                                 (dict(refused, pins_before=less), "not those of the start"),
                                 (dict(refused, pins_at_the_end=less), "left after its last patcher"),
                                 ({"pins_at_the_end": less}, "left after its last patcher"), ({"buffer_bytes_at_the_end": 8}, "left after its last patcher")],
            "clone-finalizer-first": [({"finalizer_reached_the_detach": False}, "missing interleaving: the finalizer of the clone"),
                                      ({"clone_detached": False}, "never did its work"), ({"pins_at_the_end": fewer}, "not whole"),
                                      ({"taker_claims": [False]}, "not whole"), ({"evicted_bytes": 0}, "not whole"), ({"pins_at_the_end": whole}, "not whole"),
                                      ({"loaded_models_name_at_the_end": [pin_probe.GONE]}, "no longer names")],
            "clone-taker-first": [({"taker_reached_a_pin": False}, "missing interleaving: the taker was not held"),
                                  ({"taker_reached_a_pin": ...}, "missing interleaving: the taker was not held"),
                                  ({"taker_claims": [False], "evicted_bytes": 0, "pins_at_the_end": whole}, "at a pin without the pins"),
                                  ({"pins_at_the_end": {}}, "not whole"), ({"pins_meanwhile": orphan}, "not whole")]}
    for case in pin_probe.JUDGED:
        for changed, reason in everywhere + only[case] + (held if case != "clone-finalizer-first" else []):
            verdict, against = pin_probe.judge(reported(case, **changed))
            assert verdict == "FAIL" and any(reason in found for found in against), (case, changed, against)
        # With what the run was started on, the gate of the process is part of the case.
        assert pin_probe.judge(reported(case), EXPECT) == ("PASS", [])
        for gate in (..., {}, {"ok": True, "problems": []}, {"ok": False, "problems": ["the checkout is not clean"], "expect": EXPECT},
                     {"ok": True, "problems": [], "expect": dict(EXPECT, head="f" * 40)}, {"ok": True, "problems": ["x"], "expect": EXPECT}):
            verdict, against = pin_probe.judge(reported(case, gate=gate), EXPECT)
            assert verdict == "FAIL" and any("the gate did not pass" in found for found in against), (case, gate, against)
    # No pin is in hand where nothing was held at one: the clone's finalizer is held at its detach.
    assert pin_probe.judge(reported("clone-finalizer-first", held_pin_dirty=..., taker_reached_a_pin=...)) == ("PASS", [])
    assert pin_probe.judge(reported("last-taker-first", held_pin_dirty=..., **refused)) == ("PASS", [])
    assert pin_probe.judge({"case": "another"})[0] == pin_probe.judge({})[0] == "FAIL"
    # What the process of a case wrote and how it ended, which is all that is known of it.
    line = pin_probe.RESULT + json.dumps(reported("last-finalizer-first"))
    assert pin_probe.judge(pin_probe.read("last-finalizer-first", "noise\n" + line + "\n", 0)) == ("PASS", [])
    for output, status in (("", 0), (None, 0), (line, 3), (pin_probe.RESULT + "{", 0), ("noise", 1)):
        verdict, against = pin_probe.judge(pin_probe.read("last-finalizer-first", output, status))
        assert verdict == "FAIL" and any("the probe failed" in found for found in against), (output, status, against)


def test_the_device_probe_of_pin_claims_ends_with_the_verdict_of_its_cases(monkeypatch, capsys):
    """The process of a case ends with status 0 whatever it saw. The one that starts the
    cases ends with 0 only when every judged case passes, and hands each what it was
    started on."""
    reports, handed = {}, []

    def started(arguments, limit):
        case = arguments[arguments.index("--case") + 1]
        handed.append(pin_probe.parse(arguments[2:]))
        if reports.get(case) == "never ends":
            return "", "", -15, [f"the process did not end in {limit} s"]
        return pin_probe.RESULT + json.dumps(reported(case, **reports.get(case, {}))) + "\n", "", 0, []

    monkeypatch.setattr(pin_probe, "supervise", started)
    for reports, status in (({}, 0), ({"last-reset": {"failures_logged": ["x"], "finished": False}}, 0),
                            ({"clone-taker-first": {"pin_claims_left": 1}}, 1), ({"last-taker-first": "never ends"}, 1),
                            ({"last-finalizer-first": {"evicted_bytes": 8}}, 1), ({"clone-finalizer-first": {"gate": {"ok": False, "problems": ["x"]}}}, 1)):
        handed.clear()
        assert pin_probe.main(STARTED_ON) == status, reports
        said = capsys.readouterr().out
        assert ("VERDICT: FAIL" in said) == bool(status) and ("VERDICT: PASS" in said) != bool(status)
        assert all(f" {case}\n" in said for case in pin_probe.JUDGED + pin_probe.OBSERVED)
        assert handed == [(case, EXPECT) for case in pin_probe.JUDGED + pin_probe.OBSERVED]
    # Nothing is started on less than all of it.
    with pytest.raises(SystemExit):
        pin_probe.main(STARTED_ON[2:])
    capsys.readouterr()


def test_the_gate_of_the_device_probe_of_pin_claims_passes_only_what_it_was_asked_for():
    head = EXPECT["head"]
    confined = {"core_limit": [0, 0], "not_dumpable": True, "dies_with_parent": True}
    environ = {"CUDA_VISIBLE_DEVICES": "GPU-aaaa", "PATH": "/usr/bin"}
    native = {"module": "/overlay/dinkster_aimdo", "version": "0.6.2.post2", "natives": {"/overlay/dinkster_aimdo/aimdo.so": "ab" * 32}}

    def gate(environ=environ, confined=confined, library=lambda: native, **answers):
        said = {"nvidia-smi": (0, "0, GPU-aaaa, 350.00\n1, GPU-bbbb, 300.00\n"), "rev-parse": (0, head + "\n"), "status": (0, "")}
        said.update(answers)
        return pin_probe.gate(EXPECT, environ, lambda arguments: next(answer for name, answer in said.items() if name in arguments), library, confined)

    passed = gate()
    assert passed["ok"] and passed["problems"] == [] and passed["expect"] == EXPECT and json.loads(json.dumps(passed)) == passed

    def missing():
        raise ImportError("No module named 'dinkster_aimdo'")

    refused = [({"nvidia-smi": (9, "")}, "could not be read"), ({"nvidia-smi": (0, "0, GPU-aaaa, 350.00\n")}, "1 cards are listed"),
               ({"nvidia-smi": (0, "0, GPU-aaaa, 350.00\n1, GPU-bbbb, 450.00\n")}, "power limit in force on card 1"),
               ({"nvidia-smi": (0, "0, GPU-aaaa, [N/A]\n1, GPU-bbbb, 350.00\n")}, "power limit in force on card 0"),
               ({"nvidia-smi": (0, "0, GPU-aaaa, 0.00\n1, GPU-bbbb, 350.00\n")}, "power limit in force on card 0"),
               ({"nvidia-smi": (0, "0, GPU-aaaa, nan\n1, GPU-bbbb, 350.00\n")}, "power limit in force on card 0"),
               ({"nvidia-smi": (0, "0, GPU-cccc, 350.00\n1, GPU-bbbb, 350.00\n")}, "is not listed"),
               ({"environ": {}}, "CUDA_VISIBLE_DEVICES is None"), ({"environ": {"CUDA_VISIBLE_DEVICES": "0"}}, "CUDA_VISIBLE_DEVICES is '0'"),
               ({"environ": {"CUDA_VISIBLE_DEVICES": "GPU-aaaa,GPU-bbbb"}}, "not the one card"),
               ({"rev-parse": (0, "f" * 40 + "\n")}, "the checkout is at"), ({"rev-parse": (128, "")}, "the checkout is at"),
               ({"status": (0, " M dinkster_inference/memory_reservations.py\n")}, "not clean"), ({"status": (0, "?? notes.txt\n")}, "not clean"),
               ({"library": lambda: dict(native, version="0.5.5.post2")}, "dinkster-aimdo is '0.5.5.post2'"),
               ({"library": lambda: dict(native, natives={"/overlay/dinkster_aimdo/aimdo.so": "cd" * 32})}, "has the digest"),
               ({"library": missing}, "dinkster-aimdo is None"),
               ({"environ": dict(environ, PYTORCH_ALLOC_CONF="backend:native")}, "another allocator"),
               ({"environ": dict(environ, PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64")}, "another allocator"),
               ({"confined": dict(confined, core_limit=[0, -1])}, "can leave a core file"), ({"confined": dict(confined, not_dumpable=False)}, "can leave a core file"),
               ({"confined": dict(confined, dies_with_parent=False)}, "would outlive")]
    for changed, problem in refused:
        found = gate(**changed)
        assert not found["ok"] and any(problem in said for said in found["problems"]), (changed, found["problems"])
    # An allocator that is asked for in so many words is the one the process sets anyway.
    assert gate(environ=dict(environ, PYTORCH_ALLOC_CONF=pin_probe.ALLOCATOR))["ok"]
    # A commit that is not named in full is no commit to be at.
    short = dict(EXPECT, head=head[:12])
    assert not pin_probe.gate(short, environ, lambda arguments: (0, head[:12] + "\n" if "rev-parse" in arguments else "0, GPU-aaaa, 350\n1, GPU-bbbb, 350\n" if "nvidia-smi" in arguments else ""), lambda: native, confined)["ok"]
    # Once a device is started, what it says of itself. One that does not say which card it is, is not the card named.
    loaded = {"allocator": "cudaMallocAsync", "natives_loaded": {"/overlay/dinkster_aimdo/aimdo.so": "ab" * 32}, "device_uuid": "GPU-aaaa"}
    assert pin_probe.started(EXPECT, loaded) == []
    for changed, problem in (({"device_uuid": None}, "device 0 is None"), ({"device_uuid": "GPU-bbbb"}, "device 0 is 'GPU-bbbb'"),
                             ({"allocator": "native"}, "the allocator is 'native'"), ({"natives_loaded": {}}, "no loaded native file"),
                             ({"natives_loaded": {"/overlay/dinkster_aimdo/aimdo.so": "cd" * 32}}, "no loaded native file")):
        found = pin_probe.started(EXPECT, dict(loaded, **changed))
        assert len(found) == 1 and problem in found[0], (changed, found)
    assert len(pin_probe.started(EXPECT, {})) == 3


def alive(pid):
    """Whether the process is there and has not ended: one that has ended and waits to be
    reaped is not alive."""
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


def gone(pid):
    deadline = time.monotonic() + 10
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not alive(pid)


WITH_A_CHILD = "import subprocess, sys, time; child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); print(child.pid, flush=True); "


def test_the_device_probe_of_pin_claims_ends_the_whole_group_of_a_process_it_started():
    python = sys.executable
    # A process that ends by itself: what it wrote and how it ended.
    assert pin_probe.supervise([python, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(7)"], limit=30) == ("out\n", "err\n", 7, [])
    # One that does not end, with a child of its own: both are gone when this returns.
    started = time.monotonic()
    output, _, status, problems = pin_probe.supervise([python, "-c", WITH_A_CHILD + "time.sleep(120)"], limit=2)
    assert problems == ["the process did not end in 2 s"] and status == -signal.SIGTERM and time.monotonic() - started < 30
    assert gone(int(output))
    # One that ends and leaves a child behind: the child is ended as well.
    output, _, status, problems = pin_probe.supervise([python, "-c", WITH_A_CHILD], limit=30)
    assert (status, problems) == (0, []) and gone(int(output))
    # One that ignores being asked to end is ended all the same.
    stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('deaf', flush=True); time.sleep(120)"
    output, _, status, problems = pin_probe.supervise([python, "-c", stubborn], limit=2, grace=1)
    assert output == "deaf\n" and status == -signal.SIGKILL and problems == ["the process did not end in 2 s"]
    # One that writes without end is ended, and no more of it is kept than the bound.
    flood = "import sys\nwhile True: sys.stdout.write('x' * 65536)"
    output, _, status, problems = pin_probe.supervise([python, "-c", flood], limit=30, log_cap=200000)
    assert len(output) == 200000 and status < 0 and problems == ["the process wrote more than 200000 bytes"]
    # The bound is on both of its streams together: neither is over it alone here.
    both = "import sys, time; sys.stdout.write('x' * 150000); sys.stdout.flush(); sys.stderr.write('y' * 150000); sys.stderr.flush(); time.sleep(120)"
    output, errors, status, problems = pin_probe.supervise([python, "-c", both], limit=30, log_cap=200000)
    assert len(output) + len(errors) == 200000 and status < 0 and problems == ["the process wrote more than 200000 bytes"]


def test_the_device_probe_of_pin_claims_that_is_told_to_end_first_ends_the_process_of_its_case(tmp_path, monkeypatch):
    """The process that starts the cases is told to end while a case runs: the process of
    the case is gone before it ends itself, so whoever waits for it has waited for both.
    Once told, it starts nothing more."""
    driver = ("import faulthandler, signal, sys; sys.path.insert(0, sys.argv[1]); import pin_claims_beside_finalizer_cuda as probe\n"
              "faulthandler.register(signal.SIGUSR1)\n"
              "probe.stop_on_signals()\n"
              "try:\n"
              "    probe.supervise([sys.executable, '-c', sys.argv[2]], limit=120)\n"
              "except probe.Stopped as stopped:\n"
              "    print('stopped', stopped.args[0], flush=True); sys.exit(2)\n")
    says = tmp_path / "pid"
    case = f"import os, time; open({str(says)!r}, 'w').write(str(os.getpid()) + chr(10)); time.sleep(120)"
    running = subprocess.Popen([sys.executable, "-c", driver, os.path.dirname(os.path.abspath(pin_probe.__file__)), case],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    started = None
    try:
        deadline = time.monotonic() + 30
        while not (says.exists() and says.read_text().endswith("\n")) and time.monotonic() < deadline:
            time.sleep(0.05)
        started = int(says.read_text())
        assert alive(started)
        running.send_signal(signal.SIGTERM)
        try:
            output, _ = running.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            # Where each of its threads is, and which signals it holds back.
            with open(f"/proc/{running.pid}/status") as status:
                signals = [line.strip() for line in status if line.startswith(("Sig", "Shd"))]
            running.send_signal(signal.SIGUSR1)
            time.sleep(1)
            running.kill()
            pytest.fail("\n".join(["it did not end", *signals, *running.communicate()]))
        assert running.returncode == 2 and output == f"stopped {int(signal.SIGTERM)}\n"
        assert not alive(started), "the process of the case outlived the one that started it"
    finally:
        if running.poll() is None:
            running.kill()
            running.wait()
        if started is not None and alive(started):
            os.kill(started, signal.SIGKILL)
    monkeypatch.setattr(pin_probe, "TOLD", [signal.SIGHUP])
    with pytest.raises(pin_probe.Stopped):
        pin_probe.supervise([sys.executable, "-c", f"open({str(tmp_path / 'later')!r}, 'w')"], limit=30)
    assert not (tmp_path / "later").exists()


@pytest.mark.parametrize("case", pin_probe.JUDGED + pin_probe.OBSERVED)
def test_the_device_probe_of_pin_claims_makes_its_cases_meet(world, monkeypatch, case):
    """The cases of pin_claims_beside_finalizer_cuda.py as they run on a device, over
    stand-in buffers: each brings the finalizer and the taker together, reports what its
    verdict reads, and leaves no thread behind. Whether a patcher's last going and a taker
    are kept apart is what the probe is for, and is not asked here."""
    pinned = Pinned(monkeypatch, "patches" if case == "last-reset" else "weights")
    seen = pin_probe.run(case, types.SimpleNamespace(model=pinned.model, device=DEVICE, only=pinned.patchers, wait=10))
    verdict, against = pin_probe.judge(json.loads(json.dumps(seen)))
    print(case, verdict, against)
    assert seen["finished"] and "probe_failed" not in seen and seen["threads_unfinished"] == []
    assert not any(reason.startswith(("missing interleaving", "precondition")) for reason in against), against
    if case.startswith("clone"):
        assert (verdict, against) == ("PASS", [])
    elif case == "last-reset":
        assert verdict == "OBSERVED" and seen["finalizer_reached_a_pin"]
    else:
        assert verdict in ("PASS", "FAIL")


@pytest.mark.parametrize("case", ["last-finalizer-first", "last-taker-first"])
@pytest.mark.parametrize("taker", ["finds no model", "is given the pins and takes none"])
def test_the_device_probe_of_pin_claims_is_not_passed_by_a_taker_that_was_never_at_the_pins(world, monkeypatch, case, taker):
    """An eviction that frees nothing leaves the last patcher's pins to its finalizer, and
    everything ends clean. That is no proof that the two are kept apart: the eviction asked
    for no pins, or was given them and took none."""
    pinned = Pinned(monkeypatch)
    if taker == "finds no model":
        monkeypatch.setattr(mm, "models_for_pin_eviction", lambda active, current_prompt=None: iter(()))
    else:
        unload = model_patcher.ModelPatcherDynamic.partially_unload_ram
        # An eviction asks for the bytes of one pin; a finalizer asks for all there are.
        monkeypatch.setattr(model_patcher.ModelPatcherDynamic, "partially_unload_ram",
                            lambda patcher, size, *arguments, **named: 0 if size < 1e29 else unload(patcher, size, *arguments, **named))
    seen = pin_probe.run(case, types.SimpleNamespace(model=pinned.model, device=DEVICE, only=pinned.patchers, wait=10))
    verdict, against = pin_probe.judge(json.loads(json.dumps(seen)))
    print(case, taker, seen["taker_claims"], verdict, against)
    assert seen["finished"] and seen["evicted_bytes"] == 0 and seen["pins_at_the_end"] == {} and seen["failures_logged"] == []
    if taker == "finds no model":
        assert seen["taker_claims"] == [] and verdict == "FAIL" and any("never asked for the pins" in reason for reason in against)
    elif seen["taker_claims"] == [True]:
        assert verdict == "FAIL" and any("was given" in reason for reason in against)
    else:
        # Where the taker is refused the pins, what it would have done with them is nothing to the case.
        assert seen["taker_claims"] == [False] and (verdict, against) == ("PASS", [])


@pytest.mark.parametrize("the_run", ["has queued work that has not run", "is that of a job that waits to end"])
def test_a_patcher_that_goes_does_no_work_on_a_model_whose_run_is_not_shown_to_have_run(world, monkeypatch, the_run):
    """The block of the run is left, and the patcher that loaded the model goes while the
    device may still read the model for that run. A job whose wait fails keeps the patcher
    itself, with its models."""
    class Queued(Mark):
        ran = False

        def query(self):
            return self.ran

    queued, measured, waiting, go_on = [], [], threading.Event(), threading.Event()
    job_ends = the_run == "is that of a job that waits to end"

    def marked(streams):
        queued.extend(Queued(key) for key in streams if measured)
        return queued[len(queued) - len(streams):] if measured else []

    def work_done(marks):
        if marks and job_ends and not waiting.is_set():
            waiting.set()
            assert go_on.wait(10)
        for mark in marks:
            mark.ran = True

    def another_run_ends():
        with memory_reservations.executing([other]):
            pass

    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {(device, "default"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "marked", marked)
    monkeypatch.setattr(memory_reservations, "work_done", work_done)
    model, other = Injected(), sampled_model()
    measured.append(True)
    a, loading = Job(), [model.shared.clone()]
    assert torch.equal(a.run(sample, loading[0]), model.with_injection)
    before = model.seen()
    assert before[2:] == ("flipped", 1)
    ending = threading.Thread(target=a.end)
    if job_ends:
        # What the run marked has run. The job's own wait, for everything it queued, is not over.
        for mark in queued:
            mark.ran = True
        ending.start()
        assert waiting.wait(10)
    try:
        joining = model.shared.clone()
        loading.clear()
        gc.collect()
        # The run has the model as its patcher left it, also once a run of another model is over.
        another_run_ends()
        assert model.seen() == before
        # Nobody has the claim on that work, so the model is not kept from anyone for it:
        # the job that ran it may unload or change it.
        assert not memory_reservations.finalizing(model.base.model)
        if not job_ends:
            a.run(memory_reservations.ensure_unheld, [joining])
        if job_ends:
            # The end of the job does the work itself, when its wait is over.
            go_on.set()
            ending.join(10)
            assert not ending.is_alive() and not memory_reservations._JOBS
        else:
            # What the run queued has run, which nobody says: the next block of a run that is
            # left finds it.
            for mark in queued:
                mark.ran = True
            # A thread that takes pins may be inside a load or a page-out, where no callback
            # may run: it leaves the work where it is.
            with memory_reservations.taking_pins(other):
                pass
            assert model.seen() == before
            another_run_ends()
        after = model.seen()
        done = after[0][len(before[0]):]
        assert after[2:] == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
        # Once: nobody who looks later does it again.
        another_run_ends()
        assert model.seen() == after
    finally:
        go_on.set()
        if not job_ends:
            a.end()


def test_a_patcher_that_goes_while_a_run_is_not_shown_done_does_its_work_when_the_job_ends(world, monkeypatch):
    """What a run queued on its device is not shown to have run when its last block is
    left: the job runs the model until it ends. Nothing is loaded and no run ends after
    that."""
    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {(device, "thread"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Mark(stream) for stream in streams])
    monkeypatch.setattr(memory_reservations, "work_done", lambda marks: None)
    model = Injected()
    a = Job()
    loading = model.shared.clone()
    assert torch.equal(a.run(sample, loading), model.with_injection)
    before = model.seen()
    assert before[2:] == ("flipped", 1)
    del loading
    gc.collect()
    assert model.seen() == before
    a.end()
    after = model.seen()
    done = after[0][len(before[0]):]
    assert after[2:] == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    mm.free_memory(1e30, torch.device("cpu"))
    assert torch.equal(model.alone(model.base.clone()), model.plain)


@pytest.mark.parametrize("released", ["as it should be", "with an error"])
def test_the_end_of_a_job_goes_on_when_the_work_of_a_patcher_that_has_gone_does_not_return(world, monkeypatch, released):
    """A callback of a detach stops the thread, in the work a patcher that has gone left for
    the end of the job. What the end of a job does after it is still done, and an error
    from before it is the one raised."""
    class Stopped(BaseException):
        pass

    def stop(*arguments):
        raise Stopped()

    def fail():
        raise RuntimeError("release failed")

    model = Injected()
    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {(device, "thread"): None for device in devices})
    monkeypatch.setattr(memory_reservations, "shared_streams", lambda devices: {})
    monkeypatch.setattr(memory_reservations, "marked", lambda streams: [Mark(stream) for stream in streams])
    monkeypatch.setattr(memory_reservations, "work_done", lambda marks: None)
    a = Job()
    loading = model.shared.clone()
    loading.add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "stops", stop)
    assert torch.equal(a.run(sample, loading), model.with_injection)
    if released == "with an error":
        a.run(lambda: memory_reservations.current().on_release(fail))
    del loading
    gc.collect()
    # The end of a job reclaims what a reset left of its models' pins, and then of their backing.
    after = []
    monkeypatch.setattr(mm, "reclaim_reset_pins", lambda models=None: after.append("pins"))
    monkeypatch.setattr(mm, "reclaim_reset_backing", lambda: after.append("backing"))
    with pytest.raises(RuntimeError if released == "with an error" else Stopped):
        a.end()
    assert after[-2:] == ["pins", "backing"] and not memory_reservations._JOBS and not memory_reservations._LEFT


PLACES = ["while a weight is unpinned", "while an injection is taken off"]
PINNED = ["diffusion_model.input_blocks.0.0.weight", "diffusion_model.input_blocks.0.0.bias"]


class Cleanup:
    """The work of the finalizer of the patcher that loaded the model of an `Injected`,
    held up once at one of `PLACES`. The model is loaded and injected, no job holds it,
    and two of its weights are pinned."""

    def __init__(self, monkeypatch, place=None):
        self.place, self.thread, self.then = place, None, None
        self.reached, self.go_on, self.unpinned = threading.Event(), threading.Event(), []
        self.model = model = Injected()
        model.before = lambda what: self.at(PLACES[1]) if what == "eject" else None
        monkeypatch.setattr(mm, "unpin_memory", self.unpin)
        self.joining = model.shared.clone()
        self.loading = [model.shared.clone()]
        assert torch.equal(contextvars.Context().run(sample, self.loading[0]), model.with_injection)
        gc.collect()
        assert model.seen()[2:] == ("flipped", 1)
        self.loading[0].pinned.update(PINNED)
        assert self.joining.pinned is self.loading[0].pinned
        self.loaded = model.seen()

    def unpin(self, weight):
        self.unpinned.append(weight)
        self.at(PLACES[0])
        return True

    def at(self, place):
        if place != self.place or self.then is None or self.reached.is_set():
            return
        if self.thread is not None and threading.current_thread() is not self.thread:
            return
        self.reached.set()
        self.then()

    def on_a_thread(self):
        """Drops the patcher on a thread, and returns when its work is held up there."""
        self.thread, self.then = dropped_on_a_thread(self.loading), lambda: self.go_on.wait(10)
        self.thread.start()
        assert self.reached.wait(10)

    def finish(self):
        self.go_on.set()
        self.thread.join(10)
        assert not self.thread.is_alive()

    def here(self, then):
        """Drops the patcher on this thread, and calls `then` where its work is held up."""
        self.then = then
        self.loading.clear()
        gc.collect()
        assert self.reached.is_set()

    def since_the_load(self):
        """How the model is, and what has been done to it since it was loaded."""
        seen = self.model.seen()
        return seen[2:], seen[0][len(self.loaded[0]):]


@pytest.mark.parametrize("asked_by", ["a job that has not run the model", "a job whose run of the model is over"])
def test_a_model_is_not_loaded_unloaded_or_changed_while_a_patcher_that_has_gone_does_its_work_on_it(world, monkeypatch, asked_by):
    """The finalizer of the patcher that loaded a model is held up while it takes an
    injection off. A load or an unload beside it would take the same injection off, and
    the model would be left with it taken off twice. A job keeps the record of a run that
    is over, with the model: that is no run for the work to wait for, and the job is
    refused like any other."""
    cleanup = Cleanup(monkeypatch, PLACES[1])
    model, joining = cleanup.model, cleanup.joining
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    b = Job()
    if asked_by == "a job whose run of the model is over":
        assert torch.equal(b.run(sample, cleanup.loading[0]), model.with_injection)
        assert b.run(lambda: model.base.model in memory_reservations.current().running)
        cleanup.loaded = model.seen()
        assert cleanup.loaded[2:] == ("flipped", 1)
    cleanup.on_a_thread()
    before = model.seen()

    def alone():
        with memory_reservations.exclusive([joining]):
            pass

    for asked in ([mm.load_models_gpu, [joining]], [mm.unload_model_and_clones, joining], [alone]):
        with pytest.raises(memory_reservations.AdmissionRefused, match="has gone") as refused:
            b.run(*asked)
        assert (refused.value.reason, refused.value.temporary) == (memory_reservations.MODEL_IN_USE, True)
    # A call that frees memory leaves the model where it is.
    mm.free_memory(1e30, torch.device("cpu"))
    assert model.seen() == before and len(mm.current_loaded_models) == 1
    cleanup.finish()
    state, done = cleanup.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    if asked_by == "a job whose run of the model is over":
        # It holds what the patcher left, which nothing makes the injections on again.
        b.end()
        assert torch.equal(contextvars.Context().run(sample, joining), model.with_injection)
    else:
        assert torch.equal(b.run(sample, joining), model.with_injection)
        b.end()
    assert torch.equal(model.alone(model.base.clone()), model.plain)


@pytest.mark.parametrize("goes", ["on another thread", "on the same thread"])
def test_patchers_of_one_model_that_go_together_do_their_work_one_after_another(world, monkeypatch, goes):
    """A clone goes while the finalizer of the patcher that loaded the model gives up a
    pin. Both would give up the same pins, and the one that finds a pin gone would fail
    before it has taken its injections off."""
    cleanup = Cleanup(monkeypatch, PLACES[0])
    clone, meanwhile = [cleanup.model.shared.clone()], []

    def gone():
        clone.clear()
        gc.collect()
        meanwhile.append((cleanup.since_the_load(), len(cleanup.unpinned)))

    if goes == "on another thread":
        cleanup.on_a_thread()
        gone()
        cleanup.finish()
    else:
        cleanup.here(gone)
    # The work of the clone waited for the work that was under way.
    assert meanwhile == [((("flipped", 1), []), 1)]
    state, done = cleanup.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 2)
    assert len(cleanup.unpinned) == len(PINNED) and not cleanup.joining.pinned


@pytest.mark.parametrize("meanwhile", ["a job has the model to itself", "a load or an unload is under way",
                                       "a load or an unload waits without the lock", "its thread has the lock"])
def test_a_patcher_that_goes_while_its_model_is_busy_does_its_work_afterwards(world, monkeypatch, meanwhile):
    cleanup = Cleanup(monkeypatch)
    seen = []

    def goes():
        if meanwhile == "its thread has the lock":
            cleanup.loading.clear()
            gc.collect()
        else:
            dropping = dropped_on_a_thread(cleanup.loading)
            dropping.start()
            dropping.join(10)
            assert not dropping.is_alive()
        seen.append(cleanup.since_the_load())

    if meanwhile == "a job has the model to itself":
        with memory_reservations.exclusive([cleanup.joining]):
            goes()
    elif meanwhile == "a load or an unload is under way":
        memory_reservations.serialized(goes)()
    elif meanwhile == "a load or an unload waits without the lock":
        def waits():
            yield goes
            assert seen == [(("flipped", 1), [])]
        memory_reservations.serialized(waits)()
    else:
        with memory_reservations.LOCK:
            goes()
        # No callback of that work runs under the lock, and letting go of it does none:
        # whoever looks next does the work.
        assert cleanup.since_the_load() == (("flipped", 1), [])
        memory_reservations.settle()
    assert seen == [(("flipped", 1), [])]
    state, done = cleanup.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)


@pytest.mark.parametrize("goes", ["before, and waits for a run that nobody says is over", "on the thread, at a pin"])
@pytest.mark.parametrize("taking", ["eviction", "reset"])
def test_a_thread_that_takes_pins_does_no_work_of_a_patcher_that_has_gone(world, monkeypatch, taking, goes):
    """A thread takes pins of one model while the work of a patcher of another model is to
    do: it waited for a run of its model, which is over when what it queued has run, or
    the patcher goes on the thread itself. The thread may be inside a page-out, so it
    does none of that work, and whoever looks next does it."""
    cleanup = Cleanup(monkeypatch)
    pinned = Pinned(monkeypatch, "weights" if taking == "eviction" else "patches")
    if goes != "on the thread, at a pin":
        running, run_by_a_job = [True], memory_reservations._run_by_a_job
        waited_for = cleanup.model.base.model
        monkeypatch.setattr(memory_reservations, "_run_by_a_job", lambda model: (running[0] and model is waited_for) or run_by_a_job(model))
        dropping = dropped_on_a_thread(cleanup.loading)
        dropping.start()
        dropping.join(10)
        assert not dropping.is_alive() and cleanup.since_the_load() == (("flipped", 1), [])
        running[0] = False
    at_a_pin = []
    pinned_memory = model_patcher.dinkster_inference.pinned_memory
    flush = pinned_memory.flush_pin

    def seen_at_a_pin(module, module_pin):
        cleanup.loading.clear()
        gc.collect()
        at_a_pin.append(cleanup.since_the_load())
        return flush(module, module_pin)

    monkeypatch.setattr(pinned_memory, "flush_pin", seen_at_a_pin)
    pinned.take(taking)
    assert at_a_pin and all(seen == (("flipped", 1), []) for seen in at_a_pin)
    assert cleanup.since_the_load() == (("flipped", 1), [])
    memory_reservations.settle()
    state, done = cleanup.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    assert memory_reservations._TAKING_PINS == {}


@pytest.mark.parametrize("case", ["last-finalizer-first", "last-taker-first", "clone-taker-first"])
def test_the_device_probe_of_pin_claims_does_nothing_beside_a_thread_held_with_a_dirty_pin(world, monkeypatch, case):
    """A dirty pin is read from its host buffer when the thread that has it in hand goes
    on. Beside such a thread the other party is not started: the case ends, and the held
    thread goes on alone."""
    pinned = Pinned(monkeypatch)
    pinned.model[3]._pins["weights"]["dirty"] = True  # the pin on top of the stack
    flushed = []
    monkeypatch.setattr(model_patcher.dinkster_inference.pinned_memory, "flush_pin", lambda module, module_pin: flushed.append(module_pin.get("dirty", False)))
    seen = pin_probe.run(case, types.SimpleNamespace(model=pinned.model, device=DEVICE, only=pinned.patchers, wait=10))
    verdict, against = pin_probe.judge(json.loads(json.dumps(seen)))
    print(case, verdict, against)
    assert seen["held_pin_dirty"] is True and "dirty" in seen["probe_failed"] and not seen["finished"]
    assert verdict == "FAIL" and any("the probe failed" in reason for reason in against)
    assert seen["threads_unfinished"] == [] and seen["waits_that_ran_out"] == [] and flushed[0] is True
    if case == "last-finalizer-first":
        # No eviction was started beside the finalizer, which gave up every pin by itself.
        assert "taker_claims" not in seen and "evicted_bytes" not in seen and pinned.pins() == (0, 0, 0)
    else:
        # The taker took its one pin with nothing beside it: no work was looked for, no clone let go.
        assert seen["taker_claims"] == [True] and seen["evicted_bytes"] == PIN and "pins_meanwhile" not in seen and pinned.pins() == (3, 3, 0)
    memory_reservations.settle()


@pytest.mark.parametrize("case", ["last-finalizer-first", "last-taker-first"])
def test_the_device_probe_of_pin_claims_rejects_a_case_in_which_a_wait_ran_out(world, monkeypatch, case):
    """An eviction that takes longer than a wait of the case lasts. The finalizer that is
    held is let go by the clock and the two are no longer where the case put them; a taker
    that neither reaches a pin nor ends has nothing done beside it."""
    pinned = Pinned(monkeypatch)
    go_on = threading.Event()
    monkeypatch.setattr(mm, "free_model_pins", lambda *arguments, **named: 0 if go_on.wait(4) else 0)
    try:
        seen = pin_probe.run(case, types.SimpleNamespace(model=pinned.model, device=DEVICE, only=pinned.patchers, wait=1))
    finally:
        go_on.set()
    verdict, against = pin_probe.judge(json.loads(json.dumps(seen)))
    print(case, verdict, against, seen["waits_that_ran_out"])
    assert verdict == "FAIL" and any("a wait ran out" in reason for reason in against)
    if case == "last-finalizer-first":
        assert seen["waits_that_ran_out"] == ["the release of the thread held at a pin"] and seen["finished"] and seen["threads_unfinished"] == []
    else:
        assert seen["waits_that_ran_out"] == ["the taker reaching a pin or ending"] and "in time" in seen["probe_failed"]
        assert seen["threads_unfinished"] == ["the taker"] and "pins_meanwhile" not in seen and pinned.pins() == (4, 4, 0)
    # The taker that was left behind ends, and whoever looks next does the work that waited.
    deadline = time.monotonic() + 10
    while any(thread.is_alive() for thread in threading.enumerate() if thread is not threading.current_thread() and not thread.daemon) and time.monotonic() < deadline:
        time.sleep(0.05)
    memory_reservations.settle()


@pytest.fixture
def async_pool(world, monkeypatch):
    local = threading.local()
    state = types.SimpleNamespace(driver={DEVICE: 900, OTHER: 20}, cached={DEVICE: 50, OTHER: 200},
                                  calls=[], queried=[], limit=200, capturing=False, before_trim=None, error=None, status="trimmed")
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "cudaMallocAsync")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(mm, "set_torch_device", lambda device: None)

    @contextlib.contextmanager
    def context(device):
        previous = getattr(local, "device", DEVICE)
        local.device = device
        try:
            yield
        finally:
            local.device = previous

    def free(device, torch_free_too=False):
        total = state.driver[device] + state.cached[device]
        return (total, state.cached[device]) if torch_free_too else total

    def driver_free(device):
        assert device == local.device
        state.queried.append(device)
        return state.driver[device], 2048

    def trim(index, shortfall):
        device = torch.device("cuda", index)
        assert device == local.device == OTHER
        assert not memory_reservations.LOCK._is_owned()
        state.calls.append((device, shortfall))
        if state.before_trim is not None:
            state.before_trim()
        if state.error is not None:
            raise state.error
        released = min(shortfall, state.cached[device], state.limit)
        state.cached[device] -= released
        state.driver[device] += released
        # The gate must read actual free memory, not spend the reported release.
        return types.SimpleNamespace(released=10 ** 9, cached=0, status=state.status)

    def global_trim(*args, **kwargs):
        pytest.fail("pressure cleanup reached a process-wide trim or synchronization")

    monkeypatch.setattr(mm, "cuda_device_context", context)
    monkeypatch.setattr(mm, "get_free_memory", free)
    monkeypatch.setattr(torch.cuda, "mem_get_info", driver_free)
    state.allocator = types.SimpleNamespace(control=types.SimpleNamespace(trim_pool=trim))
    monkeypatch.setattr(dinkster_inference.memory_management, "dinkster_aimdo", state.allocator, raising=False)
    monkeypatch.setattr(mm.dinkster_aimdo.control, "trim_pool", global_trim, raising=False)
    monkeypatch.setattr(mm, "soft_empty_cache", global_trim)
    for name in ("empty_cache", "ipc_collect", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, global_trim)
    return state


@pytest.mark.parametrize("finalizing", [False, True, "with the trim of the device not left out"])
def test_dynamic_pressure_preserves_resident_weights_while_a_finalizer_owns_demand_pages(world, monkeypatch, async_pool, finalizing):
    state = async_pool
    dynamic = Patcher(world, 40, device=OTHER, dynamic=True)
    resident = Patcher(world, 64, device=OTHER)
    for model in (dynamic, resident):
        loaded = mm.LoadedModel(model)
        loaded.model_load()
        mm.current_loaded_models.append(loaded)
    dynamic.model.staged = 40
    reached, finish = threading.Event(), threading.Event()

    def finalizer_work():
        reached.set()
        assert finish.wait(10), "finalizer was not released"

    worker = threading.Thread(target=memory_reservations.leaving, args=(dynamic, finalizer_work))
    unload = resident.partially_unload

    def evict(*args, **kwargs):
        freed = unload(*args, **kwargs)
        state.driver[OTHER] += freed
        return freed

    monkeypatch.setattr(resident, "partially_unload", evict)
    job = Job()
    try:
        if finalizing:
            worker.start()
            assert reached.wait(10), "finalizer did not claim the model"
        assert memory_reservations.finalizing(dynamic.model) == bool(finalizing)
        if finalizing is True:
            # No trim starts on a device beside the work of a patcher that has gone
            # (`idle_for_pool_trim`), so nothing is reclaimed here whatever is credited:
            # that is the trim left out, not a credit for the finalizer's pages.
            job.run(mm.free_memory, 95, OTHER, for_dynamic=True)
            assert state.calls == [] and state.cached[OTHER] == 200
            assert dynamic.loaded_size() == 40
            return
        if finalizing:
            # The credit alone: the work counts as on another device, so the trim is not
            # left out, and the model is still one a finalizer is at work on.
            for left in memory_reservations._LEFT:
                left.device = DEVICE
        job.run(mm.free_memory, 95, OTHER, for_dynamic=True)
        # Cache alone fits. A finalizer's pages cannot reduce that demand, while
        # unclaimed on-demand pages still give the ordinary 40-byte credit.
        assert resident.loaded_size() == 64
        assert dynamic.loaded_size() == 40
        assert state.driver[OTHER] == (95 if finalizing else 55)
    finally:
        finish.set()
        if worker.ident is not None:
            worker.join(10)
            assert not worker.is_alive()
        job.end()


@pytest.mark.parametrize("case", ["pressure", "partial", "declined", "failure", "unloaded", "dead", "zero", "enough-driver", "no-cache", "no-device",
                                 "unindexed", "cpu", "native", "rocm", "disabled", "missing-api", "legacy-only", "missing-control", "foreign-import", "capture", "foreign",
                                 "busy", "jobless-busy", "quarantine", "containment-off", "fractional", "bounded"])
def test_free_memory_only_trims_an_idle_explicit_async_device_under_pressure(world, monkeypatch, async_pool, case):
    state, device, required = async_pool, OTHER, 95
    job, peer = Job(), Job()
    done = None
    expected = 75
    if case == "partial":
        state.limit = 30
    elif case == "declined":
        state.limit, state.status = 0, "unsupported"
    elif case == "failure":
        state.error = RuntimeError("native trim failed")
    elif case == "unloaded":
        model = Patcher(world, 16, device=OTHER)
        loaded = mm.LoadedModel(model)
        loaded.model_load()
        mm.current_loaded_models.append(loaded)
        required = 240
        expected = 200
    elif case == "dead":
        mm.current_loaded_models.append(types.SimpleNamespace(device=OTHER, is_dead=lambda: True, real_model=lambda: object()))
    elif case == "zero":
        required = 0
    elif case == "enough-driver":
        required = 20
    elif case == "no-cache":
        state.cached[OTHER] = 0
    elif case == "no-device":
        device = None
    elif case == "unindexed":
        device = torch.device("cuda")
    elif case == "cpu":
        device = torch.device("cpu")
    elif case == "native":
        monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    elif case == "rocm":
        monkeypatch.setattr(torch.version, "hip", "test")
    elif case == "disabled":
        monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", False)
    elif case == "missing-api":
        monkeypatch.delattr(state.allocator.control, "trim_pool")
    elif case in ("legacy-only", "foreign-import"):
        monkeypatch.delattr(dinkster_inference.memory_management, "dinkster_aimdo")
        if case == "foreign-import":
            monkeypatch.setitem(sys.modules, "dinkster_aimdo", state.allocator)
    elif case == "missing-control":
        monkeypatch.delattr(state.allocator, "control")
    elif case == "capture":
        state.capturing = True
    elif case == "foreign":
        peer.run(memory_reservations.use_devices, [OTHER])
    elif case == "busy":
        done = job.run(memory_reservations.hand_over, OTHER, object())
    elif case == "jobless-busy":
        done = memory_reservations.hand_over(OTHER, object())
    elif case == "quarantine":
        monkeypatch.setattr(memory_reservations, "_QUARANTINED", {OTHER: RuntimeError("unproven")})
    elif case == "containment-off":
        monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
    elif case == "fractional":
        required, expected = 20.5, 1
    elif case == "bounded":
        required, expected = 1e30, 200
    try:
        if case == "failure":
            with pytest.raises(RuntimeError) as caught:
                job.run(mm.free_memory, required, device)
            assert caught.value is state.error and state.driver[OTHER] == 20
            return
        result = job.run(mm.free_memory, required, device)
        if case in ("pressure", "partial", "declined", "unloaded", "dead", "fractional", "bounded"):
            assert state.calls == [(OTHER, expected)]
            assert state.queried == [OTHER]
            assert state.driver[DEVICE] == 900 and state.cached[DEVICE] == 50
            assert state.driver[OTHER] == 20 + min(expected, state.limit)
        else:
            assert state.calls == state.queried == []
        if case == "unloaded":
            assert result == [loaded] and model.loaded_size() == 0
        else:
            assert result == []
        if case == "partial":
            job.run(mm.free_memory, required, device)
            assert state.calls == [(OTHER, 75), (OTHER, 45)]
            assert state.driver[OTHER] == 80 < required
    finally:
        if done is not None:
            done()
        peer.end()
        job.end()


@pytest.mark.parametrize("entry", ["free", "load", "multi-load", "unload", "unload-all", "failure", "cancel", "outer-lock"])
def test_pressure_trim_excludes_only_its_target_outside_all_admission_locks(world, monkeypatch, async_pool, entry):
    state = async_pool
    job = Job()
    model, neighbor = Patcher(world, 16, device=OTHER), Patcher(world, 8)
    done, errors, outcomes = threading.Event(), [], []
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 40)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: 0)
    monkeypatch.setattr(mm, "get_torch_device", lambda: OTHER)
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [OTHER, DEVICE])
    if entry == "failure":
        state.error = RuntimeError("native wait failed")
    elif entry == "cancel":
        state.error = asyncio.CancelledError()
    elif entry == "unload-all":
        state.cached[DEVICE] = 0

    # A sibling of the same job, without trying to enter one Context twice.
    sibling = job.run(contextvars.copy_context)

    def incoming():
        try:
            for context in (contextvars.Context(), sibling):
                for operation in (lambda: memory_reservations.use_devices([OTHER]),
                                  lambda: memory_reservations.hand_over(OTHER, object()),
                                  lambda: mm.load_models_gpu([model]),
                                  lambda: memory_reservations.executing([model]).__enter__()):
                    with pytest.raises(memory_reservations.AdmissionRefused) as caught:
                        context.run(operation)
                    assert caught.value.reason == memory_reservations.DEVICE_IN_USE
                with contextlib.ExitStack() as stack:
                    assert not context.run(stack.enter_context, memory_reservations.taking_pins(model))
            # Another device can load and hand work over before the trim returns.
            sibling.run(mm.load_models_gpu, [neighbor])
            finish = sibling.run(memory_reservations.hand_over, DEVICE, object())
            finish()
            with contextlib.ExitStack() as stack:
                assert sibling.run(stack.enter_context, memory_reservations.taking_pins(neighbor))
            outcomes.append(neighbor.loaded_size())
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=incoming)

    def during_trim():
        thread.start()
        assert done.wait(5), "unrelated admission blocked behind a native device wait"
        assert not errors and outcomes == [8]

    state.before_trim = during_trim
    try:
        if entry == "outer-lock":
            with memory_reservations.LOCK:
                assert job.run(mm.free_memory, 95, OTHER) == []
            assert not state.calls
        elif entry in ("failure", "cancel"):
            with pytest.raises(type(state.error)) as caught:
                job.run(mm.free_memory, 95, OTHER)
            assert caught.value is state.error
        elif entry in ("load", "multi-load"):
            models = [neighbor, model] if entry == "multi-load" else [model]
            assert job.run(mm.load_models_gpu, models, memory_required=95) is None
            assert model.loaded_size() == 16
            assert sum(loaded.model is model for loaded in mm.current_loaded_models) == 1
            assert sum(loaded.model is neighbor for loaded in mm.current_loaded_models) == 1
        elif entry in ("unload", "unload-all"):
            loaded = mm.LoadedModel(model)
            loaded.model_load()
            mm.current_loaded_models.append(loaded)
            assert job.run(mm.unload_model_and_clones, model, all_devices=entry == "unload-all") is None
            assert model.loaded_size() == 0 and all(x.model is not model for x in mm.current_loaded_models)
            assert neighbor.loaded_size() == 8
        else:
            assert job.run(mm.free_memory, 95, OTHER) == []
        # Every exit removes the exclusion; the same target is usable again.
        job.run(memory_reservations.use_devices, [OTHER])
        finish = job.run(memory_reservations.hand_over, OTHER, object())
        finish()
    finally:
        if thread.ident is not None:
            thread.join(5)
        job.end()


@pytest.mark.parametrize("released,victim", [(0, False), (0, True), (15, True), (38, True)])
@pytest.mark.parametrize("destination", ["driver", "pool"])
@pytest.mark.parametrize("entry", ["load", "free"])
def test_load_reclaims_cache_once_before_fresh_residual_eviction(world, monkeypatch, async_pool, released, victim, destination, entry):
    state = async_pool
    state.limit = released
    state.cached[DEVICE] = 0
    if destination == "pool":
        state.cached[OTHER] = 20
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 40)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: 0)
    neighbor, resident = Patcher(world, 8), Patcher(world, 64, device=OTHER)
    for patcher in ([neighbor, resident] if victim else [neighbor]):
        loaded = mm.LoadedModel(patcher)
        loaded.model_load()
        mm.current_loaded_models.append(loaded)
    evictions, errors = [], []
    unload = resident.partially_unload

    def evict(*args, **kwargs):
        freed = unload(*args, **kwargs)
        (state.cached if destination == "pool" else state.driver)[OTHER] += freed
        evictions.append(freed)
        return freed

    monkeypatch.setattr(resident, "partially_unload", evict)

    def remove_neighbor():
        try:
            mm.free_memory(1000, DEVICE)
        except BaseException as error:
            errors.append(error)

    def during_trim():
        if len(state.calls) > 1:
            assert evictions, "only new eviction cache justifies another reclaim"
            return
        assert not evictions, "weights were evicted before cached bytes were tried"
        thread = threading.Thread(target=remove_neighbor)
        thread.start()
        thread.join(5)
        assert not thread.is_alive() and not errors
        assert neighbor.loaded_size() == 0

    state.before_trim = during_trim
    incoming = Patcher(world, 16, device=OTHER)
    job = Job()
    try:
        if entry == "load":
            job.run(mm.load_models_gpu, [incoming])
        else:
            assert job.run(mm.free_memory, 58, OTHER) == []
        # Demand is 16 * 1.1 + 40, with 20 physical bytes already free.
        first = min(released, 20) if destination == "pool" else released
        evicted = 38 - first if victim else 0
        expected = [(OTHER, 20 if destination == "pool" else 38)]
        if destination == "pool" and evicted:
            expected.append((OTHER, evicted))
        assert state.calls == expected
        assert sum(evictions) == evicted
        assert resident.loaded_size() == (64 - evicted if victim else 0)
        physical = 20 + first + (min(evicted, released) if destination == "pool" else evicted)
        assert state.driver[OTHER] == physical
        assert incoming.loaded_size() == (min(16, max(0, physical - 40)) if entry == "load" else 0)
        assert all(loaded.model is not neighbor for loaded in mm.current_loaded_models)
    finally:
        job.end()


@pytest.mark.parametrize("backend", ["partial", "declined", "native", "missing-api", "capture", "admission"])
def test_aimdo_loads_spend_only_physical_room_after_pressure_reclaim(world, monkeypatch, async_pool, backend):
    state = async_pool
    state.limit = 3 if backend == "partial" else 0
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 10)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: 0)
    if backend == "native":
        monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    elif backend == "missing-api":
        monkeypatch.delattr(state.allocator.control, "trim_pool")
    elif backend == "capture":
        state.capturing = True
    model = Patcher(world, 16, device=OTHER)
    if backend == "admission":
        # With containment off, a reservation still cannot spend cached bytes
        # that no trim has actually returned to the driver.
        monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
        peer, job = Job(), Job()
        try:
            peer.run(memory_reservations.current).working[OTHER] = 5
            with pytest.raises(memory_reservations.AdmissionRefused) as caught:
                job.run(mm.load_models_gpu, [model], memory_required=40)
            assert caught.value.reason == memory_reservations.WORKING_MEMORY
            assert model.loads == model.loaded_size() == 0
        finally:
            peer.end()
            job.end()
    else:
        mm.load_models_gpu([model])
        assert model.loaded_size() == (13 if backend == "partial" else 10)
        assert state.cached[OTHER] == (197 if backend == "partial" else 200)


def test_work_of_a_finalizer_that_is_cancelled_leaves_no_other_model_claimed(world, monkeypatch):
    """The patchers that loaded two models go together, and the work of the first is
    cancelled in the middle. Whoever looked gets that error. The second model is not left
    as one a finalizer is at work on: its pins can be taken, its work is still to do and
    is done by whoever looks next, and it runs."""
    first, second = Cleanup(monkeypatch), Cleanup(monkeypatch)
    cancelled = asyncio.CancelledError()

    def cancel(*arguments):
        raise cancelled

    first.loading[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "cancel", cancel)
    # A run of both models is stood in for while they go, so the work of both waits and is
    # claimed at once by whoever looks next.
    standing, run_by_a_job = [True], memory_reservations._run_by_a_job
    monkeypatch.setattr(memory_reservations, "_run_by_a_job", lambda model: standing[0] or run_by_a_job(model))
    for going in (first, second):
        going.loading.clear()
        gc.collect()
    standing[0] = False
    assert [left.model for left in memory_reservations._LEFT] == [first.model.base.model, second.model.base.model]
    with pytest.raises(asyncio.CancelledError) as raised:
        memory_reservations.settle()
    assert raised.value is cancelled
    assert not memory_reservations.finalizing(first.model.base.model)
    assert not memory_reservations.finalizing(second.model.base.model)
    # The work of the second is neither done nor lost, and waits while its pins are taken.
    assert [left.model for left in memory_reservations._LEFT] == [second.model.base.model]
    with memory_reservations.taking_pins(second.joining) as taken:
        assert taken
        memory_reservations.settle()
        assert second.since_the_load() == (("flipped", 1), [])
    memory_reservations.settle()
    state, done = second.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    assert not memory_reservations._LEFT
    b = Job()
    assert torch.equal(b.run(sample, second.joining), second.model.with_injection)
    b.end()


def test_a_job_ends_although_work_of_a_finalizer_was_cancelled_while_a_block_joined_it(world, monkeypatch):
    """A patcher has gone and its work is still to do while a block joins a job, and that
    work is cancelled wherever it is done. Whoever did it gets the error, once. The block
    is not left counted as inside the job: the job ends with its last block, and gives
    back what it reserved."""
    cleanup = Cleanup(monkeypatch)
    cancelled = asyncio.CancelledError()

    def cancel(*arguments):
        raise cancelled

    cleanup.loading[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "cancel", cancel)
    a = Job()
    a.run(mm.load_models_gpu, [Patcher(world, 1 * GIB)], memory_required=4 * GIB)
    assert memory_reservations.reserved(DEVICE) == 4 * GIB
    # A run of the model is stood in for while its patcher goes, so the work waits for
    # whoever looks next.
    standing, run_by_a_job = [True], memory_reservations._run_by_a_job
    monkeypatch.setattr(memory_reservations, "_run_by_a_job", lambda model: standing[0] or run_by_a_job(model))
    cleanup.loading.clear()
    gc.collect()
    standing[0] = False
    assert [left.model for left in memory_reservations._LEFT] == [cleanup.model.base.model]

    def joins():
        with memory_reservations.job():
            pass

    raised = []
    for step in (lambda: a.run(joins), a.end, memory_reservations.settle):
        try:
            step()
        except asyncio.CancelledError as error:
            raised.append(error)
    assert raised == [cancelled] and not memory_reservations._LEFT
    assert memory_reservations.reserved(DEVICE) == 0 and not memory_reservations._JOBS


def placed_on(monkeypatch, cleanup, device):
    """Has the model of `cleanup`, which is loaded on the CPU, count as placed on `device`."""
    placed, model = memory_reservations.placed_device, cleanup.model.base.model
    monkeypatch.setattr(memory_reservations, "placed_device", lambda patcher: device if patcher.model is model else placed(patcher))


@pytest.mark.parametrize("place", PLACES)
def test_no_pressure_trim_of_a_device_starts_while_a_patcher_that_has_gone_does_its_work_there(world, monkeypatch, request, place):
    """The finalizer of the patcher that loaded a model is held up while it gives up a pin
    or takes an injection off. A pressure trim of the device the model is placed on waits
    without the lock and stands for no pin change there, so none starts beside that work:
    memory is freed without it. The device is trimmed as ever once the work is done."""
    cleanup = Cleanup(monkeypatch, place)
    placed_on(monkeypatch, cleanup, OTHER)
    state = request.getfixturevalue("async_pool")
    model = cleanup.model.base.model
    cleanup.on_a_thread()
    assert memory_reservations.finalizing(model)
    job = Job()
    try:
        assert job.run(mm.free_memory, 95, OTHER) == []
        beside = list(state.calls)
        cleanup.finish()
        assert not memory_reservations.finalizing(model)
        state_of_the_model, done = cleanup.since_the_load()
        assert state_of_the_model == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
        assert beside == []
        assert job.run(mm.free_memory, 95, OTHER) == []
        assert state.calls == [(OTHER, 75)]
    finally:
        cleanup.go_on.set()
        job.end()


@pytest.mark.parametrize("work", ["of a patcher that goes during the trim", "that waited for a run that is over during the trim"])
def test_no_work_of_a_patcher_that_has_gone_starts_while_a_pressure_trim_of_its_device_waits(world, monkeypatch, request, work):
    """A pressure trim waits without the lock, inside a call that frees memory. The work of
    a patcher whose model is placed on the trimmed device is not started meanwhile, by the
    thread the patcher goes on or by any thread that looks. The call that kept it waiting
    does it when it ends, once."""
    cleanup = Cleanup(monkeypatch)
    placed_on(monkeypatch, cleanup, OTHER)
    state = request.getfixturevalue("async_pool")
    model, meanwhile = cleanup.model.base.model, []
    standing, run_by_a_job = [work.startswith("that waited")], memory_reservations._run_by_a_job
    monkeypatch.setattr(memory_reservations, "_run_by_a_job", lambda asked: (standing[0] and asked is model) or run_by_a_job(asked))

    def finished(thread):
        thread.start()
        thread.join(10)
        assert not thread.is_alive()

    if standing[0]:
        finished(dropped_on_a_thread(cleanup.loading))
        assert [left.model for left in memory_reservations._LEFT] == [model]

    def during_trim():
        assert memory_reservations._trimming(OTHER)
        if standing[0]:
            standing[0] = False
        else:
            finished(dropped_on_a_thread(cleanup.loading))
        finished(threading.Thread(target=memory_reservations.settle))
        memory_reservations.settle()
        meanwhile.append((cleanup.since_the_load(), memory_reservations.finalizing(model)))

    state.before_trim = during_trim
    job = Job()
    try:
        assert job.run(mm.free_memory, 95, OTHER) == []
        state_of_the_model, done = cleanup.since_the_load()
    finally:
        job.end()
    assert state.calls == [(OTHER, 75)]
    assert meanwhile == [((("flipped", 1), []), False)]
    assert state_of_the_model == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    assert not memory_reservations._LEFT


@pytest.fixture
def graph_pool(async_pool, monkeypatch):
    state = async_pool
    state.cached[OTHER] = 0
    state.graph_calls, state.graph_bytes, state.graph_status = [], 96, "trimmed"
    state.graph_error, state.during_graph_trim = None, None
    monkeypatch.setattr(mm, "_GRAPH_POOL_RECLAIM_ENABLED", True)
    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [OTHER])
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})

    def trim(index):
        assert not memory_reservations.LOCK._is_owned()
        state.graph_calls.append(index)
        if state.during_graph_trim is not None:
            state.during_graph_trim()
        if state.graph_error is not None:
            raise state.graph_error
        state.driver[OTHER] += state.graph_bytes
        return state.graph_status

    state.allocator.control.trim_graph_pool = trim
    return state


@pytest.mark.parametrize("case", ["graph-only", "default-sufficient", "partial-default", "zero", "enough", "explicit-idle",
                                 "unknown", "job-only", "expired", "disabled", "unsupported", "one-attempt", "partial-unload"])
def test_graph_reclaim_requires_explicit_containment_and_physical_pressure(graph_pool, monkeypatch, caplog, world, case):
    state = graph_pool
    required = 95
    managed = case not in ("unknown", "job-only", "expired")
    if case in ("default-sufficient", "partial-default"):
        state.cached[OTHER] = 200
        if case == "partial-default":
            state.limit = 10
    elif case == "zero":
        required = 0
    elif case == "enough":
        required = 20
    elif case == "disabled":
        monkeypatch.setattr(mm, "_GRAPH_POOL_RECLAIM_ENABLED", False)
    elif case == "unsupported":
        state.graph_status, state.graph_bytes = "unsupported", 0
    elif case == "one-attempt":
        # Eviction creates ordinary cache for a second phase, not a second graph trim.
        state.graph_bytes = 0
        model = Patcher(world, 16, device=OTHER)
        loaded = mm.LoadedModel(model)
        loaded.model_load()
        mm.current_loaded_models.append(loaded)
        unload = model.partially_unload
        def unload_to_cache(*args):
            result = unload(*args)
            state.cached[OTHER] += 16
            return result
        monkeypatch.setattr(model, "partially_unload", unload_to_cache)
    if case == "expired":
        with memory_reservations.managed_cuda_context([OTHER]):
            expired = contextvars.copy_context()
        expired.run(mm.free_memory, required, OTHER)
    else:
        with memory_reservations.managed_cuda_context([OTHER]) if managed else contextlib.nullcontext():
            with memory_reservations.job() if case == "job-only" else contextlib.nullcontext():
                if case == "explicit-idle":
                    assert not mm.current_loaded_models
                    assert mm.unload_all_models() is None
                elif case == "partial-unload":
                    monkeypatch.setattr(mm, "get_torch_device", lambda: OTHER)
                    mm.unload_model_and_clones(Patcher(world, 16, device=OTHER))
                else:
                    mm.free_memory(required, OTHER)
    expected = case in ("graph-only", "partial-default", "explicit-idle", "unsupported", "one-attempt")
    assert state.graph_calls == ([1] if expected else [])
    assert state.driver[DEVICE] == 900
    if case == "graph-only":
        assert state.driver[OTHER] == 116 and not state.calls
    elif case == "partial-default":
        assert state.driver[OTHER] == 126
    elif case == "default-sufficient":
        assert state.driver[OTHER] == 95
    elif case in ("unknown", "job-only", "expired", "disabled"):
        mm.unload_all_models()
        assert "unsupported" in caplog.text and not state.graph_calls
    elif case == "unsupported":
        assert state.driver[OTHER] == 20


@pytest.mark.parametrize("failure", ["status", "exception", "cancel", "unsupported", "default-status", "default-cancel"])
def test_graph_reclaim_preserves_unproven_resources_and_releases_exclusion(graph_pool, failure):
    state = graph_pool
    state.graph_bytes = 0
    if failure in ("exception", "cancel"):
        state.graph_error = RuntimeError("native fence failed") if failure == "exception" else asyncio.CancelledError()
    elif failure.startswith("default-"):
        state.cached[OTHER], state.limit = 200, 0
        if failure == "default-status":
            state.status = "failed"
        else:
            state.error = asyncio.CancelledError()
    else:
        state.graph_status = "failed" if failure == "status" else "unsupported"
    with memory_reservations.managed_cuda_context([OTHER]):
        if failure == "unsupported":
            mm.free_memory(95, OTHER)
            assert memory_reservations.quarantined(OTHER) is None
            with memory_reservations.cuda_graph_replay(OTHER):
                pass
        else:
            with pytest.raises(asyncio.CancelledError if "cancel" in failure else RuntimeError) as caught:
                mm.free_memory(95, OTHER)
            assert memory_reservations.quarantined(OTHER) is caught.value
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                with memory_reservations.cuda_graph_replay(OTHER):
                    pytest.fail("unproven device admitted replay")
            assert refused.value.reason == memory_reservations.DEVICE_UNPROVEN
    assert not memory_reservations._TRIMMING and state.driver[OTHER] == 20
    if failure.startswith("default-"):
        assert not state.graph_calls
    assert memory_reservations.quarantined(DEVICE) is None


@pytest.mark.parametrize("submission", ["capture", "replay"])
@pytest.mark.parametrize("first", ["submission", "trim"])
def test_graph_reclaim_and_submission_exclude_each_other_without_blocking_other_devices(graph_pool, submission, first):
    state = graph_pool
    entered, release = threading.Event(), threading.Event()
    errors = []
    scope = memory_reservations.cuda_graph_capture if submission == "capture" else memory_reservations.cuda_graph_replay

    def run_submission():
        try:
            with scope(OTHER):
                entered.set()
                assert release.wait(5)
        except BaseException as error:
            errors.append(error)

    def during_trim():
        entered.set()
        assert release.wait(5)

    def trim():
        try:
            mm.free_memory(95, OTHER)
        except BaseException as error:
            errors.append(error)

    with memory_reservations.managed_cuda_context([OTHER]):
        context = contextvars.copy_context()
        if first == "trim":
            state.during_graph_trim = during_trim
        thread = threading.Thread(target=lambda: context.run(run_submission if first == "submission" else trim))
        thread.start()
        try:
            assert entered.wait(5)
            if first == "submission":
                mm.unload_all_models()  # busy cleanup must not wait on the open host scope
                assert not state.graph_calls
            else:
                with pytest.raises(memory_reservations.AdmissionRefused):
                    with scope(OTHER):
                        pytest.fail("trim admitted a new submission")
            # Both managed and unrelated contexts can progress on a different device.
            for context in (contextvars.copy_context(), contextvars.Context()):
                with contextlib.ExitStack() as stack:
                    if submission == "capture":
                        # A capture that is not thread-local forbids other threads a wait for a
                        # device, whichever one. A trim on another device is such a wait, and so
                        # are the caller's own under another's open capture.
                        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                            context.run(stack.enter_context, scope(DEVICE))
                        assert not isinstance(refused.value, memory_reservations.CaptureDeclined)
                        context.run(stack.enter_context, memory_reservations.cuda_graph_capture(DEVICE, thread_local=True))
                    else:
                        context.run(stack.enter_context, scope(DEVICE))
        finally:
            release.set()
            thread.join(5)
        assert not thread.is_alive() and not errors
        state.during_graph_trim = None
        mm.unload_all_models()  # also valid jobless, after the host scope has closed
        assert state.driver[OTHER] >= 116


def test_managed_context_rejects_unrelated_submissions_and_expires_copied_claims(graph_pool):
    with memory_reservations.managed_cuda_context([OTHER]):
        inherited = contextvars.copy_context()
        for operation in (lambda: memory_reservations.use_devices([OTHER]),
                          lambda: memory_reservations.cuda_graph_capture(OTHER).__enter__(),
                          lambda: memory_reservations.cuda_graph_replay(OTHER).__enter__()):
            with pytest.raises(memory_reservations.AdmissionRefused):
                contextvars.Context().run(operation)
        assert inherited.run(memory_reservations.managed_cuda_device, OTHER)
    assert not inherited.run(memory_reservations.managed_cuda_device, OTHER)


@pytest.mark.parametrize("recovered", [0, 64])
def test_graph_trim_success_is_not_credit_for_a_load(graph_pool, world, monkeypatch, recovered):
    state = graph_pool
    state.graph_bytes = recovered
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 40)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: 0)
    model = Patcher(world, 16, device=OTHER)
    with memory_reservations.managed_cuda_context([OTHER]):
        job = Job()
        try:
            if recovered:
                job.run(mm.load_models_gpu, [model], memory_required=40)
                assert model.loaded_size() == 16
            else:
                # An unshared device keeps existing adaptive low-VRAM loading;
                # successful trim without physical recovery buys no weights.
                job.run(mm.load_models_gpu, [model], memory_required=40)
                assert model.loaded_size() == 0
            assert state.graph_calls == [1]
            assert state.driver[OTHER] == 20 + recovered
        finally:
            job.end()


@pytest.mark.parametrize("module, owner, operation, arguments", [
    ("sd", "CLIP", "encode_from_tokens_scheduled", (None,)),
    ("sd", "CLIP", "encode_from_tokens", (None,)),
    ("sd", "CLIP", "generate", (None,)),
    ("clip_vision", "ClipVisionModel", "encode_image", (None,)),
    ("bg_removal_model", "BackgroundRemovalModel", "encode_image", (None,)),
    ("ldm.moge.model", "MoGeModel", "infer", (None,)),
    ("ldm.hunyuan_video.upsampler", "HunyuanVideo15SRModel", "resample_latent", (None,)),
    ("audio_encoders.audio_encoders", "AudioEncoderModel", "encode_audio", (None, 16000)),
    ("audio_encoders.audio_encoders", "SheetSage2AudioEncoder", "generate_abc", (None, 16000)),
])
def test_outer_encoder_operation_refuses_a_competing_clone_before_preparation(monkeypatch, module, owner, operation, arguments):
    method = getattr(getattr(importlib.import_module("dinkster_inference." + module), owner), operation)
    cpu = torch.device("cpu")
    patcher = model_patcher.ModelPatcher(torch.nn.Linear(2, 3), cpu, cpu)
    # Loading compatible resident weights can be a no-op. It cannot stand in
    # for a run covering the preprocessing and forward of the outer method.
    monkeypatch.setattr(mm, "load_model_gpu", lambda patcher: None)
    # Accessing anything but the patcher would prepare an operation that must
    # refuse before options, preprocessing, loading or forwards can change.
    caller = types.SimpleNamespace(patcher=patcher)
    competitor = contextvars.Context()
    held = contextlib.ExitStack()
    try:
        competitor.run(held.enter_context, memory_reservations.executing([patcher.clone()]))
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            method(caller, *arguments)
        assert refused.value.reason == memory_reservations.MODEL_IN_USE
        assert refused.value.temporary
    finally:
        competitor.run(held.close)


@pytest.fixture
def cache_cleanup(monkeypatch):
    """`soft_empty_cache` on a host with two CUDA devices: what it asks of them, in order."""
    asked = []
    monkeypatch.setattr(mm, "cpu_state", mm.CPUState.GPU)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    for name in ("synchronize", "empty_cache", "ipc_collect"):
        monkeypatch.setattr(torch.cuda, name, lambda *args, name=name: asked.append(name))
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    return asked


@pytest.mark.parametrize("busy", ["capture", "replay", "another job", "another job without the rule", "unproven"])
@pytest.mark.parametrize("device", [DEVICE, OTHER])
def test_emptying_the_cache_waits_for_no_device_that_is_busy(cache_cleanup, monkeypatch, busy, device):
    # The allocator's cleanup waits for every device of the process and gives back what
    # is kept on each, whichever one the caller is on.
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    elsewhere, held = contextvars.Context(), contextlib.ExitStack()
    if busy in ("capture", "replay"):
        scope = memory_reservations.cuda_graph_capture if busy == "capture" else memory_reservations.cuda_graph_replay
        elsewhere.run(held.enter_context, scope(device))
    elif busy.startswith("another job"):
        # Who uses a device is recorded whether or not a second job may use it too.
        monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", busy == "another job")
        elsewhere.run(held.enter_context, memory_reservations.job())
        elsewhere.run(memory_reservations.use_devices, [device])
    else:
        memory_reservations.quarantine([device], RuntimeError("never shown to have run"))
        held.callback(memory_reservations._QUARANTINED.clear)
    try:
        mm.soft_empty_cache()
        assert not cache_cleanup
    finally:
        elsewhere.run(held.close)
    mm.soft_empty_cache(True)
    assert cache_cleanup == ["synchronize", "empty_cache", "ipc_collect"]


@pytest.mark.parametrize("aimdo", [False, True])
def test_emptying_the_cache_is_as_it_was_for_a_job_alone_and_where_aimdo_places_nothing(cache_cleanup, monkeypatch, aimdo):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", aimdo)
    user = Job()
    try:
        user.run(memory_reservations.use_devices, [DEVICE, OTHER])
        # With AIMDO the job that uses the devices empties its own cache; without it, any caller does.
        (user.run if aimdo else contextvars.Context().run)(mm.soft_empty_cache)
    finally:
        user.end()
    assert cache_cleanup == ["synchronize", "empty_cache", "ipc_collect"]


@pytest.mark.parametrize("submission", ["capture", "replay"])
def test_a_graph_begun_while_the_cache_is_emptied_waits_for_it(cache_cleanup, monkeypatch, submission):
    scope = memory_reservations.cuda_graph_capture if submission == "capture" else memory_reservations.cuda_graph_replay
    emptying, go_on, begun = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def empty():
        emptying.set()
        assert go_on.wait(5)
        cache_cleanup.append("emptied")

    def submit():
        try:
            with scope(OTHER):
                cache_cleanup.append(submission)
                begun.set()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    cleanup = threading.Thread(target=mm.soft_empty_cache)
    graph = threading.Thread(target=submit)
    cleanup.start()
    try:
        assert emptying.wait(5)
        graph.start()
        assert not begun.wait(0.2)
    finally:
        go_on.set()
        cleanup.join(5)
        graph.join(5)
    assert not errors and cache_cleanup == ["synchronize", "emptied", "ipc_collect", submission]


@pytest.mark.parametrize("cleaner", ["a job", "no job"])
def test_no_trim_and_no_other_job_begins_while_the_cache_is_emptied(cache_cleanup, monkeypatch, cleaner):
    # The cleanup was admitted because no trim was under way and nobody else used a device.
    # It waits for every device with no lock held, so neither may begin until it is over.
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    emptying, go_on = threading.Event(), threading.Event()

    def empty():
        emptying.set()
        assert go_on.wait(5)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    mine, other = Job(), Job()
    cleanup = None
    try:
        if cleaner == "a job":
            mine.run(memory_reservations.use_devices, [DEVICE])
        cleaning = (mine.run(contextvars.copy_context) if cleaner == "a job" else contextvars.Context())
        cleanup = threading.Thread(target=lambda: cleaning.run(mm.soft_empty_cache))
        cleanup.start()
        assert emptying.wait(5)
        for device in (DEVICE, OTHER):
            assert not mine.run(memory_reservations.idle_for_pool_trim, device)
            with mine.run(memory_reservations.pool_trim, device) as admitted:
                assert not admitted
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                other.run(memory_reservations.use_devices, [device])
            assert refused.value.reason == memory_reservations.DEVICE_IN_USE and refused.value.temporary
            assert not other.run(memory_reservations.current).devices
            with pytest.raises(memory_reservations.AdmissionRefused):
                with memory_reservations.managed_cuda_context([device]):
                    pytest.fail("a managed submission context opened during the cleanup")
            # A capture waits for the cleanup, but not by giving up a lock its caller holds.
            with memory_reservations.LOCK, pytest.raises(memory_reservations.AdmissionRefused) as refused:
                with memory_reservations.cuda_graph_capture(device):
                    pytest.fail("a capture began during the cleanup")
            assert refused.value.temporary and not memory_reservations._CAPTURING
        if cleaner == "a job":
            mine.run(memory_reservations.use_devices, [OTHER])  # the job that empties goes on
        go_on.set()
        cleanup.join(5)
        assert not cleanup.is_alive() and cache_cleanup == ["synchronize", "ipc_collect"]
        other.run(memory_reservations.use_devices, [torch.device("cuda", 2)])
        assert mine.run(memory_reservations.idle_for_pool_trim, torch.device("cuda", 3))
    finally:
        go_on.set()
        if cleanup is not None:
            cleanup.join(5)
        mine.end()
        other.end()


def refused_use(use, *arguments, reason=memory_reservations.DEVICE_IN_USE, **named):
    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
        use(*arguments, **named)
    assert (refused.value.reason, refused.value.temporary) == (reason, True)


def test_jobs_with_models_of_their_own_share_a_device_only_under_an_attestation(world, monkeypatch):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(dinkster_aimdo.model_vbar, "vbars_analyze", lambda index=None: 0)
    first, second, third = (Patcher(world, 2 * GIB, dynamic=True) for _ in range(3))
    outsider, before = Job(), Job()
    with memory_reservations.distinct_models_share([DEVICE]):
        a, b = Job(), Job()
        late = contextvars.copy_context()
        # A job that was on the device with no part in this keeps it to itself.
        before.run(memory_reservations.use_devices, [DEVICE])
        refused_use(a.run, mm.load_models_gpu, [first], memory_required=1 * GIB)
        before.end()
        with pytest.raises(memory_reservations.AdmissionRefused):
            with memory_reservations.distinct_models_share([DEVICE, OTHER]):
                pytest.fail("a device was shared under two attestations")
        a.run(mm.load_models_gpu, [first], memory_required=1 * GIB)
        b.run(mm.load_models_gpu, [second], memory_required=1 * GIB)
        assert (first.loads, second.loads, first.detached) == (1, 1, 0)
        mine, theirs = a.run(memory_reservations.current), b.run(memory_reservations.current)
        # Both are on record as using the device, and each counts what the other reserved.
        assert mine.devices == theirs.devices == {DEVICE}
        assert a.run(memory_reservations.reserved, DEVICE) == b.run(memory_reservations.reserved, DEVICE) == 1 * GIB
        # Neither keeps the other from the device, so neither's idle models are out of a load's reach.
        assert not a.run(memory_reservations.used_elsewhere, DEVICE)
        # A job that took no part and a caller with no job stay out, with nothing loaded.
        refused_use(outsider.run, mm.load_models_gpu, [third], memory_required=1 * GIB)
        refused_use(mm.load_models_gpu, [third], memory_required=1 * GIB)
        assert third.loads == 0 and outsider.run(memory_reservations.used_elsewhere, DEVICE)
        # The attestation names one device. On any other, one job at a time as before.
        a.run(memory_reservations.use_devices, [OTHER])
        refused_use(b.run, memory_reservations.use_devices, [OTHER])
        # No trim and no cleanup of the cache on a device two jobs use, for either of them.
        for job in (a, b):
            assert not job.run(memory_reservations.idle_for_pool_trim, DEVICE)

            def cleanup():
                with memory_reservations.emptying_caches([DEVICE, OTHER]) as admitted:
                    return admitted

            assert not job.run(cleanup)
        # One model is still run by one job at a time, and each runs its own beside the other.
        ours, others = contextlib.ExitStack(), contextlib.ExitStack()
        try:
            a.run(ours.enter_context, memory_reservations.executing([first]))
            clone = Patcher(world, 2 * GIB, module=first.model, dynamic=True)
            refused_use(b.run, others.enter_context, memory_reservations.executing([clone]), reason=memory_reservations.MODEL_IN_USE)
            b.run(others.enter_context, memory_reservations.executing([second]))
        finally:
            b.run(others.close)
            a.run(ours.close)
    # The jobs go on beside each other after the scope has closed. No job joins them.
    b.run(memory_reservations.use_devices, [DEVICE])
    joiner = late.run(Job)
    refused_use(joiner.run, memory_reservations.use_devices, [DEVICE])
    joiner.end()
    a.end()
    refused_use(outsider.run, memory_reservations.use_devices, [DEVICE])
    assert b.run(memory_reservations.idle_for_pool_trim, DEVICE)
    b.end()
    outsider.run(mm.load_models_gpu, [third], memory_required=1 * GIB)
    assert third.loads == 1
    outsider.end()
    mm.free_memory(1e30, None)


@pytest.mark.parametrize("shared", [False, True])
def test_a_capture_that_is_not_thread_local_has_every_device_to_itself(monkeypatch, shared):
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
    third = torch.device("cuda", 2)
    there = DEVICE if shared else OTHER  # beside the capturing job on its device, or on another one
    held, scope = contextlib.ExitStack(), contextlib.ExitStack()
    if shared:
        scope.enter_context(memory_reservations.distinct_models_share([DEVICE]))
    a, b = Job(), Job()
    try:
        a.run(memory_reservations.use_devices, [DEVICE])
        b.run(memory_reservations.use_devices, [there])
        # The other job waits for its device whenever it likes, on whichever device it is. On
        # another device that declines the capture and nothing else: the job goes on with what
        # it was admitted for. On the capturing device itself it is a refusal like any other.
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            a.run(held.enter_context, memory_reservations.cuda_graph_capture(DEVICE))
        assert (type(refused.value), refused.value.reason) == (
            (memory_reservations.AdmissionRefused, memory_reservations.DEVICE_IN_USE) if shared
            else (memory_reservations.CaptureDeclined, memory_reservations.CAPTURE_DECLINED))
        assert (refused.value.device, refused.value.temporary) == (DEVICE, True)
        assert not memory_reservations._CAPTURING and not memory_reservations._CAPTURING_ALONE
        a.run(memory_reservations.use_devices, [DEVICE])
        # A capture that leaves other threads alone is begun beside it, and takes nothing from it.
        with contextlib.ExitStack() as local:
            a.run(local.enter_context, memory_reservations.cuda_graph_capture(DEVICE, thread_local=True))
            b.run(memory_reservations.use_devices, [there])
        b.end()
        b = Job()
        a.run(held.enter_context, memory_reservations.cuda_graph_capture(DEVICE))
        # Until it ends no other job is given a device, and nothing waits for one.
        for device in (DEVICE, OTHER, third):
            refused_use(b.run, memory_reservations.use_devices, [device])
            assert not a.run(memory_reservations.idle_for_pool_trim, device)
            with pytest.raises(memory_reservations.AdmissionRefused):
                with memory_reservations.managed_cuda_context([device]):
                    pytest.fail("a managed submission context opened under the capture")
        assert not b.run(memory_reservations.current).devices
        a.run(memory_reservations.use_devices, [OTHER])  # the capturing job goes on
        a.run(held.close)
        b.run(memory_reservations.use_devices, [third])
        assert a.run(memory_reservations.idle_for_pool_trim, DEVICE)
    finally:
        a.run(held.close)
        a.end()
        b.end()
        scope.close()


@pytest.mark.parametrize("elsewhere", [False, True])
@pytest.mark.parametrize("against", ["unproven", "trim", "trim on another device", "managed context", "another capture",
                                     "cleanup under a lock", "a job on the same device", "a job on a device that may be it"])
def test_what_is_against_the_device_refuses_a_capture_and_does_not_decline_it(cache_cleanup, monkeypatch, against, elsewhere):
    # A declined capture lets its caller go on without capturing. These forbid that too, and
    # take precedence where a job on another device, which alone would decline, is there as well.
    monkeypatch.setattr(dinkster_inference.memory_management, "aimdo_enabled", True)
    third = torch.device("cuda", 2)
    if elsewhere and against in ("another capture", "cleanup under a lock"):
        pytest.skip("neither begins while another job is on a device")
    a, b, c, other = Job(), Job(), Job(), contextvars.Context()
    held, go_on, emptying = contextlib.ExitStack(), threading.Event(), threading.Event()
    cleanup = None
    try:
        a.run(memory_reservations.use_devices, [DEVICE])
        reason = memory_reservations.DEVICE_IN_USE
        if against == "unproven":
            memory_reservations.quarantine([DEVICE], RuntimeError("never shown to have run"))
            reason = memory_reservations.DEVICE_UNPROVEN
        elif against.startswith("trim"):
            monkeypatch.setattr(memory_reservations, "_TRIMMING", {DEVICE if against == "trim" else OTHER})
        elif against == "managed context":
            other.run(held.enter_context, memory_reservations.managed_cuda_context([OTHER]))
            a.end()
            a = Job()  # with no device yet, so the context could open; it captures where the context is
        elif against == "another capture":
            # Under it the caller's own waits would be the unsafe ones. It is open only
            # where the caller is not yet on record on a device.
            a.end()
            other.run(held.enter_context, memory_reservations.cuda_graph_capture(OTHER))
            a = Job()
        elif against == "cleanup under a lock":
            def empty():
                emptying.set()
                assert go_on.wait(5)

            monkeypatch.setattr(torch.cuda, "empty_cache", empty)
            cleanup = threading.Thread(target=a.run(contextvars.copy_context).run, args=(mm.soft_empty_cache,))
            cleanup.start()
            assert emptying.wait(5)
            held.enter_context(memory_reservations.LOCK)
        else:
            # Two jobs are on one device only where the rule allows it.
            monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", False)
            b.run(memory_reservations.use_devices, [DEVICE if against == "a job on the same device" else torch.device("cuda")])
            monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", True)
        if elsewhere:
            # Beside a job that names no index, a third job is on a device only without the rule.
            monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", against != "a job on a device that may be it")
            c.run(memory_reservations.use_devices, [third])
            monkeypatch.setattr(memory_reservations, "ONE_JOB_PER_AIMDO_DEVICE", True)
        device = OTHER if against == "managed context" else DEVICE
        # The scope is entered in the job's context: it is the job that captures.
        with pytest.raises(memory_reservations.AdmissionRefused) as refused, contextlib.ExitStack() as entered:
            a.run(entered.enter_context, memory_reservations.cuda_graph_capture(device))
            pytest.fail("the capture began")
        assert not isinstance(refused.value, memory_reservations.CaptureDeclined)
        assert refused.value.reason == reason and refused.value.temporary == (against != "unproven")
        assert not memory_reservations._CAPTURING_ALONE or against == "another capture"
    finally:
        go_on.set()
        other.run(held.close)
        if cleanup is not None:
            cleanup.join(5)
        memory_reservations._QUARANTINED.clear()
        for job in (a, b, c):
            job.end()
