"""Jobs that overlap on one device: what each may load, and what a load leaves alone.

The device is a stand-in with a stated capacity. `memory_reservations_cuda.py` runs the
same rules on a real one.
"""

import asyncio
import contextlib
import ctypes
import contextvars
import gc
import itertools
import math
import threading
import time
import types
import weakref

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True  # no test here touches a device; a hidden GPU must not fail the import

import comfy_aimdo.model_vbar  # noqa: E402
import dinkster_inference.controlnet  # noqa: E402
import dinkster_inference.memory_management  # noqa: E402
import dinkster_inference.model_management as mm  # noqa: E402
import dinkster_inference.model_state  # noqa: E402
from dinkster_inference import memory_reservations, model_base, model_patcher, patcher_extension, sampler_helpers, samplers, supported_models  # noqa: E402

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
        self.model.dynamic_pins = {device: {"active": False}}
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
    monkeypatch.setattr(model_patcher.comfy_aimdo.host_buffer, "HostBuffer", lambda *args: types.SimpleNamespace(size=0))
    monkeypatch.setattr(model_patcher.comfy_aimdo.host_buffer, "write_host_to_file", write_host_to_file)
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


def test_a_module_no_patcher_wraps_is_one_jobs_alone_for_a_block(world):
    module = torch.nn.Linear(2, 2)
    a, b = Job(), Job()

    def alone(then=lambda: None):
        with memory_reservations.exclusive((), [module]):
            then()

    def fails():
        # Another job, and a caller with no job, is told while the first moves, runs or copies it.
        for use in (b.run, contextvars.Context().run):
            with pytest.raises(memory_reservations.AdmissionRefused, match="^Linear is another job's alone") as refused:
                use(alone)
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
def test_a_device_closed_without_an_index_or_a_name_closes_every_device_it_may_be(world, devices, monkeypatch):
    any_cuda, cpu, other_kind, error = torch.device("cuda"), torch.device("cpu"), torch.device("mps"), RuntimeError("lost")
    closed = memory_reservations.quarantined

    def closes(*entries):
        monkeypatch.setattr(memory_reservations, "_QUARANTINED", {})
        memory_reservations.quarantine(entries, error)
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
    devices.lost = set()
    assert not memory_reservations.unfinished([any_cuda, DEVICE, cpu])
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
    monkeypatch.setattr(comfy_aimdo.model_vbar, "vbars_analyze", lambda index=None: sum(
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


def sample(patcher, after_step=None):
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]])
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
    # A clone made of the loading patcher since it loaded would take the injections off around
    # its cleanup, under the job that holds the model.
    since = loading.clone()
    assert since.is_injected
    for tried in (loads_more, injects_other, patches_object, since):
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

    monkeypatch.setattr(model_patcher.comfy_aimdo.host_buffer, "HostBuffer", lambda *args: types.SimpleNamespace(size=0))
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
    """A clone made of the patcher a job samples says of itself that it has injected. When
    it goes, between two steps of that sampling, its finalizer would take the injections
    off, call the unload callbacks and take the shared patches off the device."""
    model = Injected()
    a, b = Job(), Job()
    loading = model.shared.clone()
    sampling, results = model.between_two_steps(a, loading)
    before = model.seen()
    assert before[2:] == ("flipped", 1) and loading.is_injected

    def refused_and_dropped():
        # Another job is told that the model is run, and drops the clone it made for it.
        clone = loading.clone()
        assert clone.is_injected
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
    assert model.seen() == before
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


def test_a_model_is_not_loaded_unloaded_or_changed_while_a_patcher_that_has_gone_does_its_work_on_it(world, monkeypatch):
    """The finalizer of the patcher that loaded a model is held up while it takes an
    injection off. A load or an unload beside it would take the same injection off, and
    the model would be left with it taken off twice."""
    cleanup = Cleanup(monkeypatch, PLACES[1])
    model, joining = cleanup.model, cleanup.joining
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"))
    b = Job()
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


@pytest.mark.parametrize("meanwhile", ["a job has the model to itself", "a load or an unload is under way", "its thread has the lock"])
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
    else:
        with memory_reservations.LOCK:
            goes()
    assert seen == [(("flipped", 1), [])]
    state, done = cleanup.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)


def test_a_thread_that_was_refused_the_lock_with_an_error_does_not_count_as_having_it(world, monkeypatch):
    """A thread that has the lock leaves the work of a finalizer for when it lets go. One
    that asked for the lock and got an error does not have it, and has nothing to let go."""
    cleanup = Cleanup(monkeypatch)
    with pytest.raises(ValueError):
        memory_reservations.LOCK.acquire(blocking=False, timeout=1)
    cleanup.loading.clear()
    gc.collect()
    state, done = cleanup.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)


def test_work_of_a_finalizer_that_is_cancelled_leaves_no_other_model_claimed(world, monkeypatch):
    """The patchers that loaded two models go together, and the work of the first is
    cancelled in the middle. The caller gets that error, and the second model is not
    left as one a finalizer is at work on."""
    first, second = Cleanup(monkeypatch), Cleanup(monkeypatch)
    cancelled = asyncio.CancelledError()

    def cancel(*arguments):
        raise cancelled

    first.loading[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "cancel", cancel)
    with pytest.raises(asyncio.CancelledError) as raised:
        # Put down under the lock, the work of both is claimed at once when it is let go.
        with memory_reservations.LOCK:
            first.loading.clear()
            second.loading.clear()
            gc.collect()
    assert raised.value is cancelled
    assert not memory_reservations.finalizing(first.model.base.model)
    assert not memory_reservations.finalizing(second.model.base.model)
    # Whoever looks next does the work that is left.
    memory_reservations.settle()
    state, done = second.since_the_load()
    assert state == ("as loaded", 0) and (done.count("eject"), done.count("detach")) == (1, 1)
    b = Job()
    assert torch.equal(b.run(sample, second.joining), second.model.with_injection)
    b.end()
