"""Working memory that jobs running side by side reserve on a device.

`model_management.load_models_gpu` sizes a load from the free memory of a device, and
the memory a job will allocate while it runs is still free when the next job looks. A
job is one use of the devices by one piece of work:

    with memory_reservations.job():
        ... load_models_gpu(...), then the work that allocates ...

Inside a job, a load reserves on each device it loads to the working memory the caller
asked for and the models it loaded. Until the job is left, by return, error or
cancellation alike, every other caller sees that device with the reserved memory taken:
its loads are sized without it, `free_memory` does not unload the job's models, and a
load that cannot have its minimum beside it is refused with `DeviceMemoryReserved`
instead of taking it. Within a job a device's working memory only grows and its models
add up, so a load made in the middle of a forward takes nothing from the forward.

Memory is counted once. A job that loads a model another job holds, as the same patcher
or as a clone that would leave the model exactly as it is, joins the loaded model: it is
not loaded, detached or patched again. And scratch a job has allocated is no longer
free, so it is taken out of what the job still has reserved.

Code that opens no job reserves nothing and is protected from nothing, and still leaves
alone what jobs reserved. With no job open, loads and frees are sized as without this
module.

This module decides what may be loaded and unloaded. It does not make it safe for two
jobs to run one model at once.
"""

import contextlib
import contextvars
import functools
import threading
import weakref

import torch

import dinkster_inference

LOCK = threading.RLock()
_CURRENT = contextvars.ContextVar("dinkster_inference_memory_job", default=None)
_JOBS = []
# Per device, the scratch that was allocated when the first of its present reservations
# was made: memory no job reserved.
_UNRESERVED_SCRATCH = {}


class DeviceMemoryReserved(RuntimeError):
    """A load was refused because of what another job reserved; nothing of it was loaded."""


def serialized(function):
    """Runs `function` for one thread at a time, together with every other function so
    marked: they read a device's free memory and act on it."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        with LOCK:
            return function(*args, **kwargs)
    return call


class MemoryJob:
    """What one job has reserved. Made by `job()`."""

    def __init__(self):
        self.working = {}
        self.models = weakref.WeakSet()

    def reserve(self, device, working=0, models=()):
        """Reserves at least `working` bytes of working memory on `device`, and holds
        `models` (the modules that patchers wrap) against being unloaded or repatched by
        other jobs. For a device whose load was not told what the job allocates there."""
        with LOCK:
            if not any(self is active for active in _JOBS):
                raise RuntimeError("this memory job has ended")
            if not any(device in active.working for active in _JOBS):
                _UNRESERVED_SCRATCH[device] = allocated_scratch(device)
            working = int(min(working, dinkster_inference.model_management.get_total_memory(device)))
            self.working[device] = max(self.working.get(device, 0), working)
            self.models.update(models)

    @contextlib.contextmanager
    def attach(self):
        """Makes this the job of the calling thread, for another thread of the same job."""
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)


@contextlib.contextmanager
def job():
    """One job's use of the devices. Entered inside a job, it is that job."""
    current = _CURRENT.get()
    if current is not None:
        yield current
        return
    new = MemoryJob()
    with LOCK:
        _JOBS.append(new)
    token = _CURRENT.set(new)
    try:
        yield new
    finally:
        with LOCK:
            _JOBS[:] = [active for active in _JOBS if active is not new]
            new.working.clear()
            new.models.clear()
        _CURRENT.reset(token)


def current():
    """The calling thread's job, or None."""
    return _CURRENT.get()


def allocated_scratch(device):
    """Bytes Torch holds on `device` that are not weights of a loaded model."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    weights = {}
    for loaded in dinkster_inference.model_management.current_loaded_models:
        patcher = loaded.model
        if patcher is not None and loaded.device == device:
            weights[id(patcher.model)] = patcher.model.model_loaded_weight_memory
    return torch.cuda.memory_stats(device)["active_bytes.all.current"] - sum(weights.values())


def reserved(device):
    """Bytes on `device` that jobs other than the calling thread's reserved and have not
    allocated.

    Torch does not say which thread allocated what. The scratch allocated on the device
    since it had no reservation is taken to be the calling job's as far as its own
    reservation goes, and the other jobs' beyond that: a job that stays within what it
    reserved never counts another job's memory as allocated when it is not.
    """
    me = _CURRENT.get()
    with LOCK:
        mine = me.working.get(device, 0) if me is not None else 0
        others = sum(active.working.get(device, 0) for active in _JOBS) - mine
        if others <= 0:
            return 0
        spent = max(0, allocated_scratch(device) - _UNRESERVED_SCRATCH.get(device, 0))
        return max(0, others - max(0, spent - mine))


def unreserved(device):
    """Bytes on `device` the calling thread's job can count on: free memory, and weights
    that are evicted when an allocation needs their place, less what other jobs
    reserved."""
    management = dinkster_inference.model_management
    with LOCK:
        evictable = {}
        for loaded in management.current_loaded_models:
            patcher = loaded.model
            if patcher is not None and loaded.device == device and patcher.is_dynamic():
                evictable[id(patcher.model)] = patcher.loaded_size() - patcher.model.model_loaded_weight_memory
        return management.get_free_memory(device) + sum(evictable.values()) - reserved(device)


def held(model):
    """Whether a job other than the calling thread's holds `model`, the module a patcher
    wraps."""
    me = _CURRENT.get()
    with LOCK:
        return any(model in active.models for active in _JOBS if active is not me)


def join_held(models_to_load):
    """Splits a load into the models to load and the loaded models it joins.

    A model another job holds is in use. The caller joins it where its patcher is the
    loaded one, or a clone that would leave the model as it is. Any other patcher would
    patch the model under the job that runs it, and is refused.
    """
    load, joined = [], []
    with LOCK:
        for loaded_model in models_to_load:
            patcher = loaded_model.model
            using = None
            if held(patcher.model):
                using = next((loaded for loaded in dinkster_inference.model_management.current_loaded_models
                              if loaded.model is not None and loaded.model.model is patcher.model), None)
            if using is None:
                load.append(loaded_model)
            elif using.model is patcher or (using.model.clone_has_same_weights(patcher)
                                            and using.model.object_patches == patcher.object_patches):
                joined.append(using)
            else:
                raise DeviceMemoryReserved(
                    f"{patcher.model.__class__.__name__} is in use by another job with other patches, "
                    "and loading it would patch it under that job")
    return load, joined


def ensure_room(device, minimum):
    """Refuses a load whose `minimum` bytes of working memory do not fit on `device`
    beside what other jobs reserved. Memory they have allocated is theirs as well: it
    comes back to them, not to the caller, when they free it between two steps."""
    me = _CURRENT.get()
    with LOCK:
        if not any(device in active.working for active in _JOBS if active is not me):
            return
        room = unreserved(device)
    if room < minimum:
        raise DeviceMemoryReserved(
            f"{device} has {max(0, room) / 2 ** 20:.0f} MiB that other jobs have not reserved, "
            f"and this load needs {minimum / 2 ** 20:.0f} MiB of working memory")


def reserve_loaded(devices, working, loaded_models):
    """Reserves for the calling thread's job what a load took: `working` bytes on each of
    `devices`, and the models."""
    me = _CURRENT.get()
    if me is None:
        return
    models = [loaded.model.model for loaded in loaded_models if loaded.model is not None]
    for device in devices:
        me.reserve(device, working if device.type != "cpu" else 0, models)
