"""Working memory that jobs running side by side reserve on a device.

`model_management.load_models_gpu` sizes a load from the free memory of a device, and
the memory a job will allocate while it runs is still free when the next job looks. A
job is one use of the devices by one piece of work:

    with memory_reservations.job():
        ... load_models_gpu(...), then the work that allocates ...

Inside a job, a load reserves on each device it loads to the working memory the caller
asked for and the models it loaded. Beside another job's claim it reserves of that
working memory what the device has for it once the models are loaded, and at least the
minimum the load was admitted for. Until the job ends, every other caller sees that
device with the reserved memory taken: its loads are sized without it, `free_memory`
does not unload the job's models, their weights are not counted as memory that gives
way, and a load that cannot have its minimum beside all that is refused with
`AdmissionRefused` instead of taking it. So are `unload_model_and_clones` of a model
the job holds, whose caller is about to change the model, and the selection of a model
state into one. Nothing here waits for another job. Within a job a device's working memory only grows and its models add up, so a load
made in the middle of a forward takes nothing from the forward.

The job is the calling context's: code after an await, and a thread or task that runs
in a copy of the context, are in it. A job ends when the block that opened it and every
block that joined it, with `job()` or `MemoryJob.attach`, have been left, by return,
error or cancellation alike, and the work the job queued on its devices has run: what
each of those blocks had queued on its thread's streams when it left, what is queued on
the streams the library keeps for those devices, and what is queued on streams the job
named with `MemoryJob.queues_on`. Work other streams queued is not the job's and is not
waited for. A thread that works for the job joins it before the opening block is left
and stays in it while it uses the devices: once the last block has left, nothing joins
the job, and a context that still carries it opens a job of its own.

The wait for that work can fail. The job then waits for each of its devices whole, and
ends as it would have where every device answers: the error of the first wait is raised
all the same. Where one does not, nothing says the work has run, and the job never ends:
it keeps what it reserved and the models it holds, nothing it was to release is
released, and the device is closed to every caller, whose loads and placements there
are refused with `DEVICE_UNPROVEN` (`quarantined`). Its other devices stay open beside
what it keeps on them, and a refusal that only its claims or its hold of a model
cause is not temporary.

Memory is counted once. A job that loads a model another job holds joins the loaded
model where a load of its patcher would put on the model exactly what the load that is
there put on it: it is not loaded, detached or patched again. What is there is what
that load applied, whatever patcher the loaded model names since: it names the parent
once a clone that loaded it is gone, and the clone's weights stay.

What a job reserved stays reserved while the job lasts, whether it has allocated it or
not. Torch does not say who allocated what, so memory a job has allocated is not taken
out of what it reserved: it is no longer free and the reservation stands. Other jobs
are let in for less than is there, never for more, and a job that asks for more than it
was admitted for is checked as if it had allocated nothing yet.

Private cast buffers have explicit storage ownership. Their actual live bytes are
admitted before allocation as transient increments beside working: an aggregate
working estimate proves no unused coverage. The charge lasts until the readers have
completed and the final storage alias is gone, including aliases that outlive a job.

A job that spreads a model over devices states its share of each with `MemoryJob.place`,
for all of them or none: the working memory it allocates on each device and, for a
patcher that brings a part of its model to its device, the bytes of that part. Of a copy
that runs nothing on its device it says so, and a load then takes no working memory there
for it: a load has one figure of working memory for every device it loads to. A load is
checked for that figure on every device another job has a claim on (`claimed`), also one
where no byte is reserved, so a share is stated whole there.

Memory is counted for a device with its index. A CUDA device named without one is the
device the calling thread is on when it hands the name in, to a placement, a load or a
query, and what was counted stays with that device whatever thread asks about it later.
A thread that cannot say which device it is on has the name counted as a device of its
own.

A caller that unloads models to copy them has them to itself with `exclusive`, from
before it unloads the first until its copies are made: a job that loaded one in between
would have it copied from its device, with the job's patches in it. `ModelState.load`
has the same way the model it selects its values in and the place where that model is
attached to its owner, from before it looks at either: a job that selected for the same
owner meanwhile would attach a model of its own, or have its values replaced under it.

Code that opens no job reserves no working share or models, and still leaves alone
what jobs reserved. Its private cast buffers require the same transient admission.
`exclusive` and `executing` open a job for the length of their block where the caller
has none.

A caller that runs a model says so with `executing`, from before it prepares the run
until it has cleaned up, and sampling does. A run keeps state on the model, so a second
run of the same model meanwhile is refused, loaded or not: by another job, by a caller
with no job, which has a job for the length of its run, and by the same job from a
context the run did not start. A job that only loads the model still joins the loaded
weights.

A load in a job that the device runs out of memory for, after the load has unloaded what
it could, is refused with `DeviceExhausted`, raised from the out-of-memory error and one
itself, with the model taken off the device again. Nothing is refused for exhaustion
before it has happened.

While AIMDO places a device's memory, one job at a time uses the device
(`ONE_JOB_PER_AIMDO_DEVICE`): the library's state of a device is not safe for two threads.
A job takes a device when it loads to it, plans a share of it, unloads from it or hands
work to a pool's thread for it, and has it until it ends; another job, or a caller with no
job, is refused there with `DEVICE_IN_USE` and uses another device meanwhile. Within a job
one thread works on a device at a time as the library hands work over: the caller waits
while a pool's thread has the device, and a second pool is refused there until the first
pool's work is done. This rule is apart from what is reserved, which is counted the same
with it and without.

This module decides what may be loaded, unloaded and run. Only sampling says what it runs:
two jobs that run one text encoder, VAE or control model at once are not kept apart. It
does not choose which weights comfy-aimdo evicts for an allocation that goes beyond what
a job reserved.
"""

import contextlib
import contextvars
import functools
import inspect
import logging
import sys
import threading
import weakref

import torch
from torch.multiprocessing.reductions import StorageWeakRef

import dinkster_inference
import dinkster_inference.patcher_extension

LOCK = threading.RLock()
# How many calls of the functions marked `serialized` are under way. They load and unload
# models, any model: while one is under way no finalizer starts its work on a model.
_CHANGING = 0
_CURRENT = contextvars.ContextVar("dinkster_inference_memory_job", default=None)
_JOBS = []
_PRIVATE_ALLOCATIONS = []

# Why a request was refused.
WORKING_MEMORY = "working_memory"  # a load's minimum working memory does not fit
PLACEMENT = "placement"  # a share stated with `MemoryJob.place` does not fit
MODEL_IN_USE = "model_in_use"  # another job holds the model, or a finalizer is at work on it: it is not patched, unloaded or changed under them
DEVICE_IN_USE = "device_in_use"  # another job uses the device, and AIMDO's state of a device is not safe for two threads
EXHAUSTED = "exhausted"  # the device ran out of memory while a model was loaded, after the load unloaded what it could
DEVICE_UNPROVEN = "device_unproven"  # work queued on the device was never shown to have run
CAPTURE_DECLINED = "capture_declined"  # a job on another device could wait for it under the capture: the caller goes on without capturing

# comfy-aimdo keeps the state of a device (the pins, residency and watermark of each VBAR, and
# the list of VBARs) without a lock. A call into a VBAR on one thread and an allocation on the
# device on another fault or corrupt it (Kosinkadink/comfy-vibe-station#2374, comment
# 8144359427). While this is set and AIMDO is on, a device is used by one job at a time. It is
# a rule about who runs, apart from what is reserved: turned off, jobs share a device by the
# memory they reserved, as they do without AIMDO.
ONE_JOB_PER_AIMDO_DEVICE = True

# The error of the wait that left the work queued on a device unproven, by device.
_QUARANTINED = {}

# The device of a model whose patcher names a CUDA device without its index, by the model:
# the one the thread that placed or loaded it was on.
_NAMED = weakref.WeakKeyDictionary()

# The patcher that last loaded a model, weakly and by its `id` in a list of one, and what
# its load left on the model (`_applies`), by the model. The `id` tells the patcher in its
# own finalizer, where a weak reference to it may be dead already, and is None once that
# finalizer has done its work: set in the list, so that the record of a load made since
# is never written over.
_APPLIED = weakref.WeakKeyDictionary()

# Patchers that have gone, each with the work its finalizer does on the model, until the
# work is done (`leaving`).
_LEFT = []

# The claim on the work of the patchers of one model that have gone, by the model: a lock
# that is only ever taken without waiting. Whoever has it does that work, one patcher
# after another, and nobody else loads, unloads, runs or changes the model meanwhile.
_CLAIMS = weakref.WeakKeyDictionary()


class _Leaving:
    """A patcher that has gone and the work of its finalizer, with the claim of its model
    and the device the model is placed on, where that work gives up pins and takes patches
    off."""

    def __init__(self, patcher, work):
        self.patcher, self.work, self.model = patcher, work, patcher.model
        self.claim = _CLAIMS.setdefault(self.model, threading.Lock())
        self.device = placed_device(patcher)


def _resolved(device):
    """`device` as memory is counted for it. A CUDA device named without its index is the
    one the calling thread is on, which only that thread can say, and only now: the name
    is resolved here, where the caller hands it in, and what is recorded and compared
    from then on is the device with its index. A thread that cannot say which device it
    is on leaves the name as it is, and it is counted as a device of its own, not as
    every device it may be."""
    if device is None or device.type != "cuda" or device.index is not None:
        return device
    try:
        return torch.device("cuda", torch.cuda.current_device())
    except Exception:
        return device


def _name(patcher):
    """The load device of `patcher` with its index, for the thread that places or loads the
    model. What it resolves a name without an index to is kept for the model while the
    model is on the device or a job has stated or loaded it: what was counted for one
    device is not moved to another because another thread asks."""
    device = patcher.load_device
    if device.type != "cuda" or device.index is not None:
        return device
    with LOCK:
        known, model = _NAMED.get(patcher.model), patcher.model
        if known is None or not (patcher.loaded_size() or any(
                model in active.models or any(model in kept for kept in active.weights.values())
                or any(model in idle for idle in active.idle.values()) for active in _JOBS)):
            known = _resolved(device)
            if known.index is None:
                _NAMED.pop(model, None)
            else:
                _NAMED[model] = known
        return known


def placed_device(patcher):
    """The model's retained placement device, without resolving a name on this thread.

    Cleanup and pin ownership may run after the job ends, on another CUDA device.
    An unresolved placement keeps its original name, as in reservation accounting.
    """
    device = patcher.load_device
    if device.type == "cuda" and device.index is None:
        return _NAMED.get(patcher.model, device)
    return device


def _on(loaded):
    """The device a loaded model is on, with the index its name was resolved to when it was
    placed or loaded. Nothing is resolved here: this is asked on any thread."""
    device = loaded.device
    if loaded.model is not None and device.type == "cuda" and device.index is None:
        return _NAMED.get(loaded.model.model, device)
    return device


class AdmissionRefused(RuntimeError):
    """A load or a placement was refused, and nothing of it was loaded or reserved.

    `reason` is `WORKING_MEMORY`, `PLACEMENT`, `MODEL_IN_USE`, `DEVICE_IN_USE`, `EXHAUSTED`, `DEVICE_UNPROVEN` or
    `CAPTURE_DECLINED`. `requested` and
    `available` are bytes on `device`. `temporary` tells contention from a request that
    cannot fit: it is true where other jobs have claims on the device and the request is
    within the device's size, so the same request may be admitted when they end. Where
    it is false, waiting for jobs does not help: that is also so where the only claims,
    or the model, are kept by a job that never ends.
    """

    def __init__(self, message, reason, device, requested, available, temporary):
        super().__init__(message)
        self.reason = reason
        self.device = device
        self.requested = int(requested)
        self.available = int(max(0, available))
        self.temporary = temporary


class CaptureDeclined(AdmissionRefused):
    """An exclusive graph capture was not begun, with reason `CAPTURE_DECLINED`, for one
    cause and no other: a job on a different device could wait for that device while the
    capture was open (`cuda_graph_capture`).

    It says nothing against the caller's device or its admission. Nothing was entered,
    recorded or changed, and the work the caller was admitted for goes on without the
    capture, which is an optimization of it. It is temporary: the capture may be begun
    when the other job has ended. Every other refusal of a capture is an
    `AdmissionRefused` that is not of this class, and forbids that work as well, also
    where a job on a different device is there besides."""


class DeviceExhausted(AdmissionRefused, torch.OutOfMemoryError):
    """The refusal of a load that the device ran out of memory for, with reason `EXHAUSTED`.
    It is the out-of-memory error it was raised from as well, so callers that recover from
    that error still do."""


def serialized(function):
    """Runs ordinary calls and load/free generator phases under LOCK, waits without it.

    Nested load/free phases use yield from on the undecorated generator. An
    external caller already holding LOCK skips optional waits rather than
    releasing a lock it owns or synchronizing under it.
    """
    @functools.wraps(function)
    def call(*args, **kwargs):
        global _CHANGING
        if not inspect.isgeneratorfunction(function):
            with _looking_after(), LOCK:
                _CHANGING += 1
                try:
                    return function(*args, **kwargs)
                finally:
                    _CHANGING -= 1
        locked = LOCK._is_owned()
        with _looking_after():
            # The call is under way from its first phase to its last, also while it waits
            # without the lock: no work of a patcher that has gone is started in between.
            with LOCK:
                _CHANGING += 1
            try:
                phases = function(*args, **kwargs)
                error = None
                try:
                    while True:
                        with LOCK:
                            try:
                                wait = phases.throw(error) if error is not None else next(phases)
                            except StopIteration as done:
                                return done.value
                        error = None
                        if not locked:
                            try:
                                wait()
                            except BaseException as failure:
                                error = failure
                finally:
                    with LOCK:
                        phases.close()
            finally:
                with LOCK:
                    _CHANGING -= 1
    return call


class MemoryJob:
    """What one job has reserved. Made by `job()`."""

    def __init__(self):
        self.working = {}
        self.models = weakref.WeakSet()
        # Models the job has to itself, inside an `exclusive` block.
        self.alone = weakref.WeakSet()
        # The run of each model the job runs, inside `executing` blocks.
        self.running = weakref.WeakKeyDictionary()
        # Devices the job ran a model on: it has work there, whether it reserved anything
        # there or not.
        self.ran_on = set()
        # Devices the job uses, where AIMDO places memory: recorded whether or not another
        # job may use them at the same time.
        self.devices = set()
        # Per device, the attestation under which the job uses it beside other jobs
        # (`distinct_models_share`).
        self.shares = {}
        # Per device, the pieces of work the job handed to a pool's thread that are not done.
        self.at_work = {}
        # Per device, the bytes of a model the job keeps there when that is not all of it.
        self.weights = {}
        # Per device, the models whose copy there the job said runs nothing.
        self.idle = {}
        self.users = 0
        # Set when the last block has left: the job keeps what it reserved while the
        # work it queued runs, and nothing joins it any more.
        self.ending = False
        # Streams the job said it queues work on, by device and stream, and the events that
        # end the work each block that left had queued and that have not happened yet.
        self.streams = {}
        self.queued = []
        # Set when a block left and could not mark the end of what it had queued.
        self.unmarked = False
        self._release = []
        # Set for a job that never ends, with its loaded patchers, which nothing else may keep.
        self.never_ends = False
        self.kept = []

    def active(self):
        return not self.ending and any(self is active for active in _JOBS)

    def still_runs(self, model):
        """Whether a run of `model` by this job is not over or not shown to have run what
        it queued: by its marks while the job goes on, and by the end of the job's wait
        once it ends, whatever the marks say."""
        run = self.running.get(model)
        return run is not None and (self.ending or run.pending())

    def queues_on(self, *streams):
        """Says that the job queues work on `streams` besides the streams its threads
        work on: the job does not end before the work queued there has run."""
        with LOCK:
            if not self.active():
                raise RuntimeError("this memory job has ended")
            for stream in streams:
                self.streams[stream.device, stream.cuda_stream] = stream

    def place(self, working=None, weights=None, idle=()):
        """Reserves on several devices at once, or on none of them.

        `working` maps a device to the working memory the job allocates there. A CUDA
        device named without its index is the one the calling thread is on: it is
        resolved here, and the share stays with that device whatever thread asks about
        it later. `weights`
        maps a patcher to the bytes of its model the job keeps on the patcher's load
        device, for a patcher that brings there a part of its model. The part is reserved
        until it is on the device, and a load of the patcher frees room for the part, not
        for the model. Two jobs that keep bytes of one model on a device share them. What
        a job states for a patcher replaces what it stated before, so a job that plans
        again can keep less of a model on one device and more on another.

        `idle` lists patchers whose copy of the model runs nothing on its load device, as
        the copy of a model does on a device that keeps none of its blocks. A load of
        models the job runs nothing of on a device reserves, frees and asks for no
        working memory there; the models are held all the same. It is a statement of its
        own: a share of working memory of nothing, or weights of nothing, does not make
        it, because a share is also little where little is left. It lasts until the job
        states weights for the patcher without listing it here.

        Raises `AdmissionRefused`, with nothing reserved, when a device has no room for
        its share beside what other jobs hold, after everything a load may unload is
        counted as room. Nothing is unloaded here; the load does that.

        A share the job was admitted for before is its own and is not checked again,
        however much of it the job has allocated since. A share that adds to it, in
        working memory or in weights that are not there, is checked whole: the room must
        hold all the job's working memory on the device, as if it had allocated none.
        """
        named, working = working or {}, {}
        for device, amount in named.items():
            if _resolved(device) in working:
                raise ValueError(f"the placement names {_resolved(device)} twice, once without its index; "
                                 "a device has one share of working memory")
            working[_resolved(device)] = amount
        placed = {}
        for patcher, amount in (weights or {}).items():
            placed.setdefault(_name(patcher), {})[patcher.model] = int(amount)
        devices = [*working, *(device for device in placed if device not in working)]
        with LOCK:
            if not self.active():
                raise RuntimeError("this memory job has ended")
            for patcher in weights or ():
                _ensure_not_alone(patcher)
            _use(self, devices)
            for device in devices:
                _ensure_proven(device, working.get(device, 0))
            for device in devices:
                admitted, before = self.working.get(device, 0), _kept(device, [self])
                mine = dict(before)
                for module, amount in placed.get(device, {}).items():
                    mine[id(module)] = amount
                patchers = _patchers(device)

                def to_come(kept):
                    return sum(max(0, amount - (patchers[module].loaded_size() if module in patchers else 0))
                               for module, amount in kept.items())

                if working.get(device, 0) <= admitted and to_come(mine) <= to_come(before):
                    continue
                need = max(working.get(device, 0), admitted) + to_come(mine)
                room = _room(device, self, mine, unloadable=True)
                if room < need:
                    raise _refusal(PLACEMENT, device, need, room, self, "this placement needs {} MiB there")
            for device in devices:
                _reserve(self, device, working.get(device, 0), placed.get(device, ()))
                kept = self.weights.setdefault(device, weakref.WeakKeyDictionary())
                for module, amount in placed.get(device, {}).items():
                    kept[module] = amount
                    self.idle.setdefault(device, weakref.WeakSet()).discard(module)
            for patcher in idle:
                self.idle.setdefault(_name(patcher), weakref.WeakSet()).add(patcher.model)

    def attach(self):
        """Joins the job for the length of a `with` block: it is the job of the calling
        thread or task inside the block, and it does not end before the block is left."""
        return _joined(self)

    def on_release(self, callback):
        """Releases a resource after final stream completion, before reservations go.

        The callback takes no arguments and runs outside LOCK, once the work the job
        queued is known to have run: the wait for it passed, or it failed and the wait
        for each of the job's devices passed. Every callback is attempted, including
        when the first wait or an earlier callback failed; the first error is raised
        after resources and reservations have been released.

        Where a device wait failed too, no callback runs, then or later. The job keeps
        them, and with them what they would have released.
        """
        with LOCK:
            if not self.active():
                raise RuntimeError("this memory job has ended")
            self._release.append(callback)


def _reserve(reserving, device, working, models):
    """Records a reservation that has been admitted: by `MemoryJob.place`, or by a load,
    which checked every device before it loaded."""
    working = int(min(working, dinkster_inference.model_management.get_total_memory(device)))
    reserving.working[device] = max(reserving.working.get(device, 0), working)
    reserving.models.update(models)


@contextlib.contextmanager
def _joined(joined, or_new=False, runs=()):
    """Makes `joined` the calling context's job. With `or_new`, a new job where there is
    none or it has ended. `runs` are the runs of models the block is, by model: what the
    block queued is marked for them as it is left, and the block counts as inside them
    until the job has been left as well."""
    with LOCK:
        if or_new and (joined is None or not joined.active()):
            joined = MemoryJob()
            _JOBS.append(joined)
        elif not joined.active():
            raise RuntimeError("this memory job has ended")
        joined.users += 1
    token = _CURRENT.set(joined)
    body_error = None
    try:
        yield joined
    except BaseException as error:
        body_error = error
        raise
    finally:
        marks, unmarked = [], None
        try:
            try:
                _CURRENT.reset(token)
                with LOCK:
                    devices = list(dict.fromkeys([*joined.working, *joined.ran_on]))
                    streams = dict(joined.streams) if runs else {}
                # Mark execution before this attachment leaves: another scope may
                # be the last parent, and must not release the job before this mark.
                streams.update(thread_streams(devices))
                if runs:
                    streams.update(shared_streams(devices))
                marks = marked(streams)
                with LOCK:
                    for _, run in runs:
                        run.marks.extend(zip(streams, marks))
            except BaseException as error:
                unmarked = error
                if body_error is None:
                    raise
            finally:
                try:
                    _left(joined, marks, unmarked)
                except BaseException:
                    if body_error is None:
                        raise
        finally:
            with LOCK:
                for model, run in runs:
                    run.blocks -= 1
                    run.marks = [(key, mark) for key, mark in run.marks if not _happened(mark)]
                    run.unmarked |= joined.unmarked or joined.never_ends
                # Patchers that went during a run do their work on the model when a block of a
                # run is left and no run of the model is unfinished. It is claimed here,
                # before another run of the model can start, and done outside the lock: a
                # block of a run is not left with the lock held.
                gone = _claim_work() if runs else []
            _do(gone)
            settle()


def _left(left, marks, unmarked=None):
    """Takes a block out of the job `left`, and ends the job with the last one.

    The work the job queued on its devices still uses its models and memory. From the
    moment the last block leaves, nothing joins the job, so one caller waits for all of
    that work, outside the lock, and the job keeps what it reserved until the wait is
    over.

    Blocks that leave on threads that share a stream get here in any order, so the
    mark of one does not stand for the mark of another: each is kept until it has
    happened. A block that could not mark its work, with the error `unmarked`, leaves
    work that no mark ends.

    A wait that fails has shown nothing, and neither have marks that leave work out.
    The job then waits for each of its devices whole, here and nowhere else. Where
    every device answers, the work has run, and the job ends as after a wait that
    passed. Where one does not, the job keeps everything, for good: what it reserved,
    its models and what it was to release, of which nothing is called. The device is
    quarantined in the step that says so: no thread finds the job gone for good and the
    device still open. The first error is raised in either case: the one that kept this
    block from marking, or else that of the wait."""
    with LOCK:
        left.queued = [event for event in left.queued if not _happened(event)] + marks
        left.unmarked = left.unmarked or unmarked is not None
        left.users -= 1
        if left.users > 0:
            return
        left.ending = True
        devices, streams = list(dict.fromkeys([*left.working, *left.ran_on])), dict(left.streams)
        queued, proven = left.queued, not left.unmarked
        used = list(left.devices)
    first_error = unmarked
    try:
        streams.update(shared_streams(devices))
        work_done(queued + marked(streams))
    except BaseException as error:
        proven = False
        if first_error is None:
            first_error = error
    if not proven:
        failed = unfinished([*devices, *(device for device, _ in streams), *used])
        if failed:
            with LOCK:
                for device, error in failed.items():
                    quarantine([device], error)
                left.never_ends = True
                # The devices that answered are free for the next job to use, beside what this
                # one keeps on them. Those that did not are closed to everyone.
                left.devices.clear()
                left.kept = [loaded.model for loaded in dinkster_inference.model_management.current_loaded_models
                             if loaded.model is not None and loaded.model.model in left.models]
            raise first_error if first_error is not None else next(iter(failed.values()))
    try:
        with LOCK:
            # Completion covers only outstanding storage, not every cast the job
            # ever made. Reaped tokens must not accumulate in release callbacks.
            for allocation in _PRIVATE_ALLOCATIONS:
                if allocation.job is left and allocation.device.type in ("cpu", "cuda"):
                    allocation.retire()
            _reap_private()
        for callback in left._release:
            try:
                callback()
            except BaseException as error:
                if first_error is None:
                    first_error = error
    finally:
        with LOCK:
            completed_models = list(left.models)
            _JOBS[:] = [active for active in _JOBS if active is not left]
            left.working.clear()
            left.models.clear()
            left.running.clear()
            left.ran_on.clear()
            left.devices.clear()
            left.shares.clear()
            left.weights.clear()
            left.idle.clear()
            left.streams.clear()
            left.queued.clear()
            left._release.clear()
    # The job's completion is proven and its ownership is gone. Outside LOCK, patchers of
    # its models that have gone, and that waited for work the job had queued, do their
    # work, and the reclaim a reset deferred because it left this job's live pins alone is
    # retried. Each is tried whatever the one before it did.
    for step in (settle,
                 lambda: dinkster_inference.model_management.reclaim_reset_pins(completed_models),
                 dinkster_inference.model_management.reclaim_reset_backing):
        try:
            step()
        except BaseException as error:
            if first_error is None:
                first_error = error
    # The error that kept this block from marking is on its way out of the block already.
    if first_error is not None and first_error is not unmarked:
        raise first_error


def _happened(event):
    """Whether the work `event` ends has run. An event that cannot say has not happened:
    the wait for it fails in its turn."""
    try:
        return event.query()
    except Exception:
        return False


def unfinished(devices):
    """Waits for all the work queued on each of `devices`, on whatever stream, and returns
    the error of every device it could not show that for, by device. Every device is
    waited for, also after one has failed. With nothing returned, all of it has run.

    The caller had work queued that a wait for marks could not show done, so nothing is
    taken for granted: a CUDA device is waited for also where CUDA does not look
    initialized, and one that cannot be waited for is returned. A CUDA device without an
    index stands for whichever one a thread worked on, so every CUDA device is waited
    for, and it is returned where one of them fails. What runs on the CPU has run when
    the call that ran it returns. Of any other device, and of one the caller cannot
    name (None), nothing can be shown here.

    It is the proof of last resort, and holds up every thread that uses the devices: it
    is called outside locks, and on an error only."""
    failed = {}
    for device in dict.fromkeys(devices):
        if device is not None and device.type == "cpu":
            continue
        if device is None or device.type != "cuda":
            failed[device] = RuntimeError(f"work queued on {device} cannot be waited for")
            continue
        each = [device]
        if device.index is None:
            each += [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
        for one in each:
            try:
                torch.cuda.synchronize(one)
            except BaseException as error:
                failed.setdefault(device, error)
    return failed


def quarantine(devices, error):
    """Closes `devices` for the life of the process: work queued on them was never shown
    to have run, and `error` is why. Every load of a model to one of them and every
    placement there is refused from now on with `DEVICE_UNPROVEN`. A job that cannot
    end does this itself; so does a caller with no job that could not prove its own
    work done, which keeps what that work uses.

    A device without an index closes every device of its kind, since it stands for
    whichever one a thread worked on. A device the caller cannot name (None), or no
    device at all, closes every device but the CPU: nothing can be shown healthy. The
    CPU is never closed, because nothing is queued on it."""
    with LOCK:
        for device in list(devices) or [None]:
            if device is None or device.type != "cpu":
                _QUARANTINED.setdefault(device, error)


def _may_be(device, other):
    """Whether `device` and `other` may be one device. A device without an index is whichever
    of its kind a thread works on, and one nobody can name (None) is any device at all."""
    return device is None or other is None or (device.type == other.type and (
        device.index is None or other.index is None or device.index == other.index))


def quarantined(device):
    """The error that left the work queued on `device` unproven, or None.

    A device with an index is closed by its own entry, by one of its kind without an
    index and by one nobody could name; a named device of its kind with another index
    leaves it open. A device without an index, which may be any of its kind, is closed
    by every entry of its kind, and a device the caller cannot name (None) by every
    entry."""
    with LOCK:
        if device is not None and device.type == "cpu":
            return None
        for closed, error in _QUARANTINED.items():
            if _may_be(closed, device):
                return error
        return None


def _ensure_proven(device, requested):
    """Refuses `requested` bytes on a device that is quarantined."""
    error = quarantined(device)
    if error is not None:
        raise AdmissionRefused(
            f"work queued on {device} was never shown to have run ({error!r}), and nothing is loaded or placed "
            "there; waiting for jobs does not help",
            DEVICE_UNPROVEN, device, requested, 0, False) from error


def thread_streams(devices):
    """The stream the calling thread queues work on, on each of `devices`, by device and
    stream."""
    streams = {}
    for device in devices:
        if device.type == "cuda" and torch.cuda.is_initialized():
            stream = torch.cuda.current_stream(device)
            streams[device, stream.cuda_stream] = stream
    return streams


def shared_streams(devices):
    """The streams the library keeps for each of `devices`, by device and stream: those
    for casting weights ahead of their use, for data copies and for captured graphs.
    Every job on a device queues on them, and a forward that fails can leave work there
    that its thread's stream never waited for."""
    management = dinkster_inference.model_management
    prefetch = sys.modules.get("dinkster_inference.model_prefetch")
    streams = {}
    for device in devices:
        if device.type != "cuda":
            continue
        kept = list(management.STREAMS.get(device, ())) + [management.DATA_STREAMS.get(device)]
        if prefetch is not None:
            kept.append(prefetch.GRAPH_CAPTURE_STREAMS.get(device))
        for stream in kept:
            if stream is not None:
                streams[device, stream.cuda_stream] = stream
    return streams


def marked(streams):
    """An event at the end of what is queued now on each of `streams`."""
    marks = []
    for stream in streams.values():
        marks.append(torch.cuda.Event())
        marks[-1].record(stream)
    return marks


def work_done(marks):
    """Returns when the work that `marks` end has run."""
    first_error = None
    for event in marks:
        try:
            event.synchronize()
        except BaseException as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def job():
    """One job's use of the devices, for the length of a `with` block. Entered inside a
    job, it joins that job. A context copied from a job that has ended since opens a job
    of its own."""
    return _joined(_CURRENT.get(), or_new=True)


def current():
    """The calling context's job, or None."""
    with LOCK:
        mine = _CURRENT.get()
        return mine if mine is not None and mine.active() else None


class PrivateAllocation:
    """A private cast's charge, until both its readers and its storage are gone.

    Dtype views need not keep their root Python tensor alive. The storage's weak
    handle observes every alias without keeping the allocation itself alive.
    """

    def __init__(self, device, size, job):
        self.device, self.size, self.job = device, size, job
        self.storage = None
        self.retired = False
        self.events = ()

    def retire(self, events=()):
        with LOCK:
            self.events = tuple(events)
            self.retired = True


def _reap_private():
    _PRIVATE_ALLOCATIONS[:] = [allocation for allocation in _PRIVATE_ALLOCATIONS
                              if not (allocation.retired and allocation.storage is not None
                                      and allocation.storage.expired()
                                      and all(_happened(event) for event in allocation.events))]


def allocate_private(size, device):
    """Admit one actual private cast buffer before allocating it, without waiting.

    A job's aggregate working estimate proves no unused allocation coverage.
    Resident aliases, pool reuse and evictions also prevent inferring coverage
    from physical usage. Admit the full live increment beside working instead.
    The charge is transient, not an increase to the global working estimate.
    """
    device, size = _resolved(torch.device(device)), int(size)
    with LOCK:
        _reap_private()
        me = current()
        _use(me, [device])
        _ensure_proven(device, size)
        management = dinkster_inference.model_management
        # A dead storage whose last reader has not completed can already look
        # free to a backend. Its logical bytes still belong to those readers.
        pending = sum(allocation.size for allocation in _PRIVATE_ALLOCATIONS
                      if me is not None and allocation.job is me and allocation.device == device
                      and (allocation.storage is None or allocation.storage.expired()))
        room = _room(device, me, _kept(device, [me] if me is not None else [])) - pending
        working = me.working.get(device, 0) if me is not None else 0
        room -= working
        if size > room:
            refusal = _refusal(WORKING_MEMORY, device, size, room, me,
                               "this private cast needs {} MiB before allocation")
            # Private readers, including this job's, can release capacity. No
            # stream count or busy scratch claim bounds their simultaneous bytes.
            # This job's working share cannot shrink while it retries, though.
            refusal.temporary = size <= management.get_total_memory(device) - working and (
                refusal.temporary or any(
                    allocation.device == device and (allocation.job is None or not allocation.job.never_ends)
                    for allocation in _PRIVATE_ALLOCATIONS))
            raise refusal
        allocation = PrivateAllocation(device, size, me)
        _PRIVATE_ALLOCATIONS.append(allocation)
        try:
            tensor = torch.empty((size,), dtype=torch.uint8, device=device)
            allocation.storage = StorageWeakRef(tensor.untyped_storage())
            if me is not None and device.type in ("cpu", "cuda"):
                # Even a job with no load/working share must mark this device's
                # work before job completion may retire the buffer.
                me.working.setdefault(device, 0)
        except BaseException:
            _PRIVATE_ALLOCATIONS.remove(allocation)
            raise
        return tensor, allocation


def _patchers(device):
    """The loaded patcher of each model on `device`, by the id of the model."""
    patchers = {}
    for loaded in dinkster_inference.model_management.current_loaded_models:
        patcher = loaded.model
        if patcher is not None and _on(loaded) == device:
            patchers[id(patcher.model)] = patcher
    return patchers


def _kept(device, jobs):
    """The most bytes of each model that one of `jobs` keeps on `device`, by the id of
    the model."""
    kept = {}
    for active in jobs:
        for module, amount in active.weights.get(device, {}).items():
            kept[id(module)] = max(kept.get(id(module), 0), amount)
    return kept


def _reserved(device, me, mine):
    """Bytes on `device` that jobs other than `me` reserved: their working memory, and
    weights they keep there that are not there. `mine` is what `me` keeps of each model
    there: weights it brings itself are not reserved against it."""
    _reap_private()
    others = [active for active in _JOBS if active is not me]
    working = sum(active.working.get(device, 0) for active in others)
    working += sum(allocation.size for allocation in _PRIVATE_ALLOCATIONS
                   if allocation.device == device and (allocation.job is not me or me is None))
    kept = _kept(device, others)
    if not kept:
        return working
    patchers = _patchers(device)
    return working + sum(
        max(0, amount - max(patchers[module].loaded_size() if module in patchers else 0, mine.get(module, 0)))
        for module, amount in kept.items())


def evicted_on_demand(patcher):
    """Whether an allocation that needs room takes the pages AIMDO placed for `patcher`'s
    model. It takes a writable model's when the library saves their values itself, and
    leaves them where only the model's page-out callback can: the callback is Python,
    which cannot run inside an allocation. Pages it leaves are room once they have been
    unloaded, and not before.

    The model's VBAR says which. Where the library cannot say, a writable model's pages
    are taken as left: nothing confirms that an allocation would get them, and room that
    is not there is worse than a load that unloads what an allocation would have taken.
    A model that is not writable has no page-out callback, and its pages always give way."""
    said = _said_of_allocations(patcher)
    return said if said is not None else not getattr(patcher.model, "comfy_writable", False)


def _said_of_allocations(patcher):
    """What the library says of whether an allocation takes the pages of `patcher`'s model,
    or None where it cannot say."""
    vbar = getattr(patcher.model, "dynamic_vbars", {}).get(patcher.load_device)
    asked = getattr(vbar, "evicted_by_allocations", None)
    return asked() if asked is not None else None


def _placed(patcher):
    """Bytes AIMDO placed on its device for `patcher`'s model."""
    return max(0, patcher.loaded_size() - patcher.model.model_loaded_weight_memory)


def _room(device, me, mine, unloadable=False):
    """Bytes on `device` that `me` can count on: free memory, and weights that are
    evicted when an allocation needs their place, less what other jobs reserved. A model
    another job holds stays as it is, and so does the part of a model in `mine`. With
    `unloadable`, also the other models a load by `me` would unload."""
    others = [active for active in _JOBS if active is not me]
    gives_way = 0
    for module, patcher in _patchers(device).items():
        if any(patcher.model in active.models for active in others):
            continue
        if patcher.is_dynamic() and evicted_on_demand(patcher):
            gives_way += max(0, _placed(patcher) - mine.get(module, 0))
        elif unloadable and module not in mine:
            gives_way += patcher.loaded_size()
    return dinkster_inference.model_management.get_free_memory_for_load(device) + gives_way - _reserved(device, me, mine)


def _claimed(device, me):
    """Whether a job other than `me` has a claim on `device`."""
    _reap_private()
    return (any(device in active.working for active in _JOBS if active is not me)
            or any(allocation.device == device and (allocation.job is not me or me is None)
                   for allocation in _PRIVATE_ALLOCATIONS))


def _ending(device, me):
    """Whether a job other than `me` that ends has a claim on `device`. What a job that
    never ends keeps there is not given back, and waiting for it does not help."""
    _reap_private()
    return (any(device in active.working for active in _JOBS if active is not me and not active.never_ends)
            or any(allocation.device == device and (allocation.job is not me or me is None)
                   and (allocation.job is None or not allocation.job.never_ends)
                   for allocation in _PRIVATE_ALLOCATIONS))


def _outlook(device, me):
    """What a caller refused for lack of memory on `device` can expect of waiting."""
    if _ending(device, me):
        return "it may fit when other jobs end"
    if _claimed(device, me):
        return "what is reserved there is kept by a job whose work was never shown to have run"
    return "no other job has a claim on the device"


def _kept_for_good(model):
    """Whether a job that never ends holds `model`."""
    return any(model in active.models or model in active.running for active in _JOBS if active.never_ends)


def _refusal(reason, device, requested, available, me, needs):
    """The refusal of `requested` bytes on `device` where `me` can count on `available`."""
    total = dinkster_inference.model_management.get_total_memory(device)
    contended = _ending(device, me)
    if requested > total:
        outlook = f"the device has {total / 2 ** 20:.0f} MiB in all"
    else:
        outlook = _outlook(device, me)
    return AdmissionRefused(
        f"{device} has {max(0, available) / 2 ** 20:.0f} MiB that other jobs have not reserved, and "
        + needs.format(f"{requested / 2 ** 20:.0f}") + f"; {outlook}",
        reason, device, requested, available, contended and requested <= total)


def reserved(device):
    """Bytes on `device` that jobs other than the calling context's reserved: their
    working memory, and weights they keep there that have not come."""
    me, device = _CURRENT.get(), _resolved(device)
    with LOCK:
        return _reserved(device, me, _kept(device, [me] if me is not None else []))


def claimed(device):
    """Whether a job other than the calling context's has a claim on `device`: it reserved
    working memory there, stated weights for it or loaded a model to it, however little
    of that is still to come. A load there is then checked for its working memory, and a
    refusal there is temporary. `reserved` can be nothing on such a device: a job that
    runs nothing there and has its weights on it reserves no byte, and its model stays."""
    with LOCK:
        return _claimed(_resolved(device), _CURRENT.get())


def unreserved(device, unloadable=False):
    """Bytes on `device` the calling context's job can count on: free memory, and
    weights that are evicted when an allocation needs their place, less what other jobs
    reserved. Models other jobs hold stay, and so does the part of a model the job keeps
    there. With `unloadable`, what a plan made before a load can count on: also the
    models the load would unload, those no other job holds. Never less than nothing,
    though jobs that allocated what they reserved are counted for both."""
    me, device = _CURRENT.get(), _resolved(device)
    with LOCK:
        return max(0, _room(device, me, _kept(device, [me] if me is not None else []), unloadable))


def spendable(device, free, gives_way=0):
    """What the calling context's job can spend on `device` when it decides how much to
    run at once: of `free` bytes, and of `gives_way` bytes, the library's count of what
    AIMDO placed there for weights. What other jobs reserved is not its to spend, nor are
    the weights of models they hold, nor pages an allocation leaves where they are. Where
    no other job has a claim on the device and an allocation takes every page, that is
    all of both.

    A library that says which pages an allocation takes has left the others out of its
    count, and they are not taken out of it again here. One that cannot say counts every
    page."""
    me, device = _CURRENT.get(), _resolved(device)
    with LOCK:
        others = [active for active in _JOBS if active is not me]
        stay = sum(_placed(patcher) for patcher in _patchers(device).values()
                   if patcher.is_dynamic() and _said_of_allocations(patcher) is not False and (
                       not evicted_on_demand(patcher) or any(patcher.model in active.models for active in others)))
        gives_way = max(0, gives_way - stay)
        if not _claimed(device, me):
            return free + gives_way
        return max(0, free + gives_way - _reserved(device, me, _kept(device, [me] if me is not None else [])))


def weights_to_load(loaded_model):
    """Bytes a load brings to the device of `loaded_model`: what is not there of the
    model, or of the part the calling context's job keeps there."""
    device = loaded_model.device
    required = loaded_model.model_memory_required(device)
    me = _CURRENT.get()
    if me is None:
        return required
    with LOCK:
        kept = me.weights.get(_on(loaded_model), {}).get(loaded_model.model.model)
    if kept is None:
        return required
    return min(required, max(0, kept - loaded_model.model_loaded_memory()))


def held(model):
    """Whether a job other than the calling context's holds `model`, the module a
    patcher wraps: has it loaded, has planned for it, or runs it."""
    me = _CURRENT.get()
    with LOCK:
        return any(model in active.models or active.still_runs(model) for active in _JOBS if active is not me)


def _run_elsewhere(model):
    """Whether a run of `model` by a job other than the calling context's is unfinished."""
    me = _CURRENT.get()
    return any(active.still_runs(model) for active in _JOBS if active is not me)


def _applies(patcher):
    """What a load of `patcher` leaves on its model until an unload, and after the patcher
    itself has gone: the weight patches, by the patcher's id for them and whether it has
    any; the objects of its object patches, by name; and whether it forces hooks. Nothing
    here refers to the patcher or to what it holds: an object patch that is on the model
    is the model's, so its `id` is no other object's while it is there."""
    return (patcher.patches_uuid, bool(patcher.patches or patcher.weight_wrapper_patches),
            {name: id(patch) for name, patch in patcher.object_patches.items()}, patcher.forced_hooks is not None)


def _does_on_load(patcher):
    """What a load and an unload of `patcher` do for it and for no patcher that joins the
    loaded model: its injections, the callbacks of a load, an unload, an injection and an
    ejection, and the hooks it forces. Wrappers and the callbacks of a run are not here: a
    sampling calls its own patcher's, whoever loaded the model."""
    kinds = dinkster_inference.patcher_extension.CallbacksMP
    return ([injection for injections in patcher.injections.values() for injection in injections],
            [[callback for callbacks in patcher.callbacks.get(kind, {}).values() for callback in callbacks]
             for kind in (kinds.ON_LOAD, kinds.ON_DETACH, kinds.ON_UNLOAD_RAM, kinds.ON_INJECT_MODEL, kinds.ON_EJECT_MODEL)],
            patcher.forced_hooks)


def _leaves_as_it_is(loaded, patcher):
    """Whether a load of `patcher` would leave the model of `loaded` as it is.

    The weights and object patches on the model are those the last load applied
    (`_APPLIED`), not those of the patcher the loaded model names: that is the parent once
    a clone that loaded the model is gone, with the clone's weights and object patches
    still there, and a patcher may have been given other patches since it loaded. The
    patcher must have the same weight patches, or none where none are there, and the same
    objects as object patches.

    What a load does besides (`_does_on_load`) is compared with the patcher that loaded,
    object for object, while it is there. Its injections are its own to take off: another
    patcher that says of itself that it has made them would take them off around its
    cleanup and when it goes, under the job that runs the model, so it does not join. A
    clone says so only once it has made them itself, whenever it was made. A patcher that
    has gone took its injections off and called its unload
    callbacks when it went. Nothing of the kind is there any more, a patcher that has any
    does not join what it left, and hooks it forced are nobody's to take off.

    Hook patches, attachments and additional models are compared by their keys with the
    patcher the loaded model names, as `clone_has_same_weights` compares them."""
    record = _APPLIED.get(patcher.model)
    if record is None:
        return False
    loader, (uuid, patched, objects, forced) = record[0](), record[2]
    its_uuid, its_patched, its_objects, _ = _applies(patcher)
    if (uuid != its_uuid and (patched or its_patched)) or objects != its_objects:
        return False
    injections, callbacks, hooks = _does_on_load(patcher)
    if loader is None:
        if forced or injections or any(callbacks) or hooks is not None:
            return False
    else:
        there, their_callbacks, their_hooks = _does_on_load(loader)
        if not loader.is_injected:
            there = []
        if (injections, callbacks, hooks) != (there, their_callbacks, their_hooks):
            return False
        if injections and patcher is not loader and patcher.is_injected:
            return False
    named = loaded.model
    return named is patcher or (
        named.current_hooks == patcher.current_hooks and named.hook_patches.keys() == patcher.hook_patches.keys()
        and named.attachments.keys() == patcher.attachments.keys()
        and named.additional_models.keys() == patcher.additional_models.keys())


def loaded_by(patcher):
    """Whether what the last load left on `patcher`'s model is `patcher`'s own: its
    injections are the model's, and the callbacks of its load ran. A clone says of itself
    that it has injected because the patcher it was made from had; this says whether it
    did. True also where no load was recorded for the model, as for one patched outside
    `load_models_gpu`: nothing then says whose the injections are."""
    record = _APPLIED.get(patcher.model)
    if record is None:
        return True
    loader = record[0]()
    return loader is patcher or (loader is None and record[1][0] == id(patcher))


def _run_by_a_job(model):
    return any(active.still_runs(model) for active in list(_JOBS))


def leaving(patcher, work):
    """Called by the finalizer of `patcher` with `work`, what it does on the patcher's
    model: it takes off injections, calls the callbacks of an unload and gives up pins,
    all on a model the patcher shares with its clones.

    The work has the model to itself. While a job runs the model or has it to itself, and
    while a load or an unload is under way, the work waits: a forward in the middle of
    which injections go or pins are given up computes something else, and a load or an
    unload takes the same injections off and puts them on. The patcher is kept, with
    everything that names it weakly still naming it, and the work is done once, when the
    model is no longer busy. While the work is done a run, a load, an unload or a change
    of the model is refused with `MODEL_IN_USE`, and may be asked for again. Patchers of
    one model that go together do their work one after another, also one that goes in the
    middle of the work of another.

    The patcher is put down before anything is asked, so whoever is busy with the model
    finds it when it is done. Nothing here waits for a lock, and the work is never done
    by a thread that has the lock of this module, nor where that lock is let go: it calls
    callbacks. Work that waits is done by whoever looks next (`_claim_work`)."""
    _LEFT.append(_Leaving(patcher, work))
    settle()


def _busy(model):
    """Whether a job runs `model` or has it to itself, a load or an unload is under way,
    which may be of any model, a thread is taking pinned memory from `model`
    (`taking_pins`), or staging reads a pin of it (`staging_reader`)."""
    return (_CHANGING > 0 or _run_by_a_job(model) or any(model in active.alone for active in list(_JOBS))
            or id(model) in _TAKING_PINS
            or any(pins.get("staging_readers", 0) for pins in list(getattr(model, "dynamic_pins", {}).values())))


def finalizing(model):
    """Whether `model`, the module a patcher wraps, has the work of a patcher that has gone
    done on it (`leaving`): the claim on that work is taken, by somebody who does it, is
    about to, or is about to leave it for later. The model is not unloaded meanwhile."""
    claim = _CLAIMS.get(model)
    return claim is not None and claim.locked()


def _ensure_not_finalizing(patcher):
    """Refuses to load, unload or change `patcher`'s model while it has the work of a
    patcher that has gone done on it. A job with a block of a run of the model entered
    asks nothing: the work waits for that block, which only the job leaves, under the
    lock. A run whose blocks are left is no such thing, though the job still has its
    record: what it queued may have run since, which nobody says, and the work may have
    started."""
    me = _CURRENT.get()
    run = me.running.get(patcher.model) if me is not None else None
    if finalizing(patcher.model) and (run is None or not run.blocks):
        raise _left_to_a_finalizer(patcher)


def _left_to_a_finalizer(patcher):
    return AdmissionRefused(
        f"{patcher.model.__class__.__name__} has the work of a patcher that has gone done on it: its "
        "injections, callbacks of an unload or pins; it may be run, loaded or changed when that is done",
        MODEL_IN_USE, patcher.load_device, patcher.model_size(), 0, True)


def _claim_work():
    """Takes the claims of the models that have patchers in `_LEFT` and that nothing is
    busy with, and returns them for `_do`, each with its model. Waits for nothing and
    calls nothing.

    A claim and whoever is about to be busy with a model each say so and then look for
    the other: the claim is taken before `_busy` is asked here, and a run, a job that
    takes the model to itself, a load and an unload are put down before they read the
    claim. So at least one of them sees the other, and the work and they never both go
    ahead. A claim that sees the model busy is given back, and the model is asked about
    once more. A claim somebody else has is theirs to see to.

    Work that is left waits for whoever looks next. Nobody looks where the lock is let go:
    the work calls callbacks, and an error of one would be taken for an error of whatever
    the lock was held for. A load, an unload and a block that is left look when they are
    over, a run that was refused looks when it has taken itself off again, and the end of
    a job looks once its completion is proven. A run whose blocks are left is over when
    what it queued has run, which nobody says: its work waits for the next of those.

    The work of the last dynamic patcher of a model gives up the pins of the model, which
    a thread that takes pinned memory walks as well (`taking_pins`), and that thread is no
    job. It is busy with the model like the others: it puts its claim down before it
    reads the claim here. It ends its claim without the lock and looks for no work, since
    it may be inside a load or a page-out, so its work waits for whoever looks next too.

    Staging reads a pin until the copy it queued out of it is proven over, with or without
    a job, and the work cannot give up a pin that is read. A reader is busy with the model
    as well and puts itself down before it reads the claim (`staging_reader`). The one
    that takes the last reader of a model off looks, once what belongs to the reader is
    given back and the cleanup it is part of is over (`settle_after_cleanup`)."""
    taken = []
    for entry in list(_LEFT):
        model, claim = entry.model, entry.claim
        if any(claim is mine for mine, _ in taken):
            continue
        while not _busy(model) and claim.acquire(blocking=False):
            if not _busy(model):
                taken.append((claim, model))
                break
            claim.release()
    return taken


def _do(taken):
    """Does the work of the patchers of the models whose claims `_claim_work` returned, also
    of those that go meanwhile, and gives the claims back. Returns whether there were any.
    A thread that has the lock gives them back at once: the work is for whoever looks
    next. Work that raises what is no `Exception`, as a cancellation does, ends
    this: the claims that are left are given back, with the work of their patchers still
    to do for whoever looks next, and the error goes on as it is."""
    if LOCK._is_owned():
        for claim, _ in taken:
            claim.release()
        return False
    given_back = 0
    try:
        for claim, model in taken:
            try:
                given_back += 1
                _do_for(model)
            finally:
                claim.release()
    finally:
        for claim, _ in taken[given_back:]:
            claim.release()
    return bool(taken)


def _do_for(model):
    """Does the work of the patchers of `model` that have gone, also of those that go
    meanwhile. Called with the claim of the model."""
    while True:
        entry = next((left for left in list(_LEFT) if left.model is model), None)
        if entry is None:
            break
        patcher = entry.patcher
        try:
            entry.work()
        except Exception:
            logging.exception("The work of the finalizer of a patcher failed")
        finally:
            record = _APPLIED.get(model)
            if record is not None and record[1][0] == id(patcher) and record[0]() in (None, patcher):
                # Its `id` is another patcher's from now on.
                record[1][0] = None
            _LEFT.remove(entry)
            entry.patcher = entry.work = patcher = None


def settle():
    """Does the work of the finalizers of the patchers that have gone and whose models
    nothing is busy with. A thread that has the lock does none: that work calls
    callbacks. Nor does a thread inside a `taking_pins` block, which may be inside a load
    or a page-out: a patcher that goes on it there leaves its work for whoever looks next."""
    if LOCK._is_owned() or getattr(_TAKING_HERE, "blocks", 0):
        return
    while _do(_claim_work()):
        pass


@contextlib.contextmanager
def _looking_after():
    """Looks for the work of patchers that have gone once the block is left, whatever it
    did: inside it the caller was busy with models, and has said under the lock that it
    no longer is. An error of the block is the one raised."""
    try:
        yield
    except BaseException:
        try:
            settle()
        except BaseException:
            logging.exception("The work of the finalizer of a patcher was ended beside another error")
        raise
    settle()


def join_held(models_to_load):
    """Splits a load into the models to load, the loaded models it joins and the patchers
    that join them, one for each.

    A model another job holds is in use. The caller joins it where a load of its patcher
    would leave the model as it is (`_leaves_as_it_is`): the patcher that loaded it, or a
    clone, as long as what is on the model is what the patcher applies. Any other patcher
    would patch the model under the job that runs it, and is refused before anything is
    loaded or changed. So is the patcher the loaded model names, and a plain clone of it,
    when the weights there are those of a patched clone that loaded the model and is gone.
    A model that has the work of a patcher that has gone done on it (`leaving`) is neither
    loaded nor joined until that is done.
    """
    load, joined, joining = [], [], []
    with LOCK:
        for loaded_model in models_to_load:
            _ensure_proven(_name(loaded_model.model), loaded_model.model.model_size())
        for loaded_model in models_to_load:
            patcher = loaded_model.model
            _ensure_not_alone(patcher)
            _ensure_not_finalizing(patcher)
            using = None
            if held(patcher.model):
                using = next((loaded for loaded in dinkster_inference.model_management.current_loaded_models
                              if loaded.model is not None and loaded.model.model is patcher.model), None)
            if using is None:
                if _run_elsewhere(patcher.model):
                    raise AdmissionRefused(
                        f"{patcher.model.__class__.__name__} is run by another job that has not loaded it yet, and is "
                        "that job's to load; it may load when that job has loaded it or its run ends",
                        MODEL_IN_USE, patcher.load_device, patcher.model_size(), 0, True)
                load.append(loaded_model)
            elif _leaves_as_it_is(using, patcher):
                joined.append(using)
                joining.append(patcher)
            else:
                for_good = _kept_for_good(patcher.model)
                raise AdmissionRefused(
                    f"{patcher.model.__class__.__name__} is in use by another job with other patches, and "
                    "loading it would patch it under that job; "
                    + ("that job's work was never shown to have run, and it keeps the model" if for_good
                       else "it may load when that job ends"),
                    MODEL_IN_USE, using.device, patcher.model_size(), 0, not for_good)
    return load, joined, joining


def ensure_unheld(patchers):
    """Refuses to unload or change the models of `patchers` where another job holds one
    of them, loaded or still to load. The caller asks before it touches any of them:
    whoever unloads a model for good goes on to change it or to copy it, and the job
    runs it as it is, or has planned for it as it is. Refuses the same way while one of
    them has the work of a patcher that has gone done on it (`leaving`)."""
    with LOCK:
        for patcher in patchers:
            _ensure_not_alone(patcher)
            _ensure_not_finalizing(patcher)
            if held(patcher.model):
                for_good = _kept_for_good(patcher.model)
                raise AdmissionRefused(
                    f"{patcher.model.__class__.__name__} is in use by another job and is not unloaded or changed "
                    "under it; "
                    + ("that job's work was never shown to have run, and it keeps the model" if for_good
                       else "it may be when that job ends"),
                    MODEL_IN_USE, patcher.load_device, patcher.loaded_size(), 0, not for_good)


def _ensure_not_alone(patcher):
    """Refuses to load, plan for, run, unload or change `patcher`'s model while a job other
    than the calling context's has it to itself, or another thread is taking pinned memory
    from it (`taking_pins`)."""
    _ensure_not_trimming(placed_device(patcher))
    me = _CURRENT.get()
    if any(patcher.model in active.alone for active in _JOBS if active is not me):
        raise AdmissionRefused(
            f"{patcher.model.__class__.__name__} is another job's alone while that job copies or changes it; "
            "it may be loaded or changed when that is done",
            MODEL_IN_USE, patcher.load_device, patcher.model_size(), 0, True)
    if _TAKING_PINS.get(id(patcher.model), (threading.get_ident(),))[0] != threading.get_ident():
        raise AdmissionRefused(
            f"another thread is taking pinned memory from {patcher.model.__class__.__name__}, which nobody was using; "
            "it may be loaded, run or changed when that is done",
            MODEL_IN_USE, patcher.load_device, patcher.model_size(), 0, True)


# The models a thread is taking pinned memory from, by `id`, with the thread, the device of
# the model and the device the thread has work on.
_TAKING_PINS = {}
# Per thread, the `taking_pins` blocks it is inside, with a claim or without.
_TAKING_HERE = threading.local()


def staging_reader(pins):
    """Puts down a reader of a pin of the model whose pins on a device are `pins`, the
    entry of its `dynamic_pins` there, and returns whether it may read. Called with the
    lock, before the reader is recorded on the pin. The count is kept in `pins`, so it
    goes with the model.

    Staging queues a copy out of a pin for a block that has not run yet, and the pin is
    read until that copy is proven over, which may be after the forward that queued it
    and where no job runs the model. The work of a patcher that has gone gives up the
    pins of the model and stops at one that is read, so it waits while a reader is live
    (`_busy`). The reader puts itself down before it reads the claim on that work
    (`_claim_work`); where the claim is taken it takes itself off again and does not
    read, and the caller casts without the pin.

    The readers are those staging puts down: one for a pin that
    `pinned_memory.registered_packed_source` keeps for a planned copy, and one for every
    other member of a staged unit, whose cast reads whichever pin of the model it is
    given. A cast that staging did not make, prefetched or on demand, asks
    `pinned_memory.get_pin` for its pin, records nothing and is no reader here: inside a
    job the run of the model keeps the work away from it, and outside one nothing does."""
    pins["staging_readers"] = pins.get("staging_readers", 0) + 1
    if any(left.claim.locked() and any(there is pins for there in list(getattr(left.model, "dynamic_pins", {}).values()))
           for left in list(_LEFT)):
        staging_reader_gone(pins)
        return False
    return True


def staging_reader_gone(pins):
    """Takes a reader that `staging_reader` admitted off again, and returns whether it was
    the last of these pins. Called with the lock, once the copy the reader read for is
    proven over; a reader whose wait failed stays, and the work of a patcher that has
    gone keeps waiting for it. So does a reader whose cast the device did not give back.
    Whoever takes the last one off calls `settle_after_cleanup` when what belongs to the
    reader is given back and it has no lock: nobody else says that the model is no
    longer busy."""
    pins["staging_readers"] -= 1
    return not pins["staging_readers"]


# Per thread, the `cleaning_up` blocks it is inside and whether a look for work is owed
# when it leaves the outermost.
_CLEANING_HERE = threading.local()


def settle_after_cleanup():
    """`settle`, for whoever took the last staging reader of a model off. Inside a
    `cleaning_up` block the look waits for the end of the outermost: the work calls
    callbacks and gives up pins, and the block is still giving back what other modules
    of the model hold."""
    if getattr(_CLEANING_HERE, "blocks", 0):
        _CLEANING_HERE.owed = True
    else:
        settle()


@contextlib.contextmanager
def cleaning_up():
    """A block that gives back what the casts of several modules hold, one after the
    other. A look for work that `settle_after_cleanup` was asked for inside is made once,
    when the outermost block of the thread is left, whatever the block did. An error of
    the block is the one raised."""
    _CLEANING_HERE.blocks = getattr(_CLEANING_HERE, "blocks", 0) + 1
    error = None
    try:
        yield
    except BaseException as raised:
        error = raised
        raise
    finally:
        _CLEANING_HERE.blocks -= 1
        if not _CLEANING_HERE.blocks and _CLEANING_HERE.__dict__.pop("owed", False):
            try:
                settle()
            except BaseException:
                if error is None:
                    raise
                logging.exception("The work of the finalizer of a patcher was ended beside another error")


def _pins_in_use(me, patcher):
    """Whether somebody other than the calling thread may be using the pinned memory of
    `patcher`'s model: a job other than `me` that holds the model, runs it or has it to
    itself, a run of `me` that the calling context is not part of, or a pool's thread that
    has work of `me` on the model's device, where the caller is not that thread."""
    model = patcher.model
    if any(model in active.models or active.still_runs(model) or model in active.alone for active in _JOBS if active is not me):
        return True
    if me is None:
        return False
    run = me.running.get(model)
    if run is not None and run.blocks and run not in _RUNS.get():
        return True
    device = placed_device(patcher)
    return ((model in me.models or run is not None) and me.at_work.get(device, 0) > 0
            and _AT_WORK.get() != device)


@contextlib.contextmanager
def taking_pins(patcher):
    """Claims the pinned host memory of `patcher`'s model for the calling thread, for the
    length of a `with` block in which the caller frees pins of it or unregisters them, and
    yields whether it got the claim. A caller that did not get it leaves the model alone
    and goes on to the next.

    Pinned memory is one budget for the process, so a thread that needs some takes it from
    any loaded model. The pins of a model are a stack that one thread at a time may change,
    and the thread that runs the model adds to it. So there is no claim on a model that a
    job other than the caller's holds, runs or has to itself, on one that another run of
    the caller's job runs, or on one another thread has the claim on. A model nobody uses
    is anyone's to take pins from, and a job takes them from its own.

    Nor is there a claim on a model while a patcher of it that has gone does its work on
    it (`leaving`): the last dynamic patcher of a model gives up these pins itself. While
    the claim stands that work waits.

    A job that runs a model on several devices has a pool's thread on each. While one of
    them has work on a device, the job's models there are that thread's: it takes pins
    from them itself, and the job's other threads leave them alone. A device without work
    is not handed any while another of the job's threads has the claim on a model of the
    job there (`hand_over`).

    While the claim stands, a job that would load the model, plan for it, run it, unload it
    or change it is refused with `MODEL_IN_USE`, temporary: it would start on the stack the
    caller is changing. Whether there is a claim is decided in one step with those, under
    the lock, and the lock is not held inside the block.

    Nothing waits here. Pins are also taken inside a load, and inside a page-out that the
    library runs while it holds a lock of its own, so a thread that waited for the lock a
    load holds could wait for good. Where the lock is not free at once the caller gets no
    claim, as where the model is in use, and falls back as it does wherever no pin can be
    had."""
    key, taken = id(patcher.model), False
    # The caller may be inside a load or a page-out: it does no finalizer's work inside the
    # block (`settle`).
    _TAKING_HERE.blocks = getattr(_TAKING_HERE, "blocks", 0) + 1
    try:
        if LOCK.acquire(blocking=False):
            try:
                taken = (not _trimming(placed_device(patcher)) and key not in _TAKING_PINS
                         and not _pins_in_use(_CURRENT.get(), patcher))
                if taken:
                    _TAKING_PINS[key] = (threading.get_ident(), placed_device(patcher), _AT_WORK.get())
                    # Read after the claim is put down (`_claim_work`).
                    if finalizing(patcher.model):
                        del _TAKING_PINS[key]
                        taken = False
            finally:
                LOCK.release()
        try:
            yield taken
        finally:
            if taken:
                # Without the lock: this ends a claim and admits nothing, and a thread that
                # holds the lock may be waiting for this one.
                del _TAKING_PINS[key]
    finally:
        _TAKING_HERE.blocks -= 1


@contextlib.contextmanager
def exclusive(patchers, places=()):
    """Gives the calling context's job the models of `patchers` to itself for the length of
    a `with` block, in which it unloads them and copies or changes them: until the block
    is left, a job that would load one, plan for one, unload one or change one is refused
    with `MODEL_IN_USE`. What the caller copies is the models as it unloaded them.

    `places` are what no patcher wraps, and the job has them to itself as well: a module a
    caller moves, runs and copies itself, or an object that stands for where a model that
    may not exist yet is put. A job that asks for one of them is refused.

    Raises `AdmissionRefused`, with nothing taken, where another job holds one of the
    models or has it or one of the places to itself, or where a run of the caller's own
    job that the calling context is not part of runs one of the models: the caller asks
    for all of them before it touches any. A call from inside the run changes the model
    the run is the only one to use. A caller with no job has one for the block. Nothing
    waits for the block, and loads and frees of other models go on beside it."""
    with executing(patchers), job() as me:
        with LOCK:
            ensure_unheld(patchers)
            for place in places:
                if any(place in active.alone for active in _JOBS if active is not me):
                    named = place.__class__.__name__ if isinstance(place, torch.nn.Module) else place
                    raise AdmissionRefused(
                        f"{named} is another job's alone while that job changes it; it may be changed when that is done",
                        MODEL_IN_USE, None, 0, 0, True)
                mine = me.running.get(place)
                if _run_elsewhere(place) or (mine is not None and mine.blocks and mine not in _RUNS.get()):
                    raise AdmissionRefused(
                        f"{place.__class__.__name__} is run by another job, or by another run of this job; "
                        "it may be changed when that run is over",
                        MODEL_IN_USE, None, 0, 0, True)
            taken = [mine for mine in [*(patcher.model for patcher in patchers), *places] if mine not in me.alone]
            me.alone.update(taken)
            try:
                # Asked again now that the models are put down as the job's (`_claim_work`).
                for patcher in patchers:
                    _ensure_not_finalizing(patcher)
            except AdmissionRefused:
                me.alone.difference_update(taken)
                raise
        try:
            yield
        finally:
            with LOCK:
                me.alone.difference_update(taken)


class _Run:
    """Host blocks and unfinished device work of one run of a model."""

    def __init__(self):
        self.blocks = 0
        self.marks = []
        self.unmarked = False

    def pending(self):
        return bool(self.blocks or self.unmarked or any(not _happened(mark) for _, mark in self.marks))

    def order(self):
        """Orders this job's next scope after prior device work without a host wait."""
        if self.unmarked:
            return False
        pending = [(key, mark) for key, mark in self.marks if not _happened(mark)]
        if not pending:
            return True
        streams = thread_streams(dict.fromkeys(device for (device, _), _ in pending))
        if not streams:
            return False
        for key, stream in streams.items():
            for origin, mark in pending:
                if origin != key:
                    stream.wait_event(mark)
        return True


# The runs the calling context is inside: its own, and those of the context it was copied from.
_RUNS = contextvars.ContextVar("dinkster_inference_model_runs", default=frozenset())


@contextlib.contextmanager
def executing(patchers, *, places=()):
    """Says that the calling context's job runs the models of `patchers` for the length of a
    `with` block: from before it prepares them, through their forwards, until it has
    cleaned up. A run keeps state on the model itself, so one model is not run twice at
    once: until its queued work is proven complete, a job that would run one of them, through the same
    patcher or any clone, is refused with `MODEL_IN_USE`, whether the model is loaded yet
    or not. So is a job that would unload or change one, or load one the running job has
    not loaded yet. A run is refused the same way while a patcher of the model that has
    gone does the work of its finalizer on it (`leaving`), and is not waited for either.

    Inside one job a run belongs to the context that started it and to every context
    copied from that one afterwards: the thread a pool hands the run's work to, a task the
    run starts. A block for the same model entered from one of those is part of the run,
    whose host work is over when the last of its blocks is left. A block entered from
    any other context of the job while a host block is open is refused the same way.
    Sequential runs of that job continue in stream order, with device event waits
    when they change streams, never host waits. Unmarkable work is refused until
    completion is proven. Other jobs remain excluded until the device work completes, and
    once the job ends, from every model it ran until its wait for that work is over,
    whatever was marked. The job is at work on the load devices of the models it ran,
    whether it reserved anything there or not: its blocks mark their streams there, and
    its end waits for them and asks those devices where the wait fails.

    `places` are shared objects no patcher wraps, such as bare control modules and their
    mutable wrappers. They share the same run lifetime and conflict with `exclusive`.
    Repeated objects, including a place also named by a patcher, are claimed once.

    Loaded weights are still shared. A job that only loads a model another job runs, as
    the same patcher or a clone that leaves the model as it is, joins the loaded model
    as before, and may run it once the other run is over.

    Raises `AdmissionRefused`, with none of the models taken, where one of them is run
    already or another job has it to itself: the caller asks before it changes anything
    for the run. A caller with no job has one for the block, so two callers with no job
    are told apart as two jobs are. Nothing waits for the block, and the lock is not held
    inside it."""
    runs = []
    with _joined(_CURRENT.get(), or_new=True, runs=runs) as me:
        with LOCK:
            inside = _RUNS.get()
            models = {patcher.model: patcher for patcher in patchers}
            for place in places:
                models.setdefault(place, None)
            for model, patcher in models.items():
                if patcher is not None:
                    _ensure_not_alone(patcher)
                elif any(model in active.alone for active in _JOBS if active is not me):
                    raise AdmissionRefused(
                        f"{model.__class__.__name__} is another job's alone while that job changes it; "
                        "it may run when that is done", MODEL_IN_USE, None, 0, 0, True)
                mine = me.running.get(model)
                if _run_elsewhere(model) or (mine is not None and (
                        (mine.blocks and mine not in inside) or (not mine.blocks and not mine.order()))):
                    raise AdmissionRefused(
                        f"{model.__class__.__name__} is run by another job, or by another run of this "
                        "job, and one model is not run twice at once; it may run when that run is over",
                        MODEL_IN_USE, patcher.load_device if patcher is not None else None,
                        patcher.model_size() if patcher is not None else 0, 0, not _kept_for_good(model))
            put = []
            for model in models:
                run = previous = me.running.get(model)
                if run is None or not run.blocks:
                    run = _Run()
                    if previous is not None:
                        run.marks, run.unmarked = previous.marks, previous.unmarked
                    me.running[model] = run
                run.blocks += 1
                put.append((model, run, previous))
            # Read after the runs are put down (`_claim_work`). A run that is under way has
            # nothing to ask: the work waits for it.
            at_work = next((model for model, run, previous in put if run is not previous and finalizing(model)), None)
            if at_work is None:
                runs.extend((model, run) for model, run, _ in put)
                me.ran_on.update(_resolved(patcher.load_device) for patcher in patchers)
            else:
                # The runs are taken off again, and the record of each is as it was.
                for model, run, previous in put:
                    run.blocks -= 1
                    if previous is None:
                        del me.running[model]
                    else:
                        me.running[model] = previous
        if at_work is not None:
            # Whoever had the claim may have given it back for the run that is off again.
            settle()
            patcher = models[at_work]
            raise AdmissionRefused(
                f"{at_work.__class__.__name__} has the work of a patcher that has gone done on it: its "
                "injections, callbacks of an unload or pins; it may be run, loaded or changed when that is done",
                MODEL_IN_USE, patcher.load_device if patcher is not None else None,
                patcher.model_size() if patcher is not None else 0, 0, True)
        entered = _RUNS.set(inside.union(run for _, run in runs))
        try:
            yield
        finally:
            _RUNS.reset(entered)


def running_its_patcher(operation):
    """Makes a method of an object that keeps the patcher of its model as `self.patcher`
    a run of that model (`executing`), for the outer operations that load a model and
    forward it themselves: an encoding, a generation, an inference. The run starts before
    the model is loaded and ends when the operation has cleaned up, so nothing of a
    patcher that goes meanwhile is done on the model in the middle of a forward, and a
    second caller that would run the model at once is refused before it changes anything.

    A caller that forwards a model itself, without such an operation, says so with
    `executing`, and keeps a patcher of the model for as long as the forward lasts: a
    forward that nothing has said is protected from nothing here."""
    @functools.wraps(operation)
    def run(self, *args, **kwargs):
        with executing([self.patcher]):
            return operation(self, *args, **kwargs)
    return run


@contextlib.contextmanager
def loading(loaded_model):
    """Wraps the load of one model by `load_models_gpu`, which has unloaded for it what it
    could. Where the device runs out of memory all the same, a job gets a refusal in place
    of the error: `DeviceExhausted`, raised from the error, with the device, the bytes of
    the model as `requested` and the bytes free once the model has been taken off the
    device again as `available`. It is temporary where another job has a claim on the
    device. Only PyTorch's out-of-memory error counts, which is also what AIMDO raises for
    a device that has no memory; no other error is read as one. A caller with no job gets
    the error as it was.

    A load that succeeds is recorded as what is on the model (`_applies`), with the
    patcher that made it, for the jobs that ask to join it."""
    patcher = loaded_model.model
    # Until the load has succeeded nothing says what is on the model, and nobody joins it.
    _APPLIED.pop(patcher.model, None)
    try:
        yield
        _APPLIED[patcher.model] = (weakref.ref(patcher), [id(patcher)], _applies(patcher))
    except torch.OutOfMemoryError as error:
        me = current()
        if me is None or isinstance(error, AdmissionRefused):
            raise
        patcher, device = loaded_model.model, _on(loaded_model)
        try:
            patcher.detach()
        finally:
            free = dinkster_inference.model_management.get_free_memory(device)
            raise DeviceExhausted(
                f"{device} ran out of memory while {patcher.model.__class__.__name__} was loaded there, after the load "
                f"had unloaded what it could; {free / 2 ** 20:.0f} MiB are free with the model taken off again; "
                + _outlook(device, me),
                EXHAUSTED, device, patcher.model_size(), free, _ending(device, me)) from error


def _recorded(device):
    """Whether the use of `device` is recorded for a job: wherever AIMDO places memory,
    whatever the rule about who may use it."""
    return dinkster_inference.memory_management.aimdo_enabled and device is not None and device.type != "cpu"


def _one_job_per_device(device):
    return ONE_JOB_PER_AIMDO_DEVICE and _recorded(device)


def _used_by_another(me, device):
    """Whether a job other than `me` uses `device`, under whatever name: a job that named a
    device without its index uses every device of that kind, as far as anyone can tell."""
    return any(_may_be(device, used) for active in _JOBS if active is not me for used in active.devices)


_SHARING = contextvars.ContextVar("dinkster_inference_shared_devices", default=None)
_SHARED = {}


def _sharing(me, device):
    """The attestation under which the job `me` uses `device` beside other jobs, or may
    take it in the calling context, or None."""
    if me is None:
        return None
    claim = me.shares.get(device)
    if claim is None:
        claim = _SHARING.get()
        if claim is None or _SHARED.get(device) is not claim:
            return None
    return claim


def _shut_out(me, device):
    """Whether a job other than `me` uses `device` and does not share it with `me`."""
    claim = _sharing(me, device)
    return any(_may_be(device, used) and (claim is None or active.shares.get(used) is not claim)
               for active in _JOBS if active is not me for used in active.devices)


@contextlib.contextmanager
def distinct_models_share(devices):
    """Attests that the jobs begun in this context run different models and may use indexed
    `devices` beside each other, where one job at a time uses a device otherwise.

    Only a caller that has qualified its jobs for it opens this scope. It lifts one
    refusal, that of a second job on a device, and only between jobs that took the device
    inside the scope. Everything else stands. Which job uses which device is recorded as
    before, so no pressure trim and no cleanup of the allocator's cache is admitted on a
    device two jobs use. A model is run by one job at a time. A job that took no part and
    a caller with no job are refused the device, and refuse it to the others. Work a
    second pool hands to a thread of the device is refused. A capture that is not
    thread-local is refused while another job uses any device (`cuda_graph_capture`).

    A job that took a device inside the scope uses it beside the others until it ends,
    also after the scope has closed; no job joins them then."""
    devices = set(devices)
    if not devices or any(device.type != "cuda" or device.index is None for device in devices):
        raise ValueError("shared devices must have explicit indices")
    claim = object()
    with LOCK:
        for device in devices:
            if device in _SHARED:
                raise AdmissionRefused(f"{device} is shared under another attestation", DEVICE_IN_USE, device, 0, 0, True)
        for device in devices:
            _SHARED[device] = claim
    token = _SHARING.set(claim)
    try:
        yield
    finally:
        with LOCK:
            for device in devices:
                del _SHARED[device]
        _SHARING.reset(token)


def used_elsewhere(device):
    """Whether a job other than the calling context's uses `device` and keeps it to itself,
    where one job at a time uses a device."""
    me = _CURRENT.get()
    with LOCK:
        return _trimming(device) or (_one_job_per_device(device) and _shut_out(me, device))


_TRIMMING = set()
_CAPTURING = {}
_REPLAYING = {}
# The job of each open capture that is not thread-local, None for a caller with no job.
_CAPTURING_ALONE = []
_MANAGED_CUDA = contextvars.ContextVar("dinkster_inference_managed_cuda", default=None)
_MANAGED_CUDA_DEVICES = {}


def managed_cuda_device(device):
    """Whether this context has an explicit, still-live submission containment claim."""
    claim = _MANAGED_CUDA.get()
    with LOCK:
        return claim is not None and _MANAGED_CUDA_DEVICES.get(device) is claim


@contextlib.contextmanager
def managed_cuda_context(devices):
    """Attest exclusive control of all CUDA submissions on indexed `devices`.

    Only an isolated executor that controls raw, plugin and jobless submissions may
    open this scope, after previous external work has completed. Every capture/replay
    uses the shared submission scopes, and workers inherit this context and finish
    before it closes. A MemoryJob or a device reservation alone proves none of this.
    Unsupported external consumers must not open it. This does not enable reclaim.
    No graph owner is destroyed when the scope closes.
    """
    devices = set(devices)
    if not devices or any(device.type != "cuda" or device.index is None for device in devices):
        raise ValueError("managed CUDA devices must have explicit indices")
    claim = object()
    with LOCK:
        for device in devices:
            if device in _MANAGED_CUDA_DEVICES or not idle_for_pool_trim(device):
                raise AdmissionRefused("CUDA submission context is busy", DEVICE_IN_USE, device, 0, 0, True)
        for device in devices:
            _MANAGED_CUDA_DEVICES[device] = claim
    token = _MANAGED_CUDA.set(claim)
    try:
        yield
    finally:
        with LOCK:
            for device in devices:
                if (_trimming(device) or _CAPTURING.get(device) or _REPLAYING.get(device)
                        or any(_may_be(device, handed) for handed in _HANDED)):
                    quarantine([device], RuntimeError("managed CUDA context closed with unfinished submissions"))
                del _MANAGED_CUDA_DEVICES[device]
        _MANAGED_CUDA.reset(token)


def _trimming(device):
    return any(_may_be(device, target) for target in _TRIMMING)


def _ensure_not_trimming(device):
    if _trimming(device):
        raise AdmissionRefused(
            f"{device} is reclaiming cached memory; it may be used when that finishes",
            DEVICE_IN_USE, device, 0, 0, True)
    if any(_may_be(device, target) and not managed_cuda_device(target) for target in _MANAGED_CUDA_DEVICES):
        raise AdmissionRefused(
            f"{device} has an exclusively managed CUDA submission context",
            DEVICE_IN_USE, device, 0, 0, True)


def idle_for_pool_trim(device):
    """Whether a pressure trim may reclaim this device's cached working memory.

    Called under LOCK before taking a target exclusion. Existing pool work,
    including this job's, must finish first. Foreign reservations and pin
    reclamation remain protected. Without containment jobless work is untracked.

    The work of a patcher that has gone gives up the pins of a model placed here and
    is no job's: while its claim is taken there is no trim. The caller is inside a
    load or an unload (`serialized`), which was under way before this looks, so a
    claim that is free here is not taken until the trim is over (`_claim_work`).
    """
    me = _CURRENT.get()
    with LOCK:
        return (ONE_JOB_PER_AIMDO_DEVICE
                and not _trimming(device)
                and not _EMPTYING
                and not _CAPTURING_ALONE
                and not any(_may_be(device, target) and not managed_cuda_device(target) for target in _MANAGED_CUDA_DEVICES)
                and not any(_may_be(device, closed) for closed in _QUARANTINED)
                and not _used_by_another(me, device)
                and not any(_may_be(device, handed) for handed in _HANDED)
                and not any(_may_be(device, captured) for captured in _CAPTURING)
                and not any(_may_be(device, replayed) for replayed in _REPLAYING)
                and not any(_may_be(device, there) for _, there, _ in _TAKING_PINS.values())
                and not any(left.claim.locked() and _may_be(device, left.device) for left in list(_LEFT)))


@contextlib.contextmanager
def cuda_graph_capture(device, thread_local=False):
    """Fence a CUDA capture against native pressure waits, apart from AIMDO graphs.

    Enter before capture_begin and leave after capture_end, including on errors.
    No lock is held while the capture runs. Raw caller captures must use this
    scope too: a current-stream query cannot see another thread's capture.

    A capture in CUDA's global mode, which `torch.cuda.graph` begins unless it is told
    another, forbids every other thread of the process calls that may be unsafe under
    it, a wait for a device among them, on whichever device that thread works. Owning
    the captured device does not cover that. So a capture is exclusive unless
    `thread_local` says it was begun in a mode that leaves other threads alone.

    An exclusive capture is declined with `CaptureDeclined` where the one thing in its
    way is another job that uses a different device, where AIMDO places memory. The
    caller then does without the capture what it was admitted for. Everything else is
    an `AdmissionRefused` of another kind and forbids that work too, whatever else is
    also in the way: the device unproven, a pressure trim under way on any device,
    another's managed submission context on the device, another job on the capturing
    device itself or on one that may be it, and an exclusive capture of another job
    that is open, under which the caller's own waits would be the unsafe ones.

    Until an exclusive capture ends no other job is given the use of a device, and no
    trim, managed submission context or cache cleanup is admitted anywhere. The other
    threads of the capturing job and callers with no job are not held off: their owner
    keeps them from the devices while it captures.
    """
    with _cuda_graph_submission(device, _CAPTURING, alone=not thread_local):
        yield


@contextlib.contextmanager
def cuda_graph_replay(device):
    """Exclude reclaim from before replay enqueue until enqueue returns or raises.

    After enqueue the native reclaim fence drains scheduled work. All replay sites,
    including immediate replay after capture, use this scope. It neither destroys
    graphs nor synchronizes after ordinary replay.
    """
    with _cuda_graph_submission(device, _REPLAYING):
        yield


@contextlib.contextmanager
def _cuda_graph_submission(device, active, alone=False):
    device = _resolved(device)
    me = _CURRENT.get()
    held = LOCK._is_owned()
    with LOCK:
        while _EMPTYING:
            if held:
                # The wait would give up a lock the caller holds for something else.
                raise AdmissionRefused(
                    f"the allocator's cache is being emptied; {device} may be used when that finishes",
                    DEVICE_IN_USE, device, 0, 0, True)
            _EMPTIED.wait()
        _ensure_proven(device, 0)
        _ensure_not_trimming(device)
        if alone:
            if any(owner is None or owner is not me for owner in _CAPTURING_ALONE):
                raise AdmissionRefused(
                    f"another job captures a graph, which forbids every other thread a wait for its device; {device} "
                    "may be used when the capture ends",
                    DEVICE_IN_USE, device, 0, 0, True)
            elsewhere = [used for other in _JOBS if other is not me for used in other.devices]
            if _TRIMMING or any(_may_be(device, used) for used in elsewhere):
                raise AdmissionRefused(
                    f"a graph capture on {device} forbids every other thread a wait for its device, and a trim "
                    f"is under way or another job uses {device}; it may be used when they are done",
                    DEVICE_IN_USE, device, 0, 0, True)
            if elsewhere:
                # The one thing in the way, and nothing is wrong on this device: only
                # the capture is left out.
                raise CaptureDeclined(
                    f"a graph capture on {device} forbids every other thread a wait for its device, and "
                    "another job uses another device; it may be captured when that job ends",
                    CAPTURE_DECLINED, device, 0, 0, True)
            _CAPTURING_ALONE.append(me)
        active[device] = active.get(device, 0) + 1
    try:
        yield
    finally:
        with LOCK:
            active[device] -= 1
            if not active[device]:
                del active[device]
            if alone:
                del _CAPTURING_ALONE[next(index for index, job in enumerate(_CAPTURING_ALONE) if job is me)]


@contextlib.contextmanager
def pool_trim(device):
    """Exclude target admission, handoff and pin changes while a trim waits unlocked.

    Enter and leave under the serialized phase lock. The exclusion survives
    the yielded wait, and is removed on failure or cancellation as on success.
    """
    admitted = idle_for_pool_trim(device)
    if admitted:
        _TRIMMING.add(device)
    try:
        yield admitted
    finally:
        if admitted:
            _TRIMMING.remove(device)


# The job of each cleanup of the allocator's cache that is under way, None for a caller with
# no job (`emptying_caches`).
_EMPTYING = []
_EMPTIED = threading.Condition(LOCK)


@contextlib.contextmanager
def emptying_caches(devices):
    """Admits a cleanup that waits for every one of `devices` and gives back what the
    allocator keeps for reuse there. `torch.cuda.empty_cache` on the cudaMallocAsync
    backend is one: it waits for and trims every device the process uses, whichever one
    the caller is on, so `devices` are all of them.

    Yields whether the cleanup may run. It may not while a graph is captured or replayed
    on one of the devices, on any thread, since a device is not waited for under a
    capture; nor during a pressure trim, beside a managed submission context that is not
    the caller's, or on a device whose queued work was never shown to have run. Where
    AIMDO places memory it may not on a device another job uses, whose working memory
    is what the allocator keeps there. The caller then goes on without the cleanup.

    No lock is held while it runs, so until it is over nothing begins that it was admitted
    for the absence of. A capture or replay waits for it, unless its caller holds `LOCK`,
    which is refused as the others are. No pressure trim is admitted and no managed
    submission context opens. Where AIMDO places memory, a job other than the caller's
    is refused the use of a device, with reason `DEVICE_IN_USE`, temporary; the caller's
    own job goes on."""
    me = _CURRENT.get()
    aimdo = dinkster_inference.memory_management.aimdo_enabled
    with LOCK:
        admitted = not any(
            _trimming(device)
            or any(_may_be(device, target) and not managed_cuda_device(target) for target in _MANAGED_CUDA_DEVICES)
            or any(_may_be(device, closed) for closed in _QUARANTINED)
            or any(_may_be(device, busy) for busy in (*_CAPTURING, *_REPLAYING))
            or (aimdo and _used_by_another(me, device))
            for device in devices)
        if admitted:
            _EMPTYING.append(me)
    try:
        yield admitted
    finally:
        if admitted:
            with LOCK:
                del _EMPTYING[next(index for index, job in enumerate(_EMPTYING) if job is me)]
                _EMPTIED.notify_all()


def _use(me, devices):
    """Takes `devices` for the job `me`, or for none where `me` is None, once no other job uses
    any of them."""
    devices = list(devices)
    for device in devices:
        _ensure_not_trimming(device)
        if not _recorded(device):
            continue
        if any(job is None or job is not me for job in _EMPTYING):
            raise AdmissionRefused(
                f"the allocator's cache of every device is being emptied for another job; {device} may be used "
                "when that finishes",
                DEVICE_IN_USE, device, 0, 0, True)
        if any(job is None or job is not me for job in _CAPTURING_ALONE):
            raise AdmissionRefused(
                f"another job captures a graph, which forbids every other thread a wait for its device; {device} "
                "may be used when the capture ends",
                DEVICE_IN_USE, device, 0, 0, True)
    devices = [device for device in devices if _recorded(device)]
    for device in devices:
        if not ONE_JOB_PER_AIMDO_DEVICE:
            continue
        _ensure_proven(device, 0)
        if _shut_out(me, device):
            raise AdmissionRefused(
                f"{device} is in use by another job, and two jobs do not use one device at the same time "
                "while AIMDO places its memory; it may be used when that job ends",
                DEVICE_IN_USE, device, 0, 0, True)
    if me is not None:
        # The use is recorded whatever the rule: who may use a device beside whom is one
        # question, who is on it another, and trims and cleanups ask the second.
        for device in devices:
            claim = _sharing(me, device)
            if claim is not None:
                me.shares[device] = claim
        me.devices.update(devices)


def use_devices(devices):
    """Says that the calling context's job uses `devices` from now until it ends: it loads
    to them, unloads from them, or hands work to a thread for them. Where one job at a time
    uses a device (`ONE_JOB_PER_AIMDO_DEVICE`, with AIMDO on), raises `AdmissionRefused`
    with reason `DEVICE_IN_USE`, temporary, and none of the devices taken, when another job
    uses one of them. A job keeps a device until it has ended and the work it queued there
    has run, however it ends. A caller with no job is refused the same way and takes
    nothing. Other devices are used beside it, and what is reserved is counted as before.

    A device named without its index, as `torch.device("cuda")`, is whichever one a thread
    works on: it is in use where a job uses any device of its kind, and a job that uses it
    uses them all. The callers in this library name a device with its index.

    The use is recorded wherever AIMDO places memory, whatever the rule about who may use a
    device beside whom. Jobs that took a device under one `distinct_models_share`
    attestation use it beside each other. While another job empties the allocator's cache
    (`emptying_caches`) or captures a graph that is not thread-local (`cuda_graph_capture`),
    the use of any device is refused the same way, temporarily."""
    with LOCK:
        _use(current(), devices)


# Per device, the pool whose thread has unfinished work there and how many pieces of it.
_HANDED = {}
# The device a pool's thread works on, in the context of the work it was handed.
_AT_WORK = contextvars.ContextVar("dinkster_inference_device_at_work", default=None)


def work_on(device):
    """Says that the calling context is work a pool handed to its thread for `device`."""
    _AT_WORK.set(device)


def hand_over(device, pool):
    """Admits a piece of work that `pool` hands to its thread for `device`, and returns what
    the thread calls when the work is done, however it ends. Where one job at a time uses a
    device, the calling job takes the device as with `use_devices`, and the work is refused
    with `DEVICE_IN_USE` while the thread of another pool has unfinished work there: each
    pool has a thread of its own for a device, and two of them would be on it at once, also
    within one job. Work a pool hands to its one thread for the device runs in turn.

    A device is the same one under every name it may have (`_may_be`): work handed over for
    a device named without its index is on every device of that kind.

    Under every rule, the calling job counts the work as unfinished on `device` until the
    thread is done with it (`taking_pins`), and the work is refused with `MODEL_IN_USE`,
    temporary, while a thread for another device is taking pinned memory from a model the
    job holds or runs on `device`: the work would add to the pins that thread is changing.
    That thread took them while the device had no work, and is done with them shortly."""
    me, busy = current(), None
    with LOCK:
        if me is not None:
            for model in (*me.models, *me.running):
                _, there, taker = _TAKING_PINS.get(id(model), (None, None, None))
                if there == device and taker != device:
                    raise AdmissionRefused(
                        f"another thread of this job is taking pinned memory from {model.__class__.__name__} on {device}, "
                        "and no work is handed to the device under it; it may be when that is done",
                        MODEL_IN_USE, device, 0, 0, True)
        if _one_job_per_device(device):
            named = me is not None and device in me.devices
            _use(me, [device])
            if any(other is not pool for handed, (other, _) in _HANDED.items() if _may_be(handed, device)):
                if me is not None and not named:
                    me.devices.discard(device)  # refused, the job uses no more than it did
                    me.shares.pop(device, None)
                raise AdmissionRefused(
                    f"{device} has unfinished work on the thread of another pool, and two threads do not use one "
                    "device at the same time while AIMDO places its memory; it may be used when that work is done",
                    DEVICE_IN_USE, device, 0, 0, True)
            busy = _HANDED.setdefault(device, [pool, 0])
            busy[1] += 1
        if me is not None:
            me.at_work[device] = me.at_work.get(device, 0) + 1

    def done():
        with LOCK:
            if busy is not None:
                busy[1] -= 1
                if busy[1] == 0 and _HANDED.get(device) is busy:
                    del _HANDED[device]
            if me is not None:
                me.at_work[device] -= 1
    return done


def ensure_room(device, minimum):
    """Refuses a load whose `minimum` bytes of working memory do not fit on `device`
    beside what other jobs reserved. A device no other job has a claim on refuses
    nothing: the load is sized as without this module. Nor is a job refused working
    memory it was admitted for there before: it may have allocated it since, and the
    load is sized from what is left."""
    me, device = _CURRENT.get(), _resolved(device)
    with LOCK:
        if not _claimed(device, me):
            return
        if me is not None and minimum - dinkster_inference.model_management.extra_reserved_memory() <= me.working.get(device, 0):
            return
        room = _room(device, me, _kept(device, [me] if me is not None else []))
        if room < minimum:
            raise _refusal(WORKING_MEMORY, device, minimum, room, me, "this load needs {} MiB of working memory")


def idle_devices(loaded_models):
    """The devices on which the calling context's job runs none of `loaded_models`: of
    each that is there it said so, with `MemoryJob.place`. A load needs no working memory
    on them. One model there that the job said nothing of, and the device is not one."""
    with LOCK:
        me = current()
        if me is None:
            return set()
        there = {}
        for loaded in loaded_models:
            if loaded.model is not None:
                there.setdefault(_on(loaded), []).append(loaded.model.model)
        idle = {device for device, models in there.items()
                if all(model in me.idle.get(device, ()) for model in models)}
        # The caller knows a device by the name its models have for it.
        return {loaded.device for loaded in loaded_models if loaded.model is not None and _on(loaded) in idle}


def reserve_loaded(devices, working, loaded_models, minimum=0):
    """Reserves for the calling context's job what a load took: `working` bytes on each
    of `devices` where it runs one of the models, and the models.

    Beside another job's claim the load was checked for `minimum` bytes only, and the
    rest of `working` is the job's where it is there now that the models are loaded:
    the job reserves what the device has for it, no less than the minimum and no more
    than it asked for. A share that was never there is not one the job was admitted
    for, and is not taken out of what the other jobs can spend."""
    with LOCK:
        me = current()
        if me is None:
            return
        models = [loaded.model.model for loaded in loaded_models if loaded.model is not None]
        idle = idle_devices(loaded_models)
        for named in devices:
            # A name without an index is the device its models were loaded to, so two names of
            # one device take one share there.
            for device in dict.fromkeys(_on(loaded) for loaded in loaded_models
                                        if loaded.model is not None and loaded.device == named) or [named]:
                share = working if named.type != "cpu" and named not in idle else 0
                admitted = me.working.get(device, 0)
                if share > max(admitted, minimum) and _claimed(device, me):
                    share = min(share, max(admitted, minimum, _room(device, me, _kept(device, [me]))))
                _reserve(me, device, share, models)
