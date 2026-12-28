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

Code that opens no job reserves nothing and is protected from nothing but that, and still
leaves alone what jobs reserved. With no job open, loads and frees are sized as without
this module. `exclusive` and `executing` open a job for the length of their block where
the caller has none.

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

This module decides what may be loaded, unloaded and run. Only sampling says what it runs:
two jobs that run one text encoder, VAE or control model at once are not kept apart. It
does not choose which weights comfy-aimdo evicts for an allocation that goes beyond what
a job reserved.
"""

import contextlib
import contextvars
import functools
import logging
import sys
import threading
import weakref

import torch

import dinkster_inference
import dinkster_inference.patcher_extension

class _Lock:
    """The lock of this module, which one thread takes as often as it likes, as it does a
    `threading.RLock`. The work of the finalizers of patchers calls callbacks and is never
    done by a thread that has the lock (`settle`): a thread that lets go of it for good
    looks for that work afterwards, so whoever said under the lock that a model is no
    longer busy has looked once that is said."""

    def __init__(self):
        self._lock, self._thread = threading.RLock(), threading.local()

    def mine(self):
        """Whether the calling thread has the lock, or is about to have it or to have let
        go of it."""
        return getattr(self._thread, "taken", 0) > 0

    def acquire(self, blocking=True, timeout=-1):
        self._thread.taken = getattr(self._thread, "taken", 0) + 1
        try:
            if self._lock.acquire(blocking, timeout):
                return True
        except BaseException:
            # Not taken, and the thread does not have it: the error goes on as it is, and
            # the next thread that lets go of the lock looks for work.
            self._thread.taken -= 1
            raise
        self._let_go()
        return False

    def release(self):
        self._lock.release()
        self._let_go()

    def _let_go(self):
        self._thread.taken -= 1
        if not self._thread.taken and _LEFT:
            settle()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *error):
        self.release()


LOCK = _Lock()
# How many calls of the functions marked `serialized` are under way. They load and unload
# models, any model: while one is under way no finalizer starts its work on a model.
_CHANGING = 0
_CURRENT = contextvars.ContextVar("dinkster_inference_memory_job", default=None)
_JOBS = []

# Why a request was refused.
WORKING_MEMORY = "working_memory"  # a load's minimum working memory does not fit
PLACEMENT = "placement"  # a share stated with `MemoryJob.place` does not fit
MODEL_IN_USE = "model_in_use"  # another job holds the model, or a finalizer is at work on it: it is not patched, unloaded or changed under them
EXHAUSTED = "exhausted"  # the device ran out of memory while a model was loaded, after the load unloaded what it could
DEVICE_UNPROVEN = "device_unproven"  # work queued on the device was never shown to have run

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
    """A patcher that has gone and the work of its finalizer, with the claim of its model."""

    def __init__(self, patcher, work):
        self.patcher, self.work, self.model = patcher, work, patcher.model
        self.claim = _CLAIMS.setdefault(self.model, threading.Lock())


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


def _on(loaded):
    """The device a loaded model is on, with the index its name was resolved to when it was
    placed or loaded. Nothing is resolved here: this is asked on any thread."""
    device = loaded.device
    if loaded.model is not None and device.type == "cuda" and device.index is None:
        return _NAMED.get(loaded.model.model, device)
    return device


class AdmissionRefused(RuntimeError):
    """A load or a placement was refused, and nothing of it was loaded or reserved.

    `reason` is `WORKING_MEMORY`, `PLACEMENT`, `MODEL_IN_USE`, `EXHAUSTED` or `DEVICE_UNPROVEN`. `requested` and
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


class DeviceExhausted(AdmissionRefused, torch.OutOfMemoryError):
    """The refusal of a load that the device ran out of memory for, with reason `EXHAUSTED`.
    It is the out-of-memory error it was raised from as well, so callers that recover from
    that error still do."""


def serialized(function):
    """Runs `function` for one thread at a time, together with every other function so
    marked: they read a device's free memory and act on it."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        global _CHANGING
        with LOCK:
            _CHANGING += 1
            try:
                return function(*args, **kwargs)
            finally:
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
def _joined(joined, or_new=False):
    """Makes `joined` the calling context's job. With `or_new`, a new job where there is
    none or it has ended."""
    with LOCK:
        if or_new and (joined is None or not joined.active()):
            joined = MemoryJob()
            _JOBS.append(joined)
        elif not joined.active():
            raise RuntimeError("this memory job has ended")
        joined.users += 1
    token = _CURRENT.set(joined)
    try:
        yield joined
    finally:
        marks, unmarked = [], None
        try:
            _CURRENT.reset(token)
            with LOCK:
                devices = list(joined.working)
            # What this block queued, on the streams its thread works on.
            marks = marked(thread_streams(devices))
        except BaseException as error:
            unmarked = error
            raise
        finally:
            _left(joined, marks, unmarked)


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
        devices, streams, queued, proven = list(left.working), dict(left.streams), left.queued, not left.unmarked
    first_error = unmarked
    try:
        streams.update(shared_streams(devices))
        work_done(queued + marked(streams))
    except BaseException as error:
        proven = False
        if first_error is None:
            first_error = error
    if not proven:
        failed = unfinished([*devices, *(device for device, _ in streams)])
        if failed:
            with LOCK:
                for device, error in failed.items():
                    quarantine([device], error)
                left.never_ends = True
                left.kept = [loaded.model for loaded in dinkster_inference.model_management.current_loaded_models
                             if loaded.model is not None and loaded.model.model in left.models]
            raise first_error if first_error is not None else next(iter(failed.values()))
    try:
        for callback in left._release:
            try:
                callback()
            except BaseException as error:
                if first_error is None:
                    first_error = error
    finally:
        with LOCK:
            _JOBS[:] = [active for active in _JOBS if active is not left]
            left.working.clear()
            left.models.clear()
            left.running.clear()
            left.weights.clear()
            left.idle.clear()
            left.streams.clear()
            left.queued.clear()
            left._release.clear()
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
            if closed is None or device is None or (closed.type == device.type and (
                    closed.index is None or device.index is None or closed.index == device.index)):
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
    others = [active for active in _JOBS if active is not me]
    working = sum(active.working.get(device, 0) for active in others)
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
    return dinkster_inference.model_management.get_free_memory(device) + gives_way - _reserved(device, me, mine)


def _claimed(device, me):
    """Whether a job other than `me` has a claim on `device`."""
    return any(device in active.working for active in _JOBS if active is not me)


def _ending(device, me):
    """Whether a job other than `me` that ends has a claim on `device`. What a job that
    never ends keeps there is not given back, and waiting for it does not help."""
    return any(device in active.working for active in _JOBS if active is not me and not active.never_ends)


def _outlook(device, me):
    """What a caller refused for lack of memory on `device` can expect of waiting."""
    if _ending(device, me):
        return "it may fit when other jobs end"
    if _claimed(device, me):
        return "what is reserved there is kept by a job whose work was never shown to have run"
    return "no other job has a claim on the device"


def _kept_for_good(model):
    """Whether a job that never ends holds `model`."""
    return any(model in active.models for active in _JOBS if active.never_ends)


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
        return any(model in active.models or model in active.running for active in _JOBS if active is not me)


def _run_elsewhere(model):
    """Whether a job other than the calling context's runs `model`."""
    me = _CURRENT.get()
    return any(model in active.running for active in _JOBS if active is not me)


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
    object for object, while it is there. Its injections are its own to take off: a clone
    made of it since it loaded says of itself that it has made them, takes them off around
    its cleanup and when it goes, and would do so under the job that runs the model, so it
    does not join. A patcher that has gone took its injections off and called its unload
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
    return any(model in active.running for active in list(_JOBS))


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
    by a thread that has the lock of this module: it calls callbacks."""
    _LEFT.append(_Leaving(patcher, work))
    settle()


def _busy(model):
    """Whether a job runs `model` or has it to itself, or a load or an unload is under
    way, which may be of any model."""
    return _CHANGING > 0 or _run_by_a_job(model) or any(model in active.alone for active in list(_JOBS))


def finalizing(model):
    """Whether `model`, the module a patcher wraps, has the work of a patcher that has gone
    done on it (`leaving`): the claim on that work is taken, by somebody who does it, is
    about to, or is about to leave it for later. The model is not unloaded meanwhile."""
    claim = _CLAIMS.get(model)
    return claim is not None and claim.locked()


def _ensure_not_finalizing(patcher):
    """Refuses to load, unload or change `patcher`'s model while it has the work of a
    patcher that has gone done on it. A job that runs the model asks nothing: the work
    waits for its run."""
    me = _CURRENT.get()
    if finalizing(patcher.model) and (me is None or patcher.model not in me.running):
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
    once more. Whoever is no longer busy says so under the lock and looks here when it
    lets go of the lock, so the work is left only to somebody who is busy after the claim
    was given back. A claim somebody else has is theirs to see to: they look here again
    when they have given it back."""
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
    A thread that has the lock gives them back at once and looks again when it lets go
    of the lock. Work that raises what is no `Exception`, as a cancellation does, ends
    this: the claims that are left are given back, with the work of their patchers still
    to do for whoever looks next, and the error goes on as it is."""
    if LOCK.mine():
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
    nothing is busy with. A thread that has the lock leaves it for when it lets go."""
    if LOCK.mine():
        return
    while _do(_claim_work()):
        pass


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
    """Refuses to load, plan for, unload or change `patcher`'s model while a job other than
    the calling context's has it to itself."""
    me = _CURRENT.get()
    if any(patcher.model in active.alone for active in _JOBS if active is not me):
        raise AdmissionRefused(
            f"{patcher.model.__class__.__name__} is another job's alone while that job copies or changes it; "
            "it may be loaded or changed when that is done",
            MODEL_IN_USE, patcher.load_device, patcher.model_size(), 0, True)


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
    with job() as me:
        with LOCK:
            ensure_unheld(patchers)
            inside = _RUNS.get()
            for patcher in patchers:
                mine = me.running.get(patcher.model)
                if mine is not None and mine not in inside:
                    raise AdmissionRefused(
                        f"{patcher.model.__class__.__name__} is run by another run of this job and is not unloaded "
                        "or changed under it; it may be when that run is over",
                        MODEL_IN_USE, patcher.load_device, patcher.loaded_size(), 0, True)
            for place in places:
                if any(place in active.alone for active in _JOBS if active is not me):
                    named = place.__class__.__name__ if isinstance(place, torch.nn.Module) else place
                    raise AdmissionRefused(
                        f"{named} is another job's alone while that job changes it; it may be changed when that is done",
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
    """One run of a model by a job: the blocks that are inside it."""
    blocks = 0


# The runs the calling context is inside: its own, and those of the context it was copied from.
_RUNS = contextvars.ContextVar("dinkster_inference_model_runs", default=frozenset())


def _over(me, runs):
    for model, run in runs:
        run.blocks -= 1
        if run.blocks == 0 and me.running.get(model) is run:
            del me.running[model]


@contextlib.contextmanager
def executing(patchers):
    """Says that the calling context's job runs the models of `patchers` for the length of a
    `with` block: from before it prepares them, through their forwards, until it has
    cleaned up. A run keeps state on the model itself, so one model is not run twice at
    once: until the block is left, a job that would run one of them, through the same
    patcher or any clone, is refused with `MODEL_IN_USE`, whether the model is loaded yet
    or not. So is a job that would unload or change one, or load one the running job has
    not loaded yet. A run is refused the same way while a patcher of the model that has
    gone does the work of its finalizer on it (`leaving`), and is not waited for either.

    Inside one job a run belongs to the context that started it and to every context
    copied from that one afterwards: the thread a pool hands the run's work to, a task the
    run starts. A block for the same model entered from one of those is part of the run,
    which is over when the last of its blocks is left. A block entered from any other
    context of the job is another run of the model, and is refused the same way.

    Loaded weights are still shared. A job that only loads a model another job runs, as
    the same patcher or a clone that leaves the model as it is, joins the loaded model
    as before, and may run it once the other run is over.

    Raises `AdmissionRefused`, with none of the models taken, where one of them is run
    already or another job has it to itself: the caller asks before it changes anything
    for the run. A caller with no job has one for the block, so two callers with no job
    are told apart as two jobs are. Nothing waits for the block, and the lock is not held
    inside it."""
    with job() as me:
        with LOCK:
            inside = _RUNS.get()
            for patcher in patchers:
                _ensure_not_alone(patcher)
                mine = me.running.get(patcher.model)
                if _run_elsewhere(patcher.model) or (mine is not None and mine not in inside):
                    raise AdmissionRefused(
                        f"{patcher.model.__class__.__name__} is run by another job, or by another run of this "
                        "job, and one model is not run twice at once; it may run when that run is over",
                        MODEL_IN_USE, patcher.load_device, patcher.model_size(), 0, True)
            runs = [(patcher.model, me.running.setdefault(patcher.model, _Run())) for patcher in patchers]
            started = [patcher for patcher, (_, run) in zip(patchers, runs) if run.blocks == 0]
            for _, run in runs:
                run.blocks += 1
            # Read after the runs are put down (`_claim_work`). A run that is under way has
            # nothing to ask: the work waits for it.
            at_work = next((patcher for patcher in started if finalizing(patcher.model)), None)
            if at_work is not None:
                _over(me, runs)
                raise _left_to_a_finalizer(at_work)
        entered = _RUNS.set(inside.union(run for _, run in runs))
        try:
            yield
        finally:
            _RUNS.reset(entered)
            with LOCK:
                _over(me, runs)
                # Patchers that went during the run do their work on the model now. It is
                # claimed before another run of the model can start, and done outside the lock.
                left = _claim_work()
            _do(left)
            settle()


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
