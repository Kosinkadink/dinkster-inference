"""Two jobs with models of their own on one CUDA device, at the same time.

Run alone on a device nothing else is using, with the dinkster-aimdo this branch pins:

    python tests-unit/memory_reservations_concurrent_cuda.py [--device N] [--rounds N] [--streaming [--one-job [--scratch-held]]]
                                                             [--trace [--lag private|all [--lag-by products|sleep] [--lag-ms N]] [--markers FILE]]
                                                             [--watchdog SECONDS] [--library TREE]
    python tests-unit/memory_reservations_concurrent_cuda.py --torch-only [--one-thread] [--allocator native] [--device N] [--rounds N]
                                                             [--own-memory] [--drop] [--wait] [--read-back [--no-written]] [--first-product | --first-handle]
                                                             [--products shared|own|default]
                                                             [--lag-by products|sleep] [--lag-ms N] [--markers FILE] [--watchdog SECONDS]

This qualifies jobs that share a device by the memory they reserved, for models that are
not the same. In its own process it turns off the rule that one job at a time uses a
device whose memory AIMDO places (`memory_reservations.ONE_JOB_PER_AIMDO_DEVICE`); nothing
else turns it off, and no setting does. It needs about 3 GiB of the device and ends in
well under a minute; a watchdog ends the process after ten minutes, or the seconds of
--watchdog, with every thread's stack. As it goes it says on standard error how far it
has come, so a process that is ended from outside has said where it was.

Three models whose weights AIMDO places, each with weights of its own. Two jobs have one
each, on a thread each, and the third is loaded and nobody's. Before every forward the
weights leave the device, as when an allocation needs their place. That also takes away
the model's leave to have them there, which only a load gives back, so what the forward
then does is one of two things, and a run of this script checks one of them:

  as run     The job loads its model again before the forward, as it does at the start
             of every run. The forward brings each weight back to the model's own place
             on the device (its VBAR). This is the default.
  --streaming
             The job does not load again, as in a run whose weights an allocation took
             part-way. Every layer of both jobs is then copied to the scratch of an
             offload stream of the device, used and dropped, and both jobs share those
             streams. A job that finds a stream's scratch held by the other takes memory
             of its own for the layer (`model_management.claim_scratch`).

What is checked:

  overlap    Both jobs run their models in the same seconds. Every forward brings the
             weights again through pinned host memory, of which there is less than the
             models need; and every third forward the job takes all the pinned memory it
             can get, as a thread short of it does (`free_pins`, `free_registrations`, so
             `free_model_pins` picks from whom). Every output must equal the model's
             output alone, exactly, and no thread but a job's own may have taken pinned
             memory from that job's model.
  held       With both jobs holding their models and running nothing, one job takes all it
             can get: the other job's model keeps every pin as it was, the model nobody
             holds gives its pins up. A caller with no job gets nothing from either job.
  claim      While one job is inside taking pins from the model nobody holds, the other
             job's load of that model is refused, `model_in_use`, temporary, at once; the
             same load is admitted when the taking is done, and the model gives what it
             gives alone.
  failure    One job fails in the middle of a forward and ends. Its model is then nobody's
             and gives its pins up; the other job goes on with exact outputs; a new job
             runs the failed job's model with exact outputs. That job is cancelled between
             forwards, and the next one runs the model again.
  same model One model is still not run by two jobs at once: refused, temporary.

Prints what it measured as JSON, then DISTINCT_MODELS_ONE_DEVICE_AS_RUN_PASS or
DISTINCT_MODELS_ONE_DEVICE_STREAMING_PASS, or the same with INCONCLUSIVE and the reasons
where nothing was wrong and something was not shown: no overlap was measured, or a
forward pinned nothing; weights stayed on the device when they had left; as run, a job's
forwards brought no weight back to its model's own place, or streamed one; streaming, a
job streamed nothing, a weight was given its place, no layer found a stream's scratch
held, or no scratch grew while both ran. Which of the two a weight did is counted for
each job where it happens: at the model's VBAR, which gives a weight its place or none,
and at the stream's scratch. A wrong output, a pin taken from a held model, or a refusal
that did not come is an error. A pass of one way says nothing about the other.

What the overlap measured is put in the report before anything about it is asserted: each
job's rounds that differ from the model alone, with how many values and by how much, an
error either job ended by, and every count. Where a check fails, the report as far as it
got is printed with the error, then DISTINCT_MODELS_ONE_DEVICE_AS_RUN_FAILED or
DISTINCT_MODELS_ONE_DEVICE_STREAMING_FAILED, and the process ends with the error. The
report also says what the process ran (`identity`).

  --trace    Writes down what each layer of both jobs did until the overlap is over, and
             waits for the device nowhere to do it (`Trace`). After the overlap it says,
             for a round that differs, the first layer that does, where that layer's
             weight was copied to, who else wrote there before the layer had read it, and
             which weight the layer computed with. For the whole overlap it counts the
             memory one layer's weight was copied to and another's after it, and how often
             the second copy began before the first weight's layer was done: every such
             pair, and of the rounds that were in flight beside the other job's, by whose
             copy came before whose, where each went and in which stream. Every copy,
             round and claim is given in a line as well (`evidence`). Off unless asked
             for, and then none of it runs. memory_reservations_concurrent_cuda.sh looks
             for a wrong output of the streaming way with it.
  --lag      With --trace: holds the device back behind the threads. Ahead of a layer's
             compute, work that takes about ten milliseconds is put in the stream that
             computes (`Lag`): for every layer (`all`), or for the layers that took memory
             of their own (`private`). The thread waits for none of it, so it leaves the
             layer and gives its weight's memory back while the device has yet to read
             the weight, and a copy that is not made to wait for that read then begins
             before it. Nothing is made to wait that would not wait without it, and no
             memory is kept longer. The trace says how long each layer was held back.
  --lag-by   With --lag: what the work is. `products` are products of two matrices by
             the device's linear algebra library, about --lag-ms of them (ten where not
             said); this is what is done unless asked otherwise. `sleep` is one kernel
             that only spins, for about --lag-ms, and reads and writes no memory
             (`torch.cuda._sleep`), so the layers are held back with none of that
             library's work but their own.
  --markers  With --trace: writes every record and mark of the trace to FILE as it is
             made, a line each, so a process that never gets to read its trace has left
             what its threads handed the device and in which order. Eight seconds
             before the watchdog ends a process that has not ended, FILE.stall gets, for
             every mark, whether the device has got that far (`Trace.stalled`): asked
             without waiting, and the watchdog ends the process whether or not the
             asking comes back.
  --one-job  With --streaming: one job runs its model alone, the same rounds, and
             nothing else is checked. With --lag it says whether a device held back
             behind one job's threads gets through what a second job is not there for.
  --scratch-held
             With --one-job: before the job runs, the scratch of every offload stream of
             the device is taken (`model_management.claim_scratch`) and nothing is
             written there, so every layer of the one job finds its stream's scratch held
             and takes memory of its own, layer after layer on the streams in turn, as it
             does beside another job or a staged group. Each such block is dropped when
             its layer gives it back, and the allocator may hand the next layer the same
             memory while the device has yet to read it. The trace counts the memory
             written again and whether the later copy began before the earlier layer was
             done (`memory_written_again`), and how many copies began while the layer
             ahead of them was still to compute (`copies_ahead`).
  --library  The library is the one of the tree at TREE, not of the tree this script is
             in: one script for trees that differ in what is being looked at.
  --torch-only
             Nothing of this library and no AIMDO is brought into the process, and none
             of the checks above are run. Two threads hand the device what the two jobs
             of the streaming way hand it for each layer, with PyTorch alone
             (`TorchOnly`), every layer held back as with --lag all, and with the same
             marks, markers and watchdog. Every forward must equal its model alone,
             which is a forward with every weight resident on the device and untouched
             (`TorchOnly.resident`), run once the threads are done. It
             prints what it measured, then TWO_THREADS_ONE_DEVICE_TORCH_ONLY_PASS, or
             the same with FAILED and the error. It says whether a device that stops
             under two jobs held back also stops with no job and no library there; it
             says nothing of what the library does. Where a forward differs it says how:
             the layers that differ from the same layer of the model alone, and for the
             first of them the largest difference and whose weight each value was
             computed with; and it gives the device's time for every layer's copy, read
             and compute, with how many were out of the order the waits ask for
             (`examined`). With --one-thread one thread runs its model and no other
             does. With --allocator native PyTorch's own allocator gives the device's
             memory, where every other way of this script uses cudaMallocAsync.
             With --own-memory every layer takes memory of its own, as where the scratch
             of every stream is held. With --drop that memory is dropped when the layer
             gives it back, as the library drops it, where otherwise it is kept until the
             device has got to the layer's marks. With --wait the offload stream is made
             to wait for the stream that computes once the memory is allocated and before
             it is written. With --read-back the first row of a weight on its way to
             memory of its own is read four times and compared with the weight
             afterwards: the pinned host memory the copy is from; the memory within the
             offload stream, directly behind the copy; and within the stream that
             computes, just before and just after its layer computes. No reading waits
             for anything, makes a stream wait, or allocates in an offload stream.
             With --no-written the reading behind the copy is left out, and so are
             the rows it would go to: the offload streams are handed the copies and
             nothing else.
             With --first-product each thread makes one product of the delay and
             waits for the device before it comes to the barrier the threads start
             their rounds from, so that no thread makes its first product of the
             process beside the other's layers.
             With --first-handle each thread there asks for its cuBLAS handle
             (torch.cuda.current_blas_handle) in place of the product, and waits for
             the device: the handle is taken or created ahead, and the thread's first
             product, with its workspace, stays in the rounds.
             With --products the two threads hand the device the delay and nothing
             else (`delays_alone`): no weight, no copy from the host, no offload
             stream. Both threads are in one stream made for it (shared), each in a
             stream made for it (own), or both in the default stream (default). It
             prints the device's own ids of the streams the threads were in and what
             the products gave, then TWO_THREADS_ONE_DEVICE_PRODUCTS_PASS, or the same
             with FAILED and the error. It says whether a device that stops behind a
             layer's delay under two threads also stops where the delay is all there is.

Where containment stays on, whatever this prints:
  - The rule itself, in every process but this one, until this has passed both ways on
    the devices it is to be relied on and the rule is taken out by a change of its own.
  - One model in two jobs, or in two runs of one job (`executing`): this checks that the
    refusal still comes, not that such runs are safe.
  - Any dinkster-aimdo but the pinned one. Without its lock for each device, a VBAR call on
    one thread beside an allocation on the device on another is not safe, and this refuses
    to start.
  - Two devices in one job, and work a pool hands to its threads: not run here.
  - Writable weights and their write-back registrations: the memory owner's probe
    (`tests-unit/comfy_test/offloader_writeback_threads_cuda.py`) is the check of what
    happens when an eviction reaches a weight in use. Every model here is read-only, and
    what is checked is that the eviction does not reach one.
  - Memory a layer takes for itself where it finds a stream's scratch held. It is admitted
    beside the job's working memory before it is allocated, and refused where there is no
    room (`memory_reservations.allocate_private`). The streaming way says how often a
    layer took it, not what it cost, and a refusal there ends the run with that error.
  - Weights staged ahead of a forward (`model_prefetch`), which take a stream's scratch
    before the forward that reads it: not run here.
  - `reset_cast_buffers` beside a run, and models run by a caller that says so to nobody:
    not run here.
"""

import contextlib
import faulthandler
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
import traceback

ON_DEVICE = __name__ == "__main__"
STREAMING = "--streaming" in sys.argv
TRACE = "--trace" in sys.argv
LAG = sys.argv[sys.argv.index("--lag") + 1] if "--lag" in sys.argv else None
LAG_BY = sys.argv[sys.argv.index("--lag-by") + 1] if "--lag-by" in sys.argv else "products"
LAG_MS = float(sys.argv[sys.argv.index("--lag-ms") + 1]) if "--lag-ms" in sys.argv else 10.0
TORCH_ONLY = "--torch-only" in sys.argv
ONE_THREAD = "--one-thread" in sys.argv
ALLOCATOR = sys.argv[sys.argv.index("--allocator") + 1] if "--allocator" in sys.argv else "cudaMallocAsync"
MARKERS = sys.argv[sys.argv.index("--markers") + 1] if "--markers" in sys.argv else None
ONE_JOB = "--one-job" in sys.argv
SCRATCH_HELD = "--scratch-held" in sys.argv
OWN_MEMORY, DROP, WAIT, READ_BACK, NO_WRITTEN, FIRST_PRODUCT, FIRST_HANDLE = (
    "--" + name in sys.argv for name in ("own-memory", "drop", "wait", "read-back", "no-written", "first-product", "first-handle"))
LIBRARY = sys.argv[sys.argv.index("--library") + 1] if "--library" in sys.argv else None
PRODUCTS = sys.argv[sys.argv.index("--products") + 1] if "--products" in sys.argv else None
WATCHDOG = int(sys.argv[sys.argv.index("--watchdog") + 1]) if "--watchdog" in sys.argv else 600
INDEX = int(sys.argv[sys.argv.index("--device") + 1]) if "--device" in sys.argv else 0
ROOT = Path(LIBRARY).resolve() if LIBRARY else Path(__file__).resolve().parents[1]
BEGAN = time.perf_counter()
if ON_DEVICE:
    faulthandler.dump_traceback_later(WATCHDOG, exit=True)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", f"backend:{ALLOCATOR}")
    sys.path.insert(0, str(ROOT))

import torch

if ON_DEVICE and not TORCH_ONLY:
    import dinkster_aimdo.control

    assert dinkster_aimdo.control.init("cuda") and dinkster_aimdo.control.init_device(INDEX)
    dinkster_aimdo.control.set_log_warning()

if not TORCH_ONLY:
    from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, ops

MIB = 2 ** 20
WIDTH, LAYERS = 4096, 8  # a model of eight layers of 32 MiB
LIMIT = 120  # seconds any step may take
SUBSETS = ("weights", "weights-loaded", "weights-fast", "patches", "patches-loaded", "patches-fast")


class Thread:
    """A thread with a job of its own, which does what it is handed, one call at a time."""

    def __init__(self):
        self.calls, self.results, self.ended_by = queue.Queue(), queue.Queue(), None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with memory_reservations.job():
                for call in iter(self.calls.get, None):
                    if isinstance(call, BaseException):
                        raise call
                    try:
                        self.results.put((call(), None))
                    except BaseException as error:
                        self.results.put((None, error))
        except BaseException as error:
            self.ended_by = error

    def start(self, function, *arguments, **named):
        self.calls.put(lambda: function(*arguments, **named))

    def result(self):
        result, error = self.results.get(timeout=LIMIT)
        if error is not None:
            raise error
        return result

    def do(self, function, *arguments, **named):
        self.start(function, *arguments, **named)
        return self.result()

    def end(self, error=None):
        """Leaves the job, by `error` when given."""
        self.calls.put(error)
        self.thread.join(LIMIT)
        assert not self.thread.is_alive(), "a job did not end"
        return time.perf_counter()


class Watch:
    """Every call that takes pinned memory from one of the models: which model, which thread,
    when, and how many bytes it got."""

    def __init__(self, patchers):
        self.calls, self.inside = [], {}
        for patcher in patchers:
            for name in ("partially_unload_ram", "unregister_inactive_pins"):
                setattr(patcher, name, self._recorded(patcher, getattr(patcher, name)))

    def _recorded(self, patcher, take):
        def taken(*arguments, **named):
            # What a check does while a thread is inside taking from this model, once.
            meanwhile = self.inside.pop(id(patcher), None)
            if meanwhile is not None:
                meanwhile()
            freed = take(*arguments, **named)
            self.calls.append((patcher, threading.get_ident(), time.perf_counter(), freed))
            return freed

        return taken

    def by_others(self, patcher, thread, since, until):
        """The calls that took from `patcher` on a thread other than `thread`'s, between two times."""
        return [call for call in self.calls if call[0] is patcher and call[1] != thread.thread.ident and since <= call[2] <= until]


def come_to(where):
    """Says on standard error how far the device script has come."""
    if ON_DEVICE:
        sys.stderr.write(f"{time.perf_counter() - BEGAN:.3f} s: {where}\n")
        sys.stderr.flush()


def place(tensor):
    """Where a tensor's bytes are: the kind of device, the address, and how many."""
    return (tensor.device.type, tensor.data_ptr(), tensor.numel() * tensor.element_size())


def meet(one, other):
    """Whether two places have a byte in common."""
    return one[0] == other[0] and one[1] < other[1] + other[2] and other[1] < one[1] + one[2]


def named(thing):
    return None if thing is None else id(thing)


class Clock:
    """The device's own time for a point in the work of one of its streams. `mark` asks the
    device to note when the stream gets that far, and does not wait for it. `at` reads a
    mark in milliseconds since the clock was made, once the device has been waited for
    (`settle`), and `when` is about when that was by the time of this process."""

    def __init__(self, device):
        self.device = device
        torch.cuda.synchronize(device)
        self.base = self.mark(None)
        torch.cuda.synchronize(device)
        self.began = time.perf_counter()
        self.compute = self.key(torch.cuda.current_stream(device))

    def key(self, stream):
        return None if stream is None else stream.cuda_stream

    def mark(self, stream):
        """A mark in `stream`, or in the stream the calling thread computes in."""
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device) if stream is None else stream)
        return event

    def settle(self):
        torch.cuda.synchronize(self.device)

    def at(self, mark):
        return self.base.elapsed_time(mark)

    def done(self, mark):
        """Whether the device has got to a mark, asked without waiting for it."""
        return mark.query()

    def when(self, milliseconds):
        return self.began + milliseconds / 1000


class Lag:
    """Work for the stream that computes, to hold the device back behind the threads.
    `work` waits for nothing, takes no memory when it is done and frees none. By
    `products` it is a product of two matrices into a third, all three made once and
    kept: how long one takes is measured when this is made, with the device waited for,
    and `repeats` of them take about `milliseconds`. By `sleep` it is one kernel that
    spins for `cycles` and touches no memory: how many cycles take `milliseconds` is
    measured the same way, and what one such kernel then took must be within a fifth of
    what was asked. `unit` is the milliseconds of one."""

    def __init__(self, clock, way, by="products", milliseconds=10.0, size=4096, most=16):
        assert way in ("private", "all"), "--lag is private or all"
        assert by in ("products", "sleep"), "--lag-by is products or sleep"
        self.clock, self.way, self.by, self.milliseconds, self.repeats, self.cycles = clock, way, by, milliseconds, 1, None
        if by == "products":
            self.one, self.other, self.into = (torch.ones(size, size, device=clock.device) for _ in range(3))
            self.unit = self.measured()
            self.repeats = max(1, min(most, round(milliseconds / self.unit))) if self.unit > 0 else most
        else:
            self.cycles = 1000000
            for _ in range(3):
                took = self.measured()
                assert took > 0, "a sleep took no time by the device's clock"
                self.cycles = max(1, round(self.cycles * milliseconds / took))
            self.unit = self.measured()
            assert 0.8 * milliseconds <= self.unit <= 1.2 * milliseconds, f"a sleep that was to take {milliseconds} ms took {self.unit:.3f} ms"

    def measured(self):
        """The milliseconds one `work(1)` takes, of four, with the device waited for."""
        self.work(2)
        self.clock.settle()
        begun = self.clock.mark(None)
        self.work(4)
        done = self.clock.mark(None)
        self.clock.settle()
        return (self.clock.at(done) - self.clock.at(begun)) / 4

    def work(self, repeats, into=None):
        """The delay, `repeats` times, in the stream the calling thread is in. A product
        goes to `into`, or to the one output of this."""
        for _ in range(repeats):
            if self.cycles is None:
                torch.mm(self.one, self.other, out=self.into if into is None else into)
            else:
                torch.cuda._sleep(self.cycles)


def again_and_ahead(copies):
    """What the copies of a run say of memory given again and of copies that ran ahead.
    `copies` are in the order they were asked for, each with `own` (whether it went to
    memory of the layer's own), `stream`, `at`, `key` (whose, the round, the layer) and
    the device's time for `begun`, `copied`, `reads` (the layer was to read from there)
    and `computed`; a copy with a time missing is left out.

    `given_again`: of the copies to memory of a layer's own, those to memory an earlier
    copy went to, each beside the last such copy: how many were in another stream than
    it, how many began before its layer had computed, or before that layer was to read,
    and the least time from that layer's compute to the copy's beginning. A copy that
    began before the earlier layer had computed is one the device was free to write
    under that layer's read.
    `ahead`: of the layers that have a layer before them in their round, how many copies
    began, and how many were done, before that layer had computed: the overlap of a copy
    with the compute ahead of it.
    `rounds_ms`: for each round, from its first copy's beginning to its last layer's
    compute."""
    copies = [each for each in copies if None not in (each["begun"], each["copied"], each["reads"], each["computed"])]
    pairs = [(next((before for before in reversed(copies[:index]) if meet(before["at"], each["at"])), None), each)
             for index, each in enumerate(copies) if each["own"]]
    pairs = [(before, each) for before, each in pairs if before is not None]
    between = [each["begun"] - before["computed"] for before, each in pairs]
    first = {}
    for each in copies:
        first.setdefault(each["key"], each)
    after = [(first[(who, number, layer - 1)], each) for (who, number, layer), each in first.items() if (who, number, layer - 1) in first]
    rounds = {}
    for (who, number, _), each in first.items():
        began, ended = rounds.get((who, number), (each["begun"], each["computed"]))
        rounds[(who, number)] = (min(began, each["begun"]), max(ended, each["computed"]))
    return {
        "given_again": {
            "copies_to_memory_of_a_layers_own": sum(each["own"] for each in copies), "to_memory_an_earlier_copy_went_to": len(pairs),
            "in_another_stream_than_that_copy": sum(before["stream"] != each["stream"] for before, each in pairs),
            "begun_before_that_layer_had_computed": sum(each["begun"] < before["computed"] for before, each in pairs),
            "begun_before_that_layer_was_to_read": sum(each["begun"] < before["reads"] for before, each in pairs),
            "least_ms_from_that_layers_compute_to_the_copy": round(min(between), 4) if between else None,
            "the_first_begun_before": [{"by": list(each["key"]), "at": hex(each["at"][1]), "stream": each["stream"], "copy_begun_ms": round(each["begun"], 4),
                                        "after": list(before["key"]), "its_stream": before["stream"], "its_layer_computed_ms": round(before["computed"], 4)}
                                       for before, each in pairs if each["begun"] < before["computed"]][:4]},
        "ahead": {"layers_with_a_layer_before_them": len(after),
                  "copies_begun_before_that_layer_had_computed": sum(each["begun"] < before["computed"] for before, each in after),
                  "copies_done_before_that_layer_had_computed": sum(each["copied"] < before["computed"] for before, each in after)},
        "rounds_ms": {f"{who} {number}": round(ended - began, 4) for (who, number), (began, ended) in sorted(rounds.items())}}


class Trace:
    """What each layer of every forward did, written down as it happens and read when the
    overlap is over (`told`). Writing waits for the device nowhere: a record is the
    thread, the time, the forward and the layer the thread is in, addresses, and marks of
    the device's own time. A record that cannot be written is counted, and after a few
    nothing more is written; the run goes on as it would. With a `lag`, the device is held
    back ahead of a layer's compute while this writes. With `markers`, a file open for
    writing, every mark and record also goes there as it is made, in a line that is
    written out at once (`wrote`)."""

    def __init__(self, clock, lag=None, markers=None):
        self.clock, self.lag, self.markers, self.on, self.errors = clock, lag, markers, True, []
        self.records, self.forwards, self.local, self.order = [], [], threading.local(), itertools.count()
        # Every mark by its number, in the order they were made, and the number of each.
        self.marks, self.numbers, self.count = {}, {}, itertools.count()

    def failed(self, error):
        self.errors.append(f"{type(error).__name__}: {error}")
        self.on = self.on and len(self.errors) < 8

    def wrote(self, *line):
        """Writes a line to the markers: a list whose first part says what the line is.
        m: a mark's number, its stream (none is the stream its thread computes in), the
        thread and the time. f: a thread begins its forward of that number. r: a record,
        with its number, kind, thread, time, the forward's number, the layer, and the
        rest, where {"m": n} is mark n. l: a thread leaves a layer of a forward, with the
        mark behind the layer's compute. Anything else is the caller's."""
        if self.markers is not None and self.on:
            try:
                self.markers.write(json.dumps(line) + "\n")
            except Exception as error:
                self.failed(error)

    def plain(self, value):
        """A part of a record as the markers have it."""
        if isinstance(value, (list, tuple)):
            return [self.plain(each) for each in value]
        if isinstance(value, dict):
            return {name: self.plain(each) for name, each in value.items()}
        number = self.numbers.get(id(value))
        if number is not None and self.marks[number] is value:
            return {"m": number}
        return value if value is None or isinstance(value, (bool, int, float, str)) else str(type(value).__name__)

    def note(self, kind, what=dict):
        """Writes one record of the calling thread. `what` gives the rest of it, and is not
        called where nothing is written."""
        if self.on:
            try:
                forward = getattr(self.local, "forward", None)
                record = {"kind": kind, "seq": next(self.order), "thread": threading.get_ident(), "when": time.perf_counter(),
                          "forward": forward, "layer": getattr(self.local, "layer", None)}
                rest = what()
                self.records.append({**record, **rest})
                if self.markers is not None:
                    self.wrote("r", record["seq"], kind, record["thread"], record["when"], None if forward is None else forward["number"], record["layer"],
                               {name: self.plain(value) for name, value in rest.items()})
            except Exception as error:
                self.failed(error)

    def mark(self, stream):
        if self.on:
            try:
                mark, number = self.clock.mark(stream), next(self.count)
                self.marks[number], self.numbers[id(mark)] = mark, number
                self.wrote("m", number, self.clock.key(stream), threading.get_ident(), time.perf_counter())
                return mark
            except Exception as error:
                self.failed(error)
        return None

    def stalled(self, path):
        """Says of every mark whether the device has got that far, to the file at `path`,
        a line each as it is asked: ["q", the mark's number, whether, or the error that
        asking gave]. For a process that has not ended when it should have: nothing here
        waits for the device or hands it work, and what was written before stays."""
        with open(path, "a", buffering=1) as out:
            out.write(json.dumps(["stall", time.perf_counter(), len(self.marks), len(self.records)]) + "\n")
            for number, mark in sorted(list(self.marks.items())):
                try:
                    done = bool(self.clock.done(mark))
                except Exception as error:
                    done = f"{type(error).__name__}: {error}"
                out.write(json.dumps(["q", number, done]) + "\n")
            out.write(json.dumps(["end", time.perf_counter()]) + "\n")

    def forward(self, patcher):
        """The calling thread begins a forward of `patcher`."""
        self.local.layer = None
        self.local.number = getattr(self.local, "number", -1) + 1
        self.local.forward = {"thread": threading.get_ident(), "patcher": patcher, "when": time.perf_counter(), "layers": {}, "number": self.local.number}
        if self.on:
            self.forwards.append(self.local.forward)
            self.wrote("f", self.local.forward["thread"], self.local.number, self.local.forward["when"])

    def begins(self, layer):
        self.local.layer, self.local.private = layer, False

    def reads(self):
        """The calling thread's layer has its weight on the way and computes next: a mark
        in the stream that computes, which gets there when the copy is done, so the layer
        reads its weight no sooner. A layer that is to be held back has the lag put ahead
        of that mark, and a mark ahead of the lag."""
        if getattr(self.local, "layer", None) is None:
            return {}
        marks = {}
        if self.lag is not None and (self.lag.way == "all" or self.local.private):
            marks["lag"] = self.mark(None)
            self.lag.work(self.lag.repeats)
        return {**marks, "first": self.mark(None)}

    def computed(self):
        """The calling thread's layer has computed with its weight and gives it back: the
        mark is put in the stream that computed, behind that work and before an offload
        stream is made to wait for it. A stream that waits for the layer so begins
        nothing before this mark, by the device's time."""
        if self.on and getattr(self.local, "layer", None) is not None:
            self.local.read = self.mark(None)

    def ended(self, layer, output):
        """The calling thread leaves a layer with what it gave, which is kept as it is, on
        the device. A layer that gave no weight back is marked here."""
        forward, read = getattr(self.local, "forward", None), self.local.__dict__.pop("read", None)
        if self.on and forward is not None:
            forward["layers"][layer] = {"output": output, "read": read if read is not None else self.mark(None), "seq": next(self.order), "when": time.perf_counter()}
            self.wrote("l", forward["thread"], forward["number"], layer, self.plain(forward["layers"][layer]["read"]), forward["layers"][layer]["when"])
        self.local.layer = None

    def watch(self, layers):
        """Has every layer of a model say when a thread enters and leaves it."""
        for index, layer in enumerate(layers):
            layer.register_forward_pre_hook(lambda module, given, index=index: self.begins(index))
            layer.register_forward_hook(lambda module, given, output, index=index: self.ended(index, output))

    def install(self, put=setattr):
        """Records the library's calls that say where a weight that is copied goes: whether
        its model's VBAR gave it its place, a turn at the offload streams, a claim of a
        stream's scratch and whose hold a refused one found, memory a layer takes for
        itself, every copy, the compute stream's wait for a copy, the weight given back
        when the layer has computed, and scratch given back."""
        turn, private, copy, sync, release = mm.get_offload_stream, mm.allocate_private_cast, mm.cast_to_gathered, mm.sync_stream, mm.release_scratch
        uncast = mm.uncast_weights
        vbar, fault, claim = ops.dinkster_aimdo.model_vbar, ops.dinkster_aimdo.model_vbar.vbar_fault, mm.claim_scratch
        key = self.clock.key

        def faulted(allocation):
            signature = fault(allocation)
            self.note("fault", lambda: {"placed": signature is not None})
            return signature

        def claimed(offload_stream, device, reader):
            hold = claim(offload_stream, device, reader)
            self.note("claim", lambda: {"stream": key(offload_stream), "hold": named(hold),
                                        "found": named(hold if hold is not None else mm.SCRATCH_HOLDS.get(id(offload_stream)))})
            return hold

        def turned(device):
            stream = turn(device)
            self.note("turn", lambda: {"stream": key(stream)})
            return stream

        def allocated(size, device, prefetch, stream=None):
            tensor = private(size, device, prefetch, stream)
            self.local.private = True
            self.note("private", lambda: {"stream": key(stream), "at": place(tensor)})
            return tensor

        def copied(tensors, r, non_blocking=False, stream=None, r2=None):
            called, begun = time.perf_counter(), self.mark(stream)
            try:
                return copy(tensors, r, non_blocking=non_blocking, stream=stream, r2=r2)
            finally:
                # Of two destinations the first is pinned host memory and the second the device's.
                to = r if r2 is None else r2
                self.note("copy", lambda: {"stream": key(stream), "called": called, "begun": begun, "done": self.mark(stream),
                                           "from": [place(tensor) for tensor in tensors if torch.is_tensor(tensor)],
                                           "host": None if r2 is None or r is None else place(r), "at": None if to is None else place(to)})

        def synced(device, stream):
            sync(device, stream)
            self.note("sync", lambda: {"stream": key(stream), **self.reads()})

        def given_back(offload_state):
            self.computed()
            return uncast(offload_state)

        def released(hold, reader, ordered=False):
            try:
                return release(hold, reader, ordered)
            finally:
                self.note("release", lambda: {"hold": named(hold), "ordered": ordered, "kept": hold is not None and hold.current()})

        for name, call in (("get_offload_stream", turned), ("claim_scratch", claimed), ("allocate_private_cast", allocated),
                           ("cast_to_gathered", copied), ("sync_stream", synced), ("uncast_weights", given_back), ("release_scratch", released)):
            put(mm, name, call)
        put(vbar, "vbar_fault", faulted)

    def told(self, jobs, models, given, since, until, takes, wrong):
        """Ends the writing and says what was written. `jobs` are the threads of the jobs
        that overlapped, each with its model; `models` every model with its name; `given`
        what a forward is given; `takes` every call that took pinned memory
        (`Watch.calls`); `wrong` each job's rounds that differ from its model alone.
        Whatever goes wrong here is said in `errors` and is nobody else's error."""
        self.on = False
        try:
            return {**self.read(jobs, models, given, since, until, takes, wrong), "errors": self.errors}
        except Exception as error:
            return {"errors": self.errors + [f"{type(error).__name__}: {error}", *traceback.format_exc().splitlines()[-4:]]}

    def read(self, jobs, models, given, since, until, takes, wrong):
        clock = self.clock
        clock.settle()

        def at(mark):
            return None if mark is None else round(clock.at(mark), 4)

        names = {thread: f"the {whose} job" for (thread, _), whose in zip(jobs, ("first", "second"))}
        rounds = {thread: [forward for forward in self.forwards if forward["thread"] == thread and since <= forward["when"] <= until]
                  for thread, _ in jobs}
        number = {id(forward): index for mine in rounds.values() for index, forward in enumerate(mine)}
        records = sorted(self.records, key=lambda record: record["seq"])
        # A copy with no offload stream is in the stream its thread computes in.
        streams = {None: "compute", clock.compute: "compute"}
        for record in records:
            if record["kind"] == "turn":
                streams.setdefault(record["stream"], f"offload {sum(name != 'compute' for name in streams.values())}")

        def who(forward, layer):
            which = number.get(id(forward))
            return f"{names.get(forward['thread'], 'another thread')}, {'outside the overlap' if which is None else f'round {which}'}, layer {layer}"

        # Every copy to the device, with what its layer did around it: where the copy went
        # and when, by the device's time, it began, was done, and the layer had computed.
        steps = {}
        for record in records:
            if record["forward"] is not None and record["layer"] is not None:
                steps.setdefault((id(record["forward"]), record["layer"]), []).append(record)
        writes = []
        for (_, layer), mine in steps.items():
            forward = mine[0]["forward"]
            use = forward["layers"].get(layer)
            placed = any(record["kind"] == "fault" and record["placed"] for record in mine)
            private = [record["at"][1] for record in mine if record["kind"] == "private"]
            claimed = any(record["kind"] == "claim" and record["hold"] is not None for record in mine)
            ahead = next((record for record in mine if record["kind"] == "sync" and "first" in record), {})
            first, lag = at(ahead.get("first")), at(ahead.get("lag"))
            for record in mine:
                if record["kind"] == "copy" and record["at"] is not None:
                    to = "private memory" if record["at"][1] in private else "its place in the VBAR" if placed else "a stream's scratch" if claimed else "unknown"
                    writes.append({"forward": forward, "layer": layer, "seq": record["seq"], "when": record["when"], "at": record["at"], "host": record["host"],
                                   "from": record["from"], "to": to, "stream": streams.get(record["stream"], str(record["stream"])),
                                   "called": record["called"], "begun": at(record["begun"]), "done": at(record["done"]), "read": at(use["read"]) if use else None,
                                   "first": first, "lag": None if lag is None or first is None else round(first - lag, 4), "lagged": lag,
                                   "ended": use["seq"] if use else None, "left": use["when"] if use else None})
        writes.sort(key=lambda write: write["seq"])

        # The rounds of the overlap, each from where its forward began until the device
        # had done its last layer, by the time of this process; and those in flight while
        # a round of the other job was.
        whose = {thread: label for (thread, _), label in zip(jobs, ("first", "second"))}

        def flight(forward):
            ends = [forward["when"], *(use["when"] for use in forward["layers"].values())]
            ends += [clock.when(done) for done in (at(use["read"]) for use in forward["layers"].values()) if done is not None]
            return forward["when"], max(ends)

        spans = {id(forward): flight(forward) for mine in rounds.values() for forward in mine}

        def together(one, other):
            (began, ended), (theirs, done) = spans[id(one)], spans[id(other)]
            return began <= done and theirs <= ended

        beside = {id(forward) for thread, mine in rounds.items() for forward in mine
                  if any(together(forward, other) for theirs, others in rounds.items() if theirs != thread for other in others)}
        for write in writes:
            write["round"] = number.get(id(write["forward"]))
            write["job"] = None if write["round"] is None else whose[write["forward"]["thread"]]
            write["beside"] = id(write["forward"]) in beside

        def of(write):
            return {"by": who(write["forward"], write["layer"]), "to": write["to"], "address": hex(write["at"][1]), "bytes": write["at"][2], "stream": write["stream"],
                    "copy_begun_ms": write["begun"], "copy_done_ms": write["done"], "layer_done_ms": write["read"]}

        told = {"records": len(records), "streams": sorted(set(streams.values())), "jobs": []}
        holders, claims = {}, []
        found_held = {thread: {"given": 0, "refused_held_by_another_thread": 0, "refused_held_by_this_thread": 0, "refused_held_by_nobody_seen": 0} for thread, _ in jobs}
        for record in records:
            if record["kind"] == "claim":
                holder = holders.get(record["found"])
                claims.append((record["seq"], whose.get(record["thread"]), None if record["forward"] is None else number.get(id(record["forward"])), record["layer"],
                               streams.get(record["stream"], str(record["stream"])), "given" if record["hold"] is not None else "refused",
                               None if record["hold"] is not None else "nobody seen" if holder is None else whose.get(holder, "another thread")))
            if record["kind"] == "claim" and record["thread"] in found_held and number.get(id(record["forward"])) is not None:
                if record["hold"] is not None:
                    holders[record["hold"]] = record["thread"]
                    found_held[record["thread"]]["given"] += 1
                else:
                    holder = holders.get(record["found"])
                    found_held[record["thread"]]["refused_held_by_" + ("nobody_seen" if holder is None else "this_thread" if holder == record["thread"] else "another_thread")] += 1
            elif record["kind"] == "claim" and record["hold"] is not None:
                holders[record["hold"]] = record["thread"]
        for thread, _ in jobs:
            mine = [write for write in writes if write["forward"]["thread"] == thread and number.get(id(write["forward"])) is not None]
            told["jobs"].append({
                "forwards": len(rounds[thread]), "layers_left": sum(len(forward["layers"]) for forward in rounds[thread]),
                "weights_copied_to": {to: sum(write["to"] == to for write in mine) for to in sorted({write["to"] for write in mine})},
                "bytes_of_private_memory": sum(write["at"][2] for write in mine if write["to"] == "private memory"),
                "copies_in_each_stream": {stream: sum(write["stream"] == stream for write in mine) for stream in sorted({write["stream"] for write in mine})},
                "scratch_claims": found_held[thread]})

        # Memory one layer's weight was copied to, and another's after it. In order is
        # where the later copy began, by the device's time, when the earlier weight's
        # layer had computed (`computed`). A copy in a stream that was made to wait for
        # that layer is always in order. One that is not in order began before the
        # compute stream got to the layer's mark; where the other job's work came
        # between the layer's compute and its mark, it may still have begun after the
        # compute itself. Only the copies of weights are seen: what else the device's
        # allocator gave the memory to in between is not.
        #
        # `between_jobs` and `within_a_job` count every pair of copies there are, of any
        # forward. The tables count the pairs of two rounds of the overlap that were each
        # in flight beside a round of the other job, and `outside_those_rounds` the rest.
        # `the_copy_before` has a pair only where the earlier copy was the last to write
        # some byte the later one wrote; `every_earlier_copy` has every pair. A line is
        # the jobs of the two copies, whether their rounds were in flight together, where
        # each copy went and in which stream: how many pairs, in what order, the least
        # time in milliseconds between the earlier layer's compute and the later copy's
        # beginning, in how many the later copy was asked for while, by the time of this
        # process, the device had not done the earlier layer, in how many of those it had
        # not begun that layer's read either, and how many later copies began, by the
        # device's time, before that read could.
        def counted():
            return {"in_order": 0, "not_in_order": 0, "not_timed": 0}

        def line(earlier, later):
            if earlier["job"] != later["job"]:
                flown = "rounds in flight together" if together(earlier["forward"], later["forward"]) else "one round after the other"
            else:
                flown = "the same round" if earlier["forward"] is later["forward"] else "another round"
            return " | ".join((f"{earlier['job']} then {later['job']}", flown, f"{earlier['to']} then {later['to']}", f"{earlier['stream']} then {later['stream']}"))

        reuse = {"between_jobs": counted(), "within_a_job": counted(), "not_in_order_first": []}
        tables = {"the_copy_before": {}, "every_earlier_copy": {}}
        outside = {name: counted() for name in tables}
        for index, later in enumerate(writes):
            unwritten = [(later["at"][1], later["at"][1] + later["at"][2])]
            for earlier in reversed(writes[:index]):
                if (earlier["forward"] is later["forward"] and earlier["layer"] == later["layer"]) or not meet(earlier["at"], later["at"]):
                    continue
                order = "not_timed" if later["begun"] is None or earlier["read"] is None else "in_order" if later["begun"] >= earlier["read"] else "not_in_order"
                reuse["within_a_job" if earlier["forward"]["thread"] == later["forward"]["thread"] else "between_jobs"][order] += 1
                if order == "not_in_order" and len(reuse["not_in_order_first"]) < 8:
                    reuse["not_in_order_first"].append({"first": of(earlier), "then": of(later)})
                low, high = earlier["at"][1], earlier["at"][1] + earlier["at"][2]
                last = any(begins < high and low < ends for begins, ends in unwritten)
                unwritten = [part for begins, ends in unwritten for part in ((begins, min(ends, low)), (max(begins, high), ends)) if part[0] < part[1]]
                for name in ("every_earlier_copy", "the_copy_before") if last else ("every_earlier_copy",):
                    if not (earlier["beside"] and later["beside"]):
                        outside[name][order] += 1
                        continue
                    found = tables[name].setdefault(line(earlier, later), {**counted(), "least_ms_between": None, "asked_before_the_earlier_layer_was_done": 0,
                                                                           "asked_before_the_earlier_layer_read": 0, "begun_before_the_earlier_layer_read": 0})
                    found[order] += 1
                    if order != "not_timed":
                        between = round(later["begun"] - earlier["read"], 4)
                        found["least_ms_between"] = between if found["least_ms_between"] is None else min(found["least_ms_between"], between)
                        found["asked_before_the_earlier_layer_was_done"] += later["called"] < clock.when(earlier["read"])
                        if earlier["first"] is not None:
                            found["asked_before_the_earlier_layer_read"] += later["called"] < clock.when(earlier["first"])
                            found["begun_before_the_earlier_layer_read"] += later["begun"] < earlier["first"]
        reuse["rounds_in_flight_beside_the_other_job"] = [sum(id(forward) in beside for forward in rounds[thread]) for thread, _ in jobs]
        reuse.update({name: dict(sorted(table.items())) for name, table in tables.items()})
        reuse["outside_those_rounds"] = outside
        # What is looked for: memory a layer of one job took for itself, written next by the other job.
        # The two streams of a line are one where the later copy was in the stream of the earlier.
        private = [(name.split(" | ")[1], len(set(name.split(" | ")[3].split(" then "))) == 1, found) for name, found in tables["the_copy_before"].items()
                   if name.split(" | ")[0] in ("first then second", "second then first") and name.split(" | ")[2].startswith("private memory then ")]
        reuse["private_memory_of_one_job_written_next_by_the_other"] = {
            "rounds_in_flight_together": sum(sum(found[order] for order in counted()) for flown, _, found in private if flown == "rounds in flight together"),
            "one_round_after_the_other": sum(sum(found[order] for order in counted()) for flown, _, found in private if flown != "rounds in flight together"),
            "asked_before_the_earlier_layer_was_done": sum(found["asked_before_the_earlier_layer_was_done"] for _, _, found in private),
            "of_them_in_the_same_stream": sum(found["asked_before_the_earlier_layer_was_done"] for _, same, found in private if same),
            "of_them_in_another_stream": sum(found["asked_before_the_earlier_layer_was_done"] for _, same, found in private if not same),
            "asked_before_the_earlier_layer_read": sum(found["asked_before_the_earlier_layer_read"] for _, _, found in private),
            "not_in_order": sum(found["not_in_order"] for _, _, found in private)}
        told["memory_written_again"] = reuse
        told.update(again_and_ahead([
            {"own": write["to"] == "private memory", "stream": write["stream"], "at": write["at"], "key": (write["job"], write["round"], write["layer"]),
             "begun": write["begun"], "copied": write["done"], "reads": write["first"], "computed": write["read"]}
            for write in writes if write["round"] is not None]))

        # How long the layers of the overlap were held back, and how many copies began
        # while another layer was: the lag is to leave the copies free to run.
        told["lag"] = None
        if self.lag is not None:
            held = [write for write in writes if write["lag"] is not None and write["round"] is not None]
            each = sorted(write["lag"] for write in held)
            told["lag"] = {"way": self.lag.way, "by": self.lag.by, "cycles": self.lag.cycles,
                           "asked_ms": self.lag.milliseconds, "one_ms": round(self.lag.unit, 4), "repeats": self.lag.repeats,
                           "layers": [sum(write["job"] == job for write in held) for job in ("first", "second")],
                           "ms": {"least": each[0], "median": each[len(each) // 2], "most": each[-1]} if each else None,
                           "copies_begun_while_another_layer_was_held_back": sum(
                               any(other["lagged"] <= write["begun"] < other["first"] for other in held)
                               for write in writes if write["round"] is not None and write["begun"] is not None)}

        # Every copy, round and claim in a line each, to count again another way.
        def row(*cells):
            return " ".join("-" if cell is None else str(cell).replace(" ", "_") for cell in cells)

        def seconds(when):
            return None if when is None else round(when - clock.began, 6)

        told["evidence"] = {
            "copies_are": "seq job round layer to stream address bytes called_s copy_begun_ms copy_done_ms lag_ms read_begun_ms layer_done_ms asked_s left_s beside_the_other_job from host",
            "copies": [row(write["seq"], write["job"], write["round"], write["layer"], write["to"], write["stream"], hex(write["at"][1]), write["at"][2],
                           seconds(write["called"]), write["begun"], write["done"], write["lag"], write["first"], write["read"],
                           seconds(write["when"]), seconds(write["left"]), int(write["beside"]),
                           ",".join(hex(source[1]) for source in write["from"]) or None, None if write["host"] is None else hex(write["host"][1]))
                       for write in writes],
            "rounds_are": "job round began_s device_done_s beside_the_other_job",
            "rounds": [row(whose[thread], index, seconds(spans[id(forward)][0]), seconds(spans[id(forward)][1]), int(id(forward) in beside))
                       for thread, _ in jobs for index, forward in enumerate(rounds[thread])],
            "claims_are": "seq job round layer stream given_or_refused held_by",
            "claims": [row(*claim) for claim in claims]}

        # A round that differs: the first layer whose output does, and what happened to
        # the memory its weight was copied to and from before it had computed.
        told["wrong"] = []
        labels = {id(patcher): name for name, patcher in models}
        for (thread, patcher), differing in zip(jobs, wrong):
            alone = next((forward for forward in self.forwards if forward["patcher"] is patcher and forward["layers"]), None)
            for which in differing[:4]:
                found = {"job": names[thread], "round": which}
                told["wrong"].append(found)
                if alone is None or which >= len(rounds[thread]):
                    found["error"] = "the forward, or the model's forward alone, was not written down"
                    continue
                forward = rounds[thread][which]

                def same(layer):
                    return torch.equal(forward["layers"][layer]["output"].float().cpu(), alone["layers"][layer]["output"].float().cpu())

                differs = [layer for layer in sorted(forward["layers"]) if layer in alone["layers"] and not same(layer)]
                found["layers_that_differ"] = differs
                if not differs:
                    continue
                layer = differs[0]
                mine = [write for write in writes if write["forward"] is forward and write["layer"] == layer]
                found["what_the_first_of_them_did"] = [record["kind"] + {"fault": " placed" if record.get("placed") else " not placed",
                                                                        "claim": " given" if record.get("hold") is not None else " refused"}.get(record["kind"], "")
                                                      for record in steps.get((id(forward), layer), [])]
                found["its_weight_was_copied"] = [{**of(write), "from": [hex(source[1]) for source in write["from"]]} for write in mine]

                def meanwhile(other, write):
                    if other is write or not meet(other["at"], write["at"]):
                        return False
                    if None in (other["begun"], other["done"], write["begun"], write["read"]):
                        return write["seq"] < other["seq"] < (write["ended"] if write["ended"] is not None else float("inf"))
                    return other["done"] > write["begun"] and other["begun"] < write["read"]

                found["written_there_before_it_had_computed"] = [of(other) for write in mine for other in writes if meanwhile(other, write)]
                if mine:
                    done = [write["done"] for write in mine if write["done"] is not None]
                    window = (min(write["when"] for write in mine), max([forward["layers"][layer]["when"], *(clock.when(each) for each in done)]))
                    sources = [source for write in mine for source in write["from"]]
                    found["host_memory_it_copied_from_written_meanwhile"] = [
                        of(other) for other in writes if other["host"] is not None and not any(other is write for write in mine)
                        and window[0] <= other["when"] <= window[1] and any(meet(other["host"], source) for source in sources)]
                    found["pinned_memory_taken_meanwhile"] = [
                        {"from": labels.get(id(taken), "another model"), "by": names.get(taker, "another thread"), "bytes": freed}
                        for taken, taker, when, freed in list(takes) if window[0] <= when <= window[1]]
                found["computed_with"] = self.weights(models, given, alone, forward, layer, patcher)
        return told

    def weights(self, models, given, alone, forward, layer, patcher):
        """Which weight a layer computed with. What entered the layer goes through every
        layer's weight of every model, and each row of what the layer gave is whose it
        equals: a copy that another overtook shows as rows of two weights."""
        actual = forward["layers"][layer]["output"]
        entered = alone["layers"][layer - 1]["output"] if layer else given.to(actual.device)

        def through(module):
            bias = getattr(module, "bias", None)
            return torch.nn.functional.linear(entered, module.weight.to(entered.device, entered.dtype),
                                              None if bias is None else bias.to(entered.device, entered.dtype)).flatten().float().cpu()

        with torch.inference_mode():
            gave, expected, own = actual.flatten().float().cpu(), alone["layers"][layer]["output"].flatten().float().cpu(), through(patcher.model[layer])
            exactly = torch.equal(own, expected)

            def like(rows):
                return gave == rows if exactly else torch.isclose(gave, rows, rtol=2e-3, atol=1e-3)

            mine = like(own)
            others = []
            for name, model in models:
                for index, module in enumerate(model.model):
                    if module is not patcher.model[layer]:
                        rows = like(through(module)) & ~mine
                        if rows.any():
                            others.append((int(rows.sum()), f"{name}, layer {index}", rows))
        others.sort(key=lambda other: -other[0])
        explained, found = mine.clone(), []
        for count, name, rows in others[:3]:
            where = rows.nonzero().flatten()
            found.append({"weight": name, "rows": count, "first_row": int(where[0]), "last_row": int(where[-1])})
            explained |= rows
        return {"rows": gave.numel(), "compared": "exactly" if exactly else "nearly: its own weight does not give the output alone exactly here",
                "rows_of_its_own_weight": int(mine.sum()), "rows_of_another_weight": found, "rows_of_no_weight": int((~explained).sum())}


class Device:
    """Models whose weights AIMDO places, on the device."""

    working = 256 * MIB

    def __init__(self, index, streaming=False, trace=False):
        self.device, self.cpu, self.streaming = torch.device("cuda", index), torch.device("cpu"), streaming
        self.trace = None
        if trace:
            clock = Clock(self.device)
            self.trace = Trace(clock, Lag(clock, LAG, LAG_BY, LAG_MS) if LAG is not None else None, open(MARKERS, "w", buffering=1) if MARKERS else None)
            self.trace.install()
        self.input = torch.randn(1, WIDTH, generator=torch.Generator().manual_seed(7)).to(torch.float16)
        import dinkster_aimdo.model_vbar

        # Every time a layer asked its model's VBAR for its place, and whether it was given
        # one: it is given none above the watermark, and is then streamed. And every time a
        # layer asked for the scratch of an offload stream, and whether the scratch was held,
        # so that the layer got memory of its own. Each with the thread and the time.
        self.faults, self.asked = [], []
        fault, claim = dinkster_aimdo.model_vbar.vbar_fault, mm.claim_scratch

        def faulted(allocation):
            signature = fault(allocation)
            self.faults.append((threading.get_ident(), time.perf_counter(), signature is not None))
            return signature

        def claimed(offload_stream, device, reader):
            hold = claim(offload_stream, device, reader)
            if offload_stream is not None:
                self.asked.append((threading.get_ident(), time.perf_counter(), hold is None))
            return hold

        dinkster_aimdo.model_vbar.vbar_fault, mm.claim_scratch = faulted, claimed

    def model(self, seed):
        memory_management.aimdo_enabled = False
        layers = [ops.manual_cast.Linear(WIDTH, WIDTH, bias=False, dtype=torch.float16, device=self.cpu) for _ in range(LAYERS)]
        memory_management.aimdo_enabled = True
        values = torch.Generator().manual_seed(seed)
        for layer in layers:
            layer.weight.data.copy_(torch.randn(layer.weight.shape, generator=values) / WIDTH ** 0.5)
        if self.trace is not None:
            self.trace.watch(layers)
        return model_patcher.ModelPatcherDynamic(torch.nn.Sequential(*layers), self.device, self.cpu)

    def forward(self, patcher, fails=False):
        """Runs the model once and returns what it gave. With `fails`, an error is raised
        from the middle of the model, with half its layers run."""
        def failing(module, arguments):
            raise RuntimeError("the forward failed")

        if self.trace is not None:
            self.trace.forward(patcher)
        hook = patcher.model[LAYERS // 2].register_forward_pre_hook(failing) if fails else None
        try:
            with torch.inference_mode():
                output = patcher.model(self.input.to(self.device))
            torch.cuda.synchronize(self.device)
            return output.float().cpu()
        finally:
            if hook is not None:
                hook.remove()

    def hold_scratch(self):
        """Takes the scratch of every offload stream of the device, for a reader of this
        bench's that writes nothing there: whoever asks for it then finds it held. Returns
        each hold with its reader, to give back with `release_scratch`."""
        mm.get_offload_stream(self.device)
        holds = [(mm.claim_scratch(stream, self.device, reader), reader) for stream, reader in ((stream, object()) for stream in mm.STREAMS[self.device])]
        assert holds and all(hold is not None for hold, _ in holds), "a stream's scratch was held before the bench took it"
        return holds

    def evict(self, patcher):
        """Takes the model's weights off the device, as an allocation that needs their place
        does, and with them the model's leave to have them there until it is loaded again."""
        patcher.partially_unload(self.cpu, 2 ** 62)

    def resident(self, patcher):
        """The bytes of the model's weights that are in its own place on the device."""
        return patcher.loaded_size()

    def scratch(self):
        """The bytes of scratch the offload streams have."""
        return sum(buffer.size() for buffer in list(mm.STREAM_AIMDO_CAST_BUFFERS.values()))

    def counted(self, thread, since, until):
        """What the layers `thread` ran between two times did: how many were given their
        place in the model's VBAR, how many were given none, how many asked for a stream's
        scratch, and how many of those found it held."""
        faults = [placed for ident, when, placed in list(self.faults) if ident == thread and since <= when <= until]
        asked = [held for ident, when, held in list(self.asked) if ident == thread and since <= when <= until]
        return sum(faults), len(faults) - sum(faults), len(asked), sum(asked)

    def pins(self, patcher):
        """The bytes of host memory the model has pins in, and each of its pin stacks: the
        size of its host buffer, its entries and the bytes registered."""
        state = patcher.model.dynamic_pins[self.device]
        stacks = tuple((subset, state[subset][0].size, len(state[subset][1]), state[subset][3][0]) for subset in SUBSETS)
        return (sum(stack[1] for stack in stacks), *stacks)

    def short_of_pinned_memory(self, patchers):
        """Lets a model and a half be registered at once, of the three there are. Set once the
        models exist: a model's host buffers are sized from this when it is made."""
        mm.MAX_PINNED_MEMORY = int(1.5 * patchers[0].model_size())

    def settle(self):
        mm.free_memory(1e30, self.device)
        mm.soft_empty_cache()
        assert memory_reservations._JOBS == [] and mm.current_loaded_models == []


class TorchOnly:
    """What two jobs that stream hand the device for each layer, with PyTorch alone: no
    model of the library, no AIMDO, no reservation. A model is `layers` weights in host
    memory, each with pinned host memory to go through. A forward does, for each layer,
    what the trace of the streaming way shows the library doing, in that order:

      turn     the next of the two offload streams, under a lock, and the one before it
               made to wait for the calling thread's work in the stream that computes;
      claim    that stream's scratch, where no layer holds it, or memory of the layer's
               own, new from the allocator;
      copy     the weight to pinned host memory and from there to that memory, in the
               offload stream, not waited for;
      sync     the stream that computes made to wait for the offload stream, then the
               trace's marks with the lag between them (`Trace.reads`);
      compute  the layer, in the stream that computes;
      release  the offload stream made to wait for the stream that computes, and the
               scratch free for the next claim. Memory of the layer's own is kept until
               the device has got to a mark in each of the two streams, looked for when
               the next such memory is taken.

    At the forward's end the thread waits for the device. What it does not do is anything
    the library does on the host between these: place weights, pin, reserve, evict.

    With `own`, the scratch of every stream is held by nobody's layer from the start, so
    every layer takes memory of its own. With `drop`, that memory is not kept: the layer's
    tensor is the only thing that has it, and it goes back to the allocator when the layer
    gives it back, as the library's does, read or not. With `wait`, the offload stream is
    made to wait for the stream that computes once the memory is allocated, before it is
    written.

    With `read_back`, the first row of a weight on its way to such memory is read four
    times and kept for `examined`: the pinned host memory once the copy has been asked
    for (`source`); the memory itself within the offload stream, directly behind the
    copy (`written`); and within the stream that computes just before and just after the
    layer computes (`before`, `after`). No reading waits for anything or makes a stream
    wait. `written` goes to a row of one tensor that is made here, for `readings` layers,
    with not-a-number in every value, so that the offload streams allocate nothing and a
    reading that was never made is told from one that read zero. Without `written`
    that reading is not made and neither is the tensor."""

    def __init__(self, device, trace, streams, compute, settle, width=WIDTH, layers=LAYERS, dtype=torch.float16,
                 own=False, drop=False, wait=False, read_back=False, readings=None, written=True):
        self.device, self.trace, self.streams, self.compute, self.settle = device, trace, streams, compute, settle
        self.width, self.layers, self.dtype = width, layers, dtype
        self.own, self.drop, self.wait, self.read_back = own, drop, wait, read_back
        self.lock, self.turn, self.held, self.kept = threading.Lock(), 0, {id(stream): object() for stream in streams} if own else {}, []
        self.scratch = {id(stream): torch.empty(width, width, dtype=dtype, device=device) for stream in streams}
        self.written = torch.full((2 * 12 * layers if readings is None else readings, width), float("nan"), dtype=dtype, device=device) if read_back and written else None
        self.rows = itertools.count()
        self.input = torch.randn(1, width, generator=torch.Generator().manual_seed(7)).to(dtype)

    def model(self, seed):
        values = torch.Generator().manual_seed(seed)
        weights = [(torch.randn(self.width, self.width, generator=values) / self.width ** 0.5).to(self.dtype) for _ in range(self.layers)]
        return [(weight, torch.empty_like(weight).pin_memory() if self.device.type == "cuda" else torch.empty_like(weight)) for weight in weights]

    def alone(self, model):
        """A forward to compare the others with: every layer through the scratch of its
        stream, which nothing writes again before the layer has computed, whatever the
        bench was asked to do with memory of a layer's own."""
        held, drop = self.held, self.drop
        self.held, self.drop = {}, False
        try:
            return self.forward(model)
        finally:
            self.held, self.drop = held, drop

    def resident(self, model):
        """The forward the others are compared with. Every weight is copied to the device
        by a copy that is waited for, and stays there untouched until the forward is
        over: nothing of it goes through a stream's scratch, memory a layer takes and
        gives back, or an offload stream, and it leaves nothing in the trace. Returns the
        output, what each layer gave, and whether every weight read back from the device
        as the host has it, both before the forward and after it."""
        with torch.inference_mode():
            weights = [torch.empty_like(weight, device=self.device).copy_(weight) for weight, _ in model]
            self.settle()
            intact = all(torch.equal(resident.cpu(), weight) for resident, (weight, _) in zip(weights, model))
            entered, layers = self.input.to(self.device), []
            for resident in weights:
                entered = torch.nn.functional.linear(entered, resident)
                layers.append(entered)
            self.settle()
            intact = intact and all(torch.equal(resident.cpu(), weight) for resident, (weight, _) in zip(weights, model))
        return entered.float().cpu(), layers, intact

    def recorded(self, stream):
        """A mark of the library's kind in `stream`: the device says when it got there."""
        record = getattr(stream, "record_event", None)
        return record() if record is not None else stream

    def forward(self, model):
        trace, current, key = self.trace, self.compute(), self.trace.clock.key
        trace.forward(None)
        with torch.inference_mode():
            entered = self.input.to(self.device)
            for index, (weight, pin) in enumerate(model):
                trace.begins(index)
                with self.lock:
                    oldest = self.streams[self.turn]
                    self.turn = (self.turn + 1) % len(self.streams)
                    stream = self.streams[self.turn]
                oldest.wait_stream(current)
                trace.note("turn", lambda: {"stream": key(stream)})
                with self.lock:
                    found = self.held.get(id(stream))
                    hold = self.held.setdefault(id(stream), object()) if found is None else None
                trace.note("claim", lambda: {"stream": key(stream), "hold": named(hold), "found": named(hold if hold is not None else found)})
                if hold is None:
                    with self.lock:
                        self.kept = [(memory, marks) for memory, marks in self.kept if not all(getattr(mark, "query", lambda: True)() for mark in marks)]
                    into = torch.empty(self.width, self.width, dtype=self.dtype, device=self.device)
                    if self.wait:
                        stream.wait_stream(current)
                    trace.local.private = True
                    trace.note("private", lambda: {"stream": key(stream), "at": place(into)})
                else:
                    into = self.scratch[id(stream)]
                called, begun = time.perf_counter(), trace.mark(stream)
                read, marks = ({}, {}) if self.read_back and hold is None else (None, None)
                row = next(self.rows) if read is not None else None
                with stream.as_context(stream) if hasattr(stream, "as_context") else stream:
                    pin.copy_(weight)
                    into.copy_(pin, non_blocking=True)
                    if row is not None and self.written is not None and row < len(self.written):
                        # Within the offload stream, behind the copy and ahead of anything
                        # this thread hands the stream next.
                        read["written"] = self.written[row].copy_(into[0])
                        marks["written"] = trace.mark(stream)
                trace.note("copy", lambda: {"stream": key(stream), "called": called, "begun": begun, "done": trace.mark(stream),
                                            "from": [place(weight)], "host": place(pin), "at": place(into)})
                if read is not None:
                    read["source"] = pin[0].clone()
                self.recorded(stream)
                current.wait_stream(stream)
                trace.note("sync", lambda: {"stream": key(stream), **trace.reads()})
                # A reading here is one copy of a row within the stream that computes, where
                # the layer's own read is: it waits for nothing and makes no stream wait, and
                # a mark behind each says when the device made it.
                if read is not None:
                    read["before"], marks["before"] = into[0].clone(), trace.mark(None)
                entered = torch.nn.functional.linear(entered, into)
                if read is not None:
                    read["after"], marks["after"] = into[0].clone(), trace.mark(None)
                    trace.note("rows", lambda: {"read": read, "marks": marks, "weight": weight[0], "computes": key(current)})
                trace.computed()
                stream.wait_stream(current)
                with self.lock:
                    if hold is None:
                        if not self.drop:
                            self.kept.append((into, [self.recorded(stream), self.recorded(current)]))
                    else:
                        del self.held[id(stream)]
                trace.note("release", lambda: {"hold": named(hold), "ordered": True, "kept": False})
                into = None
                trace.ended(index, entered)
        self.settle()
        return entered.float().cpu()


def differences(output, right):
    """How an output differs from the right one: how many values, the first and the last
    of them, and the largest difference."""
    wrong = (output != right).flatten().nonzero().flatten()
    return {"values": wrong.numel(), "of": output.numel(), "first": int(wrong[0]), "last": int(wrong[-1]),
            "largest": float((output.float() - right.float()).abs().max())}


def computed_with(bench, models, entered, output, whose, layer):
    """Whose weight each value of a layer's output was computed with. A layer's value is
    the product of what entered it and one row of its weight, so each value is looked for
    in what every weight of both models gives for what entered: the layer's own weight
    first, then the others in order. Returns how many values each gave, how many none did,
    and the runs of values in order, each with the first and last value and the weight."""
    names = ("first", "second")
    weights = [(whose, layer)] + [(model, index) for model in range(len(models)) for index in range(len(models[model])) if (model, index) != (whose, layer)]
    found = torch.full((output.numel(),), -1, dtype=torch.long)
    for number, (model, index) in enumerate(weights):
        right = torch.nn.functional.linear(entered, models[model][index][0].to(bench.device))
        found[((right == output).flatten().cpu()) & (found < 0)] = number
    bench.settle()

    def name(number):
        return "none" if number < 0 else "its own" if number == 0 else f"the {names[weights[number][0]]} thread's model, layer {weights[number][1]}"

    runs, counts = [], {}
    for index, number in enumerate(found.tolist()):
        counts[name(number)] = counts.get(name(number), 0) + 1
        if runs and runs[-1][2] == name(number):
            runs[-1][1] = index
        else:
            runs.append([index, index, name(number)])
    return {"values_as_by_the_weight": counts, "runs": len(runs), "the_first_runs": runs[:16]}


def examined(bench, models, threads, since, ended, reference):
    """What the trace has of the overlap, read once the device has been waited for.
    `reference` is what each layer of each model gave in the forward the threads are
    compared with (`TorchOnly.resident`).

    `copies`: every layer of both threads in a line, with where its weight went and the
    device's time for the copy's beginning and end, the lag, the layer's read and its
    compute done. `order`: how many layers read before their own copy was done, and how
    many copies began in memory before the layer that had it before was done, with the
    first of each. Neither can be where every wait between the streams was kept.
    `layers`: for each thread and round, the layers whose output differs from the same
    layer of the model alone, and for the first of them how it differs and whose weight
    its values were computed with. `given_again`, `ahead` and `rounds_ms` are
    `again_and_ahead` of the copies. `rows_read_back`: the layers that had the first row
    of their weight read (`TorchOnly`), a line for each, and each reading that differs
    from the weight. A line has the memory's address, how many copies of the process
    went to that memory before this one, each reading as `ok`, `none` where it was not
    made, or the values that differ as count:first-last:read-as-zero, and the device's
    time for the copy, the readings and the layer's compute done. A reading that differs
    also has the address of the first value that differs, and how many blocks at other
    addresses a layer of the process had taken for itself before. `stream_ids` are the
    device's own names for the streams."""
    trace, clock = bench.trace, bench.trace.clock
    names, streams = ("first", "second"), {clock.key(stream): f"offload_{index}" for index, stream in enumerate(bench.streams)}
    whose = {thread.ident: index for index, thread in enumerate(threads)}
    inside = lambda thread, when: thread in whose and since <= when <= ended
    layers = {}
    for record in trace.records:
        if inside(record["thread"], record["when"]) and record["layer"] is not None:
            layer = layers.setdefault((whose[record["thread"]], record["forward"]["number"], record["layer"]), {"to": "a_stream's_scratch"})
            if record["kind"] == "private":
                layer["to"] = "private_memory"
            elif record["kind"] == "copy":
                layer.update(stream=streams.get(record["stream"], "unknown"), at=record["at"], begun=clock.at(record["begun"]), copied=clock.at(record["done"]), seq=record["seq"])
            elif record["kind"] == "sync" and record.get("lag") is not None:
                layer.update(lagged=clock.at(record["lag"]), read=clock.at(record["first"]))
    forwards = [[forward for forward in trace.forwards if forward["thread"] == thread.ident and since <= forward["when"] <= ended] for thread in threads]
    for index, mine in enumerate(forwards):
        for forward in mine:
            for layer, left in forward["layers"].items():
                layers.setdefault((index, forward["number"], layer), {})["done"] = clock.at(left["read"])
    told = {"copies_are": "thread round layer to stream address bytes copy_begun_ms copy_done_ms lag_ms read_begun_ms layer_done_ms", "copies": [], "not_whole": 0}
    whole = []
    for (thread, number, layer), each in sorted(layers.items(), key=lambda item: item[1].get("begun", float("inf"))):
        if not all(part in each for part in ("at", "begun", "copied", "lagged", "read", "done")):
            told["not_whole"] += 1
            continue
        whole.append({"by": f"the {names[thread]} thread, round {number}, layer {layer}", "key": (names[thread], number, layer), **each})
        told["copies"].append(f"{names[thread]} {number} {layer} {each['to']} {each['stream']} {hex(each['at'][1])} {each['at'][2]} "
                              f"{each['begun']:.4f} {each['copied']:.4f} {each['read'] - each['lagged']:.4f} {each['read']:.4f} {each['done']:.4f}")
    early = [each for each in whole if each["lagged"] < each["copied"]]
    over = [(before, each) for index, each in enumerate(whole) for before in whole[:index] if meet(before["at"], each["at"]) and each["begun"] < before["done"]]
    told["order"] = {
        "layers_that_read_before_their_copy_was_done": len(early), "copies_begun_before_the_layer_before_them_there_was_done": len(over),
        "the_first_of_them": [{"by": each["by"], "copy_done_ms": each["copied"], "read_from_ms": each["lagged"]} for each in early[:4]]
                             + [{"by": each["by"], "copy_begun_ms": each["begun"], "before": before["by"], "its_layer_done_ms": before["done"]} for before, each in over[:4]]}
    told.update(again_and_ahead([
        {"own": each["to"] == "private_memory", "stream": each["stream"], "at": each["at"], "key": each["key"],
         "begun": each["begun"], "copied": each["copied"], "reads": each["read"], "computed": each["done"]}
        for each in sorted(whole, key=lambda each: each["seq"])]))

    def off(row, weight):
        """How a row read back differs from the weight's, or None: how many values, the
        first and last of them, and how many of them were read as zero, and as not a
        number, which is what a reading that was never made has."""
        row, weight = row.cpu(), weight.cpu()
        wrong = (row != weight).nonzero().flatten()
        return {"values": wrong.numel(), "of": row.numel(), "first": int(wrong[0]), "last": int(wrong[-1]),
                "read_as_zero": int((row[wrong] == 0).sum()), "read_as_not_a_number": int(row[wrong].isnan().sum())} if wrong.numel() else None

    whens = ("source", "written", "before", "after")
    rows = [record for record in trace.records if record["kind"] == "rows" and inside(record["thread"], record["when"])]
    copied = [record for record in trace.records if record["kind"] == "copy"]
    back = told["rows_read_back"] = {
        "layers": len(rows), "readings": {when: {"made": 0, "differ": 0} for when in whens}, "differ_from_the_weight": [],
        "stream_ids": {"computes": sorted({str(record["computes"]) for record in rows}), **{name: str(stream) for stream, name in streams.items()}},
        "lines_are": "thread round layer stream address copies_there_before " + " ".join(whens) + " copy_begun_ms written_ms copy_done_ms before_ms after_ms layer_done_ms",
        "lines": []}
    for record in rows:
        by = (whose[record["thread"]], record["forward"]["number"], record["layer"])
        each, said = layers.get(by, {}), []
        there = sum(copy["seq"] < each["seq"] and meet(copy["at"], each["at"]) for copy in copied) if "seq" in each else None
        taken = sum(other["kind"] == "private" and other["seq"] < each["seq"] and not meet(other["at"], each["at"]) for other in trace.records) if "seq" in each else None
        for when in whens:
            row = record["read"].get(when)
            found = None if row is None else off(row, record["weight"])
            back["readings"][when]["made"] += row is not None
            back["readings"][when]["differ"] += found is not None
            said.append("none" if row is None else "ok" if found is None else f"{found['values']}:{found['first']}-{found['last']}:{found['read_as_zero']}")
            if found is not None:
                back["differ_from_the_weight"].append({
                    "by": [names[by[0]], by[1], by[2]], "when": when, "sampled_ms": round(clock.at(record["marks"][when]), 4) if when in record["marks"] else None,
                    "stream": each.get("stream"), "address": hex(each["at"][1]) if "at" in each else None,
                    "first_changed_address": hex(each["at"][1] + found["first"] * record["weight"].element_size()) if "at" in each else None,
                    "copies_there_before": there, "other_blocks_of_a_layers_own_taken_before": taken, **found})
        written, before, after = (clock.at(record["marks"][when]) if when in record["marks"] else None for when in whens[1:])
        times = [each.get("begun"), written, each.get("copied"), before, after, each.get("done")]
        back["lines"].append(" ".join([names[by[0]], str(by[1]), str(by[2]), str(each.get("stream")), hex(each["at"][1]) if "at" in each else "none", str(there), *said,
                                       *("none" if at is None else f"{at:.4f}" for at in times)]))
    back["differ_from_the_weight"] = back["differ_from_the_weight"][:64]
    told["layers"] = []
    for index, mine in enumerate(forwards):
        for forward in mine:
            wrong = [layer for layer in sorted(forward["layers"]) if not torch.equal(forward["layers"][layer]["output"], reference[index][layer])]
            if wrong:
                first = wrong[0]
                output, entered = forward["layers"][first]["output"], forward["layers"][first - 1]["output"] if first else bench.input.to(bench.device)
                told["layers"].append({
                    "thread": names[index], "round": forward["number"], "layers_that_differ": wrong,
                    "the_first_of_them": {**differences(output, reference[index][first]),
                                          **{part: value for part, value in layers.get((index, forward["number"], first), {}).items() if part in ("to", "stream")},
                                          **computed_with(bench, models, entered, output, index, first)}})
    return told


def apart(bench, rounds, report, count=2, first_product=False, first_handle=None):
    """Runs each of two models of `bench` through scratch (`TorchOnly.alone`), then both at
    once on a thread each, or the first on its thread where `count` is one, `rounds`
    forwards each, and then each model alone with its weights resident
    (`TorchOnly.resident`), which is what the forwards are compared with: the model
    alone. Puts what it measured in `report` before anything about it is asserted.
    Raises the error a thread ended by, that the resident forward is no reference (a
    weight of it did not read back, or the forwards through scratch ahead of the overlap
    differ from it), or that forwards of the threads differ from the model alone.

    With `first_product`, each thread makes one product of the delay and waits for the
    device once it is told to go and before it comes to the barrier, which is where it is
    without: the threads start their rounds from it together either way. With
    `first_handle`, each thread calls it there in place of the product, and what it gives
    is told of the thread with the times around the call."""
    trace, clock = bench.trace, bench.trace.clock
    models, alone = [bench.model(1), bench.model(2)], []
    come_to("the models are made")

    def threaded(call, *given):
        gave = []
        thread = threading.Thread(target=lambda: gave.append(call(*given)), daemon=True)
        thread.start()
        thread.join(LIMIT)
        assert gave, "a forward alone did not end, or ended by an error"
        return gave[0]

    for model in models:
        alone.append(threaded(bench.alone, model))
        come_to("its forward alone is done")
    assert not torch.equal(alone[0], alone[1]), "two models give one output, so outputs would tell nothing"
    go, start, gave, firsts = threading.Event(), threading.Barrier(count), [([], None)] * count, [None] * count
    handles = [None] * count

    def job(index, model):
        outputs = []
        try:
            assert go.wait(LIMIT)
            if first_product:
                ahead = trace.mark(None)
                trace.lag.work(1)
                firsts[index] = (ahead, trace.mark(None))
                bench.settle()
            elif first_handle is not None:
                ahead, called = trace.mark(None), time.perf_counter()
                given = first_handle()
                handles[index] = (ahead, trace.mark(None), (time.perf_counter() - called) * 1000, given)
                bench.settle()
            start.wait(LIMIT)
            for _ in range(rounds):
                outputs.append(bench.forward(model))
            gave[index] = (outputs, None)
        except BaseException as error:
            gave[index] = (outputs, error)

    threads = [threading.Thread(target=job, args=(index, model), daemon=True) for index, model in enumerate(models[:count])]
    for thread in threads:
        thread.start()
    trace.wrote("jobs", *(thread.ident for thread in threads))
    since = time.perf_counter()
    come_to("the overlap begins")
    go.set()
    for thread in threads:
        thread.join()
    ended = time.perf_counter()
    come_to(f"the overlap is over, the threads gave {[len(outputs) for outputs, _ in gave]} forwards")
    bench.settle()
    reference = [bench.resident(model) for model in models]
    come_to("the forwards with resident weights are done")
    ahead, alone = alone, [output for output, _, _ in reference]
    report["reference"] = {
        "way": "resident", "weights_read_back_as_the_host_has_them": [intact for _, _, intact in reference],
        "forwards_through_scratch_ahead_of_the_overlap_that_differ_from_it": [
            {"model": index, **differences(output, alone[index])} for index, output in enumerate(ahead) if not torch.equal(output, alone[index])]}
    mine = [[record for record in trace.records if record["thread"] == thread.ident and since <= record["when"] <= ended] for thread in threads]
    held = [[{"lagged": clock.at(record["lag"]), "first": clock.at(record["first"])} for record in records if record["kind"] == "sync" and record.get("lag") is not None]
            for records in mine]
    each = sorted(layer["first"] - layer["lagged"] for layers in held for layer in layers)
    begun = [clock.at(record["begun"]) for records in mine for record in records if record["kind"] == "copy" and record.get("begun") is not None]
    differing = [[{"round": index, **differences(output, alone[whose])}
                  for index, output in enumerate(outputs) if not torch.equal(output, alone[whose])] for whose, (outputs, _) in enumerate(gave)]
    errors = [error for _, error in gave if error is not None]
    report["overlap"] = {
        "rounds": rounds, "seconds": ended - since, "forwards_each_thread_gave": [len(outputs) for outputs, _ in gave],
        "forwards_that_differ_from_the_model_alone": differing, "errors_the_threads_ended_by": [f"{type(error).__name__}: {error}" for error in errors],
        "layers_left": [sum(record["kind"] == "release" for record in records) for records in mine],
        "layers_that_took_memory_of_their_own": [sum(record["kind"] == "private" for record in records) for records in mine]}
    # When each thread made its first product of the process: ahead of the barrier where
    # that was asked for, and the first delay of its rounds either way.
    report["first_products"] = {
        "made_ahead": [{"thread": ("first", "second")[index], "begun_ms": clock.at(marks[0]), "done_ms": clock.at(marks[1])} for index, marks in enumerate(firsts) if marks is not None],
        "first_delay_of_the_rounds_begun_ms": [layers[0]["lagged"] if layers else None for layers in held],
        "the_delays_output_is_the_product_at_the_end": bool((trace.lag.into == trace.lag.one.shape[0]).all()) if trace.lag.cycles is None else None}
    # The handle each thread asked for ahead of the barrier, where that was asked for: the
    # device's time around the call, and how long the call took on the host.
    report["first_handles"] = {
        "asked_for_ahead": [{"thread": ("first", "second")[index], "begun_ms": clock.at(asked[0]), "done_ms": clock.at(asked[1]), "host_ms": round(asked[2], 4), **asked[3]}
                            for index, asked in enumerate(handles) if asked is not None]}
    report["trace"] = {
        "records": len(trace.records), "marks": len(trace.marks), "errors": trace.errors,
        "lag": {"way": trace.lag.way, "by": trace.lag.by, "cycles": trace.lag.cycles, "asked_ms": trace.lag.milliseconds, "one_ms": round(trace.lag.unit, 4),
                "repeats": trace.lag.repeats, "layers": [len(layers) for layers in held],
                "ms": {"least": each[0], "median": each[len(each) // 2], "most": each[-1]} if each else None,
                "copies_begun_while_another_layer_was_held_back": sum(any(layer["lagged"] <= at < layer["first"] for layers in held for layer in layers) for at in begun)}}
    try:
        report["trace"].update(examined(bench, models, threads, since, ended, [layers for _, layers, _ in reference]))
    except Exception as error:
        trace.failed(error)
    if errors:
        raise errors[0]
    assert all(report["reference"]["weights_read_back_as_the_host_has_them"]), "a resident weight did not read back as the host has it, so there is no reference"
    assert not report["reference"]["forwards_through_scratch_ahead_of_the_overlap_that_differ_from_it"], \
        "a forward through scratch ahead of the overlap differs from the forward with resident weights"
    for rounds_that_differ, whose in zip(differing, ("first", "second")):
        assert not rounds_that_differ, f"forwards {[each['round'] for each in rounds_that_differ]} of the {whose} thread's model differ from the model alone"
    return report


def delays_alone(device, trace, way, rounds, report, layers=LAYERS, new=None, within=None, current=None, settle=None):
    """Two threads hand the device the delay of `trace.lag` and nothing else: `rounds` of
    `layers` delays each, a mark ahead of every delay and one behind it, and at the end of
    a round the thread waits for the device, as a forward does. By `way` both threads are
    in one stream made for it (shared), each in a stream made for it (own), or both in the
    stream a thread is in where it enters none (default).

    Each product of a delay goes to an output of its own, of the thread's own, so that
    two streams never write one output and no product is written over before it is
    looked at. Behind each delay the least and the greatest value of each of its outputs
    are taken on the device, into vectors made before the threads start: nothing is
    allocated while they run, and nothing is waited for. A product of ones is the size of
    the matrices everywhere; a product with another value, or with none taken, is told.

    Each thread writes down the device's own id of the stream it is in at every delay.
    Puts what it measured in `report` before anything about it is asserted. Raises the
    error a thread ended by, that the threads were not in the streams asked for or did
    not hand over every delay, or that a product had another value."""
    clock, lag = trace.clock, trace.lag
    new = new or (lambda: torch.cuda.Stream(device=device))
    within = within or torch.cuda.stream
    current = current or (lambda: torch.cuda.current_stream(device))
    settle = settle or (lambda: torch.cuda.synchronize(device))
    assert way in ("shared", "own", "default"), "--products is shared, own or default"
    made = [new() for _ in range({"shared": 1, "own": 2, "default": 0}[way])]
    streams = [made[index % len(made)] if made else None for index in range(2)]
    checked, each = lag.cycles is None, rounds * layers
    want = float(lag.one.shape[0]) if checked else None
    outputs = [[torch.empty_like(lag.into) for _ in range(lag.repeats)] if checked else [] for _ in range(2)]
    least, most = ([torch.full((each * lag.repeats,), float("nan"), device=device) if checked else None for _ in range(2)] for _ in range(2))
    settle()
    come_to(f"the streams are made: {[clock.key(stream) for stream in made]}")
    go, start, gave = threading.Event(), threading.Barrier(2), [(0, None)] * 2

    def job(index):
        done = 0
        try:
            assert go.wait(LIMIT)
            with contextlib.nullcontext() if streams[index] is None else within(streams[index]):
                start.wait(LIMIT)
                for _ in range(rounds):
                    trace.forward(None)
                    for layer in range(layers):
                        trace.begins(layer)
                        ran, ahead = clock.key(current()), trace.mark(None)
                        if checked:
                            for output in outputs[index]:
                                lag.work(1, output)
                        else:
                            lag.work(lag.repeats)
                        behind = trace.mark(None)
                        for product, output in enumerate(outputs[index]):
                            torch.amin(output, (0, 1), out=least[index][done * lag.repeats + product])
                            torch.amax(output, (0, 1), out=most[index][done * lag.repeats + product])
                        trace.note("delay", lambda: {"stream": ran, "ahead": ahead, "behind": behind})
                        done += 1
                    settle()
            gave[index] = (done, None)
        except BaseException as error:
            gave[index] = (done, error)

    threads = [threading.Thread(target=job, args=(index,), daemon=True) for index in range(2)]
    for thread in threads:
        thread.start()
    trace.wrote("jobs", *(thread.ident for thread in threads))
    since = time.perf_counter()
    come_to("the overlap begins")
    go.set()
    for thread in threads:
        thread.join()
    ended = time.perf_counter()
    come_to(f"the overlap is over, the threads handed over {[done for done, _ in gave]} delays")
    settle()
    mine = [[record for record in trace.records if record["kind"] == "delay" and record["thread"] == thread.ident] for thread in threads]
    errors = [error for _, error in gave if error is not None]
    report["streams"] = {"default": str(clock.compute), "made": [str(clock.key(stream)) for stream in made],
                         "ran_in": [sorted({str(record["stream"]) for record in records}) for records in mine]}
    report["overlap"] = {"rounds": rounds, "layers": layers, "seconds": ended - since, "delays_each_thread_handed_over": [done for done, _ in gave],
                         "errors_the_threads_ended_by": [f"{type(error).__name__}: {error}" for error in errors]}
    took = [sorted(clock.at(record["behind"]) - clock.at(record["ahead"]) for record in records) for records in mine]
    report["delays"] = {"by": lag.by, "cycles": lag.cycles, "asked_ms": lag.milliseconds, "one_ms": round(lag.unit, 4), "repeats": lag.repeats,
                        "ms": [{"least": times[0], "median": times[len(times) // 2], "most": times[-1]} if times else None for times in took]}
    report["products"] = None
    if checked:
        said = lambda value: None if value != value else value
        read = [(least[index].cpu().tolist(), most[index].cpu().tolist()) for index in range(2)]
        other = [[{"round": place // lag.repeats // layers, "layer": place // lag.repeats % layers, "product": place % lag.repeats, "least": said(low), "greatest": said(high)}
                  for place, (low, high) in enumerate(zip(*values)) if not low == high == want] for values in read]
        report["products"] = {"want": want, "checked": [sum(low == low and high == high for low, high in zip(*values)) for values in read], "with_another_value": [len(found) for found in other],
                              "the_first_of_them": [found[:8] for found in other],
                              "outputs_right_at_the_end": [all(bool((output == want).all()) for output in mine) for mine in outputs]}
    report["trace"] = {"records": len(trace.records), "marks": len(trace.marks), "errors": trace.errors}
    if errors:
        raise errors[0]
    ran_in, ids = report["streams"]["ran_in"], report["streams"]["made"]
    assert ran_in == {"shared": [ids, ids], "own": [ids[:1], ids[1:]], "default": [[report["streams"]["default"]]] * 2}[way] \
        and len(set(ids)) == len(ids) and report["streams"]["default"] not in ids, f"the threads were in the streams {ran_in}, and {way} was asked for of {ids}"
    assert report["overlap"]["delays_each_thread_handed_over"] == [each, each], "a thread did not hand over every delay"
    if checked:
        for found, whose in zip(report["products"]["with_another_value"], ("first", "second")):
            assert not found, f"{found} products of the {whose} thread have another value than {want}"
        assert all(report["products"]["outputs_right_at_the_end"]), "an output is not the product once the device has been waited for"
    return report


def demand():
    """What a thread short of pinned host memory does: it takes all it can get, pins and
    registrations. Returns the bytes of the pins it took."""
    freed = mm.free_pins(1e30, evict_active=True)
    mm.free_registrations(1e30, evict_active=True)
    return freed


def depart(bench, patcher):
    """The model's weights leave the device. Unless the bench streams, the caller then loads
    the model again, as at the start of a run, so the forward may bring them back to it.
    Returns the bytes of them that were still on the device when they had left."""
    bench.evict(patcher)
    stayed = bench.resident(patcher)
    if not bench.streaming:
        mm.load_models_gpu([patcher], memory_required=bench.working)
    return stayed


def again(bench, patcher):
    """A forward that brings the model's weights to the device again."""
    depart(bench, patcher)
    return bench.forward(patcher)


def run(bench, patcher, rounds, spans, start=None, fails_at=None):
    """A job's run of its model: `rounds` forwards, each after the weights left the device,
    and every third followed by a demand for pinned memory. Returns every output. `spans`
    gets when each round began and ended, what stayed on the device when the weights had
    left, and what the forward left there."""
    outputs = []
    with memory_reservations.executing([patcher]):
        if start is not None:
            start.wait(LIMIT)
        for index in range(rounds):
            began = time.perf_counter()
            stayed = depart(bench, patcher)
            outputs.append(bench.forward(patcher, fails=index == fails_at))
            spans.append((began, time.perf_counter(), stayed, bench.resident(patcher)))
            if index % 3 == 2:
                demand()
    return outputs


def overlapping(mine, theirs):
    """How many of the rounds `mine` began while one of `theirs` was in flight."""
    return sum(any(began <= start < ended for began, ended, *_ in theirs) for start, *_ in mine)


def described(refusal, seconds):
    return {"reason": refusal.reason, "temporary": refusal.temporary, "seconds": seconds, "message": str(refusal)}


def qualify(bench, rounds=12, report=None):
    """Runs every check on the models of `bench` and returns what it measured, with
    `doubts`: what was not shown, where nothing was wrong. Raises where something was,
    with every job it started ended; a `report` the caller gave then has what was
    measured until then."""
    jobs, waits = [], [threading.Event() for _ in range(2)]
    try:
        return checks(bench, rounds, jobs, *waits, {} if report is None else report)
    finally:
        for wait in waits:
            wait.set()
        for job in jobs:
            if job.thread.is_alive():
                job.calls.put(None)
                job.thread.join(LIMIT)


def checks(bench, rounds, jobs, proceed, leave, report):
    doubts = []

    def Job():
        jobs.append(Thread())
        return jobs[-1]

    first, second, idle = (bench.model(seed) for seed in (11, 12, 13))
    watch = Watch([first, second, idle])

    def load(patcher):
        mm.load_models_gpu([patcher], memory_required=bench.working)

    def differing(outputs, patcher):
        """The forwards that differ from the model alone: which, in how many values, and by how much at most."""
        return [{"round": index, "values": int((output != alone[id(patcher)]).sum()), "of": output.numel(),
                 "largest": float((output - alone[id(patcher)]).abs().max())}
                for index, output in enumerate(outputs) if not torch.equal(output, alone[id(patcher)])]

    def exact(outputs, patcher, whose):
        wrong = [each["round"] for each in differing(outputs, patcher)]
        assert not wrong, f"forwards {wrong} of {whose} model differ from the model alone"

    def refused(attempt, what):
        started = time.perf_counter()
        try:
            attempt()
        except memory_reservations.AdmissionRefused as refusal:
            assert refusal.reason == memory_reservations.MODEL_IN_USE and refusal.temporary, refusal
            return described(refusal, time.perf_counter() - started)
        raise AssertionError(what)

    # Each model alone, in a job of its own: what its forward gives.
    alone = {}
    come_to("the models are made")
    for patcher in (first, second, idle):
        job = Job()
        job.do(load, patcher)
        come_to("a model is loaded")
        alone[id(patcher)] = job.do(bench.forward, patcher)
        come_to("its forward alone is done")
        job.end()
        come_to("its job has ended")
    assert not torch.equal(alone[id(first)], alone[id(second)]), "two models give one output, so outputs would tell nothing"
    report["pinned_by_a_first_forward_mib"] = [bench.pins(patcher)[0] / MIB for patcher in (first, second, idle)]
    if not all(report["pinned_by_a_first_forward_mib"]):
        doubts.append("a forward pinned no host memory, so there was nothing to take from anybody")
    bench.short_of_pinned_memory([first, second, idle])

    if ONE_JOB:
        # One job runs its model alone, as each job of the overlap does: what a device
        # that is behind its threads does with no second job there.
        a = Job()
        a.do(load, first)
        holds = bench.hold_scratch() if SCRATCH_HELD else []
        held_since, spans, outputs, errors = time.perf_counter(), [], [], []
        if getattr(bench, "trace", None) is not None:
            bench.trace.wrote("jobs", a.thread.ident)
        come_to(f"the one job's run begins, with the scratch of {len(holds)} stream(s) held")
        a.start(run, bench, first, rounds, spans)
        try:
            outputs = a.result()
        except Exception as error:
            errors.append(error)
        ended = time.perf_counter()
        for hold, reader in holds:
            mm.release_scratch(hold, reader)
        come_to(f"the one job's run is over, it gave {len(outputs)} forwards")
        wrong, counts = differing(outputs, first), bench.counted(a.thread.ident, held_since, ended)
        report["overlap"] = {
            "rounds": rounds, "jobs": 1, "seconds": [spans[-1][1] - spans[0][0] if spans else None], "forwards_each_job_gave": [len(outputs)],
            "forwards_that_differ_from_the_model_alone": [wrong], "errors_the_jobs_ended_by": [f"{type(error).__name__}: {error}" for error in errors],
            "weights_given_their_place_in_the_vbar": [counts[0]], "weights_given_none_and_streamed": [counts[1]],
            "layers_that_asked_for_a_streams_scratch": [counts[2]], "of_them_found_it_held": [counts[3]]}
        if getattr(bench, "trace", None) is not None:
            report["trace"] = bench.trace.told([(a.thread.ident, first)], [("the first job's model", first), ("the second job's model", second), ("the model nobody holds", idle)],
                                               bench.input, held_since, ended, watch.calls, [[each["round"] for each in wrong]])
        come_to("the one job's run is counted")
        if errors:
            raise errors[0]
        exact(outputs, first, "the first job's")
        a.end()
        bench.settle()
        if not counts[1]:
            doubts.append("no weight of the one job was streamed")
        if SCRATCH_HELD and counts[3] != counts[2]:
            doubts.append(f"{counts[2] - counts[3]} layer(s) of the one job found a stream's scratch free, with every stream's scratch held")
        if counts[0]:
            doubts.append(f"{counts[0]} weight(s) of the one job were given their place in its VBAR, so not every layer was streamed")
        report["doubts"] = doubts
        return report

    # Overlap: both jobs run their models at once, short of pinned memory.
    a, b = Job(), Job()
    a.do(load, first)
    b.do(load, second)
    held_since, scratch = time.perf_counter(), bench.scratch()
    start, spans = threading.Barrier(2), ([], [])
    if getattr(bench, "trace", None) is not None:
        bench.trace.wrote("jobs", a.thread.ident, b.thread.ident)
    come_to("the overlap begins")
    a.start(run, bench, first, rounds, spans[0], start)
    b.start(run, bench, second, rounds, spans[1], start)
    # What both jobs gave, or ended by, and everything counted, before anything is asserted.
    outputs, errors = [], []
    for job in (a, b):
        try:
            outputs.append(job.result())
        except Exception as error:
            outputs.append([])
            errors.append(error)
    ended = time.perf_counter()
    come_to(f"the overlap is over, the jobs gave {[len(mine) for mine in outputs]} forwards")
    inside = [overlapping(spans[0], spans[1]), overlapping(spans[1], spans[0])]
    during = [call for call in watch.calls if held_since <= call[2] <= ended]
    foreign = [watch.by_others(patcher, thread, held_since, ended) for patcher, thread in ((first, a), (second, b))]
    wrong = [differing(mine, patcher) for mine, patcher in zip(outputs, (first, second))]
    report["overlap"] = {
        "rounds": rounds, "seconds": [mine[-1][1] - mine[0][0] if mine else None for mine in spans],
        "rounds_begun_inside_a_round_of_the_other_job": inside,
        "forwards_each_job_gave": [len(mine) for mine in outputs],
        "forwards_that_differ_from_the_model_alone": wrong,
        "errors_the_jobs_ended_by": [f"{type(error).__name__}: {error}" for error in errors],
        "times_another_thread_took_pins_from_a_jobs_model": [len(each) for each in foreign],
        "pin_bytes_each_job_took_from_its_own_model": [sum(call[3] for call in during if call[0] is patcher and call[1] == thread.thread.ident)
                                                       for patcher, thread in ((first, a), (second, b))],
        "pin_bytes_taken_from_the_model_nobody_holds": sum(call[3] for call in during if call[0] is idle)}
    # What each job's forwards did, counted: a weight given its place in the model's VBAR
    # after the place was empty was brought back to it, and one given none was streamed.
    counts = [bench.counted(thread.thread.ident, held_since, ended) for thread in (a, b)]
    stayed = [max((each[2] for each in mine), default=0) for mine in spans]
    left = [min((each[3] for each in mine), default=0) for mine in spans]
    grown = bench.scratch() - scratch
    report["overlap"].update({
        "weights_given_their_place_in_the_vbar": [count[0] for count in counts],
        "weights_given_none_and_streamed": [count[1] for count in counts],
        "layers_that_asked_for_a_streams_scratch": [count[2] for count in counts],
        "of_them_found_it_held": [count[3] for count in counts],
        "most_that_stayed_when_the_weights_had_left_mib": [most / MIB for most in stayed],
        "least_a_forward_left_on_the_device_mib": [least / MIB for least in left],
        "scratch_grown_mib": grown / MIB})
    if getattr(bench, "trace", None) is not None:
        report["trace"] = bench.trace.told(
            [(a.thread.ident, first), (b.thread.ident, second)],
            [("the first job's model", first), ("the second job's model", second), ("the model nobody holds", idle)],
            bench.input, held_since, ended, watch.calls, [[each["round"] for each in mine] for mine in wrong])
    come_to("the overlap is counted" + (" and its trace read" if "trace" in report else ""))
    if errors:
        raise errors[0]
    exact(outputs[0], first, "the first job's")
    exact(outputs[1], second, "the second job's")
    for each, whose in zip(foreign, ("first", "second")):
        assert not each, f"another thread took pinned memory from the model the {whose} job holds and runs, {len(each)} time(s)"
    if not all(inside):
        doubts.append("no round of one job began while a round of the other was in flight")
    for whose, (placed, streamed, asked, _), most, least in zip(("first", "second"), counts, stayed, left):
        if most:
            doubts.append(f"weights of the {whose} job's model stayed on the device when they had left, so its forwards did not have to bring them all")
        if bench.streaming:
            if not streamed:
                doubts.append(f"no weight of the {whose} job was streamed")
            if placed:
                doubts.append(f"{placed} weight(s) of the {whose} job were given their place in its VBAR, so not every layer was streamed")
        else:
            if not placed or not least:
                doubts.append(f"the {whose} job's forwards brought no weight back to its model's own place")
            if streamed or asked:
                doubts.append(f"{max(streamed, asked)} weight(s) of the {whose} job were streamed, so not every one came back to its model's own place")
    if bench.streaming:
        if not sum(count[3] for count in counts):
            doubts.append("no layer found a stream's scratch held, so the hold was not shown to keep two jobs' weights apart")
        if grown <= 0:
            doubts.append("no stream's scratch grew while both jobs ran")

    # Held and idle: one job takes all it can get while the other holds its model and runs nothing.
    a.do(again, bench, first)
    b.do(again, bench, second)
    again(bench, idle)
    before = {name: bench.pins(patcher) for name, patcher in (("first", first), ("second", second), ("idle", idle))}
    a.do(demand)
    assert bench.pins(second) == before["second"], "a job took pinned memory from a model another job holds"
    if before["idle"][0]:
        assert bench.pins(idle)[0] < before["idle"][0], "a model nobody holds kept its pinned memory from a job that needed it"
    else:
        doubts.append("the model nobody holds had no pinned memory to give")
    report["held_and_idle_mib"] = {name: [pins[0] / MIB, bench.pins(patcher)[0] / MIB]
                                   for (name, pins), patcher in zip(before.items(), (first, second, idle))}
    # A caller with no job takes from neither job's model.
    a.do(again, bench, first)
    both = bench.pins(first), bench.pins(second)
    demand()
    assert (bench.pins(first), bench.pins(second)) == both, "a caller with no job took pinned memory from a model a job holds"

    # Claim: a load of the model that is being taken from is refused, and admitted afterwards.
    again(bench, idle)
    entered = threading.Event()

    def held_inside():
        entered.set()
        assert proceed.wait(LIMIT)

    watch.inside[id(idle)] = held_inside
    a.start(demand)
    assert entered.wait(LIMIT), "a job short of pinned memory did not ask the model nobody holds"
    try:
        report["load_under_a_claim"] = refused(lambda: b.do(load, idle), "a job loaded a model while another thread was taking its pinned memory")
    finally:
        proceed.set()
    a.result()
    b.do(load, idle)
    exact([b.do(again, bench, idle)], idle, "the retried")

    # Failure: a job fails in the middle of a forward, and its model is the next job's.
    b.start(run, bench, second, 3, [], None, 1)
    try:
        b.result()
        raise AssertionError("the forward that was to fail did not")
    except RuntimeError as error:
        assert str(error) == "the forward failed", error
        failure = error
    failed_at = b.end(failure)
    assert b.ended_by is failure
    foreign = watch.by_others(second, b, held_since, failed_at)
    assert not foreign, f"another thread took pinned memory from the model of the job that failed, before it had, {len(foreign)} time(s)"
    left = bench.pins(second)[0]
    a.do(demand)
    if left:
        assert bench.pins(second)[0] < left, "the model of a job that failed kept its pinned memory from a job that needed it"
    exact(a.do(run, bench, first, 3, []), first, "the other job's")
    c = Job()
    c.do(load, second)
    exact(c.do(run, bench, second, 3, []), second, "the failed job's")
    # Cancelled between two forwards, and run again by the next job.
    c.end(mm.InterruptProcessingException())
    assert isinstance(c.ended_by, mm.InterruptProcessingException)
    d = Job()
    d.do(load, second)
    exact([d.do(again, bench, second)], second, "the cancelled job's")
    report["after_failure_mib"] = {"pinned_by_the_failed_jobs_model": left / MIB}

    # One model is still not run by two jobs at once.
    running = threading.Event()

    def held_run():
        with memory_reservations.executing([first]):
            running.set()
            assert leave.wait(LIMIT)

    a.start(held_run)
    assert running.wait(LIMIT)
    try:
        report["same_model"] = refused(lambda: d.do(run, bench, first, 1, []), "two jobs ran one model at the same time")
    finally:
        leave.set()
    a.result()

    foreign = watch.by_others(first, a, held_since, a.end())
    assert not foreign, f"another thread took pinned memory from a model its job held to the end, {len(foreign)} time(s)"
    d.end()
    bench.settle()
    come_to("every check is done")
    report["doubts"] = doubts
    return report


def identity():
    """What this process runs: this script, the library's modules that are not this tree's,
    and every native AIMDO library the process has mapped, each by its hash."""
    strays = sorted(name for name, module in list(sys.modules.items())
                    if name.split(".")[0] == "dinkster_inference" and getattr(module, "__file__", None) and ROOT not in Path(module.__file__).resolve().parents)
    maps = Path("/proc/self/maps")
    mapped = sorted({line.split()[-1] for line in maps.read_text().splitlines() if "aimdo" in line and line.endswith((".so", ".dll"))}) if maps.exists() else []
    return {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "library_tree": str(ROOT), "library_modules_outside_this_tree": strays,
            "native_libraries": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in mapped}}


def asks_before_the_watchdog(trace):
    """A process that is still here shortly before its watchdog ends it says how far the device got."""
    if trace is not None and MARKERS is not None:
        asking = threading.Timer(max(1.0, WATCHDOG - 8 - (time.perf_counter() - BEGAN)), trace.stalled, [MARKERS + ".stall"])
        asking.daemon = True
        asking.start()


def torch_only():
    def library():
        return sorted(name for name in sys.modules if name.split(".")[0] in ("dinkster_inference", "dinkster_aimdo", "comfy_aimdo"))

    assert not library(), f"--torch-only is to run with nothing of the library in the process, and has {library()[:4]}"
    assert READ_BACK or not NO_WRITTEN, "--no-written leaves a reading of --read-back out, and needs it"
    assert not (FIRST_PRODUCT and FIRST_HANDLE), "--first-handle is in place of --first-product"
    assert torch.cuda.get_allocator_backend() == ALLOCATOR, f"the allocator is {torch.cuda.get_allocator_backend()}, and {ALLOCATOR} was asked for"
    device = torch.device("cuda", INDEX)
    assert torch.cuda.mem_get_info(device)[0] > 3 * 2 ** 30, "this needs a device with 3 GiB free"
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 12
    clock = Clock(device)
    trace = Trace(clock, Lag(clock, "all", LAG_BY, LAG_MS), open(MARKERS, "w", buffering=1) if MARKERS else None)

    def handle():
        """The calling thread's cuBLAS handle for the device and stream it computes in, with what those are."""
        given = torch.cuda.current_blas_handle()
        return {"handle": hex(given), "device": torch.cuda.current_device(), "stream": str(torch.cuda.current_stream(device).cuda_stream)}

    bench = TorchOnly(device, trace, [torch.cuda.Stream(device=device, priority=0) for _ in range(2)],
                      lambda: torch.cuda.current_stream(device), lambda: torch.cuda.synchronize(device),
                      own=OWN_MEMORY, drop=DROP, wait=WAIT, read_back=READ_BACK, readings=2 * rounds * LAYERS, written=not NO_WRITTEN)
    come_to(f"the bench is made, and one {'product' if LAG_BY == 'products' else 'sleep'} of the lag takes {trace.lag.unit:.3f} ms")
    asks_before_the_watchdog(trace)
    report = {"way": "torch_only", "threads": 1 if ONE_THREAD else 2, "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "allocator": torch.cuda.get_allocator_backend(), "own_memory": OWN_MEMORY, "drop": DROP, "wait": WAIT, "read_back": READ_BACK,
              "read_behind_copy": READ_BACK and not NO_WRITTEN, "first_products_ahead": FIRST_PRODUCT, "first_handles_ahead": FIRST_HANDLE, "identity": identity()}
    try:
        try:
            apart(bench, rounds, report, 1 if ONE_THREAD else 2, FIRST_PRODUCT, handle if FIRST_HANDLE else None)
        finally:
            # Said however the threads ended: what they did, they did with these modules.
            report["library_modules_in_the_process"] = library()
        assert not report["library_modules_in_the_process"], "the library came into the process"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        sys.stdout.write(json.dumps(report, indent=1, default=str) + "\n")
        sys.stdout.write("TWO_THREADS_ONE_DEVICE_TORCH_ONLY_FAILED " + " ".join(report["error"].split()) + "\n")
        sys.stdout.flush()
        raise
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    sys.stdout.write("TWO_THREADS_ONE_DEVICE_TORCH_ONLY_PASS\n")
    faulthandler.cancel_dump_traceback_later()


def products():
    assert TORCH_ONLY, "--products is PyTorch alone, and needs --torch-only"
    assert not {"--one-thread", "--own-memory", "--drop", "--wait", "--read-back", "--no-written"} & set(sys.argv), "--products hands the device delays, and takes none of the layers' flags"
    assert not (FIRST_PRODUCT or FIRST_HANDLE), "--first-product and --first-handle are of the layers' way, not of --products"

    def library():
        return sorted(name for name in sys.modules if name.split(".")[0] in ("dinkster_inference", "dinkster_aimdo", "comfy_aimdo"))

    assert not library(), f"--products is to run with nothing of the library in the process, and has {library()[:4]}"
    assert torch.cuda.get_allocator_backend() == ALLOCATOR, f"the allocator is {torch.cuda.get_allocator_backend()}, and {ALLOCATOR} was asked for"
    device = torch.device("cuda", INDEX)
    assert torch.cuda.mem_get_info(device)[0] > 3 * 2 ** 30, "this needs a device with 3 GiB free"
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 12
    clock = Clock(device)
    trace = Trace(clock, Lag(clock, "all", LAG_BY, LAG_MS), open(MARKERS, "w", buffering=1) if MARKERS else None)
    come_to(f"the delay is made, and one {'product' if LAG_BY == 'products' else 'sleep'} of it takes {trace.lag.unit:.3f} ms")
    asks_before_the_watchdog(trace)
    report = {"way": "delays_alone", "arrangement": PRODUCTS, "by": LAG_BY, "threads": 2, "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "allocator": torch.cuda.get_allocator_backend(), "identity": identity()}
    try:
        try:
            delays_alone(device, trace, PRODUCTS, rounds, report)
        finally:
            report["library_modules_in_the_process"] = library()
        assert not report["library_modules_in_the_process"], "the library came into the process"
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        sys.stdout.write(json.dumps(report, indent=1, default=str) + "\n")
        sys.stdout.write("TWO_THREADS_ONE_DEVICE_PRODUCTS_FAILED " + " ".join(report["error"].split()) + "\n")
        sys.stdout.flush()
        raise
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    sys.stdout.write("TWO_THREADS_ONE_DEVICE_PRODUCTS_PASS\n")
    faulthandler.cancel_dump_traceback_later()


def main():
    pinned = re.search(r'"dinkster-aimdo==([^"]+)"', (ROOT / "pyproject.toml").read_text()).group(1)
    version = importlib.metadata.version("dinkster-aimdo")
    assert version == pinned, f"this runs two jobs on one device, which needs dinkster-aimdo {pinned}; this is {version}"
    assert LAG is None or TRACE, "--lag holds the device back for a trace, and needs --trace"
    assert MARKERS is None or TRACE, "--markers are a trace's, and need --trace"
    assert LAG is not None or not {"--lag-by", "--lag-ms"} & set(sys.argv), "--lag-by and --lag-ms say what --lag does, and need --lag"
    assert not {"--one-thread", "--allocator", "--own-memory", "--drop", "--wait", "--read-back", "--no-written", "--products", "--first-product", "--first-handle"} & set(sys.argv), \
        "--one-thread, --allocator, --own-memory, --drop, --wait, --read-back, --no-written, --products, --first-product and --first-handle are of --torch-only"
    assert not ONE_JOB or STREAMING, "--one-job is one job of the streaming way, and needs --streaming"
    assert not SCRATCH_HELD or ONE_JOB, "--scratch-held is of the one job, and needs --one-job"
    memory_management.aimdo_enabled = True
    # In this process only: the cases are two jobs on one device at once.
    memory_reservations.ONE_JOB_PER_AIMDO_DEVICE = False
    come_to("the library is in")
    bench = Device(INDEX, streaming=STREAMING, trace=TRACE)
    come_to("the bench is made" + (f", and one {'product' if LAG_BY == 'products' else 'sleep'} of the lag takes {bench.trace.lag.unit:.3f} ms"
                                   if getattr(getattr(bench, "trace", None), "lag", None) else ""))
    free = mm.get_free_memory(bench.device)
    assert free > 3 * 2 ** 30, "this needs a device with 3 GiB free"
    way = "STREAMING_ONE_JOB" if ONE_JOB else "STREAMING" if STREAMING else "AS_RUN"
    asks_before_the_watchdog(getattr(bench, "trace", None))
    report = {"way": way.lower(), "device": torch.cuda.get_device_name(bench.device), "free_gib": free / 2 ** 30, "torch": torch.__version__,
              "dinkster_aimdo": version, "allocator": torch.cuda.get_allocator_backend()}
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 12
    report["traced"], report["lag"], report["one_job"], report["identity"] = getattr(bench, "trace", None) is not None, LAG, ONE_JOB, identity()
    report["scratch_held"] = SCRATCH_HELD
    try:
        qualify(bench, rounds, report)
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        sys.stdout.write(json.dumps(report, indent=1, default=str) + "\n")
        sys.stdout.write(f"DISTINCT_MODELS_ONE_DEVICE_{way}_FAILED " + " ".join(report["error"].split()) + "\n")
        sys.stdout.flush()
        raise
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    sys.stdout.write(f"DISTINCT_MODELS_ONE_DEVICE_{way}_" + ("INCONCLUSIVE " + "; ".join(report["doubts"]) if report["doubts"] else "PASS") + "\n")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    products() if PRODUCTS else torch_only() if TORCH_ONLY else main()
