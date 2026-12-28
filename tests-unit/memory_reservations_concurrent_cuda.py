"""Two jobs with models of their own on one CUDA device, at the same time.

Run alone on a device nothing else is using, with the dinkster-aimdo this branch pins:

    python tests-unit/memory_reservations_concurrent_cuda.py [--device N] [--rounds N] [--streaming]

This qualifies jobs that share a device by the memory they reserved, for models that are
not the same. In its own process it turns off the rule that one job at a time uses a
device whose memory AIMDO places (`memory_reservations.ONE_JOB_PER_AIMDO_DEVICE`); nothing
else turns it off, and no setting does. It needs about 3 GiB of the device and ends in
well under a minute; a watchdog ends the process after ten minutes with every thread's
stack.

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

import faulthandler
import importlib.metadata
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time

ON_DEVICE = __name__ == "__main__"
STREAMING = "--streaming" in sys.argv
INDEX = int(sys.argv[sys.argv.index("--device") + 1]) if "--device" in sys.argv else 0
ROOT = Path(__file__).resolve().parents[1]
if ON_DEVICE:
    faulthandler.dump_traceback_later(600, exit=True)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
    sys.path.insert(0, str(ROOT))

import torch

if ON_DEVICE:
    import dinkster_aimdo.control

    assert dinkster_aimdo.control.init("cuda") and dinkster_aimdo.control.init_device(INDEX)
    dinkster_aimdo.control.set_log_warning()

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


class Device:
    """Models whose weights AIMDO places, on the device."""

    working = 256 * MIB

    def __init__(self, index, streaming=False):
        self.device, self.cpu, self.streaming = torch.device("cuda", index), torch.device("cpu"), streaming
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
        return model_patcher.ModelPatcherDynamic(torch.nn.Sequential(*layers), self.device, self.cpu)

    def forward(self, patcher, fails=False):
        """Runs the model once and returns what it gave. With `fails`, an error is raised
        from the middle of the model, with half its layers run."""
        def failing(module, arguments):
            raise RuntimeError("the forward failed")

        hook = patcher.model[LAYERS // 2].register_forward_pre_hook(failing) if fails else None
        try:
            with torch.inference_mode():
                output = patcher.model(self.input.to(self.device))
            torch.cuda.synchronize(self.device)
            return output.float().cpu()
        finally:
            if hook is not None:
                hook.remove()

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


def qualify(bench, rounds=12):
    """Runs every check on the models of `bench` and returns what it measured, with
    `doubts`: what was not shown, where nothing was wrong. Raises where something was,
    with every job it started ended."""
    jobs, waits = [], [threading.Event() for _ in range(2)]
    try:
        return checks(bench, rounds, jobs, *waits)
    finally:
        for wait in waits:
            wait.set()
        for job in jobs:
            if job.thread.is_alive():
                job.calls.put(None)
                job.thread.join(LIMIT)


def checks(bench, rounds, jobs, proceed, leave):
    report, doubts = {}, []

    def Job():
        jobs.append(Thread())
        return jobs[-1]

    first, second, idle = (bench.model(seed) for seed in (11, 12, 13))
    watch = Watch([first, second, idle])

    def load(patcher):
        mm.load_models_gpu([patcher], memory_required=bench.working)

    def exact(outputs, patcher, whose):
        wrong = [index for index, output in enumerate(outputs) if not torch.equal(output, alone[id(patcher)])]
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
    for patcher in (first, second, idle):
        job = Job()
        job.do(load, patcher)
        alone[id(patcher)] = job.do(bench.forward, patcher)
        job.end()
    assert not torch.equal(alone[id(first)], alone[id(second)]), "two models give one output, so outputs would tell nothing"
    report["pinned_by_a_first_forward_mib"] = [bench.pins(patcher)[0] / MIB for patcher in (first, second, idle)]
    if not all(report["pinned_by_a_first_forward_mib"]):
        doubts.append("a forward pinned no host memory, so there was nothing to take from anybody")
    bench.short_of_pinned_memory([first, second, idle])

    # Overlap: both jobs run their models at once, short of pinned memory.
    a, b = Job(), Job()
    a.do(load, first)
    b.do(load, second)
    held_since, scratch = time.perf_counter(), bench.scratch()
    start, spans = threading.Barrier(2), ([], [])
    a.start(run, bench, first, rounds, spans[0], start)
    b.start(run, bench, second, rounds, spans[1], start)
    outputs = a.result(), b.result()
    ended = time.perf_counter()
    exact(outputs[0], first, "the first job's")
    exact(outputs[1], second, "the second job's")
    for patcher, thread, whose in ((first, a, "first"), (second, b, "second")):
        foreign = watch.by_others(patcher, thread, held_since, ended)
        assert not foreign, f"another thread took pinned memory from the model the {whose} job holds and runs, {len(foreign)} time(s)"
    inside = [overlapping(spans[0], spans[1]), overlapping(spans[1], spans[0])]
    during = [call for call in watch.calls if held_since <= call[2] <= ended]
    report["overlap"] = {
        "rounds": rounds, "seconds": [mine[-1][1] - mine[0][0] for mine in spans],
        "rounds_begun_inside_a_round_of_the_other_job": inside,
        "pin_bytes_each_job_took_from_its_own_model": [sum(call[3] for call in during if call[0] is patcher and call[1] == thread.thread.ident)
                                                       for patcher, thread in ((first, a), (second, b))],
        "pin_bytes_taken_from_the_model_nobody_holds": sum(call[3] for call in during if call[0] is idle)}
    if not all(inside):
        doubts.append("no round of one job began while a round of the other was in flight")
    # What each job's forwards did, counted: a weight given its place in the model's VBAR
    # after the place was empty was brought back to it, and one given none was streamed.
    counts = [bench.counted(thread.thread.ident, held_since, ended) for thread in (a, b)]
    stayed = [max(each[2] for each in mine) for mine in spans]
    left = [min(each[3] for each in mine) for mine in spans]
    grown = bench.scratch() - scratch
    report["overlap"].update({
        "weights_given_their_place_in_the_vbar": [count[0] for count in counts],
        "weights_given_none_and_streamed": [count[1] for count in counts],
        "layers_that_asked_for_a_streams_scratch": [count[2] for count in counts],
        "of_them_found_it_held": [count[3] for count in counts],
        "most_that_stayed_when_the_weights_had_left_mib": [most / MIB for most in stayed],
        "least_a_forward_left_on_the_device_mib": [least / MIB for least in left],
        "scratch_grown_mib": grown / MIB})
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
    report["doubts"] = doubts
    return report


def main():
    pinned = re.search(r'"dinkster-aimdo==([^"]+)"', (ROOT / "pyproject.toml").read_text()).group(1)
    version = importlib.metadata.version("dinkster-aimdo")
    assert version == pinned, f"this runs two jobs on one device, which needs dinkster-aimdo {pinned}; this is {version}"
    memory_management.aimdo_enabled = True
    # In this process only: the cases are two jobs on one device at once.
    memory_reservations.ONE_JOB_PER_AIMDO_DEVICE = False
    bench = Device(INDEX, streaming=STREAMING)
    free = mm.get_free_memory(bench.device)
    assert free > 3 * 2 ** 30, "this needs a device with 3 GiB free"
    way = "STREAMING" if STREAMING else "AS_RUN"
    report = {"way": way.lower(), "device": torch.cuda.get_device_name(bench.device), "free_gib": free / 2 ** 30, "torch": torch.__version__,
              "dinkster_aimdo": version, "allocator": torch.cuda.get_allocator_backend()}
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 12
    report.update(qualify(bench, rounds))
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    sys.stdout.write(f"DISTINCT_MODELS_ONE_DEVICE_{way}_" + ("INCONCLUSIVE " + "; ".join(report["doubts"]) if report["doubts"] else "PASS") + "\n")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
