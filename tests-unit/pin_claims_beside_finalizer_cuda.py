"""Does the finalizer of a dynamic patcher give up the pins of its model while another
thread takes pins of the same model, on a real device with the real host buffers?

    python tests-unit/pin_claims_beside_finalizer_cuda.py --head COMMIT --gpu-uuid GPU-... \\
        --gpu-count N --power-cap-watts W --aimdo-version V --aimdo-native-sha256 DIGEST

Run alone on a device nothing else is using, with CUDA_VISIBLE_DEVICES set to that one
card. Each case runs in a process of its own, which this one starts, reads and judges; the
exit status is 0 only when every case that is judged passes. `--case CASE` beside the same
arguments runs one case alone, for its facts as JSON and no verdict.

Before a process of a case imports anything that could start a device it makes itself
unable to leave a core file or to outlive this process, and passes a gate or ends: every
card of the machine has a power limit in force that is a number of watts up to the cap,
the one visible card is the card named, the checkout is clean and at the commit named,
dinkster-aimdo is the version named with a native file of the digest named, and nothing
asks for another allocator. Once its device is started it checks the allocator in use,
the native file that is loaded and the card that device 0 is, before it builds a model;
a device that does not say which card it is ends the case.

This process runs each of them in a process group of its own, for 420 s at most and 1 MiB
of output at most on both of its streams together, kept in memory. It ends the whole group and reaps it before it goes on
or ends, also when it is itself told to end. Nothing here writes a file.

The model is six linear layers of 128 MiB whose weights AIMDO places; one forward pins
them. Every wait of a case ends after a minute and its process after five. A wait that
runs out is put down and the case rejected, and where the party that is to be held is not
held in time, or has a dirty pin in hand, the other party does nothing.

A thread that takes pinned memory claims the pins of a model with
`memory_reservations.taking_pins`. The finalizer of the last dynamic patcher of a model
gives up the same pins. One of the two is held where its walk of the pin stack has read
the pin on top and has not taken it off, and the other then does what it does:

last-finalizer-first   the only patcher goes while nobody uses the model; a thread short of
                       pinned memory evicts the size of one pin meanwhile
last-taker-first       the only patcher goes while a run of the model stands, so its work
                       waits; the run is over without anyone saying, a thread evicts, and
                       another looks for the work of patchers that have gone. The run is
                       stood in for: `_run_by_a_job` answers for it
clone-finalizer-first  a clone goes beside the patcher that stays, which gives up no pin;
clone-taker-first      the control: the pins stay whole in either order
last-reset             as last-finalizer-first, with what a reset and the end of a job do
                       in place of the eviction. Reported and not judged: the model has no
                       pins of patches, which are the pins a reset takes

A case passes when the two were made to meet, neither was at the pins of the model while
the other was, nothing failed, no thread, claim or work is left, no layer is pinned with
its pin off the stack, and at the end the last patcher's pins are all given up, or the
clone's model has its pins whole. `judge` says what a case is rejected for.

An eviction that frees nothing says little: it found no model, or was refused the model's
pins, or was given them and took none. So each case records what `taking_pins` told the
taking thread for this model, and the verdict reads that: the two are kept apart by a
taker that was refused, or by one that held the pins at a pin while the finalizer's work
waited, and by nothing else.
"""
import argparse
import contextlib
import ctypes
import gc
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import threading
import time

JUDGED = ["last-finalizer-first", "last-taker-first", "clone-finalizer-first", "clone-taker-first"]
OBSERVED = ["last-reset"]
SUBSETS = ["weights-fast", "patches-fast", "weights-loaded", "patches-loaded", "weights", "patches"]  # as the finalizer walks them
RESULT = "PIN-CLAIMS-RESULT "
ROOT = str(Path(__file__).resolve().parents[1])
ALLOCATOR = "backend:cudaMallocAsync"
STOPS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
GONE, STAYS = "a patcher that has gone", "a patcher that stays"


def run(case, env):
    """Runs `case` on `env.model`, a dynamic model that `env.only[0]`, its only patcher,
    loaded on `env.device` and whose layers are pinned, and returns what it saw. The list
    is the only name of the patcher: the thread that clears it lets the patcher go."""
    from dinkster_inference import memory_reservations, model_management as mm, patcher_extension, pinned_memory

    model, device, only, wait = env.model, env.device, env.only, env.wait
    seen, failures, threads, claims = {"case": case, "finished": False}, [], {}, []

    class Keep(logging.Handler):
        def emit(self, record):
            if record.exc_info is not None:
                failures.append({"logged": record.getMessage(), "error": repr(record.exc_info[1])})

    def pins():
        """For each subset with pins: the layers that are pinned, the pins on the stack
        and the layers pinned with their pin off the stack."""
        found = {}
        for subset in SUBSETS:
            stacked = [module for module, _ in model.dynamic_pins[device][subset][1]]
            pinned = [layer for layer in model if "pin" in layer.__dict__.get("_pins", {}).get(subset, {})]
            if stacked or pinned:
                found[subset] = {"pinned": len(pinned), "stacked": len(stacked),
                                 "pinned_off_the_stack": sum(all(layer is not other for other in stacked) for layer in pinned)}
        return found

    def top_pin():
        """The bytes of the pin that a walk of the stacks takes off first."""
        for subset in SUBSETS:
            stack = model.dynamic_pins[device][subset][1]
            if stack:
                pin = stack[-1][0]._pins[subset]["pin"]
                return pin.numel() * pin.element_size()
        return 0

    def named():
        """What each loaded model names, which is how a thread that takes pins finds a model."""
        def kind(patcher):
            return "nothing" if patcher is None else STAYS if any(patcher is other for other in only) else GONE

        return [kind(loaded.model) for loaded in mm.current_loaded_models]

    @contextlib.contextmanager
    def told(patcher):
        """`taking_pins` as it is, with what it tells each thread about this model put down."""
        with taking_pins(patcher) as taken:
            if patcher.model is model:
                claims.append((threading.current_thread(), bool(taken)))
            yield taken

    def evict():
        asked = len(claims)
        try:
            seen["evicted_bytes"] = mm.free_model_pins(seen["top_pin_bytes"], SUBSETS, None, None)
        except Exception as error:
            seen["eviction_failed"] = repr(error)
        # One entry for each time the eviction asked for the pins of the model: none where
        # it found no model, False where it was refused, True where it was given them.
        seen["taker_claims"] = [taken for asker, taken in claims[asked:] if asker is threading.current_thread()]

    def reset():
        """What a reset does for pins, and the end of a job after it."""
        found = [loaded.model for loaded in mm.current_loaded_models]
        with mm.RESET_LOCK:
            mm.RESET_PINS.update({id(patcher.model): patcher for patcher in found if patcher is not None and patcher.is_dynamic()})
        del found
        put_down, asked = len(mm.RESET_PINS), len(claims)
        try:
            mm.reclaim_reset_pins([model])
        except Exception as error:
            seen["reset_failed"] = repr(error)
        seen["reset_took_the_pins"] = put_down > 0 and not mm.RESET_PINS
        seen["taker_claims"] = [taken for asker, taken in claims[asked:] if asker is threading.current_thread()]

    def thread(name, target):
        threads[name] = threading.Thread(target=target)
        return threads[name]

    def dropped(patchers):
        def drop():
            patchers.clear()
            gc.collect()

        return thread("the finalizer", drop)

    def in_time(event, what):
        """Waits for `event` as long as a wait of a case lasts. One that runs out is put
        down: from then on the case is not the one that was meant."""
        if not event.wait(wait):
            ran_out.append(what)
        return event.is_set()

    def held_at_a_pin(who):
        """Holds the thread `who()` up in `flush_pin`, the first time it calls it, and puts
        down whether the pin it has in hand is dirty. A dirty pin is read from its host
        buffer when the thread goes on, so nothing may be done beside it."""
        reached, resume = threading.Event(), threading.Event()
        release.append(resume)

        def held_up(module, module_pin):
            if threading.current_thread() is who() and not reached.is_set():
                seen["held_pin_dirty"] = module_pin.get("dirty", False)
                reached.set()
                in_time(resume, "the release of the thread held at a pin")
            return flush(module, module_pin)

        pinned_memory.flush_pin = held_up
        return reached, resume

    def met(reached, what, at_a_pin=True):
        """Ends the case where the held party is not where the case holds it, or the pin it
        has in hand is dirty: the other party then does nothing."""
        if not reached:
            raise RuntimeError(f"{what} in time: nothing is done beside a thread that is not held")
        if at_a_pin and seen.get("held_pin_dirty") is not False:
            raise RuntimeError(f"the pin the held thread has in hand is dirty ({seen.get('held_pin_dirty')!r}): nothing is done beside it")

    keep, flush, run_by_a_job = Keep(level=logging.WARNING), pinned_memory.flush_pin, memory_reservations._run_by_a_job
    taking_pins, release, ran_out = memory_reservations.taking_pins, [], []
    logging.getLogger().addHandler(keep)
    try:
        memory_reservations.taking_pins = told
        seen["pins_after_the_forward"], seen["top_pin_bytes"] = pins(), top_pin()
        if case in ("last-finalizer-first", "last-reset"):
            dropping = dropped(only)
            reached, resume = held_at_a_pin(lambda: dropping)
            dropping.start()
            seen["finalizer_reached_a_pin"] = in_time(reached, "the finalizer reaching a pin")
            seen["loaded_models_name"], seen["pins_before"] = named(), pins()
            met(seen["finalizer_reached_a_pin"], "the finalizer did not reach a pin")
            if case == "last-reset":
                reset()
            else:
                evict()
            seen["pins_meanwhile"] = pins()
        elif case == "last-taker-first":
            running = [True]
            memory_reservations._run_by_a_job = lambda module: running[0] or run_by_a_job(module)
            dropping = dropped(only)
            dropping.start()
            dropping.join(wait)
            seen["work_waited_for_the_run"] = not dropping.is_alive() and pins() == seen["pins_after_the_forward"]
            seen["loaded_models_name"] = named()
            running[0] = False
            taker = thread("the taker", evict)
            reached, resume = held_at_a_pin(lambda: taker)
            taker.start()
            deadline = time.monotonic() + wait
            while taker.is_alive() and not reached.wait(0.01):
                if time.monotonic() > deadline:
                    ran_out.append("the taker reaching a pin or ending")
                    met(False, "the taker neither reached a pin nor ended")
            # A taker that was given no pins of the model is at none, and has finished.
            seen["taker_reached_a_pin"], seen["pins_before"] = reached.is_set(), pins()
            if seen["taker_reached_a_pin"]:
                met(True, "the taker did not reach a pin")
            memory_reservations.settle()
            seen["pins_meanwhile"] = pins()
        elif case in ("clone-finalizer-first", "clone-taker-first"):
            going, at_work, go_on = [only[0].clone()], threading.Event(), threading.Event()
            release.append(go_on)
            seen["clone_detached"] = False

            def at_the_detach(*arguments):
                seen["clone_detached"] = True
                if threading.current_thread() is dropping and not at_work.is_set():
                    at_work.set()
                    in_time(go_on, "the release of the finalizer held at its detach")

            going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", at_the_detach)
            dropping = dropped(going)
            seen["pins_before"] = pins()
            if case == "clone-finalizer-first":
                dropping.start()
                seen["finalizer_reached_the_detach"] = in_time(at_work, "the finalizer of the clone reaching its detach")
                met(seen["finalizer_reached_the_detach"], "the finalizer of the clone did not reach its detach", at_a_pin=False)
                evict()
            else:
                taker = thread("the taker", evict)
                reached, resume = held_at_a_pin(lambda: taker)
                taker.start()
                seen["taker_reached_a_pin"] = in_time(reached, "the taker reaching a pin")
                met(seen["taker_reached_a_pin"], "the taker did not reach a pin")
                go_on.set()
                dropping.start()
                dropping.join(wait)
            seen["pins_meanwhile"] = pins()
        else:
            raise ValueError(f"unknown case {case}")
        for event in release:
            event.set()
        for started in threads.values():
            started.join(wait)
        # Whoever looks next does the work that waited.
        memory_reservations.settle()
        seen["loaded_models_name_at_the_end"], seen["pins_at_the_end"] = named(), pins()
        seen["buffer_bytes_at_the_end"] = sum(model.dynamic_pins[device][subset][0].size for subset in SUBSETS)
        seen["registered_bytes_at_the_end"] = sum(model.dynamic_pins[device][subset][3][0] for subset in SUBSETS)
        seen["failures_logged"] = failures
        seen["pin_claims_left"] = len(memory_reservations._TAKING_PINS)
        seen["finalizer_work_left"] = len(memory_reservations._LEFT)
        seen["finished"] = True
    except Exception as error:
        seen["probe_failed"] = repr(error)
    finally:
        # A thread that is held goes on alone, whatever ended the case.
        for event in release:
            event.set()
        for started in threads.values():
            if started.ident is not None:
                started.join(wait)
        seen["threads_unfinished"] = sorted(name for name, started in threads.items() if started.is_alive())
        seen["waits_that_ran_out"] = ran_out
        pinned_memory.flush_pin, memory_reservations._run_by_a_job, memory_reservations.taking_pins = flush, run_by_a_job, taking_pins
        logging.getLogger().removeHandler(keep)
    # As it is now: a thread that did not finish may still put down what it does.
    return dict(seen)


def judge(seen, expect=None):
    """Returns "PASS" or "FAIL" and what the case is rejected for, or "OBSERVED" for a case
    that is reported and not judged. A fact the case did not report counts against it.
    With `expect`, what the process of the case was to be started on, the case is also
    rejected where its gate did not pass it for exactly that."""
    case, against, missing = seen.get("case"), [], object()
    if case in OBSERVED:
        return "OBSERVED", []

    def need(holds, reason):
        if not holds:
            against.append(reason)

    def whole(pins):
        """Whether `pins` is of a model whose pinned layers all have their pin on the stack."""
        return isinstance(pins, dict) and all(subset["pinned"] == subset["stacked"] and subset["pinned_off_the_stack"] == 0 for subset in pins.values())

    def count(pins):
        return sum(subset["pinned"] for subset in pins.values()) if isinstance(pins, dict) else -1

    def orphans(pins):
        return sum(subset["pinned_off_the_stack"] for subset in pins.values()) if isinstance(pins, dict) else 0

    need(case in JUDGED, f"unknown case {case!r}")
    need("probe_failed" not in seen, f"the probe failed: {seen.get('probe_failed')}")
    need(seen.get("finished") is True, "the probe did not reach its end")
    start = seen.get("pins_after_the_forward")
    need(whole(start) and count(start) >= 2, "precondition: the forward left no two whole pins to probe")
    if expect is not None:
        gate = seen.get("gate") if isinstance(seen.get("gate"), dict) else {}
        need(gate.get("ok") is True and gate.get("problems") == [] and gate.get("expect") == expect,
             f"the gate did not pass this process for what was asked: {gate.get('problems', 'no gate reported')}")
    need(seen.get("threads_unfinished") == [], f"threads did not finish: {seen.get('threads_unfinished', 'not reported')}")
    need(seen.get("waits_that_ran_out") == [], f"a wait ran out, so the case is not the one that was meant: {seen.get('waits_that_ran_out', 'not reported')}")
    if seen.get("finalizer_reached_a_pin") is True or seen.get("taker_reached_a_pin") is True:
        need(seen.get("held_pin_dirty") is False, f"the pin the held thread had in hand is not known to be clean: {seen.get('held_pin_dirty', 'not reported')!r}")
    need(seen.get("failures_logged") == [], f"a finalizer failed: {seen.get('failures_logged', 'not reported')}")
    for failed in ("eviction_failed", "reset_failed"):
        need(failed not in seen, f"{failed.replace('_', ' ')}: {seen.get(failed)}")
    need(seen.get("pin_claims_left") == 0, f"claims on pins are left: {seen.get('pin_claims_left', 'not reported')}")
    need(seen.get("finalizer_work_left") == 0, f"the work of a patcher that has gone was never done: {seen.get('finalizer_work_left', 'not reported')} left")
    need(isinstance(seen.get("pins_meanwhile"), dict) and isinstance(seen.get("pins_at_the_end"), dict), "the pins were not reported")
    need(orphans(seen.get("pins_meanwhile")) == 0 and orphans(seen.get("pins_at_the_end")) == 0, "a layer is pinned with its pin off the stack")
    untouched = seen.get("pins_meanwhile", missing) == seen.get("pins_before")
    # What the taking thread was told when it asked for the pins of the model. Nothing else
    # tells a taker that was refused from one that found no model or took nothing.
    claims, top = seen.get("taker_claims", "not reported"), seen.get("top_pin_bytes")
    refused, given = claims == [False], claims == [True]
    took_one = given and isinstance(top, int) and top > 0 and seen.get("evicted_bytes") == top
    took_none = seen.get("evicted_bytes") == 0
    need(refused or given, "missing interleaving: the taker never asked for the pins of the model" if claims == []
         else f"missing interleaving: what the taker was told about the pins of the model is {claims!r}")
    need("evicted_bytes" in seen or "eviction_failed" in seen, "missing interleaving: the eviction did not return")
    if case in ("last-finalizer-first", "last-taker-first"):
        need(seen.get("loaded_models_name") == [GONE], f"missing interleaving: the taking thread finds the model through {seen.get('loaded_models_name', 'nothing reported')}")
        if case == "last-finalizer-first":
            need(seen.get("finalizer_reached_a_pin") is True, "missing interleaving: the finalizer was not held at a pin")
            need(not given, "both were at the pins of the model at once: the taker was given them while the finalizer was at a pin")
            need(took_none and untouched, "both were at the pins of the model at once: pins were taken while the finalizer was at one")
        else:
            need(seen.get("work_waited_for_the_run") is True, "precondition: the work of the finalizer did not wait for the run")
            reached = seen.get("taker_reached_a_pin", missing)
            if reached is True:
                need(given, "missing interleaving: the taker was at a pin without the pins of the model")
                need(untouched, "both were at the pins of the model at once: the finalizer gave up pins while the taker was at one")
                need(took_one, f"the eviction of the taker that was held did not complete: it took {seen.get('evicted_bytes', 'nothing reported')} of {top} bytes")
            elif reached is False:
                need(not given, "missing interleaving: the taker was given the pins of the model and was at none")
                need(took_none, "missing interleaving: a taker that was at no pin took pins")
                need(seen.get("pins_before") == start, "the pins were not those of the start when the work of the finalizer was looked for")
            else:
                need(False, "missing interleaving: whether the taker reached a pin was not reported")
        need(seen.get("pins_at_the_end") == {} and seen.get("buffer_bytes_at_the_end") == 0 and seen.get("registered_bytes_at_the_end") == 0,
             "pins of the model are left after its last patcher")
    elif case in ("clone-finalizer-first", "clone-taker-first"):
        if case == "clone-finalizer-first":
            need(seen.get("finalizer_reached_the_detach") is True, "missing interleaving: the finalizer of the clone was not held at its detach")
        else:
            need(seen.get("taker_reached_a_pin", missing) is True, "missing interleaving: the taker was not held at a pin")
            need(given, "missing interleaving: the taker was at a pin without the pins of the model")
        need(seen.get("clone_detached") is True, "the finalizer of the clone never did its work")
        need(seen.get("loaded_models_name_at_the_end") == [STAYS], "the loaded model no longer names the patcher that stays")
        end = seen.get("pins_at_the_end")
        need(whole(seen.get("pins_meanwhile")) and whole(end) and ((took_one and count(end) == count(start) - 1) or (refused and took_none and count(end) == count(start))),
             "the pins of the clone's model are not whole, less the one pin of a taker that was given them")
    return ("FAIL" if against else "PASS"), against


def read(case, output, status):
    """What the process of `case` reported, from what it wrote and how it ended."""
    lines = [line for line in (output or "").splitlines() if line.startswith(RESULT)]
    seen = {"case": case, "finished": False}
    if lines:
        try:
            seen = json.loads(lines[-1][len(RESULT):])
        except ValueError as error:
            seen["probe_failed"] = f"the result is not JSON: {error}"
    else:
        seen["probe_failed"] = "the process wrote no result"
    if status != 0:
        seen["probe_failed"] = f"{seen.get('probe_failed', 'the process')} ended with status {status}"
        seen["finished"] = False
    return seen


def gate(expect, environ, command, library, confined):
    """What a process of a case finds before it starts a device, with `ok` and `problems`:
    whether it is on the checkout, the card, the library and the allocator it was asked to
    be on, under power limits that are in force, and cannot leave a core file.

    `environ` is the environment the process was started with, `command` runs a command
    and returns its status and what it wrote, `library` returns the version, the folder and
    the digests of the native files of dinkster-aimdo, and `confined` is what `confine` did."""
    problems, facts = [], {"expect": dict(expect), "confined": confined}

    def need(holds, problem):
        if not holds:
            problems.append(problem)

    need(confined.get("core_limit") == [0, 0] and confined.get("not_dumpable") is True, f"the process can leave a core file: {confined}")
    need(confined.get("dies_with_parent") is True, "the process would outlive the one that started it")
    status, listed = command(["nvidia-smi", "--query-gpu=index,uuid,enforced.power.limit", "--format=csv,noheader,nounits"])
    cards = [fields for fields in ([field.strip() for field in line.split(",")] for line in listed.splitlines()) if len(fields) == 3] if status == 0 else []
    facts["cards"] = cards
    need(status == 0, "the cards and their power limits could not be read")
    need(len(cards) == expect["gpu_count"], f"{len(cards)} cards are listed with a power limit, not {expect['gpu_count']}")
    for index, _, limit in cards:
        try:
            watts = float(limit)
        except ValueError:
            watts = None
        need(watts is not None and 0 < watts <= expect["power_cap_watts"],
             f"the power limit in force on card {index} is {limit!r}, not a number of watts up to {expect['power_cap_watts']}")
    need(any(uuid == expect["gpu_uuid"] for _, uuid, _ in cards), f"the card {expect['gpu_uuid']} is not listed")
    facts["visible"] = environ.get("CUDA_VISIBLE_DEVICES")
    need(facts["visible"] == expect["gpu_uuid"], f"CUDA_VISIBLE_DEVICES is {facts['visible']!r}, not the one card {expect['gpu_uuid']}")
    status, head = command(["git", "-C", ROOT, "rev-parse", "HEAD"])
    facts["head"] = head.strip()
    need(len(expect["head"]) == 40 and status == 0 and facts["head"] == expect["head"], f"the checkout is at {facts['head']!r}, not at {expect['head']}")
    status, changes = command(["git", "-C", ROOT, "status", "--porcelain"])
    facts["changes"] = changes.splitlines()[:20]
    need(status == 0 and not changes.strip(), f"the checkout is not clean: {facts['changes']}")
    try:
        found = library()
    except Exception as error:
        found = {"error": repr(error)}
    facts["library"] = found
    need(found.get("version") == expect["aimdo_version"], f"dinkster-aimdo is {found.get('version')!r}, not {expect['aimdo_version']}")
    need(expect["aimdo_native_sha256"] in found.get("natives", {}).values(), f"no native file of dinkster-aimdo has the digest {expect['aimdo_native_sha256']}: {found.get('natives', found)}")
    facts["allocator_asked"] = {name: environ.get(name) for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")}
    need(all(asked in (None, ALLOCATOR) for asked in facts["allocator_asked"].values()), f"the environment asks for another allocator: {facts['allocator_asked']}")
    facts["ok"], facts["problems"] = not problems, problems
    return facts


def digest(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def library():
    """The version, the folder and the digests of the native files of dinkster-aimdo as this
    process imports it. Starts no device."""
    import dinkster_aimdo

    folder = Path(dinkster_aimdo.__file__).resolve().parent
    version = getattr(dinkster_aimdo, "__version__", None)
    if version is None:
        try:
            version = importlib.import_module("dinkster_aimdo._version").__version__
        except Exception:
            version = importlib.metadata.version("dinkster-aimdo")
    return {"module": str(folder), "version": version, "natives": {str(path): digest(path) for path in sorted(folder.glob("*.so"))}}


def command(arguments):
    try:
        done = subprocess.run(arguments, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 1, repr(error)
    return done.returncode, done.stdout


def confine():
    """Leaves this process no core file, whatever ends it and wherever cores go, and no life
    after the process that started it."""
    libc = ctypes.CDLL(None, use_errno=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return {"core_limit": list(resource.getrlimit(resource.RLIMIT_CORE)),
            "not_dumpable": libc.prctl(4, 0, 0, 0, 0) == 0,  # PR_SET_DUMPABLE
            "dies_with_parent": libc.prctl(1, int(signal.SIGKILL), 0, 0, 0) == 0}  # PR_SET_PDEATHSIG


class Stopped(Exception):
    """This process was told to end. It has no process of a case any more."""


TOLD = []


def stop_on_signals():
    """A signal that tells this process to end is put down in `TOLD` and does nothing
    else, wherever it arrives: `supervise` looks there, and ends in order."""
    for number in STOPS:
        signal.signal(number, lambda number, frame: TOLD.append(number))


def supervise(arguments, limit, log_cap=2 ** 20, grace=10):
    """Runs a command in a process group of its own and returns what it wrote, its status
    and what was wrong with how it ran: no end within `limit` seconds, or more than
    `log_cap` bytes written, on both of its streams together. What it wrote is kept in
    memory up to `log_cap` bytes in all and nowhere else. However this ends, the whole group is ended and the process reaped
    first: it is asked to end and, `grace` seconds later, made to. Once this process has
    been told to end, that is how this ends, with `Stopped`, and nothing more is started."""
    if TOLD:
        raise Stopped(TOLD[0])
    child = subprocess.Popen(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    kept, lock, flooded, problems = {"out": bytearray(), "err": bytearray()}, threading.Lock(), threading.Event(), []

    def drain(name, pipe):
        for chunk in iter(lambda: pipe.read1(65536), b""):
            with lock:
                room = log_cap - len(kept["out"]) - len(kept["err"])
                kept[name] += chunk[:room]
            if len(chunk) > room:
                flooded.set()

    readers = [threading.Thread(target=drain, args=pair, daemon=True) for pair in (("out", child.stdout), ("err", child.stderr))]
    deadline = time.monotonic() + limit
    try:
        for reader in readers:
            reader.start()
        while child.poll() is None and not problems and not TOLD:
            if time.monotonic() > deadline:
                problems.append(f"the process did not end in {limit} s")
            elif flooded.is_set():
                problems.append(f"the process wrote more than {log_cap} bytes")
            else:
                time.sleep(0.05)
    finally:
        for sent, given in ((signal.SIGTERM, grace), (signal.SIGKILL, None)):
            try:
                os.killpg(child.pid, sent)
            except ProcessLookupError:
                break
            try:
                child.wait(given)
            except subprocess.TimeoutExpired:
                pass
        child.wait()
        for reader in readers:
            if reader.ident is not None:
                reader.join(10)
    if TOLD:
        raise Stopped(TOLD[0])
    if flooded.is_set() and not problems:
        problems.append(f"the process wrote more than {log_cap} bytes")
    with lock:
        output, errors = bytes(kept["out"]), bytes(kept["err"])
    return output.decode(errors="replace"), errors.decode(errors="replace"), child.returncode, problems


class Refused(Exception):
    """The device was started and is not what the process was asked to be on."""


def started(expect, facts):
    """What is wrong with the device a process has started, by what the device says of
    itself. What could not be read is wrong: a device that does not say which card it is
    is not known to be the card named."""
    problems = []
    if facts.get("allocator") != "cudaMallocAsync":
        problems.append(f"the allocator is {facts.get('allocator')!r}, not cudaMallocAsync")
    if expect["aimdo_native_sha256"] not in facts.get("natives_loaded", {}).values():
        problems.append(f"no loaded native file of dinkster-aimdo has the digest {expect['aimdo_native_sha256']}: {facts.get('natives_loaded')}")
    if facts.get("device_uuid") != expect["gpu_uuid"]:
        problems.append(f"device 0 is {facts.get('device_uuid')!r}, not {expect['gpu_uuid']}")
    return problems


class Device:
    """The model on CUDA device 0, once the gate has passed this process. What the started
    device says of itself is added to the gate's facts, and a device that is not the one
    asked for ends the case before a model is built."""

    wait = 60

    def __init__(self, expect, facts):
        import torch

        facts["allocator"] = torch.cuda.get_allocator_backend()
        if facts["allocator"] != "cudaMallocAsync":
            raise Refused([f"the allocator is {facts['allocator']!r}, not cudaMallocAsync"])
        import dinkster_aimdo.control as aimdo

        assert aimdo.init("cuda") and aimdo.init_device(0)
        folder = facts["library"]["module"] + os.sep
        with open("/proc/self/maps") as maps:
            loaded = sorted({line.split()[-1] for line in maps if line.rstrip().endswith(".so") and line.split()[-1].startswith(folder)})
        facts["natives_loaded"] = {path: digest(path) for path in loaded}
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        facts["device_uuid"] = None if uuid is None else "GPU-" + str(uuid)
        problems = started(expect, facts)
        if problems:
            raise Refused(problems)
        from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, ops

        self.device = torch.device("cuda", 0)
        cpu = torch.device("cpu")
        memory_management.aimdo_enabled = False
        layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(6)]
        memory_management.aimdo_enabled = True
        for layer in layers:
            torch.nn.init.zeros_(layer.weight)
        self.model = torch.nn.Sequential(*layers)
        self.only = [model_patcher.ModelPatcherDynamic(self.model, self.device, cpu)]
        with memory_reservations.job():
            mm.load_models_gpu([self.only[0]], memory_required=2 ** 30)
            with torch.inference_mode():
                self.model(torch.zeros(1, 8192, dtype=torch.float16, device=self.device))
            torch.cuda.synchronize(self.device)


def case_process(case, expect):
    """The process of one case. It is confined and passes the gate before it imports
    anything that could start a device, and writes one result whatever it finds."""
    confined = confine()
    # A case that hangs ends here; one that fails before it reports ends at once.
    timer = threading.Timer(300, lambda: os._exit(3))
    timer.daemon = True
    timer.start()
    inherited = dict(os.environ)
    # Set, not left to what was inherited, and before anything imports torch.
    os.environ["PYTORCH_ALLOC_CONF"] = ALLOCATOR
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    sys.path.insert(0, ROOT)
    facts = gate(expect, inherited, command, library, confined)
    seen = {"case": case, "finished": False, "gate": facts}
    if facts["ok"]:
        try:
            seen = run(case, Device(expect, facts))
            seen["gate"] = facts
        except Refused as refused:
            facts["ok"], facts["problems"] = False, list(refused.args[0])
            seen["probe_failed"] = "the gate refused this process once its device was started"
    else:
        seen["probe_failed"] = "the gate refused this process before it started a device"
    sys.stdout.write(RESULT + json.dumps(seen) + "\n")
    sys.stdout.flush()
    # Not through interpreter shutdown: a case may leave the model's pins as it broke them.
    os._exit(0)


def parse(arguments):
    """The case, for the process of one, and what every process is to be started on."""
    parser = argparse.ArgumentParser(description="Pins taken beside the finalizer of a dynamic patcher, on a device.")
    parser.add_argument("--case", choices=JUDGED + OBSERVED, help="run this case alone and write its facts; no verdict")
    parser.add_argument("--head", required=True, help="the commit the checkout is at, all 40 digits; it must be clean")
    parser.add_argument("--gpu-uuid", required=True, help="the one card of CUDA_VISIBLE_DEVICES, as nvidia-smi names it")
    parser.add_argument("--gpu-count", required=True, type=int, help="the cards of the machine, each of which must have a power limit in force")
    parser.add_argument("--power-cap-watts", required=True, type=float, help="the most any card's power limit in force may be")
    parser.add_argument("--aimdo-version", required=True, help="the version of dinkster-aimdo that is imported")
    parser.add_argument("--aimdo-native-sha256", required=True, help="the SHA-256 of its native file")
    options = vars(parser.parse_args(arguments))
    return options.pop("case"), options


def main(arguments):
    case, expect = parse(arguments)
    if case is not None:
        case_process(case, expect)
    passed_on = [value for name in expect for value in ("--" + name.replace("_", "-"), str(expect[name]))]
    report, failed = {}, 0
    try:
        for case in JUDGED + OBSERVED:
            output, errors, status, problems = supervise([sys.executable, __file__, "--case", case, *passed_on], limit=420)
            seen = read(case, output, status)
            if problems:
                seen["probe_failed"], seen["finished"] = "; ".join(problems), False
            seen["stderr_tail"] = errors[-2000:]
            verdict, against = judge(seen, expect)
            failed += verdict == "FAIL"
            report[case] = {"verdict": verdict, "rejected_for": against, "seen": seen}
            sys.stdout.write(f"{verdict} {case}" + "".join(f"\n  - {reason}" for reason in against) + "\n")
            sys.stdout.flush()
    except Stopped as stopped:
        sys.stdout.write(json.dumps(report, indent=1) + "\n")
        sys.stdout.write(f"VERDICT: FAIL (stopped by signal {stopped.args[0]} with {len(report)} of {len(JUDGED + OBSERVED)} cases run; the process of the case under way was ended and reaped)\n")
        return 2
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    sys.stdout.write(f"VERDICT: {'FAIL' if failed else 'PASS'} ({len(JUDGED) - failed} of {len(JUDGED)} judged cases pass; {', '.join(OBSERVED)} is reported and not judged)\n")
    return 1 if failed else 0


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stop_on_signals()
    sys.exit(main(sys.argv[1:]))
