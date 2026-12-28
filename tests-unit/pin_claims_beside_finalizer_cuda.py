"""Does the finalizer of a dynamic patcher give up the pins of its model while another
thread takes pins of the same model, on a real device with the real host buffers?

    python tests-unit/pin_claims_beside_finalizer_cuda.py

Run alone on a device nothing else is using. Each case runs in a process of its own, which
this one starts, reads and judges; the exit status is 0 only when every case that is judged
passes. A case alone, for its facts as JSON and no verdict:

    python tests-unit/pin_claims_beside_finalizer_cuda.py --case CASE

The model is six linear layers of 128 MiB whose weights AIMDO places; one forward pins
them. Every wait of a case ends after a minute and its process after five.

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
import contextlib
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading

JUDGED = ["last-finalizer-first", "last-taker-first", "clone-finalizer-first", "clone-taker-first"]
OBSERVED = ["last-reset"]
SUBSETS = ["weights-fast", "patches-fast", "weights-loaded", "patches-loaded", "weights", "patches"]  # as the finalizer walks them
RESULT = "PIN-CLAIMS-RESULT "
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

    def held_at_a_pin(who):
        """Holds the thread `who()` up in `flush_pin`, the first time it calls it."""
        reached, resume = threading.Event(), threading.Event()

        def held_up(module, module_pin):
            if threading.current_thread() is who() and not reached.is_set():
                reached.set()
                resume.wait(wait)
            return flush(module, module_pin)

        pinned_memory.flush_pin = held_up
        return reached, resume

    keep, flush, run_by_a_job = Keep(level=logging.WARNING), pinned_memory.flush_pin, memory_reservations._run_by_a_job
    taking_pins = memory_reservations.taking_pins
    logging.getLogger().addHandler(keep)
    try:
        memory_reservations.taking_pins = told
        seen["pins_after_the_forward"], seen["top_pin_bytes"] = pins(), top_pin()
        if case in ("last-finalizer-first", "last-reset"):
            dropping = dropped(only)
            reached, resume = held_at_a_pin(lambda: dropping)
            dropping.start()
            seen["finalizer_reached_a_pin"] = reached.wait(wait)
            seen["loaded_models_name"], seen["pins_before"] = named(), pins()
            if case == "last-reset":
                reset()
            else:
                evict()
            seen["pins_meanwhile"] = pins()
            resume.set()
            dropping.join(wait)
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
            while taker.is_alive() and not reached.wait(0.01):
                pass
            # A taker that was given no pins of the model is at none, and has finished.
            seen["taker_reached_a_pin"], seen["pins_before"] = reached.is_set(), pins()
            memory_reservations.settle()
            seen["pins_meanwhile"] = pins()
            resume.set()
            taker.join(wait)
        elif case in ("clone-finalizer-first", "clone-taker-first"):
            going, at_work, go_on = [only[0].clone()], threading.Event(), threading.Event()
            seen["clone_detached"] = False

            def at_the_detach(*arguments):
                seen["clone_detached"] = True
                if threading.current_thread() is dropping and not at_work.is_set():
                    at_work.set()
                    go_on.wait(wait)

            going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", at_the_detach)
            dropping, release = dropped(going), [go_on]
            seen["pins_before"] = pins()
            if case == "clone-finalizer-first":
                dropping.start()
                seen["finalizer_reached_the_detach"] = at_work.wait(wait)
                evict()
            else:
                taker = thread("the taker", evict)
                reached, resume = held_at_a_pin(lambda: taker)
                release.append(resume)
                taker.start()
                seen["taker_reached_a_pin"] = reached.wait(wait)
                go_on.set()
                dropping.start()
                dropping.join(wait)
            seen["pins_meanwhile"] = pins()
            for event in release:
                event.set()
            for started in threads.values():
                started.join(wait)
        else:
            raise ValueError(f"unknown case {case}")
        # Whoever looks next does the work that waited.
        memory_reservations.settle()
        seen["loaded_models_name_at_the_end"], seen["pins_at_the_end"] = named(), pins()
        seen["buffer_bytes_at_the_end"] = sum(model.dynamic_pins[device][subset][0].size for subset in SUBSETS)
        seen["registered_bytes_at_the_end"] = sum(model.dynamic_pins[device][subset][3][0] for subset in SUBSETS)
        seen["threads_unfinished"] = sorted(name for name, started in threads.items() if started.is_alive())
        seen["failures_logged"] = failures
        seen["pin_claims_left"] = len(memory_reservations._TAKING_PINS)
        seen["finalizer_work_left"] = len(memory_reservations._LEFT)
        seen["finished"] = True
    except Exception as error:
        seen["probe_failed"] = repr(error)
    finally:
        pinned_memory.flush_pin, memory_reservations._run_by_a_job, memory_reservations.taking_pins = flush, run_by_a_job, taking_pins
        logging.getLogger().removeHandler(keep)
    return seen


def judge(seen):
    """Returns "PASS" or "FAIL" and what the case is rejected for, or "OBSERVED" for a case
    that is reported and not judged. A fact the case did not report counts against it."""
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
    need(seen.get("threads_unfinished") == [], f"threads did not finish: {seen.get('threads_unfinished', 'not reported')}")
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


class Device:
    """The model on CUDA device 0, with the allocator and the library a dynamic model needs."""

    wait = 60

    def __init__(self):
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import torch
        import dinkster_aimdo.control as aimdo

        assert aimdo.init("cuda") and aimdo.init_device(0)
        from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, ops

        self.library, self.device = aimdo.__file__, torch.device("cuda", 0)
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


def main(arguments):
    if arguments[:1] == ["--case"]:
        # A case that hangs ends here; one that fails before it reports ends at once.
        timer = threading.Timer(300, lambda: os._exit(3))
        timer.daemon = True
        timer.start()
        env = Device()
        seen = run(arguments[1], env)
        seen["library"] = env.library
        sys.stdout.write(RESULT + json.dumps(seen) + "\n")
        sys.stdout.flush()
        # Not through interpreter shutdown: a case may leave the model's pins as it broke them.
        os._exit(0)
    report, failed = {}, 0
    for case in JUDGED + OBSERVED:
        try:
            done = subprocess.run([sys.executable, __file__, "--case", case], capture_output=True, text=True, timeout=420)
            seen = read(case, done.stdout, done.returncode)
            seen["stderr_tail"] = done.stderr[-2000:]
        except subprocess.TimeoutExpired:
            seen = {"case": case, "finished": False, "probe_failed": "the process did not end in 420 s"}
        verdict, against = judge(seen)
        failed += verdict == "FAIL"
        report[case] = {"verdict": verdict, "rejected_for": against, "seen": seen}
        sys.stdout.write(f"{verdict} {case}" + "".join(f"\n  - {reason}" for reason in against) + "\n")
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    sys.stdout.write(f"VERDICT: {'FAIL' if failed else 'PASS'} ({len(JUDGED) - failed} of {len(JUDGED)} judged cases pass; {', '.join(OBSERVED)} is reported and not judged)\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
