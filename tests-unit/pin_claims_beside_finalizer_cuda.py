"""Does the finalizer of a dynamic patcher give up the pins of its model while another
thread takes pins of the same model, on a real device with the real host buffers?

    python tests-unit/pin_claims_beside_finalizer_cuda.py last-finalizer-first|last-taker-first|last-reset|clone-finalizer-first|clone-taker-first

Run alone on a device nothing else is using, each case in a process of its own. Prints
what it saw as JSON. The model is six linear layers of 128 MiB whose weights AIMDO places;
one forward pins them. Every wait ends after a minute and the process after five.

A thread that takes pinned memory claims the pins of a model with
`memory_reservations.taking_pins`, which looks at jobs. The finalizer of the last dynamic
patcher of a model gives up the same pins and is no job. One of the two is held where its
walk of the pin stack has read the pin on top and has not taken it off, and the other
then does what it does:

last-finalizer-first   the only patcher goes while nobody uses the model; a thread short of
                       pinned memory evicts the size of one pin meanwhile
last-taker-first       the only patcher goes while a run of the model stands, so its work
                       waits; the run is over without anyone saying, a thread evicts, and
                       another looks for the work of patchers that have gone. The run is
                       stood in for: `_run_by_a_job` answers for it
last-reset             as last-finalizer-first, with what a reset and the end of a job do
                       in place of the eviction
clone-finalizer-first  a clone goes beside the patcher that stays, which gives up no pin;
clone-taker-first      the control: the pins stay whole in either order

`overlap` in the output says whether both were at the pins of the model at once.
"""
import gc
import json
import logging
import os
from pathlib import Path
import sys
import threading

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
case = sys.argv[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, ops, patcher_extension, pinned_memory

threading.Timer(300, lambda: os._exit(3)).start()
device, cpu = torch.device("cuda", 0), torch.device("cpu")
GIB, WAIT = 2 ** 30, 60
SUBSETS = ["weights-fast", "patches-fast", "weights-loaded", "patches-loaded", "weights", "patches"]  # as the finalizer walks them
failures = []


class Keep(logging.Handler):
    def emit(self, record):
        if record.exc_info is not None:
            failures.append({"logged": record.getMessage(), "error": repr(record.exc_info[1])})


logging.getLogger().addHandler(Keep(level=logging.WARNING))

memory_management.aimdo_enabled = False
layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(6)]
memory_management.aimdo_enabled = True
for layer in layers:
    torch.nn.init.zeros_(layer.weight)
model = torch.nn.Sequential(*layers)
# The only name of the patcher: a thread that clears the list lets it go.
only = [model_patcher.ModelPatcherDynamic(model, device, cpu)]

with memory_reservations.job():
    mm.load_models_gpu([only[0]], memory_required=1 * GIB)
    with torch.inference_mode():
        model(torch.zeros(1, 8192, dtype=torch.float16, device=device))
    torch.cuda.synchronize(device)


def pins():
    """For each subset with pins: the layers that are pinned, the pins on the stack, the
    layers pinned with their pin off the stack, and the bytes of the buffer and of what is
    registered."""
    found = {}
    for subset in SUBSETS:
        hostbuf, stack, _, registered, *_ = model.dynamic_pins[device][subset]
        stacked = [module for module, _ in stack]
        pinned = [layer for layer in model if "pin" in layer.__dict__.get("_pins", {}).get(subset, {})]
        if stacked or pinned:
            found[subset] = {"pinned": len(pinned), "stacked": len(stacked),
                             "pinned_off_the_stack": sum(all(layer is not other for other in stacked) for layer in pinned),
                             "buffer_bytes": hostbuf.size, "registered_bytes": registered[0]}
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
        return "nothing" if patcher is None else "a patcher that stays" if any(patcher is other for other in only) else "a patcher that has gone"

    return [kind(loaded.model) for loaded in mm.current_loaded_models]


def evict(seen, size):
    try:
        seen["evicted_bytes"] = mm.free_model_pins(size, SUBSETS, None, None)
    except Exception as error:
        seen["eviction_failed"] = repr(error)


def reset(seen):
    """What a reset does for pins, and the end of a job after it."""
    found = [loaded.model for loaded in mm.current_loaded_models]
    with mm.RESET_LOCK:
        mm.RESET_PINS.update({id(patcher.model): patcher for patcher in found if patcher is not None and patcher.is_dynamic()})
    del found
    seen["put_down_for_a_reset"] = len(mm.RESET_PINS)
    try:
        mm.reclaim_reset_pins([model])
    except Exception as error:
        seen["reset_failed"] = repr(error)
    seen["reset_took_the_pins"] = seen["put_down_for_a_reset"] > 0 and not mm.RESET_PINS


def dropped(patchers):
    def drop():
        patchers.clear()
        gc.collect()

    return threading.Thread(target=drop)


def held_at_a_pin(who):
    """Holds the thread `who()` up in `flush_pin`, the first time it calls it."""
    reached, resume, flush = threading.Event(), threading.Event(), pinned_memory.flush_pin

    def held_up(module, module_pin):
        if threading.current_thread() is who() and not reached.is_set():
            reached.set()
            resume.wait(WAIT)
        return flush(module, module_pin)

    pinned_memory.flush_pin = held_up
    return reached, resume


seen = {"case": case, "library": aimdo.__file__, "pins_after_the_forward": pins(), "top_pin_bytes": top_pin(),
        "total_pinned_bytes": mm.TOTAL_PINNED_MEMORY}
if not seen["pins_after_the_forward"]:
    seen["verdict"] = "the forward pinned nothing: there is nothing to probe"
elif case in ("last-finalizer-first", "last-reset"):
    dropping = dropped(only)
    reached, resume = held_at_a_pin(lambda: dropping)
    dropping.start()
    seen["finalizer_reached_a_pin"] = reached.wait(WAIT)
    seen["loaded_models_name"] = named()
    before = pins()
    if case == "last-reset":
        reset(seen)
    else:
        evict(seen, seen["top_pin_bytes"])
    seen["pins_meanwhile"] = pins()
    seen["overlap"] = seen["finalizer_reached_a_pin"] and (seen["pins_meanwhile"] != before or seen.get("reset_took_the_pins", False))
    resume.set()
    dropping.join(WAIT)
    seen["finalizer_finished"] = not dropping.is_alive()
elif case == "last-taker-first":
    running, run_by_a_job = [True], memory_reservations._run_by_a_job
    memory_reservations._run_by_a_job = lambda module: running[0] or run_by_a_job(module)
    dropping = dropped(only)
    dropping.start()
    dropping.join(WAIT)
    seen["work_waited_for_the_run"] = not dropping.is_alive() and pins() == seen["pins_after_the_forward"]
    seen["loaded_models_name"] = named()
    running[0] = False
    taker = threading.Thread(target=evict, args=(seen, seen["top_pin_bytes"]))
    reached, resume = held_at_a_pin(lambda: taker)
    taker.start()
    while taker.is_alive() and not reached.wait(0.01):
        pass
    seen["taker_reached_a_pin"] = reached.is_set()
    before = pins()
    memory_reservations.settle()
    seen["pins_meanwhile"] = pins()
    seen["overlap"] = seen["taker_reached_a_pin"] and seen["pins_meanwhile"] != before
    resume.set()
    taker.join(WAIT)
    seen["taker_finished"] = not taker.is_alive()
    memory_reservations.settle()
elif case in ("clone-finalizer-first", "clone-taker-first"):
    going = [only[0].clone()]
    at_work, go_on = threading.Event(), threading.Event()

    def at_the_detach(*arguments):
        if threading.current_thread() is dropping and not at_work.is_set():
            at_work.set()
            go_on.wait(WAIT)

    going[0].add_callback_with_key(patcher_extension.CallbacksMP.ON_DETACH, "probe", at_the_detach)
    dropping = dropped(going)
    taker = threading.Thread(target=evict, args=(seen, seen["top_pin_bytes"]))
    reached, resume = held_at_a_pin(lambda: taker)
    if case == "clone-finalizer-first":
        dropping.start()
        seen["finalizer_reached_the_detach"] = at_work.wait(WAIT)
        evict(seen, seen["top_pin_bytes"])
    else:
        taker.start()
        seen["taker_reached_a_pin"] = reached.wait(WAIT)
        go_on.set()
        dropping.start()
        dropping.join(WAIT)
    seen["pins_meanwhile"] = pins()
    go_on.set()
    resume.set()
    for thread in (dropping, taker):
        if thread.ident is not None:
            thread.join(WAIT)
    seen["threads_finished"] = not dropping.is_alive() and not taker.is_alive()
    memory_reservations.settle()
else:
    raise SystemExit(f"unknown case {case}")

seen["pins_at_the_end"] = pins()
seen["total_pinned_bytes_at_the_end"] = mm.TOTAL_PINNED_MEMORY
seen["pins_left_off_the_stack"] = sum(subset["pinned_off_the_stack"] for subset in seen["pins_at_the_end"].values())
seen["failures_logged"] = failures
seen["claims_left"] = len(memory_reservations._TAKING_PINS)
sys.stdout.write(json.dumps(seen, indent=1) + "\n")
sys.stdout.flush()
os._exit(0)
