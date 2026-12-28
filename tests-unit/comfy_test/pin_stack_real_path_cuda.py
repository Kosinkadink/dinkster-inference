"""A thread short of pinned memory beside the thread that makes a writable weight current,
through the real path: the model is loaded by `load_models_gpu` inside a job, and pins are
taken by `free_model_pins`.

Run alone on a disposable CUDA host with the matching Aimdo build. Synthetic weights only.

The pins of a model are a stack that one thread at a time may change, and the thread that
uses the model adds to it. `free_model_pins` asks `memory_reservations.taking_pins` before it
takes from a model, which gives no claim on a model a job other than the caller's holds or
runs. Each case runs in its own process with a time limit, on a real VBAR, real pins and a
real file. Every weight of a writable model is written and then displaced by a CUDA
allocation, so its bytes are in a dirty pin; the weight made current again is in the middle
of the stack. A second writable model that nobody uses has pins of its own.

  protected-write, protected-read
      The model's job runs it on one thread, which is stopped as it registers the weight.
      A thread with no job then takes all the pinned memory it can. It must be refused the
      claim on the job's model, call nothing on it and free nothing of it, take the idle
      model's pins, and finish while the first thread is still stopped. The weight made
      current, every weight read back, and the weight's pin or file after another
      displacement must hold the expected bytes. Once the job is over the same call takes
      the model's pins, and the file holds every weight after unloading.

  shared-write, shared-read
      Diagnostic only. Both threads are in the job's own context, where a job takes from
      its own model. The freeing thread is stopped in the flush of the weight's pin until
      the other waits for the weight, and again in the next pin's flush until the other has
      given the weight a new pin. The case reports whether the stack race was seen. Seeing
      none is not proof of protection.
"""
import contextlib
import contextvars
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("protected-write", "protected-read", "shared-write", "shared-read")
LIMIT = 120
ALL = 540

if len(sys.argv) == 1:
    began, stopped = time.time(), None
    for case in CASES:
        left = ALL - (time.time() - began)
        if left < 30:
            stopped = f"out of time before {case}"
            break
        try:
            code = subprocess.run([sys.executable, __file__, case], timeout=min(LIMIT, left)).returncode
            outcome = "returned" if code == 0 else f"died of signal {-code}" if code < 0 else "failed"
        except subprocess.TimeoutExpired:
            outcome = "did not return"
        print("PIN_STACK_REAL_PATH", case, outcome, f"{time.time() - began:.0f} s in all", flush=True)
        if outcome != "returned":
            stopped = f"{case} {outcome}"
            break
    print("PIN_STACK_REAL_PATH_STOPPED " + stopped if stopped else "PIN_STACK_REAL_PATH_DONE", flush=True)
    sys.exit(1 if stopped else 0)

kind, operation = sys.argv[1].split("-")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, model_prefetch, offloader_writeback, ops, utils

second_waits = threading.Event()


class NotifyingRLock:
    """Tells the test that the second thread waits for a weight, without timing it."""

    def __init__(self):
        self.lock = threading.RLock()

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            if threading.current_thread().name == "second":
                second_waits.set()
            self.lock.acquire()
        return self

    def __exit__(self, *exc):
        self.lock.release()


class Threading:
    Lock = threading.Lock
    RLock = NotifyingRLock


offloader_writeback.threading = Threading
memory_management.aimdo_enabled = True
device, cpu = torch.device("cuda", 0), torch.device("cpu")
M = 1024 ** 2
PAGE = 32 * M
SUBSETS = ["weights-fast", "patches-fast", "weights-loaded", "patches-loaded", "weights", "patches"]
library = Path(aimdo.__file__).parent / "aimdo.so"
seen = {"case": sys.argv[1], "device": str(device), "device_name": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "backend": torch.cuda.get_allocator_backend(), "library": str(library), "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "inference": str(Path(mm.__file__).parent), "free_at_start": torch.cuda.mem_get_info(device)[0]}


def say(stage):
    print(f"PIN_STACK_REAL_PATH {sys.argv[1]} {stage} " + json.dumps(seen), flush=True)


files = []


def writable(count, size):
    model = torch.nn.ModuleList([ops.WritableWeight((size + 123 * i + 7,), torch.uint8) for i in range(count)])
    model.comfy_writable = True
    state, file = utils.create_safetensors(model.state_dict())
    files.append(file)
    model.load_state_dict(state, assign=True)
    return model, model_patcher.ModelPatcherDynamic(model, device, cpu, fast_disk=False)


def write(layer):
    model_prefetch.pin_modules([layer], device)
    with layer.access(device) as (value, _):
        value.random_(0, 256)
        written = value.cpu()
    model_prefetch.cleanup_prefetched_modules(None, [layer])
    return written


def read(layer):
    model_prefetch.pin_modules([layer], device)
    with layer.access(device, write=False) as (value, _):
        found = value.cpu()
    model_prefetch.cleanup_prefetched_modules(None, [layer])
    return found


def pin_of(layer):
    pin = layer._pins.get(layer._pin_subset, {}).get("pin") if layer._pin_subset is not None else None
    return None if pin is None else memory_management.interpret_gathered_like([layer.weight], pin)[0]


def in_file(layer):
    found = torch.empty(layer.weight.shape, dtype=layer.weight.dtype)
    assert memory_management.read_tensor_file_slice_into(layer.weight, found)
    return found


def resident(layer):
    owner = layer._v[0]
    residency = owner.get_residency()
    start = layer._v[1] - owner.base_addr
    return all(residency[page] & 1 for page in range(start // PAGE, (start + layer._v[2] - 1) // PAGE + 1))


def displace(layer):
    """Holds the rest of the card and allocates until the layer's pages are taken."""
    free, _ = torch.cuda.mem_get_info(device)
    taken = [torch.empty(free - 256 * M, dtype=torch.uint8, device=device)]
    while resident(layer):
        assert len(taken) < 24, "allocations did not need the weight's pages"
        taken.append(torch.empty([128 * M], dtype=torch.uint8, device=device))
    del taken
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


def stacks(patcher):
    state = patcher.model.dynamic_pins[patcher.load_device]
    return {subset: len(state[subset][1]) for subset in SUBSETS if state[subset][1]}


# A model nobody uses, with pins to take.
idle, idle_patcher = writable(2, 60 * M)
mm.load_models_gpu([idle_patcher])
idle_expected = [write(layer) for layer in idle]

# The job's model.
model, patcher = writable(5, 100 * M)
names = {id(model): "job's", id(idle): "idle"}
scope, context = memory_reservations.job(), contextvars.Context()
job = context.run(scope.__enter__)
context.run(mm.load_models_gpu, [patcher])
assert patcher.load_device == device and patcher.load_device.index == 0 and idle_patcher.load_device.index == 0
expected = [context.run(write, layer) for layer in model]
index = 2
target, below = model[index], model[index - 1]
writebacks = []
writeback = ops.WritableWeight.writeback
ops.WritableWeight.writeback = lambda layer, value: (writebacks.append(layer), writeback(layer, value))[1]
displace(target)


def saved(layer, value):
    """Where a displaced weight's bytes went, as the offloader reports it."""
    facts = {"no_signature": layer._v_signature is None, "pin_subset": layer._pin_subset, "resident": resident(layer)}
    entry = layer._pins.get(layer._pin_subset, {}) if layer._pin_subset is not None else {}
    facts["has_pin"], facts["dirty"] = "pin" in entry, bool(entry.get("dirty"))
    facts["pin_equal"] = bool(torch.equal(pin_of(layer), value)) if facts["has_pin"] else None
    facts["file_equal"] = bool(torch.equal(in_file(layer), value))
    return facts


seen["setup"] = {"callbacks_in_the_allocation": len(writebacks), "target": saved(target, expected[index]), "below": saved(below, expected[index - 1])}
say("setup")
assert not writebacks, "the page-out callback ran inside the allocation"
# As the stack cases this is built from: the weight's bytes are in its dirty pin and not in the
# file, and for the shared cases the weight below it is saved to a dirty pin as well.
assert seen["setup"]["target"]["no_signature"] and seen["setup"]["target"]["dirty"] and seen["setup"]["target"]["pin_equal"] and \
    not seen["setup"]["target"]["file_equal"], "the offloader did not save the weight to its pin"
assert kind == "protected" or (seen["setup"]["below"]["no_signature"] and seen["setup"]["below"]["dirty"]), "the weight below was not saved to a pin"
# The model's next use lets its weights return to the device.
context.run(mm.load_models_gpu, [patcher])
vbar, address = target._v[0], target._v[1]
seen["job_holds_the_model"] = model in job.models
seen["pinned_before"] = {"job's": patcher.loaded_ram_size(), "idle": idle_patcher.loaded_ram_size()}
seen["stacks_before"] = {"job's": stacks(patcher), "idle": stacks(idle_patcher)}
assert seen["job_holds_the_model"] and seen["pinned_before"]["job's"] > 0

claims, calls = [], []
taking_pins = memory_reservations.taking_pins


@contextlib.contextmanager
def watched_taking_pins(asked):
    with taking_pins(asked) as taken:
        claims.append([names.get(id(asked.model), "other"), bool(taken), threading.current_thread().name])
        yield taken


memory_reservations.taking_pins = watched_taking_pins
for method in ("partially_unload_ram", "unregister_inactive_pins"):
    def watched(self, *args, _original=getattr(model_patcher.ModelPatcherDynamic, method), _method=method, **kwargs):
        calls.append([names.get(id(self.model), "other"), _method, threading.current_thread().name])
        return _original(self, *args, **kwargs)
    setattr(model_patcher.ModelPatcherDynamic, method, watched)

paused, resume = threading.Event(), threading.Event()
errors, found, freed = [], [], {}


def hold():
    paused.set()
    assert resume.wait(LIMIT / 2), "the stopped thread was not released"


def make_current():
    found.append(write(target) if operation == "write" else read(target))


def take(label):
    freed[label] = mm.free_model_pins(1e32, SUBSETS, None, None)


def run(inside, action, *args):
    def body():
        try:
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                inside.run(action, *args)
        except BaseException as error:
            errors.append(error)
    return body


def of(thread, records):
    return [record[:-1] for record in records if record[-1] == thread]


set_writeback = vbar.set_writeback
write_file = memory_management.write_tensor_file_slice

if kind == "protected":
    def watched_set_writeback(alloc, *args, **kwargs):
        if alloc == address and threading.current_thread().name == "first" and not paused.is_set():
            hold()
        set_writeback(alloc, *args, **kwargs)

    def runs():
        with memory_reservations.executing([patcher]):
            make_current()

    vbar.set_writeback = watched_set_writeback
    first = threading.Thread(target=run(context.copy(), runs), name="first", daemon=True)
    taker = threading.Thread(target=run(contextvars.Context(), take, "competing"), name="taker", daemon=True)
    first.start()
    while not paused.wait(0.05) and first.is_alive():
        pass
    seen["first_thread_stopped_in_its_registration"] = paused.is_set() and first.is_alive()
    beside = {"pinned": patcher.loaded_ram_size(), "stacks": stacks(patcher)}
    began = time.time()
    taker.start()
    taker.join(LIMIT / 4)
    seen["taker_finished"] = not taker.is_alive()
    seen["first_thread_still_stopped_then"] = paused.is_set() and first.is_alive()
    seen["taker_seconds"] = round(time.time() - began, 3)
    seen["competing"] = {"freed": freed.get("competing"), "claims": of("taker", claims), "calls": of("taker", calls),
                         "job's_before": beside, "job's_after": {"pinned": patcher.loaded_ram_size(), "stacks": stacks(patcher)},
                         "idle_pinned_after": idle_patcher.loaded_ram_size(), "idle_stacks_after": stacks(idle_patcher)}
    resume.set()
    first.join(LIMIT / 4)
    seen["errors"] = [repr(error) for error in errors]
    say("competing")
    assert not first.is_alive() and not taker.is_alive() and not errors, f"a thread did not finish cleanly: {errors}"
    assert seen["taker_finished"], "the taker waited"
    assert ["job's", False] in seen["competing"]["claims"], "the taker did not ask for the job's model"
    assert ["job's", True] not in seen["competing"]["claims"] and not [call for call in seen["competing"]["calls"] if call[0] == "job's"], "the taker reached the job's model"
    assert seen["competing"]["job's_after"] == beside, "the job's pins changed under the taker"
    assert ["idle", True] in seen["competing"]["claims"], "the taker was not given the idle model"
    if seen["pinned_before"]["idle"]:
        assert freed["competing"] > 0 and seen["competing"]["idle_pinned_after"] < seen["pinned_before"]["idle"] and not seen["competing"]["idle_stacks_after"], \
            "the taker did not take the idle model's pins"

    if operation == "write":
        expected[index] = found[0]
    seen["weight_made_current_equal"] = bool((found[0] == expected[index]).all())
    displace(target)
    assert not writebacks, "the page-out callback ran inside the allocation"
    pin = pin_of(target)
    seen["latest_bytes_reached"] = "file" if pin is None else "pin"
    seen["latest_bytes_equal"] = bool((in_file(target) == expected[index]).all()) if pin is None else \
        bool(target._pins[target._pin_subset]["dirty"] and (pin == expected[index]).all())
    seen["weights_read_back_equal"] = all(bool((context.run(read, layer) == value).all()) for layer, value in zip(model, expected))
    seen["idle_read_back_equal"] = all(bool((read(layer) == value).all()) for layer, value in zip(idle, idle_expected))
    say("bytes")
    assert seen["weight_made_current_equal"] and seen["latest_bytes_equal"] and seen["weights_read_back_equal"] and seen["idle_read_back_equal"]

    # The job over, the model is anyone's to take pins from.
    context.run(scope.__exit__, None, None, None)
    before = patcher.loaded_ram_size()
    del claims[:], calls[:]
    retry = threading.Thread(target=run(contextvars.Context(), take, "retry"), name="retry", daemon=True)
    retry.start()
    retry.join(LIMIT / 4)
    seen["retry"] = {"freed": freed.get("retry"), "claims": of("retry", claims), "calls": of("retry", calls), "job's_pinned_before": before,
                     "job's_pinned_after": patcher.loaded_ram_size(), "stacks_after": stacks(patcher), "errors": [repr(error) for error in errors]}
    say("retry")
    assert not retry.is_alive() and not errors
    assert ["job's", True] in seen["retry"]["claims"] and before > 0 and freed["retry"] > 0 and not seen["retry"]["stacks_after"], \
        "the model's pins were not taken once its job was over"

    for unloaded in (patcher, idle_patcher):
        unloaded.unpatch_model(device_to=cpu)
    seen["files_equal_after_unloading"] = all(bool((in_file(layer) == value).all()) for layers, values in ((model, expected), (idle, idle_expected))
                                              for layer, value in zip(layers, values))
    seen["pinned_after_unloading"] = patcher.loaded_ram_size() + idle_patcher.loaded_ram_size()
    seen["claims_left"] = len(memory_reservations._TAKING_PINS)
    seen["job_left"] = {str(where): amount for where, amount in job.working.items()}
    seen["resident_after_unloading"] = sum(layer._v[0].loaded_size() for layer in (target, idle[0]) if hasattr(layer, "_v"))
    say("unloaded")
    assert seen["files_equal_after_unloading"] and seen["pinned_after_unloading"] == 0 and not seen["claims_left"] and not seen["job_left"]
else:
    def watched_write_file(weight, value):
        if threading.current_thread().name == "first":
            if weight is target.weight and not paused.is_set():
                hold()
            if weight is below.weight:
                second.join(LIMIT / 4)
        write_file(weight, value)

    memory_management.write_tensor_file_slice = watched_write_file
    first = threading.Thread(target=run(context.copy(), take, "shared"), name="first", daemon=True)
    second = threading.Thread(target=run(context.copy(), make_current), name="second", daemon=True)
    first.start()
    while not paused.wait(0.05) and first.is_alive():
        pass
    seen["freeing_thread_stopped_in_the_weight's_flush"] = paused.is_set()
    second.start()
    for _ in range(LIMIT * 5):
        if second_waits.is_set() or not second.is_alive():
            break
        second.join(0.05)
    seen["second_waited_for_the_weight"] = second_waits.is_set()
    resume.set()
    for thread in (first, second):
        thread.join(LIMIT / 4)
    seen["threads_finished"] = not first.is_alive() and not second.is_alive()
    seen["shared"] = {"freed": freed.get("shared"), "claims": of("first", claims), "calls": of("first", calls), "errors": [repr(error) for error in errors]}
    seen["stack_race_seen"] = bool(errors)
    say("shared")
    assert seen["threads_finished"], "a thread did not return"

seen["cleanup"] = {}
try:
    if kind == "protected":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        seen["cleanup"] = {"free_at_end": torch.cuda.mem_get_info(device)[0], "torch_allocated": torch.cuda.memory_allocated(device),
                           "library_total": aimdo.get_total_vram_usage()}
except BaseException as error:
    seen["cleanup"]["error"] = repr(error)
say("receipt")
os._exit(0 if "error" not in seen["cleanup"] else 1)
