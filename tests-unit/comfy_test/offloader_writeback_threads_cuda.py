"""One thread makes a writable weight current while another frees its RAM pin, on a real VBAR.

Run on a disposable CUDA host with the matching Aimdo build.

A weight whose device copy becomes current is registered with the offloader, which saves it
to the weight's RAM pin when a CUDA allocation takes its pages. Another thread that needs
pin memory for its own load redirects that registration to the backing file, flushes the pin
and frees it. Both threads register the same weight with the same VBAR, and the registration
that stands in the end must name the pin the weight has then, or the file: the offloader
would save the weight into memory nobody reads again.

Each case runs in its own process with a time limit, on a real VBAR, real pins and a real
file. Every weight of a writable model is written and then displaced by a CUDA allocation,
so its bytes are in a dirty pin. On the model's next use one thread makes one weight current
again, and the other frees that weight's pin, with one of them stopped inside its step until
the other has finished or waits for the weight:
  register-write, register-read   the first thread is stopped as it registers the weight for
                                  saving to its pin, and the second frees the pin
  release-write, release-read     the first thread is stopped as it flushes the weight's pin
                                  to the file, and the second makes the weight current
`write` gives the weight new bytes once it is current, and `read` reads the saved ones.
Afterwards a CUDA allocation takes the weight's pages again. The page-out callback must not
run inside it, the weight's latest bytes must be where the registration that stood sent
them, and the weight read back and the file after unloading must hold them.

The weight is the one pinned last, and only its pin is freed: the pins of a model are a
stack that those cases leave to one thread at a time.

  release-write-every, release-read-every   not run by default: the weight is in the middle
                                  of the stack and the first thread frees every pin
Once the first thread has freed the weight's pin it goes on to the next one, and the second,
no longer waiting, gives the weight a new pin on the same stack. No lock guards the stack:
the first thread, stopped in the next pin's flush until the second has finished, then pops
the weight's new entry in place of the one it is freeing and truncates the new pin with it.
"""
import os
from pathlib import Path
import subprocess
import sys
import threading

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("register-write", "register-read", "release-write", "release-read")
LIMIT = 180

if len(sys.argv) == 1:
    failed = []
    for case in CASES:
        try:
            code = subprocess.run([sys.executable, __file__, case], timeout=LIMIT).returncode
            outcome = "returned" if code == 0 else f"died of signal {-code}" if code < 0 else "failed"
        except subprocess.TimeoutExpired:
            outcome = "did not return"
        if outcome != "returned":
            failed.append(case)
        print("OFFLOADER_WRITEBACK_THREADS", case, outcome, flush=True)
    assert not failed, f"a weight was not kept while its pin was freed: {failed}"
    print("OFFLOADER_WRITEBACK_THREADS_PASS", flush=True)
    sys.exit(0)

held_at, operation = sys.argv[1].split("-")[:2]
every_pin = sys.argv[1].endswith("-every")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, model_patcher, model_prefetch, offloader_writeback, ops, utils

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
device = torch.device("cuda", 0)
M = 1024 ** 2
PAGE = 32 * M

model = torch.nn.ModuleList([ops.WritableWeight((100 * M + 123 * i + 7,), torch.uint8) for i in range(5)])
model.comfy_writable = True
state, file = utils.create_safetensors(model.state_dict())
model.load_state_dict(state, assign=True)
patcher = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"), fast_disk=False)
patcher.load(device)
vbar = patcher._vbar_get()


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
    residency = vbar.get_residency()
    start = layer._v[1] - vbar.base_addr
    return all(residency[page] & 1 for page in range(start // PAGE, (start + layer._v[2] - 1) // PAGE + 1))


def displace(layer):
    """Holds the rest of the card and allocates until the layer's pages are taken."""
    free, _ = torch.cuda.mem_get_info(device)
    taken = [torch.empty(free - 256 * M, dtype=torch.uint8, device=device)]
    while resident(layer):
        assert len(taken) < 8, "allocations did not need the weight's pages"
        taken.append(torch.empty([128 * M], dtype=torch.uint8, device=device))
    del taken
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


expected = [write(layer) for layer in model]
index = 2 if every_pin else len(model) - 1
target = model[index]
writebacks = []
writeback = ops.WritableWeight.writeback
ops.WritableWeight.writeback = lambda layer, value: (writebacks.append(layer), writeback(layer, value))[1]
displace(target)
assert target._v_signature is None and not writebacks, "the offloader did not save the weight"
assert target._pins[target._pin_subset]["dirty"] and torch.equal(pin_of(target), expected[index])
assert not torch.equal(in_file(target), expected[index])
assert not every_pin or (model[index - 1]._v_signature is None and model[index - 1]._pins[model[index - 1]._pin_subset]["dirty"])
address = target._v[1]
pin_ptr = pin_of(target).data_ptr()
pin_size = target._pins[target._pin_subset]["pin"].nbytes
# The model's next use lets its weights return to the device.
patcher.load(device)
assert patcher._vbar_get() is vbar

paused, resume = threading.Event(), threading.Event()
errors, destinations, found = [], {}, []


def hold():
    paused.set()
    assert resume.wait(LIMIT / 2), "the first thread was not released"


set_writeback, clear_writeback = vbar.set_writeback, vbar.clear_writeback
write_file = memory_management.write_tensor_file_slice


def watched_set_writeback(alloc, *args, **kwargs):
    if held_at == "register" and alloc == address and threading.current_thread().name == "first":
        hold()
    set_writeback(alloc, *args, **kwargs)
    destinations[alloc] = kwargs.get("host_ptr")


def watched_clear_writeback(alloc):
    clear_writeback(alloc)
    destinations.pop(alloc, None)


def watched_write_file(weight, value):
    if held_at == "release" and weight is target.weight and threading.current_thread().name == "first":
        hold()
    if every_pin and weight is model[index - 1].weight and threading.current_thread().name == "first":
        second.join(LIMIT / 4)
    write_file(weight, value)


vbar.set_writeback, vbar.clear_writeback = watched_set_writeback, watched_clear_writeback
memory_management.write_tensor_file_slice = watched_write_file


def make_current():
    found.append(write(target) if operation == "write" else read(target))


def free_pin():
    if every_pin:
        patcher.partially_unload_ram(1e32)
    else:
        assert patcher.partially_unload_ram(1) == pin_size


def run(action):
    try:
        action()
    except BaseException as error:
        errors.append(error)


first_action, second_action = (make_current, free_pin) if held_at == "register" else (free_pin, make_current)
first = threading.Thread(target=run, args=(first_action,), name="first", daemon=True)
second = threading.Thread(target=run, args=(second_action,), name="second", daemon=True)
try:
    first.start()
    while not paused.wait(0.05):
        assert first.is_alive(), f"the first thread did not reach its step: {errors or 'it finished'}"
    second.start()
    for _ in range(LIMIT * 5):
        if second_waits.is_set() or not second.is_alive():
            break
        second.join(0.05)
    waited = second_waits.is_set()
    assert waited or not second.is_alive(), "the second thread neither finished nor waited for the weight"
finally:
    resume.set()
    for thread in (first, second):
        if thread.ident is not None:
            thread.join(LIMIT / 4)
            assert not thread.is_alive()

if errors:
    raise errors[0]
if operation == "write":
    expected[index] = found[0]
# Its eviction freed the pin the weight had. Made current after that, the weight has a new one.
pin = pin_of(target)
destination = destinations.get(address)
names_freed_pin = destination is not None and (pin is None or destination != pin.data_ptr())
print(f"OFFLOADER_WRITEBACK_THREADS {sys.argv[1]}: the second thread {'waited for the weight' if waited else 'finished meanwhile'}, "
      f"the weight has {'no' if pin is None else 'a new'} pin and is registered to "
      f"{'the file' if destination is None else 'the freed pin' if names_freed_pin else 'its pin'}", flush=True)
assert address in destinations, "the weight is current and not registered"
# An allocation that saved the weight into the freed pin would kill the process.
assert not names_freed_pin, "the registration that stands names the freed pin"
assert bool((found[0] == expected[index]).all()), "the weight made current differs from what was saved"

displace(target)
assert not writebacks, "the page-out callback ran inside the allocation"
assert target._v_signature is None
if pin is None:
    assert bool((in_file(target) == expected[index]).all()), "the weight's latest bytes did not reach the file"
else:
    assert target._pins[target._pin_subset]["dirty"] and bool((pin == expected[index]).all()), "the weight's latest bytes did not reach its pin"
for layer, value in zip(model, expected):
    assert bool((read(layer) == value).all()), "a weight read back differs"
patcher.unpatch_model(device_to=torch.device("cpu"))
assert patcher.loaded_ram_size() == 0
for layer, value in zip(model, expected):
    assert bool((in_file(layer) == value).all()), "the file differs after unloading"
os._exit(0)
