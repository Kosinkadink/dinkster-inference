"""A CUDA allocation pages out a writable model without running Python.

Run on a disposable CUDA host with the matching Aimdo build.

PyTorch's allocator holds its mutex while the offloader makes room for an allocation. The
page-out callback of a writable model, entered there, would need the GIL, which a thread
polling torch.cuda.memory_allocated() keeps while it waits for that mutex, and a garbage
collection that is due would free a CUDA tensor into the allocator the thread is inside.
So the device copies are registered with the offloader, which saves them itself.

Each case runs in its own process with a time limit. A case writes random bytes to every
weight of a writable model, holds the rest of the card, and makes a PyTorch allocation that
only fits by taking the model's pages. The allocation must succeed without `writeback()`
running, every weight it displaced must already be saved exactly, in its RAM pin or in its
backing file, and must read back exactly, and the file must hold everything once the model
is unloaded.
  pin, file          weights that have a RAM pin when written, and weights that have none
  pin-poll, file-poll    the same while a second thread polls memory statistics
  pin-due, file-due      the same with a collection due, whose garbage owns a CUDA tensor
  released  the pins are flushed and freed after the write, so the file takes the save
  flushed   the pins are created by a flush after the write, and take a later write
  discarded the writes are discarded, so nothing is saved and the file keeps its zeros
  reloaded  the model is laid out again before anything asks what was saved: the pins
            the displaced weights went to still reach the file
  refused   one weight cannot be registered: the allocation leaves the model's pages
            alone, and fails unless the driver lends it memory the card does not have, as
            Windows does; the callback still saves everything in a VBAR call
  raced     weights changed since the last flush are saved to their pins while the pins
            are being freed: the allocation lands between the look at a weight and its
            registration to the file, as one made by another thread can. The pins reach
            the file, and allocations still take the model's remaining pages
"""
import gc
import os
from pathlib import Path
import subprocess
import sys
import threading

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
CASES = ("pin", "file", "pin-poll", "file-poll", "pin-due", "file-due", "released", "flushed", "discarded", "reloaded", "refused", "raced")
LIMIT = 180

if len(sys.argv) == 1:
    failed = []
    for case in CASES:
        try:
            outcome = "returned" if subprocess.run([sys.executable, __file__, case], timeout=LIMIT).returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            outcome = "did not return"
        if outcome != "returned":
            failed.append(case)
        print("OFFLOADER_WRITEBACK", case, outcome, flush=True)
    assert not failed, f"a CUDA allocation did not page out a writable model: {failed}"
    print("OFFLOADER_WRITEBACK_PASS", flush=True)
    sys.exit(0)

case = sys.argv[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, model_patcher, model_prefetch, ops, utils

memory_management.aimdo_enabled = True
device = torch.device("cuda", 0)
M = 1024 ** 2
PAGE = 32 * M

# Without a fast disk a weight gets its pin when it is first loaded; with one it gets none.
pinned = case.startswith("pin") or case in ("released", "reloaded", "raced")
model = torch.nn.ModuleList([ops.WritableWeight((100 * M + 123 * i + 7,), torch.uint8) for i in range(5)])
model.comfy_writable = True
state, file = utils.create_safetensors(model.state_dict())
model.load_state_dict(state, assign=True)
patcher = model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"), fast_disk=not pinned)
patcher.load(device)
vbar = patcher._vbar_get()

if case == "refused":
    set_writeback = vbar.set_writeback

    def refuse_one(alloc, *args, **kwargs):
        if alloc == model[2]._v[1]:
            raise RuntimeError("injected refusal")
        set_writeback(alloc, *args, **kwargs)

    vbar.set_writeback = refuse_one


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


class Node:
    pass


def make_collection_due():
    """Leaves an unreachable cycle that owns a CUDA tensor, and the young count past its threshold."""
    gc.collect()
    gc.disable()
    keep = [[] for _ in range(5000)]
    node = Node()
    node.me = node
    node.tensor = torch.empty(M, dtype=torch.uint8, device=device)
    del node
    return keep


expected = [write(layer) for layer in model]
assert all((pin_of(layer) is not None) == pinned for layer in model)
if case == "released":
    patcher.partially_unload_ram(1e32)
    assert patcher.loaded_ram_size() == 0
if case == "flushed":
    patcher.flush_writes()
    assert all(pin_of(layer) is not None for layer in model)
    expected = [write(layer) for layer in model]
if case == "raced":
    patcher.flush_writes()
    previous = expected
    expected = [write(layer) for layer in model]
    assert all(not torch.equal(old, new) for old, new in zip(previous, expected))
    assert all(torch.equal(in_file(layer), old) for layer, old in zip(model, previous))
    assert all(not layer._pins[layer._pin_subset]["dirty"] for layer in model)
if case == "discarded":
    patcher.discard_writes()
    expected = [torch.zeros_like(value) for value in expected]
saves_to_pin = case.startswith("pin") or case == "flushed"
checked = list(model)

writebacks = []
writeback = ops.WritableWeight.writeback
ops.WritableWeight.writeback = lambda layer, value: (writebacks.append(layer), writeback(layer, value))[1]
loaded = vbar.loaded_size()
free, _ = torch.cuda.mem_get_info(device)
held = torch.empty(free - 256 * M, dtype=torch.uint8, device=device)

if case.endswith("-poll"):
    def poll():
        # The statistics call keeps the GIL while it waits for the allocator's mutex.
        while True:
            torch.cuda.memory_allocated(device)

    threading.Thread(target=poll, daemon=True).start()

keep = make_collection_due() if case.endswith("-due") else None
gc.enable()
if case == "refused":
    try:
        taken = torch.empty([640 * M], dtype=torch.uint8, device=device)
    except torch.OutOfMemoryError:
        taken = None
    free_after, _ = torch.cuda.mem_get_info(device)
    print(f"OFFLOADER_WRITEBACK refused: allocation {'succeeded' if taken is not None else 'failed'}, model resident "
          f"{vbar.loaded_size() // M} of {loaded // M} MiB, callbacks {len(writebacks)}, card free {free // M} MiB before "
          f"the held {held.numel() // M} MiB and {free_after // M} MiB after", flush=True)
    assert vbar.loaded_size() == loaded and not writebacks, "the allocation took pages only the callback can save"
    # Only shared memory, which Windows lends a CUDA allocation the card has no room for, lets it succeed.
    assert taken is None or sys.platform == "win32", "the allocation fit without the model's pages"
    del taken
    assert not vbar.evicted_by_allocations()
    assert vbar.free_memory(loaded) == loaded
    assert len(writebacks) == len(model)
elif case == "raced":
    taken = []
    set_writeback = vbar.set_writeback

    def allocate_first(*args, **kwargs):
        vbar.set_writeback = set_writeback
        taken.append(torch.empty([640 * M], dtype=torch.uint8, device=device))
        set_writeback(*args, **kwargs)

    vbar.set_writeback = allocate_first
    patcher.partially_unload_ram(1e32)
    assert taken and vbar.loaded_size() < loaded, "the allocation did not need the model's pages"
    assert not writebacks, "the page-out callback ran inside the allocation"
    assert patcher.loaded_ram_size() == 0
    residency = vbar.get_residency()
    displaced = [layer for layer in model
                 if not all(residency[page] & 1 for page in range((layer._v[1] - vbar.base_addr) // PAGE,
                                                                (layer._v[1] - vbar.base_addr + layer._v[2] - 1) // PAGE + 1))]
    assert len(displaced) >= 3
    for layer in displaced:
        assert torch.equal(in_file(layer), expected[list(model).index(layer)]), "a pin freed during the race lost changes since the last flush"
    assert vbar.evicted_by_allocations(), "a completed save must not protect the model's remaining pages"
    del taken
else:
    # With a collection due, the list is the allocation that schedules it; no Python runs before the hook.
    taken = torch.empty([640 * M], dtype=torch.uint8, device=device)
    assert vbar.loaded_size() < loaded, "the allocation did not need the model's pages"
    assert not writebacks, "the page-out callback ran inside the allocation"
    if case == "reloaded":
        # A new layout discards the device copies that were not displaced, with the old VBAR.
        residency = vbar.get_residency()
        checked = [layer for layer in model
                   if not all(residency[page] & 1 for page in range((layer._v[1] - vbar.base_addr) // PAGE,
                                                                    (layer._v[1] - vbar.base_addr + layer._v[2] - 1) // PAGE + 1))]
        model.get_dynamic_vram__modules = lambda: [model]
        patcher.load(device)
        assert patcher._vbar_get() is not vbar
    else:
        checked = [layer for layer in model if layer._v_signature is None]
        for layer in checked:
            value = expected[list(model).index(layer)]
            if saves_to_pin:
                assert layer._pins[layer._pin_subset]["dirty"] and bool((pin_of(layer) == value).all()), "the pin differs"
            else:
                assert bool((in_file(layer) == value).all()), "the file differs"
    assert len(checked) >= 3
    del taken

del held
torch.cuda.synchronize()
torch.cuda.empty_cache()
expected = [expected[list(model).index(layer)] for layer in checked]
if case != "reloaded":  # A weight read back is current on the device again, and unloading would save it from there.
    for layer, value in zip(checked, expected):
        assert bool((read(layer) == value).all()), "a weight read back differs"
patcher.unpatch_model(device_to=torch.device("cpu"))
assert patcher.loaded_ram_size() == 0
for layer, value in zip(checked, expected):
    assert bool((in_file(layer) == value).all()), "the file differs after unloading"
os._exit(0)
