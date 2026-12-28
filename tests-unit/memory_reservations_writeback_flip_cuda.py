"""Can another job make a writable model that nobody runs stop giving its pages to CUDA
allocations, after a job was admitted with those pages counted as room?

    python tests-unit/memory_reservations_writeback_flip_cuda.py pins|pins-after-allocation|pins-during-allocation|flipped

Run alone on a device nothing else is using, each case in a process of its own, on the
dinkster-aimdo library with a VBAR that answers `evicted_by_allocations()`. Prints what it
measured as JSON.

The model is the one of memory_reservations_writable_cuda.py: six writable weights of about
500 MiB, file-backed, written on the device, its VBAR declared complete. It is unloaded once
and used again, so each weight on the device is registered to be saved into its RAM pin. A
job is admitted for working memory that only the model's pages can make up. Then:

pins                    another caller's pinning destroys the model's pins, then the job allocates
pins-after-allocation   the job allocates what takes some of the pages, the pins are destroyed,
                        and it allocates the rest
pins-during-allocation  pin destruction has looked at a weight and not yet registered it again
                        when the job's allocation, on another thread, takes that weight's pages
flipped                 the VBAR stops being complete after the admission, by hand
"""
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
from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, model_prefetch, offloader_writeback, ops, utils

memory_management.aimdo_enabled = True
device, cpu = torch.device("cuda", 0), torch.device("cpu")
GIB, M = 2 ** 30, 2 ** 20
free = mm.get_free_memory(device)
warnings = []


class Keep(logging.Handler):
    def emit(self, record):
        warnings.append(record.getMessage())


logging.getLogger().addHandler(Keep(level=logging.WARNING))

model = torch.nn.ModuleList([ops.WritableWeight((500 * M + 123 * i + 7,), torch.uint8) for i in range(6)])
model.comfy_writable = True
state, file = utils.create_safetensors(model.state_dict())
model.load_state_dict(state, assign=True)
writable = model_patcher.ModelPatcherDynamic(model, device, cpu, fast_disk=True)


def write(layer):
    model_prefetch.pin_modules([layer], device)
    with layer.access(device) as (value, _):
        value.random_(0, 256)
        written = value[:: 4099].cpu()
    model_prefetch.cleanup_prefetched_modules(None, [layer])
    return written


def read(layer):
    model_prefetch.pin_modules([layer], device)
    with layer.access(device, write=False) as (value, _):
        found = value[:: 4099].cpu()
    model_prefetch.cleanup_prefetched_modules(None, [layer])
    return found


def saved_to():
    """Where the library would save each weight: its pin's subset, "file", or None when unregistered."""
    out = []
    for layer in model:
        registered = layer.__dict__.get("_v_writeback")
        out.append(None if registered is None else (registered[2] or "file"))
    return out


with memory_reservations.job():
    mm.load_models_gpu([writable], memory_required=1 * GIB)
    expected = [write(layer) for layer in model]
vbar = writable._vbar_get()
seen_first = saved_to()
# The model is unloaded once and used again, as a cache that was offloaded and came back: the
# unload saves each weight into a RAM pin, and the weight is on the device again from there.
unloaded = vbar.free_memory(vbar.loaded_size())
with memory_reservations.job():
    mm.load_models_gpu([writable], memory_required=1 * GIB)
    back = [read(layer) for layer in model]
placed = vbar.loaded_size()

memory_management.aimdo_enabled = False
layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(8)]
memory_management.aimdo_enabled = True
for layer in layers:
    torch.nn.init.zeros_(layer.weight)
loading = model_patcher.ModelPatcherDynamic(torch.nn.Sequential(*layers), device, cpu)

working = int(free - 2.5 * GIB)
seen = {"case": case, "library": aimdo.__file__, "writable_placed_gib": placed / GIB, "working_gib": working / GIB,
        "says_allocations_take_it_at_admission": vbar.evicted_by_allocations(),
        "saved_to_after_the_first_write": seen_first, "unloaded_once_gib": unloaded / GIB,
        "read_back_equal_after_that": [bool((found == value).all()) for found, value in zip(back, expected)],
        "saved_to_at_admission": saved_to(),
        "pin_state_active": model.dynamic_pins[device]["active"], "prompt_refs": model.dynamic_pins[device]["prompt_refs"]}
held = []


def allocate(amount, name):
    before = vbar.loaded_size()
    try:
        held.append(torch.empty(int(amount), dtype=torch.uint8, device=device))
        seen[name] = "succeeded"
    except torch.OutOfMemoryError:
        seen[name] = "out of memory"
    seen[name + "_took_gib"] = (before - vbar.loaded_size()) / GIB


def destroy_pins():
    """What another caller's pinning does when registered pins are over their limit
    (ensure_pin_registerable): it destroys the fast pins of models outside the current prompt."""
    before = writable.pinned_memory_size()
    seen["max_pinned_gib"] = mm.MAX_PINNED_MEMORY / GIB
    mm.free_registrations(1e30, evict_active=True)
    if writable.pinned_memory_size() == before:
        # The tier of free_registrations that reaches this model, called directly.
        seen["tier_called_directly"] = True
        mm.free_model_pins(1e30, mm.FAST_PIN_SUBSETS, False, True)
    seen["writable_pins_destroyed_gib"] = (before - writable.pinned_memory_size()) / GIB


with memory_reservations.job():
    mm.load_models_gpu([loading], memory_required=working)
    seen["room_at_admission_gib"] = memory_reservations.unreserved(device) / GIB
    seen["unloaded_by_the_load_gib"] = (placed - vbar.loaded_size()) / GIB
    with torch.inference_mode():
        loading.model(torch.zeros(1, 8192, dtype=torch.float16, device=device))
    torch.cuda.synchronize(device)
    if case == "pins":
        destroy_pins()
        allocate(working, "allocation")
    elif case == "pins-after-allocation":
        first = mm.get_free_memory(device) + 1 * GIB
        allocate(first, "first_allocation")
        seen["saved_to_after_first_allocation"] = saved_to()
        destroy_pins()
        allocate(working - first, "second_allocation")
    elif case == "pins-during-allocation":
        reached, resume = threading.Event(), threading.Event()
        refresh = offloader_writeback._refresh

        def held_up(module, without=None):
            # Pin destruction has seen that this weight is still registered. The allocation
            # of another thread takes its pages before it is registered again.
            if module is model[0]:  # the allocation takes the model's pages from this weight on
                reached.set()
                assert resume.wait(120)
            refresh(module, without)

        offloader_writeback._refresh = held_up
        other = threading.Thread(target=destroy_pins)
        other.start()
        assert reached.wait(120)
        allocate(working, "allocation_meanwhile")
        seen["saved_to_after_allocation"] = saved_to()
        resume.set()
        other.join(120)
        offloader_writeback._refresh = refresh
        seen["pin_destruction_finished"] = not other.is_alive()
    elif case == "flipped":
        vbar.set_writeback_complete(False)
        allocate(working, "allocation")
    seen["says_allocations_take_it_after"] = vbar.evicted_by_allocations()
    seen["saved_to_after"] = saved_to()
    seen["room_after_gib"] = memory_reservations.unreserved(device) / GIB
    seen["writable_left_gib"] = vbar.loaded_size() / GIB
    held.clear()
torch.cuda.synchronize(device)
torch.cuda.empty_cache()
seen["warnings"] = [text for text in warnings if "writable" in text or "writeback" in text.lower()]
seen["values_read_back_equal"] = [bool((read(layer) == value).all()) for layer, value in zip(model, expected)]
sys.stdout.write(json.dumps(seen, indent=1) + "\n")
sys.stdout.flush()
os._exit(0)
