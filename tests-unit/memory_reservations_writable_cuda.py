"""A job beside a writable model that nobody runs, on the dinkster-aimdo library, where a
CUDA allocation takes a callback-backed VBAR only once its writebacks are declared complete.
No answer is set by hand: the reservations ask the VBAR, or decide without an answer.

    python tests-unit/memory_reservations_writable_cuda.py complete|incomplete load|sized|sized-beside

Run alone on a device nothing else is using, each case in a process of its own. Prints what
it measured as JSON. With a library whose VBAR cannot say whether allocations take it, the
model's pages are left out of the room in both states.

complete    the writable model's writebacks are declared complete, as the loader leaves them
incomplete  one weight could not be registered: an allocation leaves the VBAR alone
load        a load whose working memory exceeds free memory by less than the model's pages
sized       an allocation of what batches would be sized from (`spendable`), less 256 MiB
sized-beside  the same with a second model on the device whose pages give way
"""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
mode, test = sys.argv[1], sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import dinkster_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, model_prefetch, ops, utils

memory_management.aimdo_enabled = True
device, cpu = torch.device("cuda", 0), torch.device("cpu")
GIB, M = 2 ** 30, 2 ** 20
free = mm.get_free_memory(device)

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


with memory_reservations.job():
    mm.load_models_gpu([writable], memory_required=1 * GIB)
    expected = [write(layer) for layer in model]
vbar = writable._vbar_get()
placed = vbar.loaded_size()
if mode != "complete":
    # As when one weight could not be registered: an allocation leaves this VBAR alone.
    vbar.set_writeback_complete(False)

writebacks = []
writeback = ops.WritableWeight.writeback
ops.WritableWeight.writeback = lambda layer, value: (writebacks.append(layer), writeback(layer, value))[1]

memory_management.aimdo_enabled = False
layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(8)]
memory_management.aimdo_enabled = True
for layer in layers:
    torch.nn.init.zeros_(layer.weight)
loading = model_patcher.ModelPatcherDynamic(torch.nn.Sequential(*layers), device, cpu)

working = int(free - 2.5 * GIB)
seen = {"mode": mode, "test": test, "vbar_says_allocations_take_it": vbar.evicted_by_allocations() if hasattr(vbar, "evicted_by_allocations") else None,
        "counted_as_taken": memory_reservations.evicted_on_demand(writable), "library": aimdo.__file__, "device": torch.cuda.get_device_name(device), "free_at_start_gib": free / GIB,
        "writable_placed_gib": placed / GIB, "working_gib": working / GIB,
        "free_before_gib": mm.get_free_memory(device) / GIB,
        "room_gib": memory_reservations.unreserved(device) / GIB,
        "room_for_a_plan_gib": memory_reservations.unreserved(device, unloadable=True) / GIB}
if test in ("sized", "sized-beside"):
    import dinkster_aimdo.model_vbar

    with memory_reservations.job():
        if test == "sized-beside":
            mm.load_models_gpu([loading], memory_required=1 * GIB)
            with torch.inference_mode():
                loading.model(torch.zeros(1, 8192, dtype=torch.float16, device=device))
            torch.cuda.synchronize(device)
            beside = loading._vbar_get().loaded_size()
            seen["placed_beside_gib"] = beside / GIB
        now = mm.get_free_memory(device)
        counted = dinkster_aimdo.model_vbar.vbars_analyze(device.index)
        sized = memory_reservations.spendable(device, now, counted)
        seen["free_gib"], seen["library_counts_gib"], seen["sized_from_gib"] = now / GIB, counted / GIB, sized / GIB
        try:
            held = torch.empty(int(sized - 256 * M), dtype=torch.uint8, device=device)
            seen["allocation_of_that"] = "succeeded"
        except torch.OutOfMemoryError:
            held = None
            seen["allocation_of_that"] = "out of memory"
        seen["taken_by_the_allocation_gib"] = (placed - vbar.loaded_size()) / GIB
        if test == "sized-beside":
            seen["taken_from_the_model_beside_gib"] = (beside - loading._vbar_get().loaded_size()) / GIB
        seen["callbacks_in_the_allocation"] = len(writebacks)
        del held
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    seen["values_read_back_equal"] = all(bool((read(layer) == value).all()) for layer, value in zip(model, expected))
    sys.stdout.write(json.dumps(seen, indent=1) + "\n")
    sys.stdout.flush()
    os._exit(0)

with memory_reservations.job():
    mm.load_models_gpu([loading], memory_required=working)
    seen["unloaded_by_the_load_gib"] = (placed - vbar.loaded_size()) / GIB
    seen["callbacks_in_the_load"] = len(writebacks)
    seen["free_after_the_load_gib"] = mm.get_free_memory(device) / GIB
    with torch.inference_mode():
        loading.model(torch.zeros(1, 8192, dtype=torch.float16, device=device))
    torch.cuda.synchronize(device)
    before = vbar.loaded_size()
    try:
        held = torch.empty(working, dtype=torch.uint8, device=device)
        seen["allocation_of_working_memory"] = "succeeded"
    except torch.OutOfMemoryError:
        held = None
        seen["allocation_of_working_memory"] = "out of memory"
    seen["taken_by_the_allocation_gib"] = (before - vbar.loaded_size()) / GIB
    seen["callbacks_in_the_allocation"] = len(writebacks) - seen["callbacks_in_the_load"]
    seen["loading_model_kept_gib"] = loading.loaded_size() / GIB
    del held
torch.cuda.synchronize(device)
torch.cuda.empty_cache()
seen["values_read_back_equal"] = all(bool((read(layer) == value).all()) for layer, value in zip(model, expected))
sys.stdout.write(json.dumps(seen, indent=1) + "\n")
sys.stdout.flush()
os._exit(0)
