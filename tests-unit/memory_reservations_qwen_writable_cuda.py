"""A Qwen 3.5 conversation on real weights whose key-value cache, a writable model, has
another job come beside it. The cache holds the only copy of the conversation between two
turns, and the second turn must read it back as it was.

    python tests-unit/memory_reservations_qwen_writable_cuda.py CHECKPOINT between|during
        [--encoder-device N] [--job-device N] [--capacity TOKENS] [--headroom GIB]

CHECKPOINT is a Qwen 3.5 text encoder file, such as qwen3.5_2b_bf16.safetensors. Run alone
on devices nothing else is using, each case in a process of its own. Prints what it
measured as JSON and ends with a status other than 0 when a turn differs from the same
conversation generated undisturbed afterwards in the same process.

between  the first turn has ended and nobody runs the encoder or the cache when another job
         loads a model and allocates working memory that the free memory does not hold
during   the other job comes on a thread of its own while the first turn is generated: it
         asks for more than is there beside the models the turn runs and is refused, then
         for what is there

No answer is set by hand: the reservations ask the cache's VBAR whether an allocation takes
its pages, or decide without an answer. For each device the report keeps apart what a plan
made before a load can count on (`room_for_a_plan_gib`), what a load is admitted against
(`room_gib`) and what batches are sized from (`sized_from_gib`).

--encoder-device  the card of the encoder and its cache (0)
--job-device      the card the other job loads to and allocates on (the encoder's)
--capacity        tokens the cache is made for, which sets its size (131072)
--headroom        GiB the other job leaves of what a plan can count on (0.9)
"""
import argparse
import contextvars
import json
import os
from pathlib import Path
import sys
import threading

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("case", choices=["between", "during"])
parser.add_argument("--encoder-device", type=int, default=0)
parser.add_argument("--job-device", type=int)
parser.add_argument("--capacity", type=int, default=131072)
parser.add_argument("--headroom", type=float, default=0.9)
asked = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import dinkster_aimdo.control as aimdo

GIB = 2 ** 30
cpu = torch.device("cpu")
encoder_device = torch.device("cuda", asked.encoder_device)
job_device = torch.device("cuda", asked.encoder_device if asked.job_device is None else asked.job_device)
devices = sorted({encoder_device, job_device}, key=lambda device: device.index)
assert aimdo.init("cuda") and aimdo.init_devices([device.index for device in devices])  # all of them in one call
import dinkster_aimdo.model_vbar  # after the library is initialized: its modules bind it when they are imported
from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, model_state, ops, sd

# As a host does once the library is initialized: models are placed by the library.
memory_management.aimdo_enabled = True
model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic

free_at_start = {device: mm.get_free_memory(device) for device in devices}
clip = sd.load_clip([asked.checkpoint], model_options={"load_device": encoder_device})
transformer = getattr(clip.cond_stage_model, clip.cond_stage_model.clip).transformer

# The other job's model: 1 GiB that the library places as its forward uses it.
memory_management.aimdo_enabled = False
layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(8)]
memory_management.aimdo_enabled = True
for layer in layers:
    torch.nn.init.zeros_(layer.weight)
other = model_patcher.ModelPatcherDynamic(torch.nn.Sequential(*layers), job_device, cpu)

writebacks = []
writeback = ops.WritableWeight.writeback
ops.WritableWeight.writeback = lambda layer, value: (writebacks.append(layer), writeback(layer, value))[1]


def cache():
    """The patcher of the conversation's cache, which the encoder's patcher keeps."""
    attached = clip.patcher.get_attachment("model_state_model")
    return attached[1] if attached is not None else None


def placed():
    """GiB the library has on the device for each model."""
    models = {"encoder": clip.patcher, "cache": cache(), "other_job_model": other}
    return {name: patcher._vbar_get().loaded_size() / GIB if patcher is not None and patcher.loaded_size() > 0 else 0.0
            for name, patcher in models.items()}


def less(before):
    return {name: round(amount - placed()[name], 4) for name, amount in before.items()}


def rooms():
    seen = {}
    for device in devices:
        free = mm.get_free_memory(device)
        seen[str(device)] = {
            "free_gib": free / GIB,
            "room_for_a_plan_gib": memory_reservations.unreserved(device, unloadable=True) / GIB,
            "room_gib": memory_reservations.unreserved(device) / GIB,
            "sized_from_gib": memory_reservations.spendable(device, free, dinkster_aimdo.model_vbar.vbars_analyze(device.index)) / GIB,
            "reserved_by_other_jobs_gib": memory_reservations.reserved(device) / GIB,
        }
    return seen


def load_and_allocate(working):
    """One load by the other job and the allocation of the working memory it asked for."""
    seen = {"working_gib": working / GIB}
    before, callbacks = placed(), len(writebacks)
    try:
        mm.load_models_gpu([other], memory_required=working)
    except memory_reservations.AdmissionRefused as refused:
        seen["load"] = {"refused": refused.reason, "temporary": refused.temporary, "says": str(refused)}
        seen["changed_by_the_refused_load_gib"] = less(before)
        return seen
    seen["load"] = "admitted"
    # What a context without a job is told, now that this job has reserved its working memory.
    seen["devices_as_others_see_them_once_it_has_loaded"] = contextvars.Context().run(rooms)
    seen["unloaded_by_the_load_gib"] = less(before)
    seen["callbacks_in_the_load"] = len(writebacks) - callbacks
    other.model(torch.zeros(1, 8192, dtype=torch.float16, device=job_device))
    torch.cuda.synchronize(job_device)
    before, callbacks = placed(), len(writebacks)
    try:
        held = torch.empty(working, dtype=torch.uint8, device=job_device)
        seen["allocation_of_working_memory"] = "succeeded"
    except torch.OutOfMemoryError:
        held = None
        seen["allocation_of_working_memory"] = "out of memory"
    seen["taken_by_the_allocation_gib"] = less(before)
    seen["callbacks_in_the_allocation"] = len(writebacks) - callbacks
    del held
    return seen


def other_job(seen):
    with torch.inference_mode(), memory_reservations.job():
        seen["devices_as_the_other_job_sees_them"] = rooms()
        seen["placed_gib"] = placed()
        vbar = cache()._vbar_get()
        seen["cache_vbar_says_allocations_take_it"] = vbar.evicted_by_allocations() if hasattr(vbar, "evicted_by_allocations") else None
        seen["cache_counted_as_taken"] = memory_reservations.evicted_on_demand(cache())
        seen["held_by_another_job"] = {"encoder": memory_reservations.held(clip.patcher.model), "cache": memory_reservations.held(cache().model)}
        if asked.case == "during":
            # More than is there beside the models the turn runs, by half of what they have placed.
            over = memory_reservations.unreserved(job_device) + (seen["placed_gib"]["encoder"] + seen["placed_gib"]["cache"]) * GIB / 2
            seen["asks_for_more_than_is_there"] = load_and_allocate(int(over))
        working = int(memory_reservations.unreserved(job_device, unloadable=True) - asked.headroom * GIB)
        seen["asks_for_what_is_there"] = load_and_allocate(working)
    torch.cuda.synchronize(job_device)
    torch.cuda.empty_cache()


def turn(state, text, limit):
    with memory_reservations.job():
        ids = clip.generate(clip.tokenize(text), do_sample=False, max_length=limit, state=state)
    return ids[0] if ids and isinstance(ids[0], list) else ids


def conversation(seen=None):
    """Two turns. With `seen`, the other job comes as the case says, and reports there."""
    state = model_state.ModelState()
    calls, forward = [0], transformer.model.forward

    def counted(*arguments, **named):
        calls[0] += 1
        if calls[0] == 40:
            # On a thread of its own, as another prompt is: the turn goes on when it is done.
            thread = threading.Thread(target=contextvars.Context().run, args=(other_job, seen))
            thread.start()
            thread.join()
        return forward(*arguments, **named)

    if seen is not None and asked.case == "during":
        transformer.model.forward = counted
    try:
        # A long limit makes the cache as large as asked; the turn ends where the model ends it.
        first = turn(state, "Write four sentences about a lighthouse keeper who repairs clocks.", asked.capacity - 2048)
    finally:
        transformer.model.forward = forward
    if seen is not None:
        seen["cache_gib"] = cache().model_size() / GIB
        seen["cache_tokens"] = state.metadata["capacity"]
        if asked.case == "between":
            other_job(seen)
        else:
            assert calls[0] >= 40, "the first turn ended before the other job came"
    second = turn(state.copy(), "Now one more sentence about the sea.", 64)
    return first, second


with torch.inference_mode():
    seen = {"case": asked.case, "library": aimdo.__file__, "checkpoint": os.path.basename(asked.checkpoint),
            "devices": {str(device): torch.cuda.get_device_name(device) for device in devices},
            "encoder_device": str(encoder_device), "job_device": str(job_device),
            "free_at_start_gib": {str(device): free / GIB for device, free in free_at_start.items()}}
    first, second = conversation(seen)
    seen["after_the_second_turn_placed_gib"] = placed()
    undisturbed = conversation()
    seen["first_turn"] = {"tokens": len(first), "equal_to_undisturbed": first == undisturbed[0], "text": clip.decode(first)}
    seen["second_turn"] = {"tokens": len(second), "equal_to_undisturbed": second == undisturbed[1], "text": clip.decode(second)}
sys.stdout.write(json.dumps(seen, indent=1) + "\n")
sys.stdout.flush()
os._exit(0 if seen["first_turn"]["equal_to_undisturbed"] and seen["second_turn"]["equal_to_undisturbed"] else 1)
