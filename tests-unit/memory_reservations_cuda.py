"""Jobs that overlap on a real CUDA device, each on a thread of its own.

Run alone on a device nothing else is using:

    python tests-unit/memory_reservations_cuda.py
    python tests-unit/memory_reservations_cuda.py --dynamic

Models are stacks of linear layers sized from the device's free memory, and a job's work
is one allocation of the working memory it asked for. `--dynamic` runs models whose
weights AIMDO places and evicts, in a process of its own because it takes another
allocator. Prints what it measured as JSON.
"""

import contextlib
import json
import os
from pathlib import Path
import queue
import sys
import threading

DYNAMIC = "--dynamic" in sys.argv
if DYNAMIC:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

if DYNAMIC:
    import comfy_aimdo.control

    assert comfy_aimdo.control.init("cuda") and comfy_aimdo.control.init_device(0)

from dinkster_inference import memory_management, memory_reservations, model_management as mm, model_patcher, ops

memory_management.aimdo_enabled = DYNAMIC

GIB = 2 ** 30
LAYER = 8192 * 8192 * 2
device = torch.device("cuda", 0)
cpu = torch.device("cpu")


def patcher_of(size):
    memory_management.aimdo_enabled = False
    layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(round(size / LAYER))]
    memory_management.aimdo_enabled = DYNAMIC
    if DYNAMIC:
        for layer in layers:
            torch.nn.init.zeros_(layer.weight)
    patcher = (model_patcher.ModelPatcherDynamic if DYNAMIC else model_patcher.ModelPatcher)(torch.nn.Sequential(*layers), device, cpu)
    patcher.detached = 0
    detach = patcher.detach

    def counted(*arguments, **named):
        patcher.detached += 1
        return detach(*arguments, **named)

    patcher.detach = counted
    return patcher


class Thread:
    """A thread that does what it is handed, one call at a time, inside a job or not."""

    def __init__(self, in_job=True):
        self.calls, self.results = queue.Queue(), queue.Queue()
        self.thread = threading.Thread(target=self._run, args=(in_job,))
        self.thread.start()

    def _run(self, in_job):
        try:
            with memory_reservations.job() if in_job else contextlib.nullcontext():
                for call in iter(self.calls.get, None):
                    if isinstance(call, BaseException):
                        raise call
                    try:
                        self.results.put((call(), None))
                    except BaseException as error:
                        self.results.put((None, error))
        except BaseException as error:
            self.ended_by = error

    def do(self, function, *arguments, **named):
        self.calls.put(lambda: function(*arguments, **named))
        result, error = self.results.get()
        if error is not None:
            raise error
        return result

    def end(self, error=None):
        """Leaves the job, by `error` when given."""
        self.calls.put(error)
        self.thread.join()


def scratch(size):
    return torch.empty(int(size), dtype=torch.uint8, device=device)


def settle(*threads):
    for thread in threads:
        if thread.thread.is_alive():
            thread.end()
    mm.free_memory(1e30, device)
    mm.soft_empty_cache()
    assert memory_reservations._JOBS == [] and mm.current_loaded_models == []


def pressure(free, in_job):
    """Job A loads and asks for working memory; job B loads beside it; then both allocate."""
    first, second = patcher_of(2 * GIB), patcher_of(0.5 * free)
    working = int(0.4 * free)
    a, b = Thread(in_job), Thread(in_job)
    held = []
    try:
        a.do(mm.load_models_gpu, [first], memory_required=working)
        b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
        seen = {"second_loaded_gib": second.loaded_size() / GIB, "second_size_gib": second.model_size() / GIB,
                "free_after_loads_gib": mm.get_free_memory(device) / GIB, "first_working_gib": working / GIB}
        try:
            held.append(a.do(scratch, working))
            seen["first_allocated"] = True
            # What A has allocated is no longer reserved: a caller outside sees B's GiB alone.
            seen["reserved_seen_outside_gib"] = memory_reservations.reserved(device) / GIB
            seen["reserved_seen_by_second_gib"] = b.do(memory_reservations.reserved, device) / GIB
            held.append(b.do(scratch, 1 * GIB))
        except torch.OutOfMemoryError:
            seen["first_allocated"] = False
        return seen, second
    finally:
        held.clear()
        settle(a, b)


def forward(patcher):
    """Runs the model once, which brings a dynamic model's weights to the device."""
    with torch.inference_mode():
        patcher.model(torch.zeros(1, 8192, dtype=torch.float16, device=device))
    torch.cuda.synchronize(device)


def dynamic(free, report):
    """Weights AIMDO places are evicted when an allocation needs their place, so a job's
    working memory is reserved against other jobs' working memory and not their weights."""
    first, second, third = patcher_of(2 * GIB), patcher_of(2 * GIB), patcher_of(1 * GIB)
    a, b, c = Thread(), Thread(), Thread()
    working = int(free - 2.5 * GIB)
    a.do(mm.load_models_gpu, [first], memory_required=working)
    a.do(forward, first)
    assert first.loaded_size() == first.model_size()
    report["torch_counts_dynamic_weights_gib"] = torch.cuda.memory_stats(device)["active_bytes.all.current"] / GIB
    # The 2 GiB of weights leave less free than the second job's minimum beside the
    # reservation; they give way, so it has room.
    report["free_beside_reservation_gib"] = (mm.get_free_memory(device) - memory_reservations.reserved(device)) / GIB
    report["room_with_weights_evictable_gib"] = memory_reservations.unreserved(device) / GIB
    b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
    b.do(forward, second)
    held = [a.do(scratch, working), b.do(scratch, 1 * GIB)]
    report["weights_left_on_device_gib"] = (first.loaded_size() + second.loaded_size()) / GIB
    # What both allocated is theirs; a third job's working memory has nowhere to go.
    held.append(None)
    try:
        c.do(mm.load_models_gpu, [third], memory_required=2 * GIB)
        raise AssertionError("a third job loaded with no working memory left for it")
    except memory_reservations.DeviceMemoryReserved as refusal:
        report["dynamic_refusal"] = str(refusal)
    held.clear()
    settle(a, b, c)


def keeping(report):
    """Two jobs that each say what they keep on the device: the second is placed only
    where nothing of the first has to give way, and then nothing does."""
    free = mm.get_free_memory(device)
    first, second = patcher_of(2 * GIB), patcher_of(2 * GIB)
    a, b = Thread(), Thread()
    working = int(free - 5.5 * GIB)
    a.do(lambda: memory_reservations.current().place({device: working}, {first: first.model_size()}))
    a.do(mm.load_models_gpu, [first], memory_required=working)
    a.do(forward, first)
    try:
        b.do(lambda: memory_reservations.current().place({device: 2 * GIB}, {second: second.model_size()}))
        raise AssertionError("a job was placed where another job's weights had to give way")
    except memory_reservations.DeviceMemoryReserved as refusal:
        report["kept_refusal"] = str(refusal)
    assert memory_reservations.reserved(device) == working
    b.do(lambda: memory_reservations.current().place({device: 1 * GIB}, {second: second.model_size()}))
    b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
    b.do(forward, second)
    held = [a.do(scratch, working), b.do(scratch, 1 * GIB)]
    report["kept_weights_left_on_device_gib"] = (first.loaded_size() + second.loaded_size()) / GIB
    assert first.loaded_size() == first.model_size() and second.loaded_size() == second.model_size()
    held.clear()
    settle(a, b)


def main():
    free = mm.get_free_memory(device)
    assert free > 8 * GIB, "this needs a device with 8 GiB free"
    report = {"device": torch.cuda.get_device_name(device), "free_gib": free / GIB, "torch": torch.__version__}
    if DYNAMIC:
        dynamic(free, report)
        keeping(report)
        sys.stdout.write(json.dumps(report, indent=1) + "\n")
        return

    # 1. Under pressure the second job loads what leaves the first its working memory.
    alone, _ = pressure(free, in_job=False)
    assert alone["second_loaded_gib"] == alone["second_size_gib"] and not alone["first_allocated"], alone
    jobs, second = pressure(free, in_job=True)
    assert 0 < jobs["second_loaded_gib"] < jobs["second_size_gib"] and jobs["first_allocated"], jobs
    assert abs(jobs["reserved_seen_outside_gib"] - 1) < 0.25, jobs
    report["without_jobs"], report["with_jobs"] = alone, jobs
    # Both jobs are over: the next load has the device.
    mm.load_models_gpu([second], memory_required=1 * GIB)
    assert second.loaded_size() == second.model_size()
    settle()

    # 2. A job whose minimum does not fit is refused, and loads once the first job is gone,
    # whether that ended by an error or by cancellation.
    for ending in (RuntimeError("the job failed"), mm.InterruptProcessingException()):
        first, second = patcher_of(2 * GIB), patcher_of(1 * GIB)
        a, b = Thread(), Thread()
        a.do(mm.load_models_gpu, [first], memory_required=mm.get_free_memory(device) - 3 * GIB)
        try:
            b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
            raise AssertionError("the second job loaded beside a reservation that left it no room")
        except memory_reservations.DeviceMemoryReserved as refusal:
            report.setdefault("refusals", []).append(str(refusal))
        assert second.loaded_size() == 0 and first.loaded_size() == first.model_size()
        a.end(ending)
        assert a.ended_by is ending and memory_reservations.reserved(device) == 0
        b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
        assert second.loaded_size() == second.model_size()
        settle(b)

    # 3. A model a job holds is not unloaded for another job's load, or by a free of everything.
    for in_job in (False, True):
        first, second = patcher_of(0.5 * free), patcher_of(0.5 * free)
        a, b = Thread(in_job), Thread(in_job)
        a.do(mm.load_models_gpu, [first], memory_required=1 * GIB)
        b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
        kept = first.loaded_size() / first.model_size()
        if in_job:
            mm.free_memory(1e30, device)
            assert first.loaded_size() == first.model_size() and first.detached == 0
            assert next(first.model.parameters()).device == device
            assert 0 < second.loaded_size() < second.model_size()
        else:
            assert kept < 1, "the control no longer unloads the first model for the second"
        report.setdefault("first_model_kept", {})["with_jobs" if in_job else "without_jobs"] = kept
        settle(a, b)

    # 4. Two jobs that load one model, as the same patcher and as a clone, load it once.
    patcher = patcher_of(2 * GIB)
    a, b = Thread(), Thread()
    a.do(mm.load_models_gpu, [patcher], memory_required=1 * GIB)
    allocated = torch.cuda.memory_allocated(device)
    b.do(mm.load_models_gpu, [patcher], memory_required=1 * GIB)
    b.do(mm.load_models_gpu, [patcher.clone()], memory_required=1 * GIB)
    assert torch.cuda.memory_allocated(device) == allocated and patcher.detached == 0
    a.end()
    mm.free_memory(1e30, device)
    assert patcher.loaded_size() == patcher.model_size(), "the second job still runs the model"
    settle(b)
    report["shared_model_gib"] = allocated / GIB

    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
