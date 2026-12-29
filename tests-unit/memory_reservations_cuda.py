"""Jobs that overlap on a real CUDA device, each on a thread of its own.

Run alone on a device nothing else is using:

    python tests-unit/memory_reservations_cuda.py
    python tests-unit/memory_reservations_cuda.py --dynamic

Models are stacks of linear layers sized from the device's free memory, and a job's work
is one allocation of the working memory it asked for, which it says is its own. `--dynamic` runs models whose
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
import time

DYNAMIC = "--dynamic" in sys.argv
if DYNAMIC:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

if DYNAMIC:
    import dinkster_aimdo.control

    assert dinkster_aimdo.control.init("cuda") and dinkster_aimdo.control.init_device(0)

from dinkster_inference import memory_management, memory_reservations, model_base, model_management as mm, model_patcher, model_prefetch, model_state, multigpu, ops, samplers, supported_models, utils

memory_management.aimdo_enabled = DYNAMIC

GIB = 2 ** 30
LAYER = 8192 * 8192 * 2
device = torch.device("cuda", 0)
cpu = torch.device("cpu")


def patcher_of(size, dynamic=DYNAMIC):
    memory_management.aimdo_enabled = False
    layers = [ops.manual_cast.Linear(8192, 8192, bias=False, dtype=torch.float16, device=cpu) for _ in range(round(size / LAYER))]
    memory_management.aimdo_enabled = DYNAMIC
    if DYNAMIC:
        for layer in layers:
            torch.nn.init.zeros_(layer.weight)
    patcher = (model_patcher.ModelPatcherDynamic if dynamic else model_patcher.ModelPatcher)(torch.nn.Sequential(*layers), device, cpu)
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
        self.thread = threading.Thread(target=self._run, args=(in_job,), daemon=True)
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

    def end(self, error=None, wait=True):
        """Leaves the job, by `error` when given."""
        self.calls.put(error)
        if wait:
            self.thread.join()


def scratch(size):
    """Allocates `size` bytes."""
    return torch.empty(int(size), dtype=torch.uint8, device=device)


def described(refusal):
    return {"reason": refusal.reason, "device": str(refusal.device), "requested_mib": refusal.requested / 2 ** 20,
            "available_mib": refusal.available / 2 ** 20, "temporary": refusal.temporary, "message": str(refusal)}


def settle(*threads):
    for thread in threads:
        if thread.thread.is_alive():
            thread.end()
    mm.free_memory(1e30, device)
    mm.soft_empty_cache()
    assert memory_reservations._JOBS == [] and mm.current_loaded_models == []


def pressure(free, in_job):
    """Job A loads and asks for working memory; job B loads beside it; then both allocate."""
    # The second model and the working memory are more than is free together, whatever the card has.
    first, second = patcher_of(2 * GIB), patcher_of(0.6 * free)
    working = int(0.5 * free)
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
            # What A allocated stays reserved: a caller outside sees all that both asked for.
            seen["reserved_seen_outside_gib"] = memory_reservations.reserved(device) / GIB
            held.append(b.do(scratch, 1 * GIB))
        except torch.OutOfMemoryError:
            seen["first_allocated"] = False
        return seen, second
    finally:
        held.clear()
        settle(a, b)


def standing(free, report):
    """What a job reserved stands while the job lasts, beside what it has allocated."""
    first, second, third = patcher_of(1 * GIB), patcher_of(1 * GIB), patcher_of(1 * GIB)
    a, b = Thread(), Thread()
    working = int((free - 2 * GIB) / 2)
    a.do(mm.load_models_gpu, [first], memory_required=working)
    b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
    held = [a.do(scratch, working)]
    seen = {"first_working_gib": working / GIB, "reserved_gib": memory_reservations.reserved(device) / GIB,
            "free_gib": mm.get_free_memory(device) / GIB}
    assert abs(seen["reserved_gib"] - seen["first_working_gib"] - 1) < 0.01, seen
    # Nobody is told whose the tensor is. A third load would fit beside it and what B
    # reserved, and is refused: A's reservation is counted beside what A allocated.
    assert seen["free_gib"] - 1 > 1.5, seen
    try:
        mm.load_models_gpu([third], memory_required=1 * GIB)
        raise AssertionError("a load was let into memory another job reserved")
    except memory_reservations.AdmissionRefused as refusal:
        seen["refusal"] = described(refusal)
    # A fails with its tensor alive: nothing of A stays reserved, and the tensor is what the device reports.
    a.end(RuntimeError("the job failed"))
    seen["reserved_after_failure_gib"] = memory_reservations.reserved(device) / GIB
    seen["free_while_its_tensor_lives_gib"] = mm.get_free_memory(device) / GIB
    assert abs(seen["reserved_after_failure_gib"] - 1) < 0.01, seen
    mm.load_models_gpu([third], memory_required=1 * GIB)
    assert third.loaded_size() == third.model_size()
    held.clear()
    settle(a, b)
    report["standing"] = seen


SPIN = 1_500_000_000  # cycles that a kernel queued by `spin` runs for


def spin(stream=None):
    """Queues a kernel that runs for a while, on `stream` or the calling thread's."""
    with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
        torch.cuda._sleep(SPIN)


def release(report):
    """A job ends when the work it queued on the device has run, on whichever stream it
    queued it, and does not wait for a stream that is not its own."""
    free = mm.get_free_memory(device)
    seen = {}

    def claimed():
        thread = Thread()
        thread.do(lambda: memory_reservations.current().place({device: int(free - 1 * GIB)}))
        return thread

    def ended(name, a, error=None):
        """How long the job takes to end, and how long until another job is let onto the device."""
        started = time.perf_counter()
        a.end(error, wait=False)
        refused = 0
        with memory_reservations.job() as next_job:
            while True:
                try:
                    next_job.place({device: 3 * GIB})
                    break
                except memory_reservations.AdmissionRefused as refusal:
                    assert refusal.temporary
                    refused += 1
                    time.sleep(0.0005)
            admitted = (time.perf_counter() - started) * 1e3
        a.thread.join()
        torch.cuda.synchronize(device)
        seen[name] = {"next_job_admitted_after_ms": admitted, "refused_meanwhile": refused,
                      "queued_work_ran_for_ms": (time.perf_counter() - started) * 1e3}
        if error is not None:
            assert a.ended_by is error
        return seen[name]

    a = claimed()
    a.do(spin)
    owned = ended("work_on_the_job_thread_stream", a)

    a = claimed()
    a.do(spin)
    failed = ended("the_same_and_the_job_fails", a, RuntimeError("the job failed"))

    a = claimed()
    spin(torch.cuda.Stream(device))
    unrelated = ended("work_on_a_stream_that_is_not_the_job_s", a)

    a = claimed()
    peer = torch.cuda.Stream(device)
    a.do(lambda: memory_reservations.current().queues_on(peer))
    a.do(spin, peer)
    named = ended("work_on_a_stream_the_job_named", a)

    a = claimed()
    job = a.do(memory_reservations.current)

    def rank():
        with torch.cuda.stream(torch.cuda.Stream(device)), job.attach():
            spin()

    joined = threading.Thread(target=rank)
    joined.start()
    joined.join()
    attached = ended("work_of_a_thread_that_joined_and_left", a)

    a = claimed()
    offload = mm.get_offload_stream(device)
    if offload is not None:
        spin(offload)
        library = ended("work_on_a_library_offload_stream", a)
        assert library["refused_meanwhile"] > 0, seen
    else:
        a.end()

    # The job queues work for a device worker that is busy, and leaves without the result.
    # The worker gets to it 200 ms later: the work is the job's until it has run.
    a = claimed()
    pool, busy = multigpu.MultiGPUThreadPool([device]), threading.Event()
    pool.submit(device, busy.wait, 10)
    a.do(pool.submit, device, spin)
    threading.Timer(0.2, busy.set).start()
    worker = ended("work_of_a_device_worker_the_job_did_not_wait_for", a)
    pool.shutdown()
    assert worker["next_job_admitted_after_ms"] > owned["next_job_admitted_after_ms"] + 100, seen

    for waited in (owned, failed, named, attached, worker):
        assert waited["refused_meanwhile"] > 0 and waited["next_job_admitted_after_ms"] > 100, seen
    assert unrelated["next_job_admitted_after_ms"] < owned["next_job_admitted_after_ms"] / 4, seen
    assert unrelated["queued_work_ran_for_ms"] > 100, seen
    settle()
    report["release"] = seen


def forward(patcher):
    """Runs the model once, which brings a dynamic model's weights to the device."""
    with torch.inference_mode():
        patcher.model(torch.zeros(1, 8192, dtype=torch.float16, device=device))
    torch.cuda.synchronize(device)


def dynamic(free, report):
    """Weights AIMDO places come to the device as they are used and are evicted when an
    allocation needs their place. Those of a model a job runs do not give way to another
    job; after the job they do."""
    first, second = patcher_of(2 * GIB), patcher_of(2 * GIB)
    a, b = Thread(), Thread()
    working = int(free - 2.5 * GIB)
    a.do(mm.load_models_gpu, [first], memory_required=working)
    a.do(forward, first)
    assert first.loaded_size() == first.model_size()
    report["torch_counts_dynamic_weights_gib"] = torch.cuda.memory_stats(device)["active_bytes.all.current"] / GIB
    report["room_beside_a_running_model_gib"] = memory_reservations.unreserved(device) / GIB
    try:
        b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
        raise AssertionError("a job was let in where a running model's weights had to give way")
    except memory_reservations.AdmissionRefused as refusal:
        report["dynamic_refusal"] = described(refusal)
    a.end()
    assert first.loaded_size() == first.model_size()
    report["room_after_the_job_gib"] = memory_reservations.unreserved(device) / GIB
    b.do(mm.load_models_gpu, [second], memory_required=working)
    b.do(forward, second)
    held = [b.do(scratch, working)]
    report["weights_left_on_device_gib"] = (first.loaded_size() + second.loaded_size()) / GIB
    assert second.loaded_size() + first.loaded_size() < first.model_size() + second.model_size()
    held.clear()
    settle(a, b)


def beside_a_running_model(report):
    """A load beside a running dynamic model takes its room from a model nobody holds,
    and not from the running one."""
    free = mm.get_free_memory(device)
    bystander = patcher_of(3 * GIB, dynamic=False)
    mm.load_models_gpu([bystander])
    first, second = patcher_of(2 * GIB), patcher_of(1 * GIB)
    a, b = Thread(), Thread()
    a.do(mm.load_models_gpu, [first], memory_required=int(free - 6.5 * GIB))
    a.do(forward, first)
    loaded = bystander.loaded_size()
    b.do(mm.load_models_gpu, [second], memory_required=2 * GIB)
    report["unloaded_of_a_model_nobody_holds_gib"] = (loaded - bystander.loaded_size()) / GIB
    assert loaded == bystander.model_size() and bystander.loaded_size() < loaded
    assert first.loaded_size() == first.model_size()
    settle(a, b)


def writable_of(size):
    """A dynamic model whose weights are written on the device. Only its page-out callback
    saves them, to the file behind them."""
    layers = torch.nn.ModuleList([ops.WritableWeight((int(size / 6) + 123 * i + 7,), torch.uint8) for i in range(6)])
    layers.comfy_writable = True
    state, layers.backing_file = utils.create_safetensors(layers.state_dict())
    layers.load_state_dict(state, assign=True)
    return model_patcher.ModelPatcherDynamic(layers, device, cpu, fast_disk=True)


def write(patcher):
    """Writes every weight of a writable model on the device, which places its pages there."""
    for layer in patcher.model:
        model_prefetch.pin_modules([layer], device)
        with layer.access(device) as (value, _):
            value.random_(0, 256)
        model_prefetch.cleanup_prefetched_modules(None, [layer])
    torch.cuda.synchronize(device)


def left_in_place(report):
    """Pages an allocation takes are room, and pages it may leave are room only once a
    load has unloaded them. A model that is not writable gives its pages to any allocation.
    A writable model's give way where the library says that it saves them; where it says
    that it does not, or cannot say, the load unloads what it needs first. The load here
    needs more than is free, and only the other model's pages can make it up."""
    for writable in (False, True):
        free = mm.get_free_memory(device)
        bystander, loading = writable_of(3 * GIB) if writable else patcher_of(3 * GIB), patcher_of(1 * GIB)
        a, b = Thread(), Thread()
        a.do(mm.load_models_gpu, [bystander], memory_required=1 * GIB)
        a.do(write if writable else forward, bystander)
        a.end()
        placed = bystander.loaded_size()
        assert placed > 2.5 * GIB, placed
        taken = memory_reservations.evicted_on_demand(bystander)
        working = int(free - 2.5 * GIB)
        seen = {"allocations_take_it": taken, "placed_gib": placed / GIB, "working_gib": working / GIB,
                "free_before_gib": mm.get_free_memory(device) / GIB,
                "room_gib": memory_reservations.unreserved(device) / GIB,
                "room_for_a_plan_gib": memory_reservations.unreserved(device, unloadable=True) / GIB,
                "sized_from_gib": b.do(memory_reservations.spendable, device, mm.get_free_memory(device),
                                       dinkster_aimdo.model_vbar.vbars_analyze(device.index)) / GIB}
        assert taken or writable, "a model without a page-out callback always gives its pages"
        assert seen["free_before_gib"] < seen["working_gib"] < seen["room_for_a_plan_gib"], seen
        assert (seen["room_gib"] >= seen["working_gib"]) == taken, seen
        assert abs(seen["sized_from_gib"] - seen["free_before_gib"] - (seen["placed_gib"] if taken else 0)) < 0.01, seen
        b.do(mm.load_models_gpu, [loading], memory_required=working)
        seen["unloaded_by_the_load_gib"] = (placed - bystander.loaded_size()) / GIB
        seen["free_after_the_load_gib"] = mm.get_free_memory(device) / GIB
        assert (seen["free_after_the_load_gib"] >= seen["working_gib"]) == (not taken), seen
        assert (seen["unloaded_by_the_load_gib"] > 0) == (not taken), seen
        b.do(forward, loading)
        held = [b.do(scratch, working)]
        assert loading.loaded_size() == loading.model_size()
        held.clear()
        report.setdefault("left_in_place", {})["writable" if writable else "not_writable"] = seen
        settle(a, b)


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
    except memory_reservations.AdmissionRefused as refusal:
        report["kept_refusal"] = described(refusal)
    assert memory_reservations.reserved(device) == working
    b.do(lambda: memory_reservations.current().place({device: 1 * GIB}, {second: second.model_size()}))
    b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
    b.do(forward, second)
    held = [a.do(scratch, working), b.do(scratch, 1 * GIB)]
    report["kept_weights_left_on_device_gib"] = (first.loaded_size() + second.loaded_size()) / GIB
    assert first.loaded_size() == first.model_size() and second.loaded_size() == second.model_size()
    held.clear()
    settle(a, b)


def batching(report):
    """Sampling runs two conds at once where one and a half times what they need is there
    for the job: not in what another job reserved, and not in place of weights it holds."""
    first, second = patcher_of(2 * GIB), patcher_of(1.5 * GIB)
    a, b = Thread(), Thread()
    a.do(mm.load_models_gpu, [first], memory_required=1 * GIB)
    a.do(forward, first)
    free = mm.get_free_memory(device)
    model, ran = first.model, []
    model.current_patcher = first
    model.memory_required = lambda input_shape, cond_shapes={}: input_shape[0] * free / 4
    model.apply_model = lambda x, timestep, **conds: ran.append(x.shape[0]) or x
    conds = [[{"model_conds": {}, "uuid": 1}], [{"model_conds": {}, "uuid": 2}]]
    ones = torch.ones(1, device=device)

    def step():
        """One sampling step on one device and one as on several: the batches each ran, the
        memory they were sized from, and what that was without this module, in GiB."""
        seen = {}
        there = mm.get_free_memory(device)
        evicted = dinkster_aimdo.model_vbar.vbars_analyze(device.index) if DYNAMIC else 0
        for name, options, sized_from, without in (
                ("one_device", {}, first.get_free_memory(device), there + evicted),
                ("several_devices", {"multigpu_clones": {device: first}, "transformer_options": {"sample_sigmas": ones}},
                 memory_reservations.spendable(device, there), there)):
            ran.clear()
            samplers.calc_cond_batch(model, conds, torch.zeros(1, 4, 8, 8, device=device), ones, options)
            seen[name] = {"batches": list(ran), "sized_from_gib": sized_from / GIB, "without_reservations_gib": without / GIB}
        return seen

    needs = 2 * free / 4 * 1.5 / GIB
    report["batching"] = seen = {"two_at_once_need_gib": needs, "alone": a.do(step)}
    # Another job brings 1.5 GiB of weights and reserves working memory: so much that two
    # at once fit neither beside it nor, where weights are evicted, in place of its weights.
    working = int(free / 4 + 1.25 * GIB)
    b.do(mm.load_models_gpu, [second], memory_required=working)
    b.do(forward, second)
    seen["beside_a_job_that_has_not_allocated"] = a.do(step)
    held = [b.do(scratch, working)]
    seen["beside_that_job_once_it_allocated"] = a.do(step)
    held.clear()
    b.end()
    seen["after_that_job"] = a.do(step)
    for when, batches in (("alone", [2]), ("beside_a_job_that_has_not_allocated", [1, 1]),
                          ("beside_that_job_once_it_allocated", [1, 1]), ("after_that_job", [2])):
        for path in seen[when].values():
            assert path["batches"] == batches, seen
            # A job alone, before another or after it, sizes its batches as without this module.
            assert batches == [1, 1] or path["sized_from_gib"] == path["without_reservations_gib"], seen
    for name in ("one_device", "several_devices"):
        waiting = seen["beside_a_job_that_has_not_allocated"][name]
        # Without this module the step ran two at once in the memory the other job was about to allocate.
        assert waiting["without_reservations_gib"] > needs, seen
        # And had the weights the other job runs counted as giving way, in place of those.
        assert not DYNAMIC or name != "one_device" or waiting["sized_from_gib"] + second.loaded_size() / GIB > needs, seen
    settle(a, b)


def state(report):
    """A model state is not selected into a model that another job runs, and no job selects
    for an owner while another does."""
    class Values(torch.nn.Module):
        comfy_writable = DYNAMIC

        def __init__(self, before=lambda: None):
            super().__init__()
            if DYNAMIC:
                self.k = ops.WritableWeight((1024, 1024), torch.float32)
            else:
                self.register_buffer("k", torch.empty(1024, 1024))
            self.before = before

        def state_dict(self, *arguments, **named):
            before, self.before = self.before, lambda: None
            before()
            return super().state_dict(*arguments, **named)

    def refused(thread, selection, key):
        try:
            thread.do(selection.load, Values(), device)
            raise AssertionError("a state was selected under the job that runs or selects the model")
        except memory_reservations.AdmissionRefused as refusal:
            assert refusal.reason == memory_reservations.MODEL_IN_USE and refusal.temporary, refusal
            report[key] = described(refusal)

    owner = patcher_of(LAYER)
    a, b, without_job = Thread(), Thread(), Thread(in_job=False)
    selected = model_state.ModelState()
    selected.owner = owner
    # While one job is putting the first values into the owner's model, another selects none.
    reached, resume = threading.Event(), threading.Event()
    a.calls.put(lambda: selected.load(Values(lambda: (reached.set(), resume.wait(60))), device))
    assert reached.wait(60)
    other = model_state.ModelState()
    other.owner = owner
    refused(b, other, "state_refusal_while_selected")
    assert other.patcher is None
    unrelated = patcher_of(LAYER)
    b.do(mm.load_models_gpu, [unrelated])
    assert unrelated.loaded_size() > 0 or DYNAMIC
    resume.set()
    model, error = a.results.get()
    assert error is None and owner.get_attachment("model_state_model")[1] is selected.patcher, error

    earlier = selected.copy()
    a.do(selected.load, Values(), device)
    refused(b, earlier, "state_refusal")
    assert selected.tensors is None, "the running job's values were read out of the model"
    refused(without_job, selected.copy(), "state_refusal_same_values")
    a.end()
    assert b.do(earlier.load, Values(), device) is model
    b.end()
    # A caller with no job selects, and nothing is held for it afterwards.
    assert without_job.do(selected.load, Values(), device) is model and memory_reservations._JOBS == []
    selected.release()
    earlier.release()
    settle(a, b, without_job)


def sampling(report):
    """A model one job samples is sampled by no other job until that sampling is over."""
    def sampled_model():
        unet = {"image_size": 32, "in_channels": 4, "out_channels": 4, "model_channels": 128, "num_res_blocks": 2, "channel_mult": [1, 2, 4],
                "transformer_depth": [0] * 6, "transformer_depth_middle": 0, "transformer_depth_output": [0] * 9, "use_spatial_transformer": False,
                "context_dim": None, "num_heads": 1, "num_head_channels": -1, "dtype": torch.float16, "adm_in_channels": None,
                "use_linear_in_transformer": False, "legacy": False, "use_temporal_attention": False, "use_temporal_resblock": False}
        memory_management.aimdo_enabled = False
        model = model_base.BaseModel(supported_models.SD15(unet), device=cpu)
        memory_management.aimdo_enabled = DYNAMIC
        values = torch.Generator().manual_seed(1)
        for parameter in model.parameters():
            parameter.data.copy_(torch.randn(parameter.shape, generator=values) * 0.02)
        return (model_patcher.ModelPatcherDynamic if DYNAMIC else model_patcher.ModelPatcher)(model, device, cpu)

    def sample(patcher, after_step=None):
        guider = samplers.CFGGuider(patcher)
        guider.set_conds([[torch.zeros(1, 4, 8), {}]], [[torch.zeros(1, 4, 8), {}]])
        guider.set_cfg(2.0)
        noise = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(2))
        return guider.sample(noise, torch.zeros(1, 4, 32, 32), samplers.sampler_object("euler"), torch.linspace(5.0, 0.0, 9),
                             callback=after_step, disable_pbar=True, seed=1).cpu()

    def as_it_is(patcher):
        return (patcher.model.current_patcher, patcher.hook_mode, len(patcher.hook_patches), patcher.loaded_size(),
                [loaded.model for loaded in mm.current_loaded_models])

    patcher, other = sampled_model(), sampled_model()
    a, b = Thread(), Thread()
    alone = a.do(sample, patcher)
    reached, resume = threading.Event(), threading.Event()

    def held_up(step, *arguments):
        if step == 3:
            reached.set()
            assert resume.wait(120)

    a.calls.put(lambda: sample(patcher, held_up))
    assert reached.wait(120)
    before, attempts = as_it_is(patcher), []
    patched = patcher.clone()
    patched.add_object_patch("manual_cast_dtype", torch.float16)
    for name, thread, tried in (("the same patcher", b, patcher), ("a clone that leaves the model as it is", b, patcher.clone()),
                                ("a clone with another object patch", b, patched), ("a caller with no job", Thread(in_job=False), patcher.clone())):
        start = time.perf_counter()
        try:
            thread.do(sample, tried)
            raise AssertionError(f"{name} sampled a model that another job was sampling")
        except memory_reservations.AdmissionRefused as refusal:
            assert refusal.reason == memory_reservations.MODEL_IN_USE and refusal.temporary, refusal
            attempts.append({"by": name, "seconds": time.perf_counter() - start, **described(refusal)})
        assert as_it_is(patcher) == before, f"{name} changed the model or what is loaded"
        if thread is not b:
            thread.end()
    # Another model is sampled meanwhile, and the weights of this one are shared with a job that only loads it.
    independent = b.do(sample, other)
    b.do(mm.load_models_gpu, [patcher])
    assert as_it_is(patcher)[:4] == before[:4]
    resume.set()
    held, error = a.results.get()
    assert error is None, error
    retried = b.do(sample, patcher)
    report["sampling"] = {"refused": attempts, "holder_bytes_equal_alone": torch.equal(held, alone),
                          "retry_bytes_equal_alone": torch.equal(retried, alone),
                          "another_model_sampled_meanwhile": bool(independent.isfinite().all())}
    assert torch.equal(held, alone) and torch.equal(retried, alone) and independent.isfinite().all(), report["sampling"]
    settle(a, b)


def one_device(report):
    """While AIMDO places the device's memory, one job at a time uses it."""
    before, memory_reservations.ONE_JOB_PER_AIMDO_DEVICE = memory_reservations.ONE_JOB_PER_AIMDO_DEVICE, True
    try:
        first, second, resident = patcher_of(2 * GIB), patcher_of(2 * GIB), patcher_of(2 * GIB)
        mm.load_models_gpu([resident])
        rows = []
        for ending in (None, RuntimeError("the job failed"), mm.InterruptProcessingException()):
            a, b = Thread(), Thread()
            a.do(mm.load_models_gpu, [first], memory_required=1 * GIB)
            loaded = [(patcher.loaded_size(), patcher.detached) for patcher in (first, second, resident)]
            pool = multigpu.MultiGPUThreadPool([device])
            attempts = {"a load": lambda: b.do(mm.load_models_gpu, [second], memory_required=1 * GIB),
                        "a placement": lambda: b.do(lambda: memory_reservations.current().place(working={device: 1 * GIB})),
                        "an unload": lambda: b.do(mm.unload_model_and_clones, resident),
                        "work for a pool's thread": lambda: b.do(pool.submit, device, scratch, 1024),
                        "a load with no job": lambda: mm.load_models_gpu([second], memory_required=1 * GIB)}
            for name, attempt in attempts.items():
                start = time.perf_counter()
                try:
                    attempt()
                    raise AssertionError(f"{name} by another job was admitted on a device a job uses")
                except memory_reservations.AdmissionRefused as refusal:
                    assert refusal.reason == memory_reservations.DEVICE_IN_USE and refusal.temporary, refusal
                    rows.append({"attempt": name, "ending": repr(ending), "seconds": time.perf_counter() - start, **described(refusal)})
            b.do(mm.free_memory, 1e30, device)
            assert loaded == [(patcher.loaded_size(), patcher.detached) for patcher in (first, second, resident)]
            assert memory_reservations.reserved(device) > 0
            # The job goes on, on its own thread and through its pool's thread, one after the other.
            a.do(pool.submit, device, scratch, 1024)
            assert pool.get_result(device)[1] is None
            a.do(scratch, 1024)
            a.end(ending)
            b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
            b.do(pool.submit, device, scratch, 1024)
            assert pool.get_result(device)[1] is None
            pool.shutdown()
            b.end()
            mm.free_memory(1e30, device)
            mm.load_models_gpu([resident])
        report["one_job_per_device"] = rows
        settle()
    finally:
        memory_reservations.ONE_JOB_PER_AIMDO_DEVICE = before


def exhausted(report):
    """A load the device runs out of memory for is refused with the error as its cause."""
    patcher = patcher_of(4 * GIB)
    a = Thread()
    # Memory nobody reserved is taken, as another process takes it: the load is admitted and
    # the device has no room for the whole model.
    taken = scratch(mm.get_free_memory(device) - 2 * GIB)
    try:
        a.do(mm.load_models_gpu, [patcher], force_full_load=True)
        raise AssertionError("a model of 4 GiB loaded whole into 2 GiB")
    except memory_reservations.DeviceExhausted as refusal:
        assert refusal.reason == memory_reservations.EXHAUSTED and not refusal.temporary, refusal
        assert isinstance(refusal.__cause__, torch.OutOfMemoryError) and not isinstance(refusal.__cause__, memory_reservations.AdmissionRefused)
        assert mm.is_oom(refusal)
        report["exhausted"] = {**described(refusal), "cause": type(refusal.__cause__).__name__, "cause_message": str(refusal.__cause__).splitlines()[0]}
    assert patcher.loaded_size() == 0 and all(loaded.model is not patcher for loaded in mm.current_loaded_models)
    report["exhausted"]["free_after_refusal_mib"] = mm.get_free_memory(device) / 2 ** 20
    assert abs(mm.get_free_memory(device) - report["exhausted"]["available_mib"] * 2 ** 20) < 64 * 2 ** 20
    del taken
    mm.soft_empty_cache()
    a.do(mm.load_models_gpu, [patcher], force_full_load=True)
    assert patcher.loaded_size() == patcher.model_size()
    settle(a)


def main():
    free = mm.get_free_memory(device)
    assert free > 8 * GIB, "this needs a device with 8 GiB free"
    report = {"device": torch.cuda.get_device_name(device), "free_gib": free / GIB, "torch": torch.__version__}
    if DYNAMIC:
        dynamic(free, report)
        beside_a_running_model(report)
        left_in_place(report)
        keeping(report)
        batching(report)
        state(report)
        sampling(report)
        one_device(report)
        sys.stdout.write(json.dumps(report, indent=1) + "\n")
        return

    # 1. Under pressure the second job loads what leaves the first its working memory.
    alone, _ = pressure(free, in_job=False)
    assert alone["second_loaded_gib"] == alone["second_size_gib"] and not alone["first_allocated"], alone
    jobs, second = pressure(free, in_job=True)
    assert 0 < jobs["second_loaded_gib"] < jobs["second_size_gib"] and jobs["first_allocated"], jobs
    assert abs(jobs["reserved_seen_outside_gib"] - jobs["first_working_gib"] - 1) < 0.25, jobs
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
        except memory_reservations.AdmissionRefused as refusal:
            report.setdefault("refusals", []).append(described(refusal))
        assert second.loaded_size() == 0 and first.loaded_size() == first.model_size()
        a.end(ending)
        assert a.ended_by is ending and memory_reservations.reserved(device) == 0
        b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
        assert second.loaded_size() == second.model_size()
        settle(b)

    # 3. A model a job holds is not unloaded for another job's load, by a free of everything,
    # or for a caller that unloads it and its clones to change it.
    for in_job in (False, True):
        first, second = patcher_of(0.5 * free), patcher_of(0.5 * free)
        a, b = Thread(in_job), Thread(in_job)
        a.do(mm.load_models_gpu, [first], memory_required=1 * GIB)
        b.do(mm.load_models_gpu, [second], memory_required=1 * GIB)
        kept = first.loaded_size() / first.model_size()
        if in_job:
            mm.free_memory(1e30, device)
            try:
                mm.unload_model_and_clones(first.clone(), all_devices=True)
                raise AssertionError("a model was unloaded under the job that runs it")
            except memory_reservations.AdmissionRefused as refusal:
                assert refusal.reason == memory_reservations.MODEL_IN_USE, refusal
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

    # 5. What a job allocated stays reserved until the job ends.
    standing(mm.get_free_memory(device), report)

    # 6. Sampling sizes its batches without what another job reserved.
    batching(report)

    # 7. The end of a job waits for the job's own device work.
    release(report)

    # 8. A model state leaves the values of a model another job runs.
    state(report)

    # 9. A model one job samples is sampled by no other job meanwhile.
    sampling(report)

    # 10. A load the device runs out of memory for is refused, and loads when there is memory.
    exhausted(report)

    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    # The cases run two jobs on one device to check what each may reserve and load there, one
    # call at a time. One job at a time uses a device under AIMDO; `one_device` turns that on.
    # Set here and not on import: a harness that imports this for its helpers keeps the rule.
    memory_reservations.ONE_JOB_PER_AIMDO_DEVICE = False
    main()
