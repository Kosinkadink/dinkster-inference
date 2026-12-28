"""Per-call window geometry and bounded use of the existing device worker pool."""

from collections import deque
from contextlib import closing
from dataclasses import dataclass

import torch

from dinkster_inference import memory_reservations


@dataclass(frozen=True)
class WindowAxisMapping:
    axis: str
    dim: int
    indices: tuple[int, ...]
    full_length: int
    input_frame_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class WindowMapping:
    """Window-input coordinates for one modality, before CFG and regional crops.

    Unlisted axes retain their original order. ``dim=0`` temporal mappings
    describe batch-axis frames; other temporal dims remain inside each batch.
    The sampler supplies the actual CFG chunk order in cond_or_uncond. Its
    per-chunk regional crop offsets are not part of this window mapping.
    """

    full_shape: tuple[int, ...]
    axes: tuple[WindowAxisMapping, ...]


def copy_window_value(value, device):
    """Copy window-local payloads before ordinary CFG concatenates them.

    Ordinary CFG does not perform the worker path's device conversion. Move
    every conditioning payload, not only tensors that matched a window axis.
    Copy containers and tensor storage so callbacks cannot change another job's
    options or the caller's conditioning. Opaque device objects need an adapter.
    """
    from dinkster_inference.conds import CONDRegular, CONDKVCache

    if device is None:
        return value

    def local(value):
        if isinstance(value, torch.Tensor):
            return value.to(device=device, copy=True)
        if isinstance(value, CONDKVCache):
            raise ValueError("Window workers require a device-local KV-cache adapter")
        if isinstance(value, CONDRegular):
            return value._copy_with(local(value.cond))
        if isinstance(value, dict):
            return {key: local(item) for key, item in value.items()}
        if isinstance(value, list):
            return [local(item) for item in value]
        if isinstance(value, tuple):
            return tuple(local(item) for item in value)
        if hasattr(value, "to"):
            raise ValueError("Window workers require an adapter for mutable device objects")
        return value

    return local(value)


def prepare_window_control(control, device=None):
    """Select a complete prewired worker chain without changing source links."""
    if device is None:
        return control
    device = torch.device(device)
    selected = control.get_instance_for_device(device)
    source, current = control, selected
    while source is not None or current is not None:
        if source is None or current is None or source.get_instance_for_device(device) is not current:
            raise ValueError("Window workers require a complete device-local control chain")
        load_device = getattr(current, "load_device", None)
        if load_device is None:
            raise ValueError("Window worker controls must declare their load_device")
        load_device = torch.device(load_device)
        same_cpu = load_device.type == device.type == "cpu"
        if (load_device != device and not same_cpu) or current.get_instance_for_device(device) is not current:
            raise ValueError("Window workers require a complete device-local control chain")
        source = getattr(source, "previous_controlnet", None)
        current = getattr(current, "previous_controlnet", None)
    return selected


def close_plans(value):
    """Release prepared conditioning payloads after their workers have drained."""
    from dinkster_inference.samplers import PreparedCondBatch

    if isinstance(value, PreparedCondBatch):
        value.close()
    elif isinstance(value, dict):
        for item in value.values():
            close_plans(item)
    elif isinstance(value, (tuple, list, deque)):
        for item in value:
            close_plans(item)


def ordered_device_jobs(pool, devices, jobs, evaluate, *, prepare=None, cleanup=None):
    """Evaluate lazy jobs as ``evaluate(device, job)`` on existing pool workers.

    Yield in submission order, with at most one outstanding job or result per
    device. The caller owns the pool, payload preparation, and result assembly,
    and must use contextlib.closing when it may stop consuming early. Closing
    or failing drains submitted work before returning; it does not cancel it.
    Each bounded round prepares every job on the caller before enqueue, then
    collects every result before yielding or preparing another round. Thus
    preparation and result assembly do not overlap workers on source devices.
    When supplied, ``prepare(device, job)`` returns worker-local payloads.
    CUDA events order preparation, evaluation and consumption across their
    actual streams; allocator records keep tensors alive on consuming streams.
    When supplied, cleanup(payload) releases every returned preparation payload
    after its round drains, including unsubmitted payloads on failure. Preparation
    owns partial state when it raises before returning a payload.
    Tensor references are snapshotted before submission and retained until drain,
    independently of an evaluator consuming a mutable conditioning plan.
    """
    from dinkster_inference.conds import CONDRegular
    from dinkster_inference.samplers import PreparedCondBatch

    devices = tuple(devices)
    if not devices or len(set(devices)) != len(devices) or not set(devices).issubset(pool.devices):
        raise ValueError("Ordered jobs require distinct eligible pool devices")
    jobs = iter(jobs)
    pending = deque()
    exhausted = object()

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, CONDRegular):
            yield from tensors(value.cond)
        elif isinstance(value, PreparedCondBatch):
            yield from tensors((value.x_in, value.timestep, value.model_options, value.batches))
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)

    def record_tensors(value, stream):
        for tensor in tensors(value):
            if tensor.device == stream.device:
                tensor.record_stream(stream)

    def evaluate_ready(device, payload, ready):
        job, snapshot = payload
        try:
            for stream in memory_reservations.thread_streams([device]).values():
                for event in ready:
                    stream.wait_event(event)
                record_tensors(snapshot, stream)
            result = evaluate(device, job)
            return result, memory_reservations.marked(memory_reservations.thread_streams([device]))
        finally:
            job = snapshot = None

    batch = deque()
    results = deque()
    prepared = deque()
    submitted = []
    calls = {}

    def cleanup_round():
        error = None
        while prepared:
            payload = prepared.popleft()
            try:
                close_plans(payload)
                if cleanup is not None:
                    cleanup(payload)
            except BaseException as failure:
                error = error or failure
            finally:
                payload = None
        if error is not None:
            raise error

    try:
        while True:
            for device in devices:
                job = next(jobs, exhausted)
                if job is exhausted:
                    break
                job = prepare(device, job) if prepare is not None else job
                prepared.append(job)
                batch.append((device, job))
            del job
            if not batch:
                return
            while batch:
                device, job = batch.popleft()
                ready = memory_reservations.marked(memory_reservations.thread_streams([device]))
                # Worker decorators may retain their arguments in tracebacks.
                # Clear this envelope after drain without changing caller payloads.
                payload = [job, tuple(tensors(job))]
                submitted.append(payload)
                calls[device] = (evaluate_ready, device, payload, ready)
                del payload
                del job
            pool.submit_each(calls)
            pending.extend(calls)
            calls.clear()
            while pending:
                device = pending.popleft()
                completed, error = pool.get_result(device)
                if error is not None:
                    raise error
                result, ready = completed
                for stream in memory_reservations.thread_streams([device]).values():
                    for event in ready:
                        stream.wait_event(event)
                    record_tensors(result, stream)
                results.append(result)
                del completed, result
            cleanup_round()
            for payload in submitted:
                payload.clear()
            submitted.clear()
            payload = None
            while results:
                yield results.popleft()
    finally:
        try:
            while pending:
                pool.get_result(pending.popleft())
        finally:
            try:
                cleanup_round()
            finally:
                batch.clear()
                results.clear()
                for payload in submitted:
                    payload.clear()
                submitted.clear()
                calls.clear()
                job = completed = result = payload = None


def evaluate_window_jobs(evaluate, calc_cond_batch, model, conds, x_in, timestep,
                         enumerated_windows, model_options, *, prepare=None, **kwargs):
    """Prepare complete windows without re-entering the CFG worker pool."""
    pool = model_options.get("multigpu_thread_pool")
    clones = model_options.get("multigpu_clones")
    if pool is None or not clones:
        for window in enumerated_windows:
            yield from evaluate(calc_cond_batch, model, x_in, conds, timestep,
                                [window], model_options, **kwargs)
        return

    devices = [device for device in pool.devices if device in clones]
    if set(devices) != set(clones):
        raise ValueError("Window dispatch needs a pool worker for every model clone")
    options = {key: value for key, value in model_options.items()
               if key not in ("multigpu_clones", "multigpu_thread_pool")}

    def prepare_job(device, window):
        job_options = {**options, "transformer_options": dict(options.get("transformer_options", {}))}
        prepared = {} if prepare is None else {"prepared_windows": prepare(
            clones[device].model, x_in, conds, timestep, [window], job_options, device=device)}
        return window, job_options, prepared

    def evaluate_job(device, job):
        window, job_options, prepared = job
        return evaluate(calc_cond_batch, clones[device].model, x_in, conds,
                        timestep, [window], job_options, device=device, **kwargs, **prepared)

    with closing(ordered_device_jobs(pool, devices, enumerated_windows, evaluate_job, prepare=prepare_job)) as results:
        for result in results:
            yield from result
            del result
