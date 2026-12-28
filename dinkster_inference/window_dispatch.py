"""Per-call window geometry and bounded use of the existing device worker pool."""

from collections import deque
from dataclasses import dataclass
from functools import partial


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


def evaluate_window_jobs(evaluate, calc_cond_batch, model, conds, x_in, timestep,
                         enumerated_windows, model_options, **kwargs):
    """Yield results with at most one submitted job per existing pool device.

    Device-local evaluations must not re-enter the CFG pool they are running
    on. Drain submitted work even if evaluation or assembly raises, so the
    next call cannot consume stale results. The caller owns the pool lifetime.
    """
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
    windows = iter(enumerated_windows)
    pending = deque()

    def submit(device):
        window = next(windows, None)
        if window is None:
            return
        job_options = {**options, "transformer_options": dict(options.get("transformer_options", {}))}
        pool.submit(device, partial(evaluate, device=device, **kwargs),
                    calc_cond_batch, clones[device].model,
                    x_in, conds, timestep, [window], job_options)
        pending.append(device)

    try:
        for device in devices:
            submit(device)
        while pending:
            device = pending.popleft()
            results, error = pool.get_result(device)
            if error is not None:
                raise error
            yield from results
            del results
            submit(device)
    finally:
        while pending:
            pool.get_result(pending.popleft())
