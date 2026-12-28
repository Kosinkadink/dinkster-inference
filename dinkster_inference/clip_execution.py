"""Clone-local execution choices for ordinary Python text encoding.

Parallel execution adapters are separate compositions. Their absence must not
make an unsupported Require request silently run ordinary encoding.
"""

import copy
import functools
import logging


def preferences(clip, *, devices=None, counts=None, max_gpus=None, strategy="auto"):
    """Copy the node's request without changing shared model or patcher options."""
    exact = None
    if strategy.startswith("exact:"):
        _, value, strategy = strategy.split(":", 2)
        exact = int(value)
        if exact < 1:
            raise ValueError("CLIP exact GPU count must be positive")
    required = strategy.startswith("require:")
    if required:
        strategy = strategy.removeprefix("require:")
    if max_gpus is not None and (type(max_gpus) is not int or max_gpus < 1):
        raise ValueError("CLIP GPU count must be a positive integer")
    selected = clip.clone()
    selected._clip_execution = (
        strategy, required, exact, max_gpus,
        tuple(devices) if devices is not None else None,
        tuple(counts) if counts is not None else None,
    ) if strategy != "auto" or exact is not None else None
    return selected


def encoding(call):
    """Resolve the ordinary encoder's choices without affecting generation."""
    @functools.wraps(call)
    def run(clip, *args, **kwargs):
        request = getattr(clip, "_clip_execution", None)
        if request is not None:
            strategy, required, exact = request[:3]
            if strategy == "tp":
                reason = ("tensor parallel needs rank-local Q/K/V and MLP weights, head partitioning, "
                          "row-output reductions and rank-local loading; ordinary CLIP encoding has no such adapter")
            elif strategy == "pp":
                reason = "concurrent pipeline scheduling is not implemented"
            elif strategy == "layer_ranges":
                reason = "sequential CLIP ranges require the separately composed placement adapter"
            elif strategy == "auto":
                reason = "ordinary CLIP encoding cannot enforce an exact GPU count without an explicit placement adapter"
            else:
                reason = f"strategy {strategy!r} is not implemented for ordinary CLIP encoding"
            if required or exact is not None:
                raise RuntimeError("CLIP execution request refused: " + reason)
            logging.warning("CLIP execution preference unavailable: %s. Keeping ordinary encoding on %s.", reason, clip.patcher.load_device)
            # Scheduled encoding can call unscheduled encoding; consume the request once.
            clip = copy.copy(clip)
            clip._clip_execution = None
        if clip.cond_stage_model is not clip.patcher.model:
            clip = copy.copy(clip)
            clip.cond_stage_model = clip.patcher.model
        return call(clip, *args, **kwargs)
    return run
