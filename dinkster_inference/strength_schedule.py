"""Immutable numerical schedules with explicit, sampling-job-owned hold state."""

from bisect import bisect_right
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import torch


@dataclass(frozen=True)
class StrengthValue:
    strength: float = 1.0
    weights: Mapping[str, tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self):
        strength = float(self.strength)
        if not math.isfinite(strength):
            raise ValueError('Schedule strength must be finite')
        weights = {key: tuple(float(value) for value in values) for key, values in (self.weights or {}).items()}
        if any(not math.isfinite(value) for values in weights.values() for value in values):
            raise ValueError('Schedule weights must be finite')
        object.__setattr__(self, 'strength', strength)
        object.__setattr__(self, 'weights', MappingProxyType(weights))


@dataclass(frozen=True)
class StrengthSchedule:
    boundaries: tuple[float, ...]
    values: tuple[StrengthValue, ...]
    guarantees: tuple[int, ...]


@dataclass(frozen=True)
class ScheduleState:
    index: int = 0
    used_steps: int = 0
    sigma: float | None = None
    strength: float | None = None


@dataclass(frozen=True)
class ScheduleEvaluation:
    value: StrengthValue
    state: ScheduleState | None
    changed: bool


def compile_schedule(starts: Sequence[float], values: Sequence[StrengthValue], *,
                     guarantees: Sequence[int] | None = None, dtype: torch.dtype = torch.float32) -> StrengthSchedule:
    """Compile descending sigma starts in the caller's comparison dtype.

    Callers resolve percentage conversion and value inheritance first. No
    tensors or mutable dtype caches survive compilation. Equal starts retain
    caller order. A consumer compiles once per required sampling dtype.
    """
    starts, values = tuple(starts), tuple(values)
    guarantees = (0,) * len(starts) if guarantees is None else tuple(guarantees)
    if len(starts) != len(values) or len(starts) != len(guarantees):
        raise ValueError('Schedule starts, values and guarantees must have equal lengths')
    if any(not math.isfinite(start) for start in starts):
        raise ValueError('Schedule starts must be finite')
    boundaries = tuple(-start for start in torch.tensor(starts, dtype=dtype, device='cpu').tolist())
    if any(a > b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError('Schedule sigma starts must descend')
    if any(not isinstance(count, int) or count < 0 for count in guarantees):
        raise ValueError('Schedule guarantees must be nonnegative integers')
    return StrengthSchedule(boundaries, values, guarantees)


def evaluate_schedule(schedule: StrengthSchedule, sigma: float, *, policy: Literal['control', 'hooks'],
                      state: ScheduleState | None = None, max_sigma: float | None = None) -> ScheduleEvaluation:
    """Select control values statelessly or advance explicit hook hold state.

    The caller converts sigma to a host scalar once. Hook state belongs to the
    sampling job and is advanced before dispatching replicas or windows, never
    once per residual evaluation. Frame selection is independent of this call.
    Hook changed reports effective scalar changes, not same-strength transitions.
    """
    if policy not in ('control', 'hooks'):
        raise ValueError('Schedule policy must be control or hooks')
    if not schedule.values:
        return ScheduleEvaluation(StrengthValue(), state, False)
    if policy == 'control':
        index = bisect_right(schedule.boundaries, -sigma) - 1
        value = schedule.values[index] if index >= 0 else StrengthValue()
        return ScheduleEvaluation(value, None, False)
    if max_sigma is None:
        raise ValueError('Hook scheduling requires the sampling job maximum sigma')
    state = ScheduleState() if state is None else state
    if not 0 <= state.index < len(schedule.values):
        raise ValueError('Hook state index is outside its schedule')
    if state.sigma == sigma:
        return ScheduleEvaluation(schedule.values[state.index], state, False)

    def guarantee(index):
        return 0 if -schedule.boundaries[index] > max_sigma else schedule.guarantees[index]

    index, used, strength = state.index, state.used_steps, state.strength
    if used >= guarantee(index):
        for candidate in range(index + 1, len(schedule.values)):
            if -schedule.boundaries[candidate] < sigma:
                break
            index, used, strength = candidate, 0, schedule.values[candidate].strength
            if guarantee(index) > 0:
                break
    next_state = ScheduleState(index, used + 1, sigma, strength)
    changed = schedule.values[index].strength != schedule.values[state.index].strength
    return ScheduleEvaluation(schedule.values[index], next_state, changed)


def original_frame_values(values: Sequence[float], indices: Sequence[int]) -> tuple[float, ...]:
    """Gather by caller-supplied original indices, retaining repeats and order."""
    values, indices = tuple(values), tuple(indices)
    if any(not isinstance(index, int) or index < 0 or index >= len(values) for index in indices):
        raise ValueError('Original frame index is outside the strength sequence')
    return tuple(values[index] for index in indices)
