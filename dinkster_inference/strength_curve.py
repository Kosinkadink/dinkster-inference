"""A hook strength curve read at the sigma of every model call.

Imported hook keyframes keep a cursor and guaranteed steps. A curve is the other reading of
(percent, multiplier) points: a function of the sigma of the model call alone, selected with
the shared evaluator's control policy.
"""
import math

import torch

import dinkster_inference.hooks
from dinkster_inference.strength_schedule import StrengthValue, compile_schedule, evaluate_schedule


class StrengthCurve(dinkster_inference.hooks.HookKeyframeGroup):
    """A strength curve of (percent, multiplier) points, read at the sigma of every model call.

    A hook with this curve has its signed base strength times the curve's multiplier at
    the sigma of the model call, whatever calls came before. Each point holds from its
    percent on, the start included; the first point holds from percent 0; of points at
    one percent the last given applies; nothing is interpolated. No step is guaranteed
    and no position is kept between calls, so a sampler that returns to a higher sigma
    gets that sigma's multiplier again. Above the sigma of percent 0 the first point's
    multiplier holds as well, so a sampler that goes above it never turns on a hook whose
    curve starts at zero. A control read from the same points is 1 there.

    Keyframes added to a HookKeyframeGroup keep their cursor and their guaranteed steps.
    """

    def __init__(self, points=()):
        super().__init__()
        points = [(float(percent), float(multiplier)) for percent, multiplier in points]
        if not all(math.isfinite(value) for point in points for value in point):
            raise ValueError("Strength curve points must be finite")
        points.sort(key=lambda point: point[0])
        self.keyframes = [dinkster_inference.hooks.HookKeyframe(strength=multiplier, start_percent=0.0 if percent == points[0][0] else percent, guarantee_steps=0)
                          for percent, multiplier in points]
        self._set_first_as_current()

    def _first(self):
        # at percent 0 the last point given there applies
        at_start = [keyframe for keyframe in self.keyframes if keyframe.start_percent == self.keyframes[0].start_percent]
        return at_start[-1] if at_start else None

    def _set_first_as_current(self):
        # before any model call the strength is that of percent 0
        self._current_keyframe = self._first()

    def clone(self):
        c = StrengthCurve()
        c.keyframes = [keyframe.clone() for keyframe in self.keyframes]
        c._set_first_as_current()
        return c

    def prepare_current_keyframe(self, curr_t, transformer_options):
        """Select the multiplier of this model call's sigma, and say whether the strength in effect changed.

        The shared evaluator reads a control without reporting changes. A patcher puts a
        hook's strength on the model again only when told it changed, so the change is
        told here, also when the sigma went up. Above the sigma of percent 0 the evaluator
        selects no point, and the curve keeps the multiplier of percent 0.
        """
        if self.is_empty():
            return False
        dtype = curr_t.dtype if isinstance(curr_t, torch.Tensor) else torch.float64
        if self._compiled_schedule is None or dtype != self._comparison_key:
            self._compiled_schedule = compile_schedule([keyframe.start_t for keyframe in self.keyframes],
                                                       [StrengthValue(keyframe.strength) for keyframe in self.keyframes], dtype=dtype)
            self._comparison_key = dtype
        value = evaluate_schedule(self._compiled_schedule, float(curr_t), policy='control').value
        previous = self.strength
        self._current_keyframe = next((keyframe for keyframe, one in zip(self.keyframes, self._compiled_schedule.values) if one is value), self._first())
        return self.strength != previous
