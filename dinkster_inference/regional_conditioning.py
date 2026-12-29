"""Regional conditioning on video, packed and windowed latents.

A region is a conditioning with a mask, and optionally its own hooks, beside a base
conditioning that is the default: the sampler predicts every conditioning separately
and blends the predictions by mask once per model evaluation, and the base takes what
the masks leave. Nothing here masks inside one model forward.

This module holds what that needs beyond the upstream sampler:

- masks given in picture and source-frame coordinates are mapped onto each latent
  stream, and follow the streams through context windows;
- evaluations that cannot change the result are not run: a region whose weight is zero
  everywhere, and a region whose model inputs equal another evaluation's.
"""
import math

import torch

import dinkster_inference.hooks
import dinkster_inference.utils


class StreamMasks:
    """One conditioning mask per latent stream, each with its stream's rank and a single channel."""

    def __init__(self, masks, channels):
        self.masks = masks
        self.channels = channels

    def resolved(self):
        """The mask in the shape the sampler weights the latent with, without the channel dimension."""
        if len(self.masks) == 1:
            return self.masks[0].squeeze(1)
        batch = max(mask.shape[0] for mask in self.masks)
        return torch.cat([mask.expand(batch, channels, *mask.shape[2:]).reshape(batch, -1)
                          for mask, channels in zip(self.masks, self.channels)], dim=-1)


def frame_weights(starts):
    """Per latent frame, the share each source frame has in it.

    `starts` is the source frame every latent frame starts at, plus the end of the last one.
    """
    return [[1.0 / (starts[k + 1] - starts[k]) if starts[k] <= frame < starts[k + 1] else 0.0 for frame in range(starts[-1])]
            for k in range(len(starts) - 1)]


FRAME_SPACES = (None, 'source', 'latent')


def _as_weights(mask):
    """A mask as floating-point weights, so that shares of a binary or integer mask are not rounded to its type."""
    if mask.is_complex():
        raise ValueError(f"A conditioning mask holds real weights, not {mask.dtype}.")
    return mask if mask.is_floating_point() else mask.to(torch.float32)


def _picture_mask(model, mask, shape, expand_frames, per_frame, frame_space=None):
    """`mask` as [batch, frames, height, width] mapped onto a picture stream of `shape`, as [batch, 1, *shape[2:]].

    `per_frame` says the mask's frames are weights for single frames, so one frame is not a picture for all of them.
    `frame_space` says what the mask's frames are: 'source' frames, 'latent' frames, or None to tell by their count.
    """
    if frame_space not in FRAME_SPACES:
        raise ValueError(f"A conditioning mask's frame space is 'source' or 'latent', not {frame_space!r}.")
    height, width = shape[-2], shape[-1]
    if mask.shape[-2:] == (1, 1):
        # one weight for a whole picture is that weight on every element; interpolation is off by a last place on some
        mask = mask.expand(-1, -1, height, width)
    elif mask.shape[-2:] != (height, width):
        mask = dinkster_inference.utils.common_upscale(mask, width, height, 'bilinear', 'none')
    frames = mask.shape[1]
    if len(shape) == 4:
        if frames != 1 or per_frame:
            raise ValueError(f"A conditioning mask with {frames} frames cannot weight a latent stream without frames.")
        return mask
    latent_frames = shape[2]
    if frames == 1 and not (per_frame and latent_frames != 1):
        if expand_frames:
            mask = mask.expand(-1, latent_frames, -1, -1)
    elif frame_space == 'latent' or (frame_space is None and frames == latent_frames):
        if frames != latent_frames:
            raise ValueError(f"A conditioning mask with {frames} latent frames cannot weight a latent of {latent_frames} frames. "
                             "Give one weight per latent frame or a single picture.")
    else:
        starts = model.latent_frame_starts(latent_frames)
        if frames != starts[-1]:
            # no frame of such a mask can be told to belong to a frame of the latent
            accepted = "one weight per source frame" if frame_space == 'source' else "one weight per source frame, one per latent frame,"
            raise ValueError(f"A conditioning mask with {frames} frames cannot weight a latent of {latent_frames} frames made from {starts[-1]} source frames. "
                             f"Give {accepted} or a single picture.")
        # source frames: every latent frame takes the mean of the mask over the frames it spans
        weights = torch.tensor(frame_weights(starts), dtype=mask.dtype, device=mask.device)
        mask = torch.einsum('kf,bfhw->bkhw', weights, mask)
    return mask.unsqueeze(1)


def resolve_masks(model, conditions, noise, latent_shapes, device):
    """Map conditioning masks in picture coordinates onto the latent streams being sampled.

    A mask is [height, width], [frames, height, width] or [batch, frames, height, width],
    with one frame per latent frame or one per source frame. `mask_frame_space` on the
    conditioning says which: 'source' or 'latent'. Without it a count equal to the
    latent's frames is read as latent frames and any other as source frames. It describes
    the first stream; every other stream gets weight zero, so it follows the base conditioning.
    Latents without frames, and masks that already hold one weight per element of a
    packed latent, are left to the sampler's own mask handling, where a mask's first
    dimension is the batch. A mask whose frames cannot be told to belong to frames of
    the latent raises instead of weighting every frame alike.
    """
    packed = latent_shapes is not None and len(latent_shapes) > 1
    if packed:
        shapes = [tuple(shape) for shape in latent_shapes]
    elif noise.ndim == 5:
        shapes = [tuple(noise.shape)]
    else:
        for i, cond in enumerate(conditions):
            mask = cond.get('mask', None)
            if mask is None or not cond.get('mask_per_frame', False):
                continue
            if mask.shape[0] != noise.shape[0]:
                raise ValueError(f"Frame weights for {mask.shape[0]} frames cannot weight a latent of shape {tuple(noise.shape)}: "
                                 "without a frame dimension its frames are its batch, and the counts differ.")
            if mask.shape[1:] == (1, 1):
                modified = cond.copy()
                modified['mask'] = mask.expand(-1, *noise.shape[2:])
                conditions[i] = modified
        return
    for i, cond in enumerate(conditions):
        mask = cond.get('mask', None)
        if mask is None or mask.ndim < 2 or mask.ndim > 4 or (packed and mask.shape[1:] == noise.shape[2:]):
            continue
        mask = _as_weights(mask.to(device=device))
        mask = mask.reshape((1,) * (4 - mask.ndim) + tuple(mask.shape))
        picture = _picture_mask(model, mask, shapes[0], expand_frames=packed, per_frame=cond.get('mask_per_frame', False),
                                frame_space=cond.get('mask_frame_space', None))
        others = [torch.zeros((1, 1) + shape[2:], dtype=picture.dtype, device=device) for shape in shapes[1:]]
        streams = StreamMasks((picture, *others), tuple(shape[1] for shape in shapes))
        modified = cond.copy()
        modified['mask_streams'] = streams
        if packed or mask.shape[1] != 1:
            # a single picture is left as it was given: the sampler resizes it to the same values
            modified['mask'] = streams.resolved()
        if packed:
            # a packed latent has no box to narrow the evaluation to; the mask alone weights it
            modified.pop('set_area_to_bounds', None)
        conditions[i] = modified


def window_masks(cond, window, device=None):
    """Cut a conditioning's stream masks to a context window, each stream by its own indices."""
    streams = cond.get('mask_streams', None)
    if streams is None:
        return
    masks = []
    for i, mask in enumerate(streams.masks):
        stream_window = window.get_window_for_modality(i)
        if mask.shape[stream_window.dim] > 1:
            mask = stream_window.get_tensor(mask, device)
            if getattr(stream_window, 'causal_anchor_index', None) is not None:
                # the frame put before the window only steers the model and its prediction is discarded;
                # with the weights of the window's first frame it never asks for an evaluation of its own
                mask.narrow(stream_window.dim, 0, 1).copy_(mask.narrow(stream_window.dim, 1, 1))
        else:
            mask = mask.to(device)
        masks.append(mask)
    cut = StreamMasks(tuple(masks), streams.channels)
    cond['mask_streams'] = cut
    cond['mask'] = cut.resolved()


def drop_unweighted(hooked_to_run):
    """Remove the evaluations whose weight is zero everywhere, which would cost a model call and add nothing."""
    for to_run in hooked_to_run.values():
        kept = []
        for entry in to_run:
            evaluation = entry[0]
            mult = evaluation.mult
            if torch.is_tensor(mult):
                latent = evaluation.input_x.shape
                try:
                    torch.broadcast_shapes(mult.shape, latent)
                except RuntimeError:
                    raise ValueError(f"A conditioning mask resolved to {tuple(mult.shape[2:])} cannot weight a latent of {tuple(latent[2:])}. "
                                     "Masks follow context windows, but not frames a window adds to the latent.") from None
                if not torch.any(mult):
                    continue
            elif mult == 0:
                continue
            kept.append(entry)
        to_run[:] = kept


def _active_hooks(hooks):
    """What a hook group does to a model call now: its hooks in order, without weight hooks at zero strength."""
    if hooks is None:
        return ()
    active = []
    for hook in hooks.hooks:
        if hook.hook_type == dinkster_inference.hooks.EnumHookType.Weight:
            strength = hook.strength_model
            if strength != 0:
                active.append((hook.hook_ref, strength))
        else:
            active.append((hook.hook_ref, None))
    return tuple(active)


def _same(a, b):
    """Whether two conditioning values are certain to be the same model input. Unknown kinds count as different."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if torch.is_tensor(a):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and bool(torch.equal(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(value, b[key]) for key, value in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if type(a).__eq__ is object.__eq__ and hasattr(a, '__dict__'):
        return _same(vars(a), vars(b))
    try:
        return (a == b) is True
    except Exception:
        return False


def expand_shared(followers, uuids, output, mult, area, cond_or_uncond):
    """Give every evaluation that shares a prediction its own weighted share of it.

    `followers` is what `share_evaluations` returned. Appends to `mult`, `area` and
    `cond_or_uncond` and returns the predictions with their new count.
    """
    output = list(output)
    for o in range(len(uuids)):
        for follower_mult, cond_index in followers.get(uuids[o], ()):
            output.append(output[o])
            mult.append(follower_mult)
            area.append(None)
            cond_or_uncond.append(cond_index)
    return output, len(output)


def share_evaluations(hooked_to_run):
    """Run evaluations with the same model inputs once.

    Two evaluations share a prediction when they belong to the same conditioning list,
    cover the whole latent, give the model equal conditioning and the same control, and
    their hooks act the same on this model call. That is how a region whose LoRA is at
    zero strength equals the base it was made from; its weight still counts in the blend.

    Returns the evaluations left out, as (weight, conditioning list) pairs by the uuid of
    the one that runs. It is a dict of lists of tuples and nothing else: a dispatcher that
    hands a prepared plan to a worker finds the plan's tensors by walking such containers,
    and a weight it does not find is released while the worker's use of it is still queued.
    """
    followers = {}
    running = {}
    uuids = [entry[0].uuid for to_run in hooked_to_run.values() for entry in to_run]
    for hooks, to_run in hooked_to_run.items():
        active = _active_hooks(hooks)
        kept = []
        for entry in to_run:
            evaluation, cond_index = entry
            if evaluation.area is not None or evaluation.patches is not None or uuids.count(evaluation.uuid) != 1:
                kept.append(entry)
                continue
            candidates = running.setdefault((cond_index, active, id(evaluation.control)), [])
            for leader in candidates:
                if _same(leader.conditioning, evaluation.conditioning):
                    followers.setdefault(leader.uuid, []).append((evaluation.mult, cond_index))
                    break
            else:
                candidates.append(evaluation)
                kept.append(entry)
        to_run[:] = kept
    return followers


def curve_keyframes(points):
    """Hook keyframes for a strength curve of (percent, multiplier) points.

    Each point holds from its percent on, the start included, and the first point's
    multiplier also holds before it: a curve that starts off needs a point of zero at
    percent 0. Without points the multiplier is 1. No point is guaranteed a step. A
    hook's strength is its base strength times this multiplier at the sigma of every
    model call.
    """
    points = sorted((float(percent), float(multiplier)) for percent, multiplier in points)
    if not points:
        points = [(0.0, 1.0)]
    elif points[0][0] > 0.0:
        points.insert(0, (0.0, points[0][1]))
    keyframes = dinkster_inference.hooks.HookKeyframeGroup()
    for percent, multiplier in points:
        keyframes.add(dinkster_inference.hooks.HookKeyframe(strength=multiplier, start_percent=percent, guarantee_steps=0))
    return keyframes


def regions_over_base(base, regions, shared_hooks=None):
    """A conditioning that blends regions over `base`, with `base` as the default that takes what the masks leave.

    Each region is a dict with a `mask` in picture coordinates, `frame_strengths` (one
    weight per latent frame or per source frame, as a control's frame strengths), or
    both, which multiply. It optionally has `hooks`, `strength` (a multiplier on the
    mask) and `conditioning` (the base's when absent). `shared_hooks` act on the base
    and on every region, before the region's own.

    `frame_space` says what the region's frames are: 'source' for the frames of a
    picture or video mask, 'latent' for weights indexed by latent frame. A count that
    is not that space's raises; one picture still weights every frame. Without it the
    count decides: the latent's frame count is read as latent frames, any other as
    source frames.

    A frame's weight is the share of the region's prediction in that frame, between 0
    and 1. Frame strengths, and a mask of several pictures, are weights for single
    frames: sampling raises when their count is not the latent's frames or its source
    frames (the batch, for a latent without a frame dimension).
    """
    if shared_hooks is not None:
        base = dinkster_inference.hooks.set_hooks_for_conditioning(base, shared_hooks)
    combined = []
    for region in regions:
        conditioning = region.get('conditioning', None)
        if conditioning is None:
            conditioning = base
        elif shared_hooks is not None:
            conditioning = dinkster_inference.hooks.set_hooks_for_conditioning(conditioning, shared_hooks)
        mask, strengths = region.get('mask', None), region.get('frame_strengths', None)
        if mask is not None:
            mask = _as_weights(mask)
        frame_space = region.get('frame_space', None)
        if frame_space not in FRAME_SPACES:
            raise ValueError(f"A region's frame space is 'source' or 'latent', not {frame_space!r}.")
        if strengths is not None:
            mask = _with_frame_strengths(mask, strengths)
        elif mask is None:
            raise ValueError("A region needs a mask or frame strengths.")
        placed = dinkster_inference.hooks.set_conds_props(
            [conditioning], region.get('strength', 1.0), 'default', mask=mask, hooks=region.get('hooks', None))[0]
        if strengths is not None or (mask.ndim == 3 and mask.shape[0] != 1):
            placed = [[cond, dict(options, mask_per_frame=True)] for cond, options in placed]
        if frame_space is not None:
            placed = [[cond, dict(options, mask_frame_space=frame_space)] for cond, options in placed]
        combined.extend(placed)
    return dinkster_inference.hooks.set_default_conds_and_combine([combined], [base])[0]


def _with_frame_strengths(mask, strengths):
    """A mask of one picture per frame from frame strengths and an optional mask over the picture or over the same frames."""
    strengths = tuple(float(value) for value in strengths)
    if not strengths or not all(math.isfinite(value) for value in strengths):
        raise ValueError("Frame strengths must be a nonempty finite sequence")
    if not all(0.0 <= value <= 1.0 for value in strengths):
        # a frame's weight is its share of the blend with the base; more than all of it does not make the region stronger
        raise ValueError("Frame strengths of a region must lie between 0 and 1. A stronger effect belongs in the strength of the region's hooks.")
    weights = torch.tensor(strengths).reshape(-1, 1, 1)
    if mask is None:
        return weights
    if mask.ndim not in (2, 3) or (mask.ndim == 3 and mask.shape[0] not in (1, len(strengths))):
        raise ValueError(f"A mask of shape {tuple(mask.shape)} cannot be combined with {len(strengths)} frame strengths: "
                         "give one picture, or one picture per frame strength.")
    return weights.to(device=mask.device, dtype=mask.dtype) * mask
