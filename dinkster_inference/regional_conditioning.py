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


def frame_weights(starts, frames):
    """Per latent frame, the share each of `frames` source frames has in it.

    `starts` is the source frame every latent frame starts at, plus the end of the last
    one. A mask whose frame count differs from that end is spread over the same span.
    """
    scale = frames / starts[-1]
    rows = []
    for k in range(len(starts) - 1):
        low, high = starts[k] * scale, starts[k + 1] * scale
        rows.append([max(0.0, min(high, frame + 1) - max(low, frame)) / (high - low) for frame in range(frames)])
    return rows


def _picture_mask(model, mask, shape, expand_frames):
    """`mask` as [batch, frames, height, width] mapped onto a picture stream of `shape`, as [batch, 1, *shape[2:]]."""
    height, width = shape[-2], shape[-1]
    if mask.shape[-2:] != (height, width):
        mask = dinkster_inference.utils.common_upscale(mask, width, height, 'bilinear', 'none')
    frames = mask.shape[1]
    if len(shape) == 4:
        if frames != 1:
            raise ValueError(f"A conditioning mask with {frames} frames cannot weight a latent stream without frames.")
        return mask
    latent_frames = shape[2]
    if frames == 1:
        if expand_frames:
            mask = mask.expand(-1, latent_frames, -1, -1)
    elif frames != latent_frames:
        # source frames: every latent frame takes the mean of the mask over the frames it spans
        weights = torch.tensor(frame_weights(model.latent_frame_starts(latent_frames), frames), dtype=mask.dtype, device=mask.device)
        mask = torch.einsum('kf,bfhw->bkhw', weights, mask)
    return mask.unsqueeze(1)


def resolve_masks(model, conditions, noise, latent_shapes, device):
    """Map conditioning masks in picture coordinates onto the latent streams being sampled.

    A mask is [height, width], [frames, height, width] or [batch, frames, height, width],
    with frames counted in latent frames or in source frames. It describes the first
    stream; every other stream gets weight zero, so it follows the base conditioning.
    Latents without frames, and masks that already hold one weight per element of a
    packed latent, are left to the sampler's own mask handling.
    """
    packed = latent_shapes is not None and len(latent_shapes) > 1
    if packed:
        shapes = [tuple(shape) for shape in latent_shapes]
    elif noise.ndim == 5:
        shapes = [tuple(noise.shape)]
    else:
        return
    for i, cond in enumerate(conditions):
        mask = cond.get('mask', None)
        if mask is None or mask.ndim < 2 or mask.ndim > 4 or (packed and mask.shape[1:] == noise.shape[2:]):
            continue
        mask = mask.to(device=device)
        mask = mask.reshape((1,) * (4 - mask.ndim) + tuple(mask.shape))
        picture = _picture_mask(model, mask, shapes[0], expand_frames=packed)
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


class SharedEvaluations:
    """Evaluations that were not run because another one has the same model inputs, by the uuid of the one that runs."""

    def __init__(self):
        self.followers = {}

    def expand(self, uuids, output, mult, area, cond_or_uncond):
        """Give every evaluation that shares a prediction its own weighted share of it.

        Appends to `mult`, `area` and `cond_or_uncond` and returns the predictions with their new count.
        """
        if not self.followers:
            return output, len(output)
        output = list(output)
        for o in range(len(uuids)):
            for follower_mult, cond_index in self.followers.get(uuids[o], ()):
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
    """
    shared = SharedEvaluations()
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
                    shared.followers.setdefault(leader.uuid, []).append((evaluation.mult, cond_index))
                    break
            else:
                candidates.append(evaluation)
                kept.append(entry)
        to_run[:] = kept
    return shared


def curve_keyframes(points):
    """Hook keyframes for a strength curve of (percent, multiplier) points.

    Each point holds from its percent on, the start included. The multiplier is 1 before
    the first point, and no point is guaranteed a step. A hook's strength is its base
    strength times this multiplier at the sigma of every model call.
    """
    points = sorted((float(percent), float(multiplier)) for percent, multiplier in points)
    if not points or points[0][0] > 0.0:
        points.insert(0, (0.0, 1.0))
    keyframes = dinkster_inference.hooks.HookKeyframeGroup()
    for percent, multiplier in points:
        keyframes.add(dinkster_inference.hooks.HookKeyframe(strength=multiplier, start_percent=percent, guarantee_steps=0))
    return keyframes


def regions_over_base(base, regions, shared_hooks=None):
    """A conditioning that blends regions over `base`, with `base` as the default that takes what the masks leave.

    Each region is a dict with a `mask` in picture coordinates and optionally `hooks`,
    `strength` (a multiplier on the mask) and `conditioning` (the base's when absent).
    `shared_hooks` act on the base and on every region, before the region's own.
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
        combined.extend(dinkster_inference.hooks.set_conds_props(
            [conditioning], region.get('strength', 1.0), 'default', mask=region['mask'], hooks=region.get('hooks', None))[0])
    return dinkster_inference.hooks.set_default_conds_and_combine([combined], [base])[0]
