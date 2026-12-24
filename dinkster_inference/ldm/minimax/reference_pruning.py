"""CodecOPSD pruning of MiniMax H3 video reference rows.

A reference video's 2x2-patch rows are scored by the detail inside the patch and
by how much the patch changed since the previous latent frame. The lowest scores
are left out of the packed sequence; a kept row keeps its dense position. The
scores, their float32 summation order, the tie break and the kept count follow
select_codec_opsd_keep_tokens in dinkster-runtime, so both backends keep the same
rows of the same latent.
"""

import math
import struct

import torch

MAX_PRUNE_RATIO = 0.95
ANCHOR_STRIDE = 4


def _float32(value):
    # the runtime holds the ratio and its thresholds as float32
    return struct.unpack("f", struct.pack("f", value))[0]


def kept_row_count(total, ratio):
    """Rows kept out of total at a prune ratio, None when every row stays."""
    ratio = _float32(ratio)
    if total <= 1 or ratio <= _float32(1e-4):
        return None
    ratio = min(ratio, _float32(MAX_PRUNE_RATIO))
    keep = min(max(math.floor(total * (1.0 - ratio) + 0.5), 1), total)
    return None if keep >= total else keep


def _sum_in_order(values):
    # float32 additions in index order along the last axis; torch.sum groups the
    # additions and torch.cumsum widens them, and either rounds differently
    total = values[..., 0].clone()
    for i in range(1, values.shape[-1]):
        total += values[..., i]
    return total


def reference_row_scores(latent):
    """[1, C, T, H, W] reference latent -> [T * H/2 * W/2] float32 scores in (t, h, w) row order."""
    c, t, h, w = latent.shape[1:]
    hp, wp = h // 2, w // 2
    # scored on the CPU in float32 so the kept rows do not depend on the device or compute dtype
    patches = latent[0].to(device="cpu", dtype=torch.float32).reshape(c, t, hp, 2, wp, 2)
    patches = patches.permute(1, 2, 4, 0, 3, 5).reshape(t, hp * wp, c, 4)

    mean = 0.25 * (((patches[..., 0] + patches[..., 1]) + patches[..., 2]) + patches[..., 3])
    spread = (patches - mean.unsqueeze(-1)).abs()
    detail = _sum_in_order(((spread[..., 0] + spread[..., 1]) + spread[..., 2]) + spread[..., 3]) / (c * 4)

    scores = torch.empty(t, hp * wp, dtype=torch.float32)
    # the first frame has no earlier frame to differ from: a coarse grid of its rows always
    # stays to anchor layout and color, and the rest rank by detail
    anchor = torch.zeros(hp, wp, dtype=torch.float32)
    anchor[::ANCHOR_STRIDE, ::ANCHOR_STRIDE] = 1.0e4
    scores[0] = anchor.reshape(-1) + 1.5 * detail[0] + 0.05
    if t > 1:
        change = _sum_in_order((patches[1:] - patches[:-1]).abs().reshape(t - 1, hp * wp, c * 4)) / (c * 4)
        scores[1:] = change + 0.35 * detail[1:]
    return scores.reshape(-1)


def kept_reference_rows(blk):
    """Ascending kept row indices of a video reference block, None when every row stays."""
    latent = blk.get("latent")
    ratio = blk.get("sparse_prune_ratio")
    if latent is None or not ratio:
        return None
    keep = kept_row_count(latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2), ratio)
    if keep is None:
        return None
    # highest scores first, equal scores in row order
    order = torch.sort(reference_row_scores(latent), descending=True, stable=True).indices
    return torch.sort(order[:keep]).values


def dense_condition_rows(segments, pruned):
    """Index of each packed visual condition row among the dense condition rows, None when nothing was pruned.

    segments is the layout's (kind, n_rows) list; pruned maps a segment's position in it to
    (dense_rows, kept_rows) for the segments that were pruned.
    """
    if not pruned:
        return None
    index = []
    offset = 0
    for i, (kind, n) in enumerate(segments):
        if kind in ("cond", "ref_img"):
            dense, keep = pruned.get(i, (n, None))
            index.append(offset + (torch.arange(n) if keep is None else keep))
            offset += dense
    return torch.cat(index)
