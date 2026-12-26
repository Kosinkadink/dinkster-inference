"""MiniMax H3 reference pruning keeps the rows dinkster-runtime keeps and leaves dense references alone."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.ldm.minimax import reference_pruning
from dinkster_inference.ldm.minimax.model import MiniMaxH3Model, PackedLayout

CHANNELS = 24
# Rows select_codec_opsd_keep_tokens in dinkster-runtime ce556bdb keeps for the latents built below.
RUNTIME_ROWS = json.loads((Path(__file__).parent / "minimax_reference_pruning_runtime_rows.json").read_text())


def _integers(seed, count):
    state = seed
    for _ in range(count):
        state = (state * 1103515245 + 12345) % 2147483648
        yield state >> 15


def _values(seed, count):
    # 24-bit integers over a power of two: each value is exact in float32, and their sums are
    # not, so the order of the additions shows in the scores
    draws = _integers(seed, count * 2)
    return torch.tensor([(((next(draws) << 8) | (next(draws) >> 8)) - 8388608) / 1048576.0 for _ in range(count)],
                        dtype=torch.float32)


def _from_patches(patches):
    # [T, H/2, W/2, C, 2, 2] rows -> [1, C, T, H, W] latent
    t, hp, wp, c = patches.shape[:4]
    return patches.permute(3, 0, 1, 4, 2, 5).reshape(1, c, t, hp * 2, wp * 2).contiguous()


def _channel_orders(seed, tokens):
    # one shuffle of the channels per row
    draws = _integers(seed, tokens * (CHANNELS - 1))
    orders = []
    for _ in range(tokens):
        order = list(range(CHANNELS))
        for i in range(CHANNELS - 1, 0, -1):
            j = next(draws) % (i + 1)
            order[i], order[j] = order[j], order[i]
        orders.append(order)
    return torch.tensor(orders)


def _moving(t, h, w):
    return _values(11, CHANNELS * t * h * w).reshape(1, CHANNELS, t, h, w)


def _still(t, h, w):
    return _values(12, CHANNELS * h * w).reshape(1, CHANNELS, 1, h, w).repeat(1, 1, t, 1, 1)


def _flat(t, h, w):
    return torch.full((1, CHANNELS, t, h, w), 0.25)


def _shuffled_detail(t, h, w):
    # every row holds the same channels in another order and no row changes over time: scores
    # differ only by how the float32 additions round, so the kept rows expose the summation order
    rows = (h // 2) * (w // 2)
    base = _values(13, CHANNELS * 4).reshape(CHANNELS, 2, 2)
    frame = base[_channel_orders(14, rows)].reshape(h // 2, w // 2, CHANNELS, 2, 2)
    return _from_patches(frame.unsqueeze(0).repeat(t, 1, 1, 1, 1, 1))


def _shuffled_change(t, h, w):
    # rows without detail whose change from an empty first frame is the same channel values in
    # another order
    rows = (h // 2) * (w // 2)
    base = _values(15, CHANNELS)
    patches = torch.zeros(t, rows, CHANNELS, 2, 2)
    for frame in range(1, t):
        patches[frame] = base[_channel_orders(16 + frame, rows)].reshape(rows, CHANNELS, 1, 1).expand(-1, -1, 2, 2)
    return _from_patches(patches.reshape(t, h // 2, w // 2, CHANNELS, 2, 2))


# name -> (builder, (t, h, w)); the runtime rows were produced from these exact latents
CASES = {
    "moving": (_moving, (5, 8, 12)),
    "moving_long": (_moving, (9, 12, 20)),
    "moving_one_frame": (_moving, (1, 8, 12)),
    "still": (_still, (6, 8, 12)),
    "flat": (_flat, (4, 8, 12)),
    "shuffled_detail": (_shuffled_detail, (3, 16, 16)),
    "shuffled_change": (_shuffled_change, (4, 16, 16)),
}


def case_latent(name):
    builder, shape = CASES[name]
    return builder(*shape)


def _block(latent, ratio=None):
    blk = {"kind": "video", "latent": latent, "latent_t": latent.shape[2],
           "latent_h": latent.shape[3], "latent_w": latent.shape[4], "ref_audio_t": 0}
    if ratio is not None:
        blk["sparse_prune_ratio"] = ratio
    return blk


def _kept(latent, ratio):
    keep = reference_pruning.kept_reference_rows(_block(latent, ratio))
    return None if keep is None else keep.tolist()


@pytest.mark.parametrize("name,ratio", [(name, ratio) for name in CASES for ratio in RUNTIME_ROWS[name]])
def test_keeps_the_rows_the_runtime_keeps(name, ratio):
    assert _kept(case_latent(name), float(ratio)) == RUNTIME_ROWS[name][ratio]


def test_fixture_covers_every_case():
    assert RUNTIME_ROWS.keys() == CASES.keys()


@pytest.mark.parametrize("ratio", [None, 0.0, 0.00005, -0.5])
def test_reference_without_a_prune_ratio_stays_dense(ratio):
    latent = case_latent("moving")
    assert _kept(latent, ratio) is None
    plain = PackedLayout(10, 5, 8, 12, 12, refs=[_block(latent)])
    layout = PackedLayout(10, 5, 8, 12, 12, refs=[_block(latent, ratio)])
    assert layout.cond_video_keep is None
    assert layout.segments == plain.segments
    assert torch.equal(layout.position_ids, plain.position_ids)


def test_pruned_rows_keep_their_dense_positions_and_the_targets_do_not_move():
    latent = case_latent("moving")
    picture = {"kind": "image", "latent": latent[:, :, :1], "latent_h": 8, "latent_w": 12}
    sound = torch.zeros(1, 32, 2, 7)
    block = dict(_block(latent), kind="video_audio", ref_audio_t=7, audio_latent=sound)
    dense = PackedLayout(10, 5, 8, 12, 12, refs=[picture, block, picture])
    sparse = PackedLayout(10, 5, 8, 12, 12, refs=[picture, dict(block, sparse_prune_ratio=0.7), picture])
    keep = reference_pruning.kept_reference_rows(_block(latent, 0.7))
    assert keep.shape[0] == 36  # 30% of 5 * 4 * 6 rows

    kinds = [kind for _, _, kind in dense.segments]
    assert [kind for _, _, kind in sparse.segments] == kinds
    video = [i for i, kind in enumerate(kinds) if kind == "ref_img"][1]
    for i, ((a, b, _), (c, d, _)) in enumerate(zip(dense.segments, sparse.segments)):
        rows = dense.position_ids[a:b]
        assert torch.equal(sparse.position_ids[c:d], rows[keep] if i == video else rows)
    # only the reference video's rows are indexed out of the dense condition rows
    picture_rows = 4 * 6
    expected = torch.cat([torch.arange(picture_rows), picture_rows + keep,
                          picture_rows + 120 + torch.arange(picture_rows)])
    assert torch.equal(sparse.cond_video_keep, expected)
    assert dense.seq_len - sparse.seq_len == 120 - 36


def test_packed_rows_of_a_pruned_reference_equal_its_dense_rows():
    model = MiniMaxH3Model(
        hidden_size=8, num_layers=0, token_refiner_num_layers=0,
        num_attention_heads=1, attention_head_dim=8, ffn_hidden_size=8,
        latents_dim=CHANNELS, audio_latents_dim=3, text_dim=5,
        timestep_input_dim=8, time_embed_hidden_size=8, time_embed_dim=8,
        dtype=torch.float32, device="cpu", operations=nn,
    )
    latent = case_latent("moving")
    video = torch.randn(1, CHANNELS, 2, 4, 4)
    audio = torch.randn(1, 3, 2, 2)
    context = torch.randn(1, 4, 8)
    packed = {}
    for ratio in (None, 0.7):
        refs = [_block(latent, ratio)]
        layout = PackedLayout(4, 2, 4, 4, 2, refs=refs)
        payload = {"refs": refs, "cond_video_latents": [latent], "seed": 3}
        packed[ratio] = (layout, model._embed_and_pack(video, audio, context, layout, payload, {}))
    (dense_layout, dense), (sparse_layout, sparse) = packed[None], packed[0.7]
    keep = sparse_layout.cond_video_keep
    a, b, _ = next(s for s in dense_layout.segments if s[2] == "ref_img")
    c, d, _ = next(s for s in sparse_layout.segments if s[2] == "ref_img")
    # the condition noise is drawn for the dense block, so pruning does not change a kept row
    torch.testing.assert_close(sparse[c:d], dense[a:b][keep])
    torch.testing.assert_close(sparse[d:], dense[b:])
    torch.testing.assert_close(sparse[:c], dense[:a])
