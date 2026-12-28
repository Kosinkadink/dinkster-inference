"""Actual Qwen forwards must preserve outputs and KV across resident ranges."""

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.block_placement import PlacementRefused
from dinkster_inference.qwen_placement import QwenRanges, place_qwen_ranges
from tools.qwen_checkpoint_probe import (
    checkpoint_inventory,
    cpu_forward_check,
    load_checkpoint,
    smoke_checkpoint,
)
from tools.qwen_range_probe import check_ranges

A, B = torch.device("cpu", 0), torch.device("cpu", 1)


@pytest.fixture
def model():
    torch.set_num_threads(1)
    with smoke_checkpoint() as directory:
        yield load_checkpoint(checkpoint_inventory(directory, capacity=16))


def test_range_evidence_matches_independent_full_forward(model):
    expected = cpu_forward_check(model, [3, 12, 5, 23])["tokens"]
    result = check_ranges(model, [3, 12, 5, 23], [A, B], counts=[2, 1])
    assert result["split"]["tokens"] == expected
    assert result["split"]["cache_positions"] == [[4, 4, 4], [5, 5, 5], [6, 6, 6]]
    assert result["teacher_forced_max_abs"] < 1e-6
    assert not result["performance_measured"]


@pytest.mark.parametrize("policy", ["counts", "shares", "automatic"])
def test_asymmetric_ranges_keep_outputs_kv_and_real_boundary_copies(model, policy):
    reference = cpu_forward_check(model, [3, 11, 5, 23])
    # Independently count the fixture's two norm vectors, Q/K norms, attention,
    # MLP and layer-local KV. The first owner gets exactly one layer, not half.
    layer = (2 * 32 + 2 * 128 + 32 * (256 + 128 + 128) + 256 * 32 + 3 * 32 * 48) * 4
    kv = 2 * 1 * 16 * 1 * 128 * 4
    embedding, head_and_norm = 67 * 32 * 4, (67 * 32 + 32) * 4
    options = {
        "room": [head_and_norm + layer + kv, embedding + 2 * (layer + kv)],
        "embedding_device": B,
        "head_device": A,
    }
    if policy == "counts":
        options["counts"] = [1, 2]
    elif policy == "shares":
        options["shares"] = [1, 2]
    with place_qwen_ranges(model, [A, B], 16, **options) as (placed, placement):
        assert [(span.first, span.last) for span in placement.spans] == [(0, 1), (1, 3)]
        actual = cpu_forward_check(placed, [3, 11, 5, 23])
        assert actual["tokens"] == reference["tokens"]
        assert actual["cache_positions"] == [6, 6, 6]
        for prompt in ([3], [3, 12, 5, 23]):
            assert (
                cpu_forward_check(placed, prompt)["tokens"]
                == cpu_forward_check(model, prompt)["tokens"]
            )
        with torch.inference_mode():
            ids = torch.tensor([[3, 11, 5, 23]])
            caches = placed.init_kv_cache(1, 16, torch.device("cpu"), torch.float32)
            pointers = [(key.data_ptr(), value.data_ptr()) for key, value, _ in caches]
            expected_owners = [A, B, B]
            for token in (None, 9, 24, 5):
                if token is not None:
                    ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
                expected = model.logits(model(ids)[0])
                input_ids = ids if token is None else torch.tensor([[token]])
                seen = []
                hooks = [
                    model.model.embed_tokens.register_forward_hook(
                        lambda _m, _a, out: seen.append(out.data_ptr())
                    ),
                    model.model.layers[0].register_forward_pre_hook(
                        lambda _m, _a, kw: seen.append(kw["x"].data_ptr()),
                        with_kwargs=True,
                    ),
                ]
                hooks.append(
                    model.model.layers[1].register_forward_pre_hook(
                        lambda _m, _a, kw: seen.append(kw["x"].data_ptr()),
                        with_kwargs=True,
                    )
                )
                try:
                    hidden, _, caches = placed(input_ids, past_key_values=caches)
                finally:
                    for hook in hooks:
                        hook.remove()
                torch.testing.assert_close(placed.logits(hidden), expected)
                assert seen[0] != seen[1] and seen[1] != seen[2]
                assert [
                    (key.data_ptr(), value.data_ptr()) for key, value, _ in caches
                ] == pointers
                assert [index for _, _, index in caches] == [ids.shape[1]] * 3
                assert all(
                    key.device.type == owner.type and value.device.type == owner.type
                    for (key, value, _), owner in zip(caches, expected_owners)
                )
        transfers = placement.describe()["transfers"]
        assert {
            row["source"] + "->" + row["target"]
            for row in transfers
            if row["kind"] == "hidden"
        } == {"cpu:0->cpu:1", "cpu:1->cpu:0"}
        assert sum(row["bytes"] for row in transfers if row["kind"] == "hidden") > 0
    assert cpu_forward_check(model, [3, 11, 5, 23])["tokens"] == reference["tokens"]
    with pytest.raises(PlacementRefused, match="execution scope"):
        placed(torch.tensor([[3]]))


def test_single_device_is_unchanged_and_can_hold_only_embedding_or_head_on_an_empty_rank(
    model,
):
    expected = cpu_forward_check(model, [3, 12, 5, 23])["tokens"]
    with place_qwen_ranges(model, [torch.device("cpu")], 16) as (placed, placement):
        assert cpu_forward_check(placed, [3, 12, 5, 23])["tokens"] == expected
        assert placement.describe()["transfers"] == []
    # Zero layers on the embedding/head owner still requires two real boundaries.
    with place_qwen_ranges(
        model, [A, B], 16, counts=[0, 3], embedding_device=A, head_device=A
    ) as (placed, _):
        assert cpu_forward_check(placed, [3, 12, 5, 23])["tokens"] == expected


def test_streamed_plan_and_invalid_kv_are_refused_before_execution(model):
    assert not torch.cuda.is_initialized()
    # No CUDA query or allocation can run: explicit room is short by design.
    with pytest.raises(PlacementRefused, match="shared Qwen weight staging"):
        QwenRanges(model, ["cuda:0", "cuda:1"], 16, room=[90000, 90000])
    assert not torch.cuda.is_initialized()
    with place_qwen_ranges(model, [A, B], 16, counts=[1, 2]) as (placed, _):
        caches = placed.init_kv_cache(1, 16, torch.device("cpu"), torch.float32)
        caches[1] = (*caches[1][:2], 1)
        with (
            torch.inference_mode(),
            pytest.raises(PlacementRefused, match="positions must agree"),
        ):
            placed(torch.tensor([[3]]), past_key_values=caches)
        assert caches[0][2] == 0
        with pytest.raises(PlacementRefused, match="planned batch, KV capacity"):
            placed.init_kv_cache(1, 17, torch.device("cpu"), torch.float32)
