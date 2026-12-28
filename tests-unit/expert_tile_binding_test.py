"""Reader-free tile projection values, sparse IDs and lease lifetime."""

import asyncio

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import ops
from dinkster_inference.expert_tiles import ExpertTiles, ExpertTileSource


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loaded_source_preserves_sparse_ids_and_cancellation(dtype):
    operations = ops.mixed_precision_ops(compute_dtype=dtype, full_precision_mm=True)
    banks = [ExpertTiles(35, 3, 3, tile_size=16, operations=operations, device="cpu") for _ in range(2)]
    for projection, bank in enumerate(banks):
        for index, tile in enumerate(bank.tiles):
            first = index * 16
            weights = torch.arange(first + 1, first + tile.num_experts + 1, dtype=dtype)
            tile.load_state_dict({"weight": weights[:, None, None] * torch.eye(3, dtype=dtype) * (projection + 1)})
    source = ExpertTileSource({20: tuple(banks)})
    x = torch.tensor([[2.0, -3.0, 7.0]], dtype=dtype)
    with pytest.raises(asyncio.CancelledError):
        with source.acquire(20, 16, 32, device=x.device, dtype=x.dtype) as (gate, down):
            torch.testing.assert_close(gate(x, 3), x * 20, rtol=0, atol=0)
            with source.acquire(20, 32, 35, device=x.device, dtype=x.dtype) as (other_gate, other_down):
                torch.testing.assert_close(other_down(other_gate(x, 2), 2), (x * 35) * 70, rtol=0, atol=0)
                torch.testing.assert_close(down(gate(x, 11), 11), (x * 28) * 56, rtol=0, atol=0)
            with pytest.raises(RuntimeError, match="outside its context"):
                other_gate(x, 0)
            raise asyncio.CancelledError()
    for expired in (gate, down, other_down):
        with pytest.raises(RuntimeError, match="outside its context"):
            expired(x, 0)
    with source.acquire(20, 16, 32, device=x.device, dtype=x.dtype) as (gate, down):
        torch.testing.assert_close(down(gate(x, 3), 3), (x * 20) * 40, rtol=0, atol=0)
    for start, stop in ((17, 32), (16, 31), (32, 36), (-16, 0), (True, 16)):
        with pytest.raises(IndexError, match="aligned tile"):
            with source.acquire(20, start, stop, device=x.device, dtype=x.dtype):
                pytest.fail("invalid lease accepted")
