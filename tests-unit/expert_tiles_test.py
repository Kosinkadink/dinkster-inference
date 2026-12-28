"""Expert values and cancellation/reload through shared CPU transport controls."""

import asyncio
import json

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management as memory, model_management as management
from dinkster_inference import model_prefetch as prefetch, ops
from dinkster_inference.expert_tiles import ExpertTiles, ExpertTileSource
from dinkster_inference.quant_ops import QuantizedTensor


@pytest.mark.parametrize("format", [None, "int8_tensorwise", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tiles_match_resident_after_eviction_and_cancellation(monkeypatch, format, dtype):
    count, rows, columns = 5, 16, 16
    x = (torch.arange(2 * columns, dtype=torch.float32).reshape(2, columns) / 13 - 1).to(dtype)
    codes = (torch.arange(count * rows * columns).reshape(count, rows, columns) % 19 - 9).to(torch.int8)
    scales = torch.arange(1, count * rows + 1, dtype=torch.float32).reshape(count, rows, 1) / 83
    weights = (codes.float() * scales).to(dtype)
    bias = (torch.arange(count * rows, dtype=torch.float32).reshape(count, rows) / 17).to(dtype)
    state = {}
    expected_weights = weights
    if format == "nvfp4":
        quantized = [QuantizedTensor.from_float(w, "TensorCoreNVFP4Layout") for w in weights]
        codes = torch.stack([w._qdata for w in quantized])
        scales = torch.stack([w._params.block_scale for w in quantized])
        outer_scales = torch.stack([w._params.scale for w in quantized])
        expected_weights = torch.stack([w.dequantize() for w in quantized])
    for index, first in enumerate(range(0, count, 2)):
        prefix = f"tiles.{index}."
        state[prefix + "weight"] = (weights if format is None else codes)[first:first + 2]
        state[prefix + "bias"] = bias[first:first + 2]
        if format is not None:
            state[prefix + "weight_scale"] = scales[first:first + 2]
            state[prefix + "comfy_quant"] = torch.tensor(list(json.dumps({"format": format}).encode()), dtype=torch.uint8)
            if format == "nvfp4":
                state[prefix + "weight_scale_2"] = outer_scales[first:first + 2]
    bank = ExpertTiles(count, columns, rows, tile_size=2, bias=True,
                       operations=ops.mixed_precision_ops(compute_dtype=dtype, full_precision_mm=True),
                       device="cpu")
    bank.load_state_dict(state)
    expected = [torch.nn.functional.linear(x, w, b) for w, b in zip(expected_weights, bias)]
    for i in range(count):
        torch.testing.assert_close(bank.expert_linear(x, i), expected[i])

    # The packed buffers contain the codes, every scale and bias. Only native
    # residency and device classification are emulated; casts and cleanup run.
    packed = {}
    for i, tile in enumerate(bank.tiles):
        size = memory.vram_aligned_size([tile.weight, tile.bias])
        packed[tile] = torch.empty(size, dtype=torch.uint8)
        management.cast_to_gathered([tile.weight, tile.bias], packed[tile])
        tile.to("meta")
        tile._v = (None, i, size)
        tile._v_signature = None
        tile._pin_state = {"fast_disk": False}
    arena = torch.empty(max(p.numel() for p in packed.values()), dtype=torch.uint8)
    pins = []
    transfers = []
    gather = management.cast_to_gathered

    def fault(allocation):
        pins.append(allocation)
        return object()  # Every reuse evicts whatever occupied the same arena.

    def copy(tensors, destination, **kwargs):
        transfers.append(destination.numel())
        return gather(tensors, destination, **kwargs)

    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_fault", fault)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_unpin", pins.remove)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(ops.dinkster_aimdo.torch, "aimdo_to_tensor", lambda allocation, device: arena[:allocation[2]])
    monkeypatch.setattr(ops, "materialize_meta_param", lambda *a: None)
    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(management, "get_offload_stream", lambda device: None)
    monkeypatch.setattr(management, "ensure_pin_registerable", lambda size: None)
    monkeypatch.setattr(management, "cast_to_gathered", copy)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "get_pin", lambda tile, **kw: packed[tile])
    dequantize = QuantizedTensor.dequantize

    def expand_expert_only(tensor, *args, **kwargs):
        assert tensor._params.orig_shape == (rows, columns), "expanded more than one expert"
        return dequantize(tensor, *args, **kwargs)

    monkeypatch.setattr(QuantizedTensor, "dequantize", expand_expert_only)
    for cancel in (True, False):
        for tile_index in (0, 2, 1, 0):
            tile = bank.tiles[tile_index]
            try:
                with prefetch.graph_execution():
                    prefetch.PREFETCH_QUEUES.append([(None, (None, [tile]))])
                    prefetch.pin_modules([tile], x.device)
                    with bank.tile_resident(x, tile_index) as linear:
                        for local in range(tile.num_experts):
                            torch.testing.assert_close(linear(x, local), expected[tile_index * 2 + local])
                        if cancel:
                            raise asyncio.CancelledError()
            except asyncio.CancelledError:
                assert cancel
            assert not pins
            assert not management.PREFETCHED_CASTS
            assert not management.PENDING_VBAR_CASTS
            with pytest.raises(RuntimeError, match="outside its context"):
                linear(x, 0)
    assert len(transfers) == 8
    assert max(transfers) == max(p.numel() for p in packed.values())
    assert max(transfers) < sum(p.numel() for p in packed.values())
    for i in (-1, count, True):
        with pytest.raises(IndexError):
            bank.expert_linear(x, i)


def test_loaded_source_preserves_sparse_ids_and_overlapping_leases(monkeypatch):
    operations = ops.mixed_precision_ops(compute_dtype=torch.float32, full_precision_mm=True)
    banks = [ExpertTiles(35, 3, 3, tile_size=16, operations=operations, device="cpu") for _ in range(2)]
    for projection, bank in enumerate(banks):
        for index, tile in enumerate(bank.tiles):
            first = index * 16
            weights = torch.arange(first + 1, first + tile.num_experts + 1, dtype=torch.float32)
            tile.load_state_dict({"weight": weights[:, None, None] * torch.eye(3) * (projection + 1)})
    # Refuse residency, forcing ordinary scoped private casts for overlapping
    # gate/down projections. Only native/device transport is replaced.
    packed = {}
    for bank in banks:
        for index, tile in enumerate(bank.tiles):
            size = memory.vram_aligned_size([tile.weight, tile.bias])
            packed[tile] = torch.empty(size, dtype=torch.uint8)
            management.cast_to_gathered([tile.weight, tile.bias], packed[tile])
            tile.to("meta")
            tile._v = (None, index, size)
            tile._v_signature = None
            tile._pin_state = {"fast_disk": False}
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_fault", lambda allocation: None)
    monkeypatch.setattr(ops.dinkster_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: False)
    monkeypatch.setattr(ops, "materialize_meta_param", lambda *a: None)
    monkeypatch.setattr(management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(management, "get_offload_stream", lambda device: None)
    monkeypatch.setattr(ops.dinkster_inference.pinned_memory, "get_pin", lambda tile, **kw: packed[tile])
    source = ExpertTileSource({20: tuple(banks)})
    x = torch.tensor([[2.0, -3.0, 7.0]])
    with pytest.raises(asyncio.CancelledError):
        with source.acquire(20, 16, 32, device=x.device, dtype=x.dtype) as (gate, down):
            expected = x * 20
            torch.testing.assert_close(gate(x, 3), expected)
            with source.acquire(20, 32, 35, device=x.device, dtype=x.dtype) as (other_gate, other_down):
                torch.testing.assert_close(other_down(other_gate(x, 2), 2), x * 35 * 70)
                torch.testing.assert_close(down(gate(x, 11), 11), x * 28 * 56)
            with pytest.raises(RuntimeError, match="outside its context"):
                other_gate(x, 0)
            torch.testing.assert_close(gate(x, 3), expected)
            raise asyncio.CancelledError()
    for expired in (gate, down, other_down):
        with pytest.raises(RuntimeError, match="outside its context"):
            expired(x, 0)
    with source.acquire(20, 16, 32, device=x.device, dtype=x.dtype) as (gate, down):
        torch.testing.assert_close(down(gate(x, 3), 3), x * 20 * 40)
    assert not management.PENDING_VBAR_CASTS
    assert not management.PREFETCHED_CASTS
    assert not management.SCRATCH_HOLDS
    for start, stop in ((17, 32), (16, 31), (32, 36), (-16, 0), (True, 16)):
        with pytest.raises(IndexError, match="aligned tile"):
            with source.acquire(20, start, stop, device=x.device, dtype=x.dtype):
                pytest.fail("invalid lease accepted")


def test_nvfp4_projection_rounds_scaled_weight_once():
    from comfy_kitchen.float_utils import to_blocked

    bank = ExpertTiles(2, 16, 16, tile_size=2, device="cpu",
                       operations=ops.mixed_precision_ops(compute_dtype=torch.bfloat16, full_precision_mm=True))
    scales = torch.stack([torch.full((16, 1), value, dtype=torch.float8_e4m3fn) for value in (1.5, 0.75)])
    outer = torch.tensor([0.031337, 0.1234567])
    bank.tiles[0].load_state_dict({
        # CK high-nibble-first: 6 -> 4, 2 -> 1, alternating along K.
        "weight": torch.full((2, 16, 8), 0x62, dtype=torch.uint8),
        "weight_scale": torch.stack([to_blocked(scale) for scale in scales]),
        "weight_scale_2": outer,
        "comfy_quant": torch.tensor(list(b'{"format":"nvfp4"}'), dtype=torch.uint8),
    })
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    x[0, 0], x[1, 1] = 1, 1
    for expert, block_scale in enumerate((1.5, 0.75)):
        values = (torch.tensor([4.0, 1.0]) * block_scale * outer[expert]).to(torch.bfloat16)
        expected = values[:, None].expand(2, 16)
        torch.testing.assert_close(bank.expert_linear(x, expert), expected, rtol=0, atol=0)
