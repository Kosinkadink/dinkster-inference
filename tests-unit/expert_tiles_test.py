"""Expert values and cancellation/reload through shared CPU transport controls."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management as memory, model_management as management
from dinkster_inference import model_prefetch as prefetch, ops
from dinkster_inference.expert_tiles import ExpertTiles, PackedExpertSource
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


@pytest.mark.parametrize("encoding", ["int8-row", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_source_reload_and_cancel(tmp_path, monkeypatch, encoding, dtype):
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save_file

    manifest = {"tensors": {}}
    expected = []
    for key, rows, width in (("gate", 131, 32), ("down", 17, 16)):
        shape = (272, rows, width)
        numbers = torch.arange(272 * rows * width).reshape(shape)
        if encoding == "int8-row":
            codes = (numbers % 23 - 11).to(torch.int8)
            scale = torch.arange(1, 272 * rows + 1).reshape(272, rows, 1).float() / 73
            components = {"weight": codes, "weight_scale": scale}
            decoded = codes.float() * scale
        else:
            # Logical block scales differ along both expert and row axes.
            codes = (numbers % 16).to(torch.uint8)
            scale = ((torch.arange(272 * rows * width // 16).reshape(272, rows, width // 16) % 7 + 1) / 8).to(torch.float8_e4m3fn)
            outer = torch.arange(1, 273).float().reshape(272, 1, 1) / 19
            components = {"weight": codes[..., 0::2] | codes[..., 1::2] << 4,
                          "weight_scale": scale, "weight_scale_2": outer}
            lookup = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
            decoded = lookup[codes.long()].reshape(272, rows, width // 16, 16)
            decoded = (decoded * scale.float().unsqueeze(-1)).flatten(-2) * outer
        expected.append(decoded.to(dtype))
        parts = []
        # The aligned tile [256,272) crosses a physical part boundary.
        for first, last in ((0, 260), (260, 272)):
            filename = f"{key}-{first}.safetensors"
            save_file({name: value[first:last].contiguous() for name, value in components.items()}, tmp_path / filename)
            parts.append({"file": filename, "start": first, "end": last,
                          "keys": {name: name for name in components}})
        manifest["tensors"][key] = {"shape": shape, "encoding": encoding, "parts": parts}
    reads = []

    def iter_parts(key, start, stop):
        for part in manifest["tensors"][key]["parts"]:
            lo, hi = max(start, part["start"]), min(stop, part["end"])
            if lo >= hi:
                continue
            reads.append(part["file"])
            with safe_open(tmp_path / part["file"], framework="pt", device="cpu") as stream:
                packed = {name: stream.get_slice(name)[lo - part["start"]:hi - part["start"]].clone() for name in part["keys"]}
            yield lo, hi, packed

    source = PackedExpertSource(SimpleNamespace(manifest=manifest, iter_expert_parts=iter_parts), {2: ("gate", "down")})
    allocations = []
    allocate = management.allocate_private_cast

    def admitted(size, device, owner, stream=None):
        allocations.append(size)
        return allocate(size, device, owner, stream)

    monkeypatch.setattr(management, "allocate_private_cast", admitted)
    dequantize = QuantizedTensor.dequantize

    def one_expert(tensor):
        assert len(tensor._params.orig_shape) == 2
        assert tensor._params.orig_shape[0] <= 131
        return dequantize(tensor)

    monkeypatch.setattr(QuantizedTensor, "dequantize", one_expert)
    for cancel in (True, False):
        try:
            with source.acquire(2, 256, 272, device="cpu", dtype=dtype) as pair:
                for project, reference in zip(pair, expected):
                    x = torch.linspace(-.3, .7, 2 * reference.shape[-1]).reshape(2, -1).to(dtype)
                    for local in (3, 11, 3):
                        torch.testing.assert_close(project(x, local), torch.nn.functional.linear(x, reference[256 + local]), rtol=2e-6, atol=1e-5)
                with pytest.raises(RuntimeError, match="already live"):
                    with source.acquire(2, 256, 272, device="cpu", dtype=dtype):
                        pass
                if cancel:
                    raise asyncio.CancelledError()
        except asyncio.CancelledError:
            assert cancel
    # Parts are read once per lease, not once per projection/token chunk.
    assert len(reads) == 8
    assert max(allocations) <= 16 * 131 * 32
    with pytest.raises(RuntimeError, match="outside its context"):
        pair[1](x, 3)
    checks = iter((False, True))
    original_check = ops.run_every_op

    def interrupt_preparation():
        if next(checks):
            raise asyncio.CancelledError()

    monkeypatch.setattr(ops, "run_every_op", interrupt_preparation)
    with pytest.raises(asyncio.CancelledError):
        with source.acquire(2, 256, 272, device="cpu", dtype=dtype):
            pytest.fail("Cancellation must interrupt preparation")
    monkeypatch.setattr(ops, "run_every_op", original_check)
    for first, last in ((-1, 1), (0, 17), (255, 257), (True, 2)):
        with pytest.raises(ValueError):
            with source.acquire(2, first, last, device="cpu", dtype=dtype):
                pass
    # A failed read also releases the exclusive lease and can retry safely.
    file = tmp_path / "gate-260.safetensors"
    saved = file.read_bytes()
    file.write_bytes(saved[:-20])
    with pytest.raises(SafetensorError):
        with source.acquire(2, 256, 272, device="cpu", dtype=dtype):
            pass
    file.write_bytes(saved)
    with source.acquire(2, 256, 272, device="cpu", dtype=dtype) as pair:
        x = torch.linspace(-.2, .9, 2 * expected[0].shape[-1]).reshape(2, -1).to(dtype)
        torch.testing.assert_close(pair[0](x, 11), torch.nn.functional.linear(x, expected[0][267]), rtol=2e-6, atol=1e-5)
