"""Observable packed checkpoint conversion, restart, and bounded expert reads."""

import json

import pytest
from safetensors.torch import save_file
import torch

from dinkster_inference import magi2_packed as packed


GATE = "block.layers.2.mlp.moe_mlp.W_gate_up"
DOWN = "block.layers.2.mlp.moe_mlp.W_down"


@pytest.mark.parametrize("encoding", ["int8-row", "nvfp4"])
def test_conversion_restart_and_nonzero_expert_reads(tmp_path, monkeypatch, encoding):
    generator = torch.Generator().manual_seed(71)
    tensors = {
        GATE: torch.randn(5, 6, 32, generator=generator).bfloat16(),
        DOWN: torch.randn(5, 3, 16, generator=generator).bfloat16(),
        "block.layers.2.mlp.router.weight": torch.randn(27, 8, generator=generator),
        "adapter.scalar": torch.tensor(1.25),
    }
    tensors[GATE][1] = 0
    tensors[GATE][3, 1, 7] = 37
    source = tmp_path / "source.safetensors"
    save_file(tensors, str(source))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, source.name)}))
    output = tmp_path / "packed"
    options = dict(encoding=encoding, experts_per_part=2, max_part_bytes=2048, max_working_bytes=12288)
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise InterruptedError("simulated interruption")
        return quantize(*args, **kwargs)

    quantize = packed.quantize_experts
    with monkeypatch.context() as patch:
        patch.setattr(packed, "quantize_experts", interrupted)
        with pytest.raises(InterruptedError):
            packed.convert_checkpoint(index, output, **options)
    assert not (output / "magi2-packed.json").exists()
    prior = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.glob("*.safetensors")}
    manifest_path = packed.convert_checkpoint(index, output, **options)
    for name, (data, mtime) in prior.items():
        assert (output / name).read_bytes() == data
        assert (output / name).stat().st_mtime_ns == mtime
    reader = packed.PackedCheckpoint(manifest_path)
    for key in (GATE, DOWN):
        for expert_id in (0, 1, 2, 4):
            actual = reader.read_expert(key, expert_id, dtype=torch.float32)
            reference = tensors[key][expert_id].float()
            assert actual.shape == reference.shape
            if encoding == "int8-row":
                bound = reference.abs().amax(dim=-1, keepdim=True) / 254 + 1e-6
                assert ((actual - reference).abs() <= bound).all()
            else:
                assert (actual - reference).square().sum() <= reference.square().sum() * 0.025
        with pytest.raises(ValueError):
            reader.read_expert(key, 5)
    for key in ("block.layers.2.mlp.router.weight", "adapter.scalar"):
        parts = [part for _, _, part in reader.iter_raw_parts(key)]
        actual = torch.cat(parts) if tensors[key].ndim else parts[0]
        assert torch.equal(actual, tensors[key])
        assert actual.dtype == tensors[key].dtype
    # Different workspace subtiles must not change scales or physical bytes.
    second = packed.convert_checkpoint(index, tmp_path / "repeat", **(options | {"max_working_bytes": 24576}))
    assert second.read_bytes() == manifest_path.read_bytes()
    for part in output.glob("*.safetensors"):
        assert part.stat().st_size <= 2048
        assert part.read_bytes() == (second.parent / part.name).read_bytes()
    # A repaired shard must match the original bytes and source; no silent mix.
    part = next(output.glob("*.safetensors"))
    original = part.read_bytes()
    part.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        packed.PackedCheckpoint(manifest_path)
    packed.convert_checkpoint(index, output, **options)
    assert part.read_bytes() == original
    manifest = json.loads(manifest_path.read_bytes())
    manifest["tensors"][GATE]["parts"][1]["start"] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Gap/overlap"):
        packed.PackedCheckpoint(manifest_path)
    # Same-sized source mutation cannot be accepted just because headers match.
    data = source.read_bytes()
    source.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="Source payload changed"):
        packed.convert_checkpoint(index, output, **options)


def test_nvfp4_physical_codes_scales_and_zero_blocks():
    values = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    weight = torch.stack((values, torch.full((16,), 2688.), torch.zeros(16))).unsqueeze(0)
    result = packed.quantize_experts(weight, "nvfp4")
    assert result["weight"][0, 0].tolist() == [0x10, 0x32, 0x54, 0x76, 0x90, 0xBA, 0xDC, 0xFE]
    assert result["weight_scale"].float().flatten().tolist() == [1, 448, 0]
    assert result["weight_scale_2"].item() == 1
    assert torch.equal(packed.dequantize_experts(result, "nvfp4", torch.float32), weight)
    # Codes 0,2,2,4,4,6,6 are round-to-nearest-even midpoint outcomes.
    weight[0, 0, :7] = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5])
    result = packed.quantize_experts(weight, "nvfp4")
    actual = packed.dequantize_experts(result, "nvfp4", torch.float32)[0, 0, :7]
    assert actual.tolist() == [0, 1, 1, 2, 2, 4, 4]


@pytest.mark.parametrize("bad", ["../escape.safetensors", "/tmp/escape.safetensors"])
def test_source_paths_cannot_escape(tmp_path, bad):
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": {GATE: bad}}))
    with pytest.raises(ValueError, match="local relative path"):
        packed.convert_checkpoint(index, tmp_path / "output")
