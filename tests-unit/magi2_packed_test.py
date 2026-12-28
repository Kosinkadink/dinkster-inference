"""Observable packed checkpoint conversion, restart, and bounded expert reads."""

import builtins
import json
import os
from pathlib import Path
import struct

import pytest
from safetensors.torch import save_file
import torch

from dinkster_inference import magi2_packed as packed


GATE = "block.layers.2.mlp.moe_mlp.W_gate_up"
DOWN = "block.layers.2.mlp.moe_mlp.W_down"
ROUTER = "block.layers.2.mlp.moe_mlp.router.weight"
BIAS = "block.layers.2.mlp.moe_mlp.router.expert_bias"


@pytest.mark.parametrize("encoding", ["int8-row", "nvfp4"])
def test_conversion_restart_and_nonzero_expert_reads(tmp_path, monkeypatch, encoding):
    generator = torch.Generator().manual_seed(71)
    tensors = {
        GATE: torch.randn(5, 6, 32, generator=generator).bfloat16(),
        DOWN: torch.randn(5, 3, 16, generator=generator).bfloat16(),
        ROUTER: torch.randn(27, 8, generator=generator),
        BIAS: torch.linspace(-.5, .5, 27),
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
    assert not packed.is_packed_checkpoint(index)
    assert not packed.is_packed_checkpoint(source)
    assert packed.is_packed_checkpoint(manifest_path)
    indexed = packed.IndexedCheckpoint(index)
    assert set(indexed.tensors) == set(tensors)
    assert indexed.tensors[ROUTER]["dtype"] == "F32"
    for name, (data, mtime) in prior.items():
        assert (output / name).read_bytes() == data
        assert (output / name).stat().st_mtime_ns == mtime
    reader = packed.PackedCheckpoint(manifest_path)
    assert set(reader.tensors) == set(tensors)
    assert reader.tensors[GATE]["shape"] == list(tensors[GATE].shape)
    assert reader.tensors[ROUTER]["dtype"] == "F32"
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
    for key in (ROUTER, BIAS, "adapter.scalar"):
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


@pytest.mark.parametrize("encoding", ["int8-row", "nvfp4"])
def test_runtime_integrity_before_dense_and_cross_part_expert_reads(tmp_path, monkeypatch, encoding):
    generator = torch.Generator().manual_seed(316)
    tensors = {GATE: torch.randn(33, 8, 32, generator=generator).bfloat16(),
               ROUTER: torch.arange(24, dtype=torch.float32).reshape(3, 8)}
    source = tmp_path / "source.safetensors"
    save_file(tensors, str(source))
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, source.name)}))
    manifest = packed.convert_checkpoint(index, tmp_path / "packed", encoding=encoding,
                                         experts_per_part=16, max_part_bytes=16384, max_working_bytes=32768)
    metadata = json.loads(manifest.read_bytes())
    files = {manifest.parent / part["file"] for tensor in metadata["tensors"].values() for part in tensor["parts"]}
    header_bytes = {}
    for file in files:
        with file.open("rb") as stream:
            header_bytes[file] = 8 + struct.unpack("<Q", stream.read(8))[0]
    reads = dict.fromkeys(files, 0)

    class CountedFile:
        def __init__(self, file, *args, **kwargs):
            self.path = Path(file)
            self.stream = builtins.open(file, *args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size):
            value = self.stream.read(size)
            reads[self.path] += len(value)
            return value

    monkeypatch.setattr(packed, "open", CountedFile, raising=False)
    reader = packed.PackedCheckpoint(manifest, verification="on_read")
    assert reads == header_bytes
    for _ in range(2):
        parts = list(reader.iter_expert_parts(GATE, 15, 17))
        assert [(lo, hi) for lo, hi, _ in parts] == [(15, 16), (16, 17)]
        for component, expected in packed.quantize_experts(tensors[GATE][15:17], encoding).items():
            actual = torch.cat([part[component].view(torch.uint8) for _, _, part in parts])
            assert torch.equal(actual, expected.view(torch.uint8))
        assert torch.equal(next(reader.iter_raw_parts(ROUTER))[2], tensors[ROUTER])
    used = {manifest.parent / part["file"] for key in (GATE, ROUTER)
            for part in metadata["tensors"][key]["parts"] if key == ROUTER or part["start"] < 17}
    assert reads == {file: size + (file.stat().st_size if file in used else 0) for file, size in header_bytes.items()}
    before = reads.copy()
    reader.verify_all()
    assert reads == {file: before[file] + file.stat().st_size for file in files}
    # Cache reuse must not bypass checks after replacement, even of valid bytes.
    expert_file = manifest.parent / metadata["tensors"][GATE]["parts"][0]["file"]
    replacement = expert_file.with_suffix(".replacement")
    replacement.write_bytes(expert_file.read_bytes())
    os.replace(replacement, expert_file)
    with pytest.raises(ValueError, match="shard changed"):
        next(reader.iter_expert_parts(GATE, 15, 17))
    with pytest.raises(ValueError, match="shard changed"):
        reader.read_expert(GATE, 0)
    # A pre-existing corrupt payload passes metadata checks but never yields.
    data = expert_file.read_bytes()
    expert_file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    reader = packed.PackedCheckpoint(manifest, verification="on_read")
    with pytest.raises(ValueError, match="checksum"):
        next(reader.iter_expert_parts(GATE, 0, 1))
    with pytest.raises(ValueError, match="checksum"):
        packed.PackedCheckpoint(manifest)
    expert_file.write_bytes(data)
    reader = packed.PackedCheckpoint(manifest, verification="on_read")
    next(reader.iter_raw_parts(ROUTER))
    dense_file = manifest.parent / metadata["tensors"][ROUTER]["parts"][0]["file"]
    before = dense_file.stat()
    with dense_file.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([value[0] ^ 1]))
    os.utime(dense_file, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="shard changed"):
        next(reader.iter_raw_parts(ROUTER))
    reader = packed.PackedCheckpoint(manifest, verification="on_read")
    with pytest.raises(ValueError, match="checksum"):
        next(reader.iter_raw_parts(ROUTER))
    # Rewriting the manifest invalidates the entire reader snapshot too.
    manifest.write_bytes(manifest.read_bytes())
    with pytest.raises(ValueError, match="manifest changed"):
        next(reader.iter_expert_parts(GATE, 0, 1))
    # A change after the copy must fail before the public iterator yields.
    reader = packed.PackedCheckpoint(manifest, verification="on_read")
    safe_open = packed.safe_open

    class ChangedDuringRead:
        def __init__(self, file, **kwargs):
            self.file = file
            self.context = safe_open(file, **kwargs)

        def __enter__(self):
            return self.context.__enter__()

        def __exit__(self, *args):
            self.context.__exit__(*args)
            self.file.write_bytes(self.file.read_bytes())

    monkeypatch.setattr(packed, "safe_open", ChangedDuringRead)
    with pytest.raises(ValueError, match="shard changed"):
        next(reader.iter_expert_parts(GATE, 0, 1))


def test_dispatch_rejects_invalid_metadata_without_fallback(tmp_path):
    path = tmp_path / "renamed.json"
    path.write_text(json.dumps({"format": "magi2-packed-v999"}))
    assert packed.is_packed_checkpoint(path)
    with pytest.raises(ValueError, match="Unsupported MAGI-2"):
        packed.PackedCheckpoint(path)
    path.write_text('{"format":"magi2-packed-v1","format":"other"}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        packed.is_packed_checkpoint(path)
    path.write_text('{"format":')
    with pytest.raises(ValueError):
        packed.is_packed_checkpoint(path)
    path.write_text(json.dumps({"format": 7}))
    assert not packed.is_packed_checkpoint(path)


@pytest.mark.parametrize("encoding", ["int8-row", "nvfp4"])
def test_head_local_ranges_cross_different_projection_part_boundaries(tmp_path, encoding):
    gate = GATE.replace("layers.2.", "layers.37.")
    down = DOWN.replace("layers.2.", "layers.37.")
    generator = torch.Generator().manual_seed(439)
    tensors = {gate: torch.randn(512, 32, 16, generator=generator).bfloat16(),
               down: torch.randn(512, 16, 16, generator=generator).bfloat16()}
    factors = torch.tensor([2. ** (i % 12 - 6) for i in range(512)]).reshape(-1, 1, 1)
    for key in tensors:
        tensors[key] = (tensors[key] * factors).bfloat16()
        tensors[key][270] = 0
    source = tmp_path / "source.safetensors"
    save_file(tensors, str(source))
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, source.name)}))
    raw = packed.IndexedCheckpoint(index, max_read_bytes=5120)
    for key, reference in tensors.items():
        assert torch.equal(raw.read_experts(key, 265, 277), reference[265:277])
        spans = list(raw.iter_expert_parts(key, 265, 277))
        assert len(spans) > 1
        assert torch.equal(torch.cat([p["weight"] for _, _, p in spans]), reference[265:277])
        with pytest.raises(ValueError, match="use bounded expert reads"):
            next(raw.iter_raw_parts(key))
    manifest = packed.convert_checkpoint(index, tmp_path / "packed", encoding=encoding,
                                          experts_per_part=7, max_part_bytes=6144,
                                          max_working_bytes=32768)
    reader = packed.PackedCheckpoint(manifest)
    assert reader.logical_shapes == {gate: (512, 32, 16), down: (512, 16, 16)}
    boundaries = []
    for key, reference in tensors.items():
        # Head 1, local IDs 9..20, unaligned at both ends, preserving row 270.
        ranges = []
        decoded = []
        expected = packed.quantize_experts(reference[265:277], encoding)
        for lo, hi, components in reader.iter_expert_parts(key, 265, 277):
            ranges.append((lo, hi))
            for name, value in components.items():
                assert torch.equal(value.view(torch.uint8), expected[name][lo - 265:hi - 265].view(torch.uint8))
            decoded.append(packed.dequantize_experts(components, encoding, torch.float32))
        assert ranges[0][0] == 265 and ranges[-1][1] == 277 and len(ranges) > 1
        assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
        boundaries.append(ranges)
        actual = reader.read_experts(key, 265, 277, dtype=torch.float32)
        assert torch.equal(actual, torch.cat(decoded))
        assert actual.shape == (12, *reference.shape[1:])
        assert not actual[5].count_nonzero()
        expected_float = reference[265:277].float()
        if encoding == "int8-row":
            assert ((actual - expected_float).abs() <= expected_float.abs().amax(-1, keepdim=True) / 254 + 1e-5).all()
        else:
            assert (actual - expected_float).square().sum() < expected_float.square().sum() * .025
        for start, stop in ((0, 16), (255, 256), (256, 272), (511, 512)):
            assert reader.read_experts(key, start, stop).shape[0] == stop - start
        for start, stop in ((-1, 1), (255, 257), (0, 17), (512, 513), (265, 265), (True, 2)):
            with pytest.raises(ValueError, match="within one head"):
                reader.read_experts(key, start, stop)
    assert boundaries[0] != boundaries[1]
    content = json.loads(manifest.read_bytes())
    content["tensors"][gate]["encoding"] = "raw"
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="Unsupported tensor encoding"):
        packed.PackedCheckpoint(manifest)


def test_released_index_dense_precision_and_preallocation_validation(tmp_path):
    generator = torch.Generator().manual_seed(931)
    tensors = {GATE: torch.randn(5, 6, 32, generator=generator).bfloat16(),
               DOWN: torch.randn(5, 3, 16, generator=generator).bfloat16(),
               ROUTER: torch.randn(27, 8, generator=generator),
               BIAS: torch.linspace(-.2, .8, 27),
               "adapter.scalar": torch.tensor(1.125)}
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    save_file({GATE: tensors[GATE], ROUTER: tensors[ROUTER]}, str(first))
    save_file({key: value for key, value in tensors.items() if key not in (GATE, ROUTER)}, str(second))
    weight_map = {key: first.name if key in (GATE, ROUTER) else second.name for key in tensors}
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    reader = packed.IndexedCheckpoint(index, max_read_bytes=768)
    assert reader.logical_shapes == {key: tuple(value.shape) for key, value in tensors.items()}
    for key in (ROUTER, BIAS, "adapter.scalar"):
        parts = [value for _, _, value in reader.iter_raw_parts(key)]
        assert all(value.numel() * value.element_size() <= 768 for value in parts)
        actual = torch.cat(parts) if tensors[key].ndim else parts[0]
        assert actual.dtype == torch.float32 and torch.equal(actual, tensors[key])
    for key in (GATE, DOWN):
        assert torch.equal(reader.read_experts(key, 1, 5), tensors[key][1:5])
        assert torch.equal(reader.read_experts(key, 1, 5, dtype=torch.float32), tensors[key][1:5].float())
    with pytest.raises(ValueError, match="Read budget"):
        packed.IndexedCheckpoint(index, max_read_bytes=32)
    index.write_text(json.dumps({"weight_map": {key: name for key, name in weight_map.items() if key != BIAS}}))
    with pytest.raises(ValueError, match="Index/header key mismatch"):
        packed.IndexedCheckpoint(index)
    index.write_text(json.dumps({"weight_map": weight_map}))
    # A late source shard must fail construction before the caller loads dense tensors.
    with second.open("r+b") as stream:
        stream.truncate(second.stat().st_size - 1)
    with pytest.raises(ValueError, match="payload length mismatch"):
        packed.IndexedCheckpoint(index)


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
