import json
import os
import sys
import types

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import memory_management, model_base, sd, supported_models
from dinkster_inference.magi2_index import IndexedCheckpoint
from safetensors.torch import save_file


@pytest.fixture
def indexed_checkpoint(tmp_path):
    bank = "block.layers.2.mlp.moe_mlp.W_gate_up"
    values = {
        "pre_adapter.video_embedder.weight": torch.tensor([[1.00390625, -3.125]], dtype=torch.float32),
        bank: torch.arange(35 * 4 * 3, dtype=torch.bfloat16).reshape(35, 4, 3),
    }
    save_file({"pre_adapter.video_embedder.weight": values["pre_adapter.video_embedder.weight"]}, tmp_path / "a.safetensors")
    save_file({bank: values[bank]}, tmp_path / "z.safetensors")
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(json.dumps({
        "metadata": {"total_size": sum(w.numel() * w.element_size() for w in values.values())},
        "weight_map": {"pre_adapter.video_embedder.weight": "a.safetensors", bank: "z.safetensors"},
    }))
    return path, values, bank


def test_indexed_reader_preserves_dense_fp32_and_reads_only_requested_expert(indexed_checkpoint):
    path, values, bank = indexed_checkpoint
    reader = IndexedCheckpoint(path)
    dense = list(reader.iter_raw_parts("pre_adapter.video_embedder.weight"))[0][2]
    torch.testing.assert_close(dense, values["pre_adapter.video_embedder.weight"], rtol=0, atol=0)
    assert dense.dtype == torch.float32
    for expert_id in (0, 16, 17, 34):
        expert = reader.read_expert(bank, expert_id, dtype=torch.float32)
        torch.testing.assert_close(expert, values[bank][expert_id].float(), rtol=0, atol=0)
        assert expert.shape == (4, 3)
    with pytest.raises(ValueError, match="bounded expert reads"):
        list(reader.iter_raw_parts(bank))
    for invalid_id in (-1, 35, True):
        with pytest.raises(ValueError, match="valid global expert ID"):
            reader.read_expert(bank, invalid_id)


@pytest.mark.parametrize("changed", ["model.safetensors.index.json", "a.safetensors", "z.safetensors"])
def test_indexed_reader_invalidates_all_reads_after_any_file_replacement(indexed_checkpoint, changed):
    path, _, bank = indexed_checkpoint
    reader = IndexedCheckpoint(path)
    original = path.parent / changed
    before = original.stat()
    replacement = path.parent / "replacement"
    replacement.write_bytes(original.read_bytes())
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    replacement.replace(original)
    with pytest.raises(ValueError, match="reload the complete index"):
        reader.read_expert(bank, 17)
    with pytest.raises(ValueError, match="reload the complete index"):
        list(reader.iter_raw_parts("pre_adapter.video_embedder.weight"))


@pytest.mark.parametrize("invalid", ["missing_shard", "extra_tensor", "traversal", "duplicate_key", "truncated", "total_size"])
def test_ordinary_index_loader_rejects_invalid_files_before_tensor_reads(indexed_checkpoint, monkeypatch, invalid):
    path, _, bank = indexed_checkpoint
    data = json.loads(path.read_text())
    if invalid == "missing_shard":
        (path.parent / "z.safetensors").unlink()
    elif invalid == "extra_tensor":
        save_file({bank: torch.ones(1, 2, 3, dtype=torch.bfloat16), "unexpected": torch.ones(1)}, path.parent / "z.safetensors")
    elif invalid == "traversal":
        data["weight_map"][bank] = "../z.safetensors"
    elif invalid == "duplicate_key":
        path.write_text('{"weight_map":{},"weight_map":{}}')
    elif invalid == "truncated":
        shard = path.parent / "z.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
    else:
        data["metadata"]["total_size"] += 1
    if invalid != "duplicate_key":
        path.write_text(json.dumps(data))

    def forbidden_mapping(*args, **kwargs):
        pytest.fail("Invalid index reached tensor mapping")

    monkeypatch.setattr("dinkster_inference.magi2_index.safe_open", forbidden_mapping)
    with pytest.raises((ValueError, OSError)):
        sd.load_diffusion_model(path, disable_dynamic=True)


def test_ordinary_index_loader_rejects_incomplete_release_before_dense_mapping(indexed_checkpoint, monkeypatch):
    path, _, _ = indexed_checkpoint

    def forbidden_mapping(*args, **kwargs):
        pytest.fail("Incomplete release reached tensor mapping")

    monkeypatch.setattr("dinkster_inference.magi2_index.safe_open", forbidden_mapping)
    with pytest.raises(ValueError, match="complete released dense and expert tensor set"):
        sd.load_diffusion_model(path, disable_dynamic=True)


def test_ordinary_loader_rejects_unknown_packed_version_explicitly(tmp_path):
    path = tmp_path / "magi2-packed.json"
    path.write_text(json.dumps({"format": "magi2-packed-v2"}))
    with pytest.raises(ValueError, match="Unsupported MAGI-2 packed format"):
        sd.load_diffusion_model(path, disable_dynamic=True)


def test_packed_wrapper_preserves_inputs_and_requires_scoped_source(monkeypatch):
    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            self.weight = torch.nn.Parameter(torch.empty(1, device=device, dtype=torch.float32))

        def forward(self, x, text, coords, modality, time_features, *, source, transformer_options):
            assert x.dtype == text.dtype == coords.dtype == time_features.dtype == torch.float32
            assert modality.dtype == torch.int64
            assert source is transformer_options["magi2_source"]
            return x + time_features

    module = types.ModuleType("dinkster_inference.ldm.magi2.model")
    module.Magi2Transformer = Transformer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config = supported_models.MAGI2({"image_model": "magi2"})
    config.set_inference_dtype(torch.bfloat16, None)
    model = config.get_model({}, device=torch.device("cpu"))
    assert isinstance(model, model_base.MAGI2)
    x = torch.tensor([[1.00390625, -2.5]])
    features = torch.tensor([[0.125, 7.0]])
    inputs = dict(c_crossattn=x, coords=x, modality=torch.tensor([0]), time_features=features)
    with pytest.raises(ValueError, match="per-call"):
        model.apply_model(x, torch.tensor([0.2]), **inputs)
    with pytest.raises(ValueError, match="time_features"):
        model.apply_model(x, None, transformer_options={"magi2_source": object()})
    options = {"magi2_source": object()}
    actual = model.apply_model(x, torch.tensor([0.2]), transformer_options=options, **inputs)
    torch.testing.assert_close(actual, x + features, rtol=0, atol=0)


@pytest.mark.parametrize("invalid,aimdo", [(None, False), (None, True), ("missing_dense", False), ("missing_bank", False), ("bank_shape", False), ("precision", False)])
def test_ordinary_loader_validates_before_reading_and_keeps_dense_precision(tmp_path, monkeypatch, invalid, aimdo):
    # Contract doubles keep this public-loader test independent of model width and codecs.
    monkeypatch.setattr(memory_management, "aimdo_enabled", aimdo)
    monkeypatch.setattr(sd.model_detection, "detect_unet_config", lambda state, prefix: {"image_model": "magi2"})

    class Transformer(torch.nn.Module):
        def __init__(self, *, device, dtype, operations):
            super().__init__()
            self.dtype = dtype
            self.adapter = torch.nn.Parameter(torch.empty(2, device=device, dtype=torch.float32))
            self.projection = operations.Linear(1, 1, bias=False, device=device, dtype=dtype)

    tensors = {
        "adapter": {"shape": [2], "dtype": "F32", "encoding": "raw"},
        "projection.weight": {"shape": [1, 1], "dtype": "BF16", "encoding": "raw"},
    }
    for layer in range(2, 38):
        for name, shape in (("W_gate_up", [4096, 4096, 512]), ("W_down", [4096, 512, 2048])):
            tensors[f"block.layers.{layer}.mlp.moe_mlp.{name}"] = {
                "shape": shape, "dtype": "BF16", "encoding": "int8-row",
            }
    if invalid == "missing_dense":
        tensors.pop("projection.weight")
    elif invalid == "missing_bank":
        tensors.pop("block.layers.37.mlp.moe_mlp.W_down")
    elif invalid == "bank_shape":
        tensors["block.layers.2.mlp.moe_mlp.W_down"]["shape"] = [4096, 2048, 512]
    elif invalid == "precision":
        tensors["adapter"]["dtype"] = "BF16"
    path = tmp_path / "magi2-packed.json"
    path.write_text(json.dumps({"format": "magi2-packed-v1", "tensors": tensors}))

    class Reader:
        def __init__(self, path):
            self.manifest = json.loads(path.read_text())

        def iter_raw_parts(self, key):
            if invalid:
                pytest.fail("Invalid checkpoint reached tensor allocation")
            if key == "adapter":
                yield 0, 1, torch.tensor([1.00390625], dtype=torch.float32)
                yield 1, 2, torch.tensor([-3.125], dtype=torch.float32)
            elif key == "projection.weight":
                yield 0, 1, torch.tensor([[2.5]], dtype=torch.bfloat16)
            else:
                pytest.fail("Loader attempted to expand an expert bank")

    for name, symbol, value in (
        ("dinkster_inference.ldm.magi2.model", "Magi2Transformer", Transformer),
        ("dinkster_inference.magi2_packed", "PackedCheckpoint", Reader),
    ):
        module = types.ModuleType(name)
        setattr(module, symbol, value)
        monkeypatch.setitem(sys.modules, name, module)
    if invalid:
        with pytest.raises(ValueError, match="MAGI-2"):
            sd.load_diffusion_model(path, disable_dynamic=True)
        return
    patcher = sd.load_diffusion_model(path, disable_dynamic=True)
    weights = patcher.model.diffusion_model.state_dict()
    torch.testing.assert_close(weights["adapter"], torch.tensor([1.00390625, -3.125]), rtol=0, atol=0)
    assert weights["projection.weight"].dtype == torch.bfloat16
    assert set(weights) == {"adapter", "projection.weight"}
