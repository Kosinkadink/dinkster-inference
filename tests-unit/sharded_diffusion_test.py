import json

import dinkster_aimdo.model_mmap
import pytest
import torch
from safetensors.torch import save_file

from dinkster_inference.cli_args import args

args.cpu = True

from comfy_test.load_torch_file_test import CPUModelMMAP
from dinkster_inference import memory_management, sd, utils


@pytest.mark.parametrize("mapped", [False, True])
def test_local_shards_match_single_file_and_cached_reload(tmp_path, monkeypatch, mapped):
    monkeypatch.setattr(memory_management, "aimdo_enabled", mapped)
    monkeypatch.setattr(dinkster_aimdo.model_mmap, "ModelMMAP", CPUModelMMAP)
    weights = {
        "img_in.proj.weight": torch.full((128, 16, 1, 2, 2), 0.125),
        "final_layer.linear.weight": torch.full((64, 128), -0.25),
        "txt_in.input_embedder.weight": torch.full((128, 32), 1.00390625),
        "txt_in.individual_token_refiner.blocks.0.norm1.weight": torch.ones(128),
    }
    metadata = {"format": "pt", "description": "bounded local shards"}
    single = tmp_path / "single.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    save_file(weights, single, metadata=metadata)
    assignment = {}
    for i, keys in enumerate((list(weights)[::2], list(weights)[1::2])):
        name = f"part-{i}.safetensors"
        save_file({key: weights[key] for key in keys}, tmp_path / name, metadata=metadata)
        assignment.update({key: name for key in keys})
    index.write_text(json.dumps({"metadata": {"total_size": 123}, "weight_map": assignment}))
    loaded = {}
    original = utils.load_torch_file

    def capture(path, **kwargs):
        tensors, info = original(path, **kwargs)
        loaded.update(tensors)
        assert info == metadata
        return tensors, info

    monkeypatch.setattr(utils, "load_torch_file", capture)
    original_state_loader = sd.load_diffusion_model_state_dict

    def check_assembly(state, **kwargs):
        assert kwargs["metadata"] == metadata
        assert state.keys() == weights.keys()
        assert all(state[key] is loaded[key] for key in state)
        return original_state_loader(state, **kwargs)

    monkeypatch.setattr(sd, "load_diffusion_model_state_dict", check_assembly)
    options = {"dtype": torch.float32}
    reference = sd.load_diffusion_model(str(single), options, disable_dynamic=True)
    sharded = sd.load_diffusion_model(str(index), options, disable_dynamic=True)
    key = "txt_in.input_embedder.weight"
    actual = sharded.model.diffusion_model.txt_in.input_embedder.weight
    torch.testing.assert_close(actual, weights[key], rtol=0, atol=0)
    x = torch.arange(32, dtype=torch.float32).reshape(1, 32)
    torch.testing.assert_close(
        torch.nn.functional.linear(x, actual),
        torch.nn.functional.linear(x, reference.model.diffusion_model.txt_in.input_embedder.weight),
        rtol=0, atol=0,
    )
    storage = loaded[key].untyped_storage()
    assert storage._comfy_source_path == str(tmp_path / assignment[key])
    if mapped:
        assert storage._comfy_tensor_file_slice is not None
        assert storage._comfy_tensor_mmap_refs
    factory, arguments = sharded.cached_patcher_init
    reloaded = factory(*arguments, disable_dynamic=True)
    torch.testing.assert_close(reloaded.model.diffusion_model.txt_in.input_embedder.weight, weights[key], rtol=0, atol=0)
    assert options == {"dtype": torch.float32}


@pytest.mark.parametrize("invalid", [
    "empty", "duplicate", "missing", "parent", "absolute", "backslash", "suffix",
    "symlink", "wrong_assignment", "extra", "metadata",
])
def test_invalid_shard_index_fails_before_model_allocation(tmp_path, monkeypatch, invalid):
    index = tmp_path / "model.safetensors.index.json"
    save_file({"a": torch.tensor([1.00390625])}, tmp_path / "a.safetensors", metadata={"format": "pt"})
    save_file({"b": torch.tensor([-2.0])}, tmp_path / "b.safetensors", metadata={"format": "pt"})
    assignment = {"a": "a.safetensors", "b": "b.safetensors"}
    if invalid == "empty":
        assignment = {}
    elif invalid == "missing":
        assignment["b"] = "missing.safetensors"
    elif invalid in ("parent", "absolute", "backslash", "suffix"):
        assignment["b"] = {"parent": "../b.safetensors", "absolute": str(tmp_path / "b.safetensors"),
                           "backslash": "sub\\b.safetensors", "suffix": "b.pt"}[invalid]
    elif invalid == "symlink":
        outside = tmp_path / "outside"
        outside.mkdir()
        save_file({"b": torch.ones(1)}, outside / "b.safetensors")
        (tmp_path / "link.safetensors").symlink_to(outside / "b.safetensors")
        assignment["b"] = "link.safetensors"
    elif invalid == "wrong_assignment":
        assignment = {"b": "a.safetensors", "a": "b.safetensors"}
    elif invalid == "extra":
        save_file({"b": torch.ones(1), "extra": torch.ones(1)}, tmp_path / "b.safetensors")
    elif invalid == "metadata":
        save_file({"b": torch.ones(1)}, tmp_path / "b.safetensors", metadata={"format": "other"})
    text = json.dumps({"weight_map": assignment})
    if invalid == "duplicate":
        text = '{"weight_map":{"a":"a.safetensors","a":"b.safetensors"}}'
    index.write_text(text)

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid index reached model detection/allocation")

    monkeypatch.setattr(sd, "load_diffusion_model_state_dict", forbidden)
    with pytest.raises(ValueError):
        sd.load_diffusion_model(str(index))
