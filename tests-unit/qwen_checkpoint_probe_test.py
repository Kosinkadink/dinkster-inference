"""The local checkpoint evidence command must reject incomplete generation inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from dinkster_inference.cli_args import args

args.cpu = True

from tools.qwen_checkpoint_probe import (
    checkpoint_inventory,
    cpu_forward_check,
    load_checkpoint,
    qwen_model,
    smoke_checkpoint,
)


def test_cpu_smoke_command(tmp_path):
    output = tmp_path / "result.json"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.qwen_checkpoint_probe",
            "--smoke",
            "--output",
            str(output),
        ],
        cwd=root,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "DINKSTER_ACCELERATOR": "cpu"},
        check=True,
    )
    result = json.loads(output.read_text())["smoke"]
    assert result["status"] == "cpu_smoke_pass"
    assert all(
        row["callbacks_match"] and row["device"] == "cpu" for row in result["checks"]
    )


@pytest.mark.parametrize("tied", [False, True])
def test_sharded_checkpoint_requires_complete_generation_weights(tmp_path, tied):
    config = dict(
        model_type="qwen3",
        vocab_size=17,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        tie_word_embeddings=tied,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = qwen_model(config, torch.float32, "meta")
    generator = torch.Generator(device="cpu").manual_seed(4)
    generation_key = "model.embed_tokens.weight" if tied else "lm_head.weight"
    body = {
        name: torch.randn(value.shape, generator=generator) * 0.02
        for name, value in model.state_dict().items()
        if name not in {"model.lm_head.weight", generation_key}
    }
    head = {generation_key: torch.randn(17, 16, generator=generator)}
    save_file(body, tmp_path / "body.safetensors")
    save_file(head, tmp_path / "head.safetensors")
    weight_map = {
        **dict.fromkeys(body, "body.safetensors"),
        generation_key: "head.safetensors",
    }
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    report = checkpoint_inventory(tmp_path, capacity=7, batch=3)
    assert report["weight_bytes"] == sum(
        value.numel() * 4 for value in [*body.values(), *head.values()]
    )
    assert report["kv_bytes"] == 2 * 2 * 3 * 7 * 128 * 4
    loaded = load_checkpoint(report)
    assert hasattr(loaded.model, "lm_head") == (not tied)
    module = loaded.model.embed_tokens if tied else loaded.model.lm_head
    assert torch.equal(module.weight, head[generation_key])
    cpu_forward_check(loaded, [1, 4], outputs=2)

    # Missing generation weights never leave an invented head or embedding.
    save_file({}, tmp_path / "head.safetensors")
    with pytest.raises(
        ValueError, match=f"missing checkpoint tensors: {generation_key}"
    ):
        checkpoint_inventory(tmp_path, capacity=7)
    with pytest.raises(ValueError, match="some model tensors remain unfilled"):
        load_checkpoint(report)
    save_file({generation_key: torch.zeros(16, 17)}, tmp_path / "head.safetensors")
    with pytest.raises(ValueError, match="unexpected tensor or shape"):
        checkpoint_inventory(tmp_path, capacity=7)
    save_file(head, tmp_path / "head.safetensors")
    weight_map[generation_key] = "body.safetensors"
    index.write_text(json.dumps({"weight_map": weight_map}))
    with pytest.raises(ValueError, match="missing checkpoint tensors"):
        checkpoint_inventory(tmp_path, capacity=7)

    save_file(
        {**head, "unexpected.weight": torch.zeros(1)}, tmp_path / "head.safetensors"
    )
    with pytest.raises(ValueError, match="unexpected tensors"):
        load_checkpoint(report)
    save_file(head, tmp_path / "head.safetensors")
    weight_map[generation_key] = "head.safetensors"
    index.write_text(json.dumps({"weight_map": weight_map}))
    config["tie_word_embeddings"] = not tied
    (tmp_path / "config.json").write_text(json.dumps(config))
    if tied:
        with pytest.raises(ValueError, match="missing checkpoint tensors"):
            checkpoint_inventory(tmp_path, capacity=7)
    else:
        with pytest.raises(ValueError, match="tied lm_head.weight must equal"):
            load_checkpoint(checkpoint_inventory(tmp_path, capacity=7))

    config["tie_word_embeddings"] = "false"
    with pytest.raises(ValueError, match="must be a boolean"):
        qwen_model(config, torch.float32, "meta")


@pytest.mark.parametrize("layout", ["single", "head_first", "head_last"])
def test_redundant_tied_head_is_validated_but_not_loaded_twice(tmp_path, layout):
    from dinkster_inference.qwen_placement import place_qwen_ranges

    torch.set_num_threads(1)
    with smoke_checkpoint(tied=True) as directory:
        config = (directory / "config.json").read_text()
        weights = load_file(directory / "model.safetensors")
        canonical = load_checkpoint(checkpoint_inventory(directory, capacity=16))
    expected = cpu_forward_check(canonical, [3, 11, 5, 23])["tokens"]
    (tmp_path / "config.json").write_text(config)
    head = {"lm_head.weight": weights["model.embed_tokens.weight"].clone()}
    if layout == "single":
        head_path = tmp_path / "model.safetensors"
        save_file({**weights, **head}, head_path)
    else:
        head_name, body_name = (
            ("a.safetensors", "z.safetensors")
            if layout == "head_first"
            else ("z.safetensors", "a.safetensors")
        )
        head_path = tmp_path / head_name
        save_file(head, head_path)
        save_file(weights, tmp_path / body_name)
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        **dict.fromkeys(weights, body_name),
                        "lm_head.weight": head_name,
                    }
                }
            )
        )
    report = checkpoint_inventory(tmp_path, capacity=16)
    resident = sum(value.numel() * value.element_size() for value in weights.values())
    redundant = head["lm_head.weight"].numel() * 4
    assert report["weight_bytes"] == resident
    assert report["checkpoint_weight_bytes"] == resident + redundant
    assert report["redundant_tied_weight_bytes"] == redundant
    loaded = load_checkpoint(report)
    assert not hasattr(loaded.model, "lm_head")
    assert sum(value.numel() * 4 for value in loaded.parameters()) == resident
    assert cpu_forward_check(loaded, [3, 11, 5, 23])["tokens"] == expected
    with place_qwen_ranges(loaded, ["cpu:0", "cpu:1"], 16, counts=[1, 2]) as (
        placed,
        _,
    ):
        assert cpu_forward_check(placed, [3, 11, 5, 23])["tokens"] == expected

    # A redundant head never substitutes for a missing canonical embedding.
    body_without_embedding = {
        key: value
        for key, value in weights.items()
        if key != "model.embed_tokens.weight"
    }
    if layout == "single":
        save_file({**body_without_embedding, **head}, head_path)
    else:
        save_file(body_without_embedding, tmp_path / body_name)
    with pytest.raises(
        ValueError, match="missing checkpoint tensors: model.embed_tokens.weight"
    ):
        checkpoint_inventory(tmp_path, capacity=16)
    with pytest.raises(ValueError, match="some model tensors remain unfilled"):
        load_checkpoint(report)
    if layout != "single":
        save_file(weights, tmp_path / body_name)

    head["lm_head.weight"][0, 0] += 1
    save_file({**weights, **head} if layout == "single" else head, head_path)
    with pytest.raises(ValueError, match="tied lm_head.weight must equal"):
        load_checkpoint(checkpoint_inventory(tmp_path, capacity=16))
    # Header validation must still reject malformed optional aliases.
    head["lm_head.weight"] = torch.zeros(32, 67)
    save_file({**weights, **head} if layout == "single" else head, head_path)
    with pytest.raises(ValueError, match="unexpected tensor or shape: lm_head.weight"):
        checkpoint_inventory(tmp_path, capacity=16)
    assert not torch.cuda.is_initialized()
