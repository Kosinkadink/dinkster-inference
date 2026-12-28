"""The local checkpoint evidence command must reject incomplete generation inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file
from dinkster_inference.cli_args import args

args.cpu = True

from tools.qwen_checkpoint_probe import (
    checkpoint_inventory,
    cpu_forward_check,
    load_checkpoint,
    qwen_model,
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
    with pytest.raises(
        ValueError, match="missing checkpoint tensors|unexpected tensor"
    ):
        checkpoint_inventory(tmp_path, capacity=7)

    config["tie_word_embeddings"] = "false"
    with pytest.raises(ValueError, match="must be a boolean"):
        qwen_model(config, torch.float32, "meta")
