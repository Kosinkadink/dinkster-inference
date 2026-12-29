"""CPU-only CLI checks for claimed-device limits; no model or CUDA execution."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tools import qwen_checkpoint_probe, qwen_replay_probe


@pytest.mark.parametrize(
    "devices", [["cuda", "cuda:0"], ["cuda:0", "cuda:0"], ["cpu:0"]]
)
def test_device_aliases_are_rejected_before_allocator_changes(
    monkeypatch, tmp_path, devices
):
    fractions = {torch.device("cuda:0"): 0.73}

    def set_fraction(value, device):
        fractions[device] = value

    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)
    monkeypatch.setattr(
        sys, "argv",
        [
            "probe", "--checkpoint", str(tmp_path),
            "--prompt-ids", str(tmp_path / "unused.json"),
            "--devices", *devices, "--allocator-cap-gib", "48",
            "--output", str(tmp_path / "result.json"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        qwen_replay_probe.main()
    assert error.value.code == 2
    assert fractions == {torch.device("cuda:0"): 0.73}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("failure", [None, "generation", "second_cap"])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_limits_preserve_allocator_state_after_cli_exit(
    monkeypatch, tmp_path, failure, diagnostics
):
    prompt = tmp_path / "prompt.json"
    prompt.write_text("[3, 11, 5]")
    output = tmp_path / "result.json"
    first, second = torch.device("cuda:0"), torch.device("cuda:1")
    fractions = {first: 0.73, second: 0.61}
    original = dict(fractions)
    rejected = False

    def set_fraction(value, device):
        nonlocal rejected
        fractions[device] = value
        if failure == "second_cap" and device == second and not rejected:
            rejected = True
            raise RuntimeError("second cap failed after mutation")

    def run(model, ids, devices, outputs, **options):
        assert fractions == {first: 0.5, second: 0.5}
        assert options["room"] == [46 * 2**30, 46 * 2**30]
        assert options["diagnostics"] is diagnostics
        assert ids == [3, 11, 5]
        if failure == "generation":
            raise RuntimeError("generation failed")
        return {"token_agreement": True}

    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda device: SimpleNamespace(total_memory=96 * 2**30),
    )
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda device: fractions[device]
    )
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)
    monkeypatch.setattr(
        qwen_checkpoint_probe, "checkpoint_inventory",
        lambda *args: {"weight_bytes": 1},
    )
    monkeypatch.setattr(qwen_checkpoint_probe, "load_checkpoint", lambda report: object())
    monkeypatch.setattr(qwen_replay_probe, "check_replay", run)
    monkeypatch.setattr(
        sys, "argv",
        [
            "probe", "--checkpoint", str(tmp_path), "--prompt-ids", str(prompt),
            "--devices", "cuda:0", "cuda:1", "--allocator-cap-gib", "48",
            "--planner-room-gib", "46", "--output", str(output),
            *(["--diagnostics"] if diagnostics else []),
        ],
    )
    if failure is None:
        qwen_replay_probe.main()
        result = json.loads(output.read_text())
        assert result["token_agreement"]
        assert result["memory_limits"]["torch_allocator_cap_bytes_per_device"] == 48 * 2**30
        assert result["memory_limits"]["planner_room_bytes_per_device"] == 46 * 2**30
        assert result["memory_limits"]["physical_free_room_reservation"] is False
    else:
        message = "generation failed" if failure == "generation" else "second cap failed"
        with pytest.raises(RuntimeError, match=message):
            qwen_replay_probe.main()
        assert message in json.loads(output.read_text())["error"]
    assert fractions == original
    assert not torch.cuda.is_initialized()
