import logging
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import sd, supported_models
from dinkster_inference.ldm.minimax.vae import MiniMaxH3VideoVAE


def test_video_frame_spans():
    vae = sd.VAE(no_init=True)
    vae.first_stage_model = MiniMaxH3VideoVAE.__new__(MiniMaxH3VideoVAE)
    shape = [1, 24, 7, 8, 12]
    assert vae.video_frame_spans(shape) == [1, 4, 4, 4, 4, 1, 4]
    vae.first_stage_model = SimpleNamespace(decode_output_shape=lambda s: (1, 3, 3 * s[2] - 2, 8, 12))
    assert vae.video_frame_spans(shape) == [1, 3, 3, 3, 3, 3, 3]
    assert shape == [1, 24, 7, 8, 12]
    vae.first_stage_model = object()
    vae.upscale_ratio = (lambda n: n * 2, 8, 8)
    assert vae.video_frame_spans((1, 4, 2, 8, 12)) == [2, 2]


def test_checkpoint_missing_components_are_reported_per_call(tmp_path, monkeypatch, caplog):
    path = tmp_path / "partial.safetensors"
    save_file({"unused": torch.zeros(1)}, path)
    monkeypatch.setattr(sd.model_detection, "model_config_from_unet", lambda *a, **kw: supported_models.SD15({}))
    missing = []
    with caplog.at_level(logging.WARNING):
        model, clip, vae, vision = sd.load_checkpoint_guess_config(
            str(path), output_model=False, on_missing_component=missing.append
        )
        assert (model, clip, vae.first_stage_model, vision) == (None, None, None, None)
        assert missing == ["vae", "clip"]
        assert not caplog.records
        sd.load_checkpoint_guess_config(str(path), output_model=False)
        assert "No VAE weights" in caplog.text
        assert "no CLIP/text encoder weights" in caplog.text
