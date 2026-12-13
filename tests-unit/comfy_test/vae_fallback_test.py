import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.sd import VAE


def test_encode_reports_automatic_tiles_without_changing_recovered_pixels(monkeypatch, caplog):
    vae = VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"), dtype=torch.float32)
    pixels = torch.linspace(0, 1, 2 * 24 * 32 * 3).reshape(2, 24, 32, 3)
    notices = []
    with torch.inference_mode():
        expected = vae.encode_tiled(pixels, tile_x=512, tile_y=512, overlap=64)
        vae.encode(pixels, on_tiled_fallback=notices.append)
        assert notices == []
        forward = vae.first_stage_model.encode

        def allocation_failure(*args, **kwargs):
            monkeypatch.setattr(vae.first_stage_model, "encode", forward)
            raise torch.OutOfMemoryError("injected allocation failure")

        caplog.clear()
        monkeypatch.setattr(vae.first_stage_model, "encode", allocation_failure)
        actual = vae.encode(pixels, on_tiled_fallback=notices.append)
        assert caplog.messages == []
        monkeypatch.setattr(vae.first_stage_model, "encode", allocation_failure)
        legacy = vae.encode(pixels)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(legacy, expected, rtol=0, atol=0)
    assert notices == [{"tile_x": 512, "tile_y": 512, "overlap": 64}]
    assert caplog.messages == ["Warning: Ran out of memory when regular VAE encoding, retrying with tiled VAE encoding."]
