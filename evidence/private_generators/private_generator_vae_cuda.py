"""CUDA check of the private decode-noise generators in the LTX video VAE and the Stable Audio 3 bottleneck.

For float32, float16 and bfloat16 latents each operation must draw different noise on two
runs and leave both the CPU and the CUDA process-wide streams where they were.
"""

import json
from types import SimpleNamespace

import torch

from dinkster_inference.ldm.audio.vae_sa3 import SoftNormBottleneck
from dinkster_inference.ldm.lightricks.vae.causal_video_autoencoder import ResnetBlock3D, VideoVAE


def twice(run):
    before = torch.get_rng_state(), torch.cuda.get_rng_state()
    first, second = run().detach().float(), run().detach().float()
    after = torch.get_rng_state(), torch.cuda.get_rng_state()
    return first, second, {
        "device": str(first.device),
        "global_streams_unchanged": bool(
            torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
        ),
        "runs_differ": not torch.equal(first, second),
    }


def ltx_decode(dtype):
    latent = torch.full((1, 4, 2, 8, 8), 2.0, device="cuda", dtype=dtype)
    vae = VideoVAE.__new__(VideoVAE)
    torch.nn.Module.__init__(vae)
    vae.timestep_conditioning = True
    vae.decode_noise_scale = 0.25
    vae.decode_timestep = 0.05
    vae.per_channel_statistics = SimpleNamespace(un_normalize=lambda x: x)
    vae.decoder = lambda x, timestep, output_buffer: x
    first, second, row = twice(lambda: vae.decode(latent))
    row["noise_std"] = [float(((x - 1.5) / 0.25).std()) for x in (first, second)]
    return row


def ltx_injected(dtype):
    hidden = torch.zeros(2, 3, 4, 16, 16, device="cuda", dtype=dtype)
    scale = torch.tensor([1.0, 2.0, -1.0], device="cuda", dtype=dtype).reshape(3, 1, 1)
    block = ResnetBlock3D.__new__(ResnetBlock3D)
    first, second, row = twice(lambda: block._feed_spatial_noise(hidden, scale))
    row["field_std"] = [float(x[0, 0, 0].std()) for x in (first, second)]
    row["one_field_for_all_frames"] = all(
        bool(torch.equal(x, (x[0, 0, 0] * scale.float())[None, :, None].expand_as(x)))
        for x in (first, second)
    )
    return row


def stable_audio(dtype):
    bottleneck = SoftNormBottleneck(
        dim=4, noise_augment_dim=2, noise_regularize=True, device="cuda", dtype=dtype
    )
    with torch.no_grad():
        bottleneck.noise_scaling_factor.fill_(3.0)
    latent = torch.linspace(-1, 1, 4 * 256, device="cuda").reshape(1, 4, 256).to(dtype)
    first, second, row = twice(lambda: bottleneck.decode(latent))
    row["shape"] = list(first.shape)
    row["regularizing_noise_differs"] = not torch.equal(first[:, :4], second[:, :4])
    row["added_channel_std"] = [float(x[:, 4:].std()) for x in (first, second)]
    return row


def main():
    torch.manual_seed(5)
    result = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        result[str(dtype)] = {
            "ltx_decode": ltx_decode(dtype),
            "ltx_injected": ltx_injected(dtype),
            "stable_audio": stable_audio(dtype),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
