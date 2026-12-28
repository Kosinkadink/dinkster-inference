"""CUDA check of the private per-invocation generators: VOID warped noise and SVD augmentation.

Each operation must draw different noise on two runs and leave both the CPU and the CUDA
process-wide streams where they were.
"""

import json
import sys
from types import SimpleNamespace

import torch
from dinkster_void._void_noise_warp import get_noise_from_video


def streams():
    return torch.get_rng_state(), torch.cuda.get_rng_state()


def unchanged(before):
    after = streams()
    return bool(torch.equal(before[0], after[0]) and torch.equal(before[1], after[1]))


def void_runs():
    frames = torch.zeros(3, 16, 16, 3, dtype=torch.uint8)

    def shift_right(previous, current):
        flow = torch.zeros(2, *previous.shape[-2:], device=previous.device)
        flow[0] = 1.0
        return flow

    def run():
        return get_noise_from_video(
            frames, shift_right, noise_channels=4, resize_flow=4, downscale_factor=2, device="cuda"
        )

    before = streams()
    first, second = run(), run()
    return {
        "device": str(first.device),
        "shape": list(first.shape),
        "global_streams_unchanged": unchanged(before),
        "runs_differ": not torch.equal(first, second),
        "std": [float(first.std()), float(second.std())],
        "later_frame_differs": not torch.equal(first[1], first[0]),
    }


def svd_runs():
    from dinkster_sd.video_conditioning import SVD_img2vid_Conditioning

    seen = []
    vae = SimpleNamespace(
        encode=lambda pixels: (seen.append(pixels.clone()), torch.zeros(1, 4, 2, 2))[1]
    )
    clip_vision = SimpleNamespace(
        encode_image=lambda image: SimpleNamespace(image_embeds=torch.zeros(1, 8))
    )
    image = torch.full((1, 16, 16, 3), 0.5, device="cuda")

    def run():
        SVD_img2vid_Conditioning.execute(
            clip_vision=clip_vision,
            init_image=image,
            vae=vae,
            width=16,
            height=16,
            video_frames=2,
            motion_bucket_id=127,
            fps=6,
            augmentation_level=0.25,
        )
        return seen[-1] - 0.5

    before = streams()
    first, second = run(), run()
    return {
        "device": str(first.device),
        "global_streams_unchanged": unchanged(before),
        "runs_differ": not torch.equal(first, second),
        "std": [float(first.std()), float(second.std())],
    }


def main():
    torch.manual_seed(5)
    result = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    for name in sys.argv[1:]:
        result[name] = {"void": void_runs, "svd": svd_runs}[name]()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
