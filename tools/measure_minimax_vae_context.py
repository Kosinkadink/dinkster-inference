"""CPU diagnostic: independently vary temporal context and spatial tiling.

Run from the checkout with PYTHONPATH=. and CUDA_VISIBLE_DEVICES='' to measure
the real small stock decoder with deterministic synthetic weights, not a trained
checkpoint. Output is a JSON measurement, not a quality acceptance threshold.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from dinkster_inference.cli_args import args

args.cpu = True
args.use_pytorch_cross_attention = True
args.disable_xformers = True

from dinkster_inference.ldm.minimax.vae import MiniMaxH3VideoVAE, ViT3DDecoder


def make_model():
    model = MiniMaxH3VideoVAE(
        encoder=False,
        decoder=False,
        embed_dim=4,
        z_channels=4,
        space_down=(2,),
        time_down=(4,),
        tile_size=8,
        tile_overlap_min=4,
    )
    model.post_quant_conv = torch.nn.Conv3d(4, 4, 1)
    model.decoder = ViT3DDecoder(
        patch_size=2,
        patch_size_t=4,
        in_channels=4,
        out_channels=3,
        num_layers=2,
        heads=2,
        dim_head=16,
    )
    rng = torch.Generator().manual_seed(2374)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=rng) * 0.07)
            if "norm" in name and name.endswith("weight"):
                parameter.add_(1)
    model.latents_mean = torch.zeros(4)
    model.latents_std = torch.ones(4)
    model.pixel_mean = torch.full((1, 3, 1, 1, 1), 0.5)
    model.pixel_std = torch.full((1, 3, 1, 1, 1), 0.2)
    return model


def whole_temporal(model, z):
    # Decode all padded tokens once. Reuse only stock output assembly: its trim,
    # overlap blending and output ordering. Each virtual window now reads from
    # whole-context pixels, rather than executing a window-local transformer.
    pad, _ = model._decode_temporal_chunks(z.shape[2])
    padded = torch.cat((z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)), dim=2) if pad else z
    original = model._adaptive_decode
    pixels = original(padded)
    start = 0

    def window(clip, frames=slice(None)):
        nonlocal start
        part = pixels[:, :, start : start + clip.shape[2] * model.vae_ratio_t]
        start += model.tokens_chunk_size * model.vae_ratio_t
        return part[:, :, frames]

    model._adaptive_decode = window
    try:
        result = model.decode_temporal(z)
    finally:
        model._adaptive_decode = original
    return result, list(pixels.shape)


def error(a, b, model):
    diff = (a - b).abs()
    seam = torch.zeros_like(diff, dtype=torch.bool)
    for axis in (-2, -1):
        starts, lengths, overlaps = model.split_tiles(diff.shape[axis])
        for position, length, overlap in zip(starts, lengths, overlaps):
            sl = [slice(None)] * diff.ndim
            sl[axis] = slice(position + length - overlap, position + length)
            seam[tuple(sl)] = True
    temporal = torch.zeros_like(seam)
    for position in range(17, diff.shape[2], 17):
        temporal[:, :, max(0, position - 1) : position + 1] = True
    boundary = torch.zeros_like(seam)
    boundary[..., :1, :] = True
    boundary[..., -1:, :] = True
    boundary[..., :, :1] = True
    boundary[..., :, -1:] = True
    return {
        "max": diff.max().item(),
        "mae": diff.mean().item(),
        "per_frame_max": diff.amax((0, 1, 3, 4)).tolist(),
        "spatial_overlap_max": diff[seam].max().item() if seam.any() else None,
        "temporal_boundary_max": diff[temporal].max().item()
        if temporal.any()
        else None,
        "outer_boundary_max": diff[boundary].max().item(),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
options = parser.parse_args()
torch.set_num_threads(1)
model = make_model()
report = {
    "torch": torch.__version__,
    "device": "cpu",
    "trained_checkpoint": False,
    "cases": [],
}
with torch.inference_mode():
    for t in (2, 7, 8, 12, 17):
        z = torch.randn(1, 4, t, 5, 7, generator=torch.Generator().manual_seed(100 + t))
        outputs = {}
        case = {"latent_shape": list(z.shape), "runs": {}}
        for tiled in (False, True):
            model.tiling = tiled
            for rolling in (False, True):
                name = f"{'rolling' if rolling else 'whole-temporal'}-{'tiled' if tiled else 'full-spatial'}"
                started = time.perf_counter()
                if rolling:
                    out, raw_shape = model.decode(z), None
                else:
                    out, raw_shape = whole_temporal(model, z)
                assert out.shape == model.decode_output_shape(z.shape)
                assert torch.isfinite(out).all()
                outputs[name] = out
                case["runs"][name] = {
                    "ms": (time.perf_counter() - started) * 1000,
                    "shape": list(out.shape),
                    "raw_shape": raw_shape,
                }
        case["comparisons"] = {}
        for name, a, b in (
            (
                "temporal-only-full-spatial",
                "rolling-full-spatial",
                "whole-temporal-full-spatial",
            ),
            ("temporal-only-tiled", "rolling-tiled", "whole-temporal-tiled"),
            ("spatial-only-rolling", "rolling-tiled", "rolling-full-spatial"),
            (
                "spatial-only-whole-temporal",
                "whole-temporal-tiled",
                "whole-temporal-full-spatial",
            ),
        ):
            case["comparisons"][name] = error(outputs[a], outputs[b], model)
        temporal_error = case["comparisons"]["temporal-only-full-spatial"]["max"]
        assert (temporal_error == 0) if t <= 7 else (temporal_error > 0)
        report["cases"].append(case)
options.output.write_text(json.dumps(report, indent=2) + "\n")
