"""What a region's weight becomes when its mask is not a floating-point tensor: CPU, counting model.

Run with the checkout on PYTHONPATH and its tests-unit directory as the first argument. A region with its own
prompt shows its weight w as w * FIRST + (1 - w) * BASE.
"""
import sys

sys.path.insert(0, sys.argv[1])

import torch

import regional_conditioning_test as t
from dinkster_inference import model_base, regional_conditioning


def weight(out):
    return ((out - t.BASE) / (t.FIRST - t.BASE)).flatten().tolist()


def attempt(label, model, region, x, shapes=None):
    try:
        out = t.predict(model, regional_conditioning.regions_over_base(t.prompt(t.BASE), [dict(region, conditioning=t.prompt(t.FIRST))]), x, latent_shapes=shapes)
        values = sorted({round(v, 6) for v in weight(out[..., : x.shape[-1]] if shapes is None else out[..., :24])})
        print(f"{label}: region weights seen {values}")
    except Exception as error:
        print(f"{label}: raised {type(error).__name__}: {str(error)[:150]}")


video = torch.zeros(1, 1, 6, 2, 2)
for dtype in (torch.float32, torch.bool, torch.uint8, torch.int64):
    binary = torch.tensor([[1, 0], [1, 0]]).to(dtype)
    attempt(f"one picture {dtype}, frame strengths 0.25", t.make_model(model_base.BaseModel), {"mask": binary, "frame_strengths": [0.25] * 6}, video)
    attempt(f"one picture {dtype}, no frame strengths", t.make_model(model_base.BaseModel), {"mask": binary}, video)
    # six latents of a packed video span 18 source frames: frames 5 to 8 belong to latent 2, half of them masked
    shapes = ((1, 1, 6, 2, 2), (1, 1, 2, 18))
    source = torch.zeros(18, 2, 2)
    source[:7] = 1
    attempt(f"source-frame pictures {dtype}", t.make_model(model_base.MiniMaxH3, shapes), {"mask": source.to(dtype)}, torch.zeros(1, 1, 24 + 36), shapes)
