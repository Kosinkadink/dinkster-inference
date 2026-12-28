import torch
from dinkster_inference.cli_args import args
args.cpu = True
import dinkster_inference.samplers as samplers, dinkster_inference.utils as utils, dinkster_inference.hooks as hooks
print("cuda", torch.cuda.is_available(), samplers.__file__)
video, audio = torch.zeros(1, 24, 15, 30, 52), torch.zeros(1, 32, 2, 140)
packed, shapes = utils.pack_latents([video, audio])
dims = packed.shape[2:]
print("packed", tuple(packed.shape), "dims", tuple(dims))
cond = [[torch.zeros(1, 4, 8), {}]]
for name, mask in (("image mask [1,H,W]", torch.ones(1, 480, 832)), ("latent mask [T,H,W]", torch.ones(15, 30, 52)),
                   ("packed mask [N]", torch.ones(packed.shape[-1]))):
    c = hooks.set_mask_for_conditioning(cond, mask, "default", 1.0)[0][1]
    try:
        cs = [dict(c)]
        samplers.resolve_areas_and_cond_masks_multidim(cs, dims, "cpu")
        print(name, "-> resolved mask", tuple(cs[0]["mask"].shape))
    except Exception as e:
        print(name, "->", type(e).__name__, e)
# one stream: an image mask against a single video latent
dims1 = video.shape[2:]
for name, mask in (("image mask [1,H,W] on one 5D stream", torch.ones(1, 480, 832)), ("frame mask [T,H,W] on one 5D stream", torch.ones(15, 30, 52))):
    c = hooks.set_mask_for_conditioning(cond, mask, "default", 1.0)[0][1]
    try:
        cs = [dict(c)]
        samplers.resolve_areas_and_cond_masks_multidim(cs, dims1, "cpu")
        print(name, "-> resolved mask", tuple(cs[0]["mask"].shape))
    except Exception as e:
        print(name, "->", type(e).__name__, e)
