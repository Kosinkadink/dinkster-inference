"""Split Flux.1's double and single streams through its existing block hooks."""

import torch

from dinkster_inference.ldm.modules import sequence_split
from dinkster_inference.ldm.modules.sequence_exchange import _shares
from dinkster_inference.ldm.modules.sequence_split import SplitRefused
from dinkster_inference.patcher_extension import WrappersMP


class _Streams(sequence_split.BlockGroup):
    def __init__(self, run, args):
        if args.get("attn_mask") is not None or args["vec"].shape[0] != args["img"].shape[0]:
            raise SplitRefused("Flux sequence attention requires unmasked rows and one timestep per sample")
        self.double = "txt" in args
        self.final_group = not self.double or not run.models[0].single_blocks
        streams = ("txt", "img") if self.double else ("img",)
        bounds = {name: _shares(args[name].shape[1], len(run.devices)) for name in streams}
        if any(a == b for spans in bounds.values() for a, b in spans):
            raise SplitRefused("each Flux rank needs a row of each active stream")
        blocks = [model.double_blocks if self.double else model.single_blocks for model in run.models]
        super().__init__(run, args, blocks, bounds, 1)

    def take(self, rank, device, args):
        # Double blocks concatenate local text then local image. Single blocks
        # see one contiguous interval of the model's rejoined sequence.
        a, b = self.bounds["img"][rank]
        pe = args["pe"]
        if self.double:
            t, u = self.bounds["txt"][rank]
            if pe is not None:
                offset = args["txt"].shape[1]
                pe = torch.cat((pe[:, :, t:u].to(device), pe[:, :, offset + a:offset + b].to(device)), dim=2)
        else:
            start = args["transformer_options"]["img_slice"][0]
            self.options[rank]["img_slice"] = [max(0, min(start, b) - a), b - a]
            if pe is not None:
                pe = pe[:, :, a:b].to(device)
        return {"vec": args["vec"].to(device), "pe": pe}

    def peer(self, block, local, options):
        if self.double:
            img, txt = block(**local, transformer_options=options)
            return {"img": img, "txt": txt}
        return {"img": block(local["img"], local["vec"], local["pe"], transformer_options=options)}


class SequenceSplit(sequence_split.SequenceSplit):
    key = "flux_sequence_split"
    group = _Streams


def _check_control(executor, x, timestep, context, y, guidance, ref_latents, control, transformer_options, **kwargs):
    if control is not None:
        raise SplitRefused("Flux ControlNet residuals require joined rows between blocks")
    return executor(x, timestep, context, y, guidance, ref_latents, control, transformer_options, **kwargs)


def split_sequence(model, mode="ulysses", partial=None, update=None, *, attend=None, kernel=None):
    """Clone a multi-device patcher and return it with its Flux sequence dispatch record."""
    from dinkster_inference.ldm.flux.model import Flux

    split = SequenceSplit(mode, partial, update, attend, kernel=kernel)
    flux = model.get_model_object("diffusion_model")
    if not isinstance(flux, Flux) or flux.params.global_modulation:
        raise SplitRefused("expected Flux with per-block modulation")
    model, split = split.install(model, {"double_block": flux.double_blocks, "single_block": flux.single_blocks})
    model.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, split.key, _check_control)
    return model, split
