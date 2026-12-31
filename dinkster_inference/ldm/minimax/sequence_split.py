"""Split H3's packed rows, leaving the token refiner and final layer on the caller."""

import torch

from dinkster_inference.ldm.modules import sequence_split
from dinkster_inference.ldm.modules.sequence_exchange import _shares
from dinkster_inference.ldm.modules.sequence_split import SplitRefused

RUN = "minimax_h3_sequence_split"


class _Packed(sequence_split.BlockGroup):
    final_group = True

    def __init__(self, run, args):
        bounds = _shares(args["img"].shape[0], len(run.devices))
        super().__init__(run, args, [model.blocks for model in run.models], {"img": bounds}, 0)

    def take(self, rank, device, args):
        start, stop = self.bounds["img"][rank]
        segments = []
        for a, b, row in args["mod_segments"]:
            low, high = max(a, start), min(b, stop)
            if low >= high:
                continue
            if isinstance(row, torch.Tensor):
                row = row[low - a:high - a].to(device)
            segments.append((low - start, high - start, row))
        return {"t_emb": args["t_emb"].to(device), "mod_segments": segments,
                "rope_freqs": args["rope_freqs"][:, start:stop].to(device)}

    def peer(self, block, local, options):
        return {"img": block(local["img"], local["t_emb"], local["mod_segments"], local["rope_freqs"],
                             transformer_options=options)}


class SequenceSplit(sequence_split.SequenceSplit):
    key = RUN
    group = _Packed
    # Four resident H3 Ring ranks spend less time contending for the interpreter
    # when they take turns submitting work. Other splits keep their own schedule.
    ring_turn_ranks = 4


def split_sequence(model, mode="ulysses", partial=None, update=None, *, attend=None, kernel=None):
    """Clone a multi-device patcher and return it with its H3 sequence dispatch record."""
    from dinkster_inference.ldm.minimax.model import MiniMaxH3Model

    split = SequenceSplit(mode, partial, update, attend, kernel=kernel)
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, MiniMaxH3Model):
        raise SplitRefused(f"{type(diffusion_model).__name__} is not a MiniMax-H3 model")
    return split.install(model, {"double_block": diffusion_model.blocks})
