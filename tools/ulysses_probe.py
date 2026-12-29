"""Diagnostic only. Load after AIMDO bootstrap and before the H3 warmup.

Call install('baseline' | 'fence' | 'scatter' | 'kitchen') once per fresh process. Keep
the same case, placement and attention callable; compare all four output
digests against baseline before comparing synchronized sampling times.
"""

from contextlib import ExitStack

import torch

from dinkster_inference.ldm.modules.sequence_exchange import SequenceRank, _shares


def install(mode):
    original = SequenceRank._ulysses

    def fenced(rank, call, q, k, v, attend):
        if q.size(1) < rank.exchange.ranks:
            raise ValueError("The fence probe needs at least one head per rank")

        def after_gathers(*inputs):
            # No device synchronization. No rank can issue attention ahead of
            # another rank's last pull from its compute stream.
            rank.exchange._meet(rank.index, (call, "issued"), None)
            return attend(*inputs)

        return original(rank, call, q, k, v, after_gathers)

    SequenceRank._ulysses = {"baseline": original, "fence": fenced, "scatter": scatter, "kitchen": kitchen}[mode]


def kitchen(rank, call, q, k, v, attend):
    """One issuer per direction, on the actual producer streams. Never silently fall back."""
    from dinkster_kitchen.ulysses import heads_to_seq, seq_to_heads

    exchange = rank.exchange
    if not q.is_cuda or q.dtype != torch.bfloat16 or q.size(1) % exchange.ranks:
        raise ValueError("The Kitchen probe needs CUDA BF16 with evenly divided heads")
    stream = torch.cuda.current_stream(q.device)
    parts = exchange._meet(rank.index, (call, "tokens"), (stream, q, k, v))
    streams = [p[0] for p in parts]
    counts = [p[1].size(2) for p in parts]
    gathered = None
    if rank.index == 0:
        if len(set(counts)) != 1 or any(not torch.cuda.can_device_access_peer(a.device, b.device)
                                       for i, a in enumerate(streams) for j, b in enumerate(streams) if i != j):
            raise ValueError("The Kitchen probe needs equal token counts and direct peers")
        with ExitStack() as stack:
            for producer in streams:
                stack.enter_context(torch.cuda.stream(producer))
            gathered = [seq_to_heads([part[at].transpose(1, 2) for part in parts]) for at in (1, 2, 3)]
    gathered = exchange._meet(rank.index, (call, "gathered"), gathered)[0]
    del parts, q, k, v
    out = attend(*(group[rank.index].transpose(1, 2) for group in gathered))
    del gathered
    outputs = exchange._meet(rank.index, (call, "heads"), out.transpose(1, 2))
    result = None
    if rank.index == 0:
        with ExitStack() as stack:
            for producer in streams:
                stack.enter_context(torch.cuda.stream(producer))
            result = heads_to_seq(outputs, counts)
    return exchange._meet(rank.index, (call, "returned"), result)[0][rank.index].transpose(1, 2)


def scatter(rank, call, q, k, v, attend):
    """Rust's destination layout and push order, using Torch copies, not its fused CUDA kernels."""
    exchange = rank.exchange
    b, h, s, d = q.shape
    heads = _shares(h, exchange.ranks)
    if h < exchange.ranks:
        raise ValueError("The scatter probe needs at least one head per rank")
    shapes = exchange._meet(rank.index, (call, "shapes"), (q.shape, q.dtype))
    rank._same_layout(call, shapes)
    counts = [shape[2] for shape, _ in shapes]
    start = sum(counts[:rank.index])
    first, last = heads[rank.index]
    mine = [q.new_empty((b, sum(counts), last - first, d)).transpose(1, 2) for _ in range(3)]
    result = q.new_empty((b, s, h, d)).transpose(1, 2)
    peers = exchange._meet(rank.index, (call, "slots"), (mine, result))
    for at, src in enumerate((q, k, v)):
        for (lo, hi), (inputs, _) in zip(heads, peers):
            inputs[at][:, :, start:start + s].copy_(src[:, lo:hi], non_blocking=True)
    exchange._meet(rank.index, (call, "issued"), None)
    out = attend(*mine)
    # A cross-device Torch copy also waits for prior destination stream work.
    exchange._meet(rank.index, (call, "attended"), None)
    for part, (_, target) in zip(out.split(counts, dim=2), peers):
        target[:, first:last].copy_(part, non_blocking=True)
    exchange._meet(rank.index, (call, "returned"), None)
    return result
