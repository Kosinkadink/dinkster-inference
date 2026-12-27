"""Attention of a sequence divided among ranks is the attention of the sequence.

Ranks run on the devices named in DINKSTER_EXCHANGE_DEVICES, a comma-separated list such
as "cuda:1,cuda:2", used in turn when a test has more ranks than the list has devices.
Unset, the tests of arithmetic and of failures run on the CPU and the tests of GPU
kernels run with every rank on cuda:0, or are skipped without CUDA.
"""

import gc
import math
import os
import threading
import weakref

import pytest
import torch
from torch import nn

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy_kitchen
from dinkster_inference.ldm.minimax.model import Attention
from dinkster_inference.ldm.modules import attention as library_attention
from dinkster_inference.ldm.modules.sequence_exchange import SequenceExchange, SequenceExchangeEnded

NAMED_DEVICES = [name for name in os.environ.get("DINKSTER_EXCHANGE_DEVICES", "").split(",") if name]
# How long a test waits for rank threads that should have been released.
RELEASED = 30.0


def devices(ranks, default):
    names = NAMED_DEVICES or [default]
    return [torch.device(names[rank % len(names)]) for rank in range(ranks)]


def gpu_devices(ranks):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return devices(ranks, "cuda:0")


def tokens(heads, width, count, dtype, seed=2374):
    """Queries, keys and values [1, heads, count, width]; keys share an offset, as a model's do."""
    generator = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(1, heads, count, width, generator=generator, dtype=torch.float64) for _ in range(3))
    return q.to(dtype), (k + 2.0).to(dtype), v.to(dtype)


def exact(q, k, v):
    """Attention in double precision, a head at a time."""
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    for head in range(q.shape[1]):
        out[:, head] = double_attention(*(t[:, head].double() for t in (q, k, v)))
    return out


def apart(a, b):
    """The largest difference, as a share of the largest value."""
    a, b = a.detach().to("cpu", torch.float64), b.detach().to("cpu", torch.float64)
    return ((a - b).abs().max() / b.abs().max()).item()


def run_ranks(exchange, work):
    """Runs `work(rank, handle)` for every rank on a thread of its own, inside the handle.

    Returns each rank's result and each rank's exception, one of them None.
    """
    results = [None] * exchange.ranks
    errors = [None] * exchange.ranks

    def run(rank):
        try:
            with exchange.rank(rank) as handle:
                results[rank] = work(rank, handle)
        except BaseException as error:
            errors[rank] = error

    threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in range(exchange.ranks)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(RELEASED)
    assert not any(thread.is_alive() for thread in threads), "a rank still waits"
    return results, errors


def divided(mode, counts, q, k, v, attend, on, **options):
    """The attention of q, k, v with consecutive `counts` of the tokens on each rank."""
    bounds = [sum(counts[:rank]) for rank in range(len(counts) + 1)]
    assert bounds[-1] == q.shape[2]
    exchange = SequenceExchange(len(counts), mode, **options)

    def work(rank, handle):
        device = on[rank]
        share = [t[:, :, bounds[rank]:bounds[rank + 1]].to(device) for t in (q, k, v)]
        if device.type != "cuda":
            return handle.attention(*share, attend)
        with torch.cuda.device(device):
            return handle.attention(*share, attend)

    results, errors = run_ranks(exchange, work)
    for error in errors:
        if error is not None:
            raise error
    return torch.cat([out.to(q.device) for out in results], dim=2)


def double_attention(q, k, v):
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return torch.matmul(torch.softmax(scores, dim=-1), v)


# Token counts of the ranks: even, uneven, a rank of one token, a rank without tokens.
COUNTS = [[6, 6], [9, 3], [5, 4, 3], [4, 4, 3, 1], [7, 0, 5]]


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("mode,heads", [("ulysses", 1), ("ulysses", 5), ("ulysses", 8), ("gather", 5)])
def test_each_token_gets_the_attention_of_the_whole_sequence(mode, counts, heads):
    # 5 heads leave two, three and four ranks unequal shares, and one head leaves ranks none.
    q, k, v = tokens(heads, 8, sum(counts), torch.float64)
    split = divided(mode, counts, q, k, v, double_attention, devices(len(counts), "cpu"))
    assert split.shape == q.shape
    assert apart(split, double_attention(q, k, v)) < 1e-12


@pytest.mark.parametrize("counts", COUNTS)
def test_ring_joins_the_parts_into_the_attention_of_the_whole_sequence(counts):
    # Keys 2 apart in offset give the ranks' parts unequal weight in a row.
    q, k, v = tokens(3, 8, sum(counts), torch.float32)
    k[:, :, : counts[0]] += 2.0
    split = divided("ring", counts, q, k, v, None, devices(len(counts), "cpu"))
    assert split.dtype == q.dtype and split.shape == q.shape
    assert apart(split, exact(q, k, v)) < 1e-5


def test_a_model_attention_layer_runs_a_ranks_tokens_through_the_library_hook():
    # MiniMax H3's attention layer, unchanged, on the first 7 and the last 4 of 11 tokens.
    layer = Attention(24, 3, 8, 1e-6, dtype=torch.float32, device="cpu", operations=nn)
    generator = torch.Generator().manual_seed(11)
    for parameter in layer.parameters():
        parameter.data = torch.randn(parameter.shape, generator=generator) * 0.3
    x = torch.randn(11, 24, generator=generator)
    whole = layer(x, transformer_options={})
    exchange = SequenceExchange(2, "ulysses")
    shares = [x[:7], x[7:]]

    def work(rank, handle):
        return layer(shares[rank], transformer_options={"optimized_attention_override": handle})

    results, errors = run_ranks(exchange, work)
    assert errors == [None, None]
    torch.testing.assert_close(torch.cat(results), whole, rtol=1e-5, atol=1e-6)


def test_the_exchange_holds_no_tensor_after_a_call():
    q, k, v = tokens(2, 8, 6, torch.float32)
    held = []

    def attend(q, k, v):
        out = double_attention(q, k, v)
        held.extend(weakref.ref(t) for t in (q, k, v, out))
        return out

    exchange = SequenceExchange(2, "ulysses")

    def work(rank, handle):
        share = [t[:, :, rank * 3:rank * 3 + 3].clone() for t in (q, k, v)]
        held.extend(weakref.ref(t) for t in share)
        out = handle.attention(*share, attend)
        del share
        return out.sum().item()

    _, errors = run_ranks(exchange, work)
    assert errors == [None, None]
    gc.collect()
    assert len(held) == 14 and all(ref() is None for ref in held)


def waiting_rank():
    """A rank that calls attention once with a tensor of its own, and a reference to that tensor."""
    q, k, v = tokens(2, 8, 4, torch.float32)
    passed = []

    def work(rank, handle):
        share = [t.clone() for t in (q, k, v)]
        passed.extend(weakref.ref(t) for t in share)
        return handle.attention(*share, double_attention)

    return work, passed


@pytest.mark.parametrize("mode", ["ulysses", "ring"])
def test_a_rank_that_raises_releases_the_rank_that_waits_for_it(mode):
    exchange = SequenceExchange(2, mode)
    calls, passed = waiting_rank()

    def work(rank, handle):
        if rank == 1:
            raise MemoryError("rank 1 ran out of memory")
        return calls(rank, handle)

    _, errors = run_ranks(exchange, work)
    assert isinstance(errors[1], MemoryError)
    assert isinstance(errors[0], SequenceExchangeEnded) and errors[0].__cause__ is errors[1]
    assert "rank 1 ran out of memory" in str(errors[0])
    # A later call of any rank raises as well.
    with pytest.raises(SequenceExchangeEnded):
        exchange.rank(0).attention(*tokens(2, 8, 4, torch.float32), double_attention)
    # What the waiting rank had passed goes with the errors and the exchange.
    del errors, exchange
    gc.collect()
    assert len(passed) == 3 and all(ref() is None for ref in passed)


def test_an_attention_function_that_raises_ends_the_exchange_for_every_rank():
    exchange = SequenceExchange(3, "ulysses")
    q, k, v = tokens(3, 8, 9, torch.float32)

    def attend(q, k, v):
        if threading.current_thread().name == "failing":
            raise RuntimeError("CUDA error: out of memory")
        return double_attention(q, k, v)

    def work(rank, handle):
        if rank == 2:
            threading.current_thread().name = "failing"
        return handle.attention(*(t[:, :, rank * 3:rank * 3 + 3] for t in (q, k, v)), attend)

    _, errors = run_ranks(exchange, work)
    assert isinstance(errors[2], RuntimeError) and not isinstance(errors[2], SequenceExchangeEnded)
    assert all(isinstance(error, SequenceExchangeEnded) for error in errors[:2])


def test_cancelling_releases_every_waiting_rank():
    exchange = SequenceExchange(3, "ring")
    calls, _ = waiting_rank()
    arrived = threading.Semaphore(0)

    def work(rank, handle):
        if rank == 2:
            # The rank the others wait for never calls; it is cancelled between layers.
            arrived.acquire()
            arrived.acquire()
            exchange.abort()
            return None
        arrived.release()
        return calls(rank, handle)

    _, errors = run_ranks(exchange, work)
    assert errors[2] is None
    assert all(isinstance(error, SequenceExchangeEnded) and "cancelled" in str(error) for error in errors[:2])


def test_a_rank_that_returns_early_releases_a_rank_that_calls_again():
    exchange = SequenceExchange(2, "ulysses")
    q, k, v = tokens(2, 8, 4, torch.float32)

    def work(rank, handle):
        share = [t[:, :, rank * 2:rank * 2 + 2] for t in (q, k, v)]
        out = handle.attention(*share, double_attention)
        if rank == 0:
            out = handle.attention(*share, double_attention)
        return out

    _, errors = run_ranks(exchange, work)
    assert errors[1] is None
    assert isinstance(errors[0], SequenceExchangeEnded)
    assert "rank 1 finished after 1 attention calls" in str(errors[0])


def test_ranks_that_pass_different_heads_are_refused():
    exchange = SequenceExchange(2, "ring")

    def work(rank, handle):
        return handle.attention(*tokens(2 + rank, 8, 4, torch.float32), double_attention)

    _, errors = run_ranks(exchange, work)
    assert all(error is not None for error in errors)
    refusal = next(error for error in errors if isinstance(error, ValueError))
    assert "(1, 2, 4, 8)" in str(refusal) and "(1, 3, 4, 8)" in str(refusal)


def test_a_rank_stops_waiting_after_the_time_it_was_given():
    exchange = SequenceExchange(2, "ulysses", timeout=0.2)
    with pytest.raises(SequenceExchangeEnded, match="waited 0.2 s for rank 1"):
        exchange.rank(0).attention(*tokens(2, 8, 4, torch.float32), double_attention)


def library(function):
    """A library attention function as a rank or one device calls it for [B, H, S, D]."""
    def attend(q, k, v):
        return function(q, k, v, q.shape[1], skip_reshape=True, skip_output_reshape=True)
    return attend


# MiniMax H3's 56 heads of 96, and 24 heads of 128. Two ranks hold uneven counts of the
# tokens; three hold 19, 19 and 18 of the 56 heads. Torch's attention sums a row's keys
# in parts when a call holds few heads and rows for the GPU, in parts that change with
# the heads and rows; every call here, a rank's too, is too large for that on a GPU of
# up to 256 multiprocessors.
GPU_CASES = [(56, 96, [1501, 1500]), (56, 96, [1000, 2001]), (56, 96, [751, 750, 1500]), (24, 128, [1536, 3072])]


@pytest.mark.parametrize("mode", ["ulysses", "gather"])
@pytest.mark.parametrize("heads,width,counts", GPU_CASES)
def test_bf16_attention_divided_among_ranks_is_the_unsplit_attention_bit_for_bit(mode, heads, width, counts):
    on = gpu_devices(len(counts))
    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    attend = library(library_attention.attention_pytorch)
    with torch.cuda.device(on[0]):
        whole = attend(q, k, v)
    split = divided(mode, counts, q, k, v, attend, on)
    assert split.dtype == torch.bfloat16
    assert torch.equal(split, whole), f"{(split != whole).sum().item()} of {whole.numel()} values differ"
    # And it is attention: as near the exact result as BF16 arithmetic comes.
    assert apart(whole, exact(q, k, v)) < 0.01


@pytest.mark.parametrize("heads,width,counts", GPU_CASES)
def test_ring_in_bf16_is_as_near_exact_attention_as_the_unsplit_call(heads, width, counts):
    on = gpu_devices(len(counts))
    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    reference = exact(q, k, v)
    with torch.cuda.device(on[0]):
        whole = apart(library(library_attention.attention_pytorch)(q, k, v), reference)
    split = divided("ring", counts, q, k, v, None, on)
    assert split.dtype == torch.bfloat16
    ring = apart(split, reference)
    assert ring <= 1.25 * whole, f"Ring is {ring} from exact attention and the unsplit call {whole}"


@pytest.mark.parametrize("heads,width,counts", GPU_CASES)
def test_ulysses_runs_ck_int8_attention_as_the_unsplit_call_does(heads, width, counts):
    on = gpu_devices(len(counts))
    if not all(comfy_kitchen.int8_attention_is_available(device) for device in on):
        pytest.skip("needs Comfy Kitchen INT8 attention on every device")
    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    attend = library(library_attention.attention_comfy_kitchen_int8)
    with torch.cuda.device(on[0]):
        whole = attend(q, k, v)
    split = divided("ulysses", counts, q, k, v, attend, on)
    assert torch.equal(split, whole), f"{(split != whole).sum().item()} of {whole.numel()} values differ"
    # INT8 ran: it rounds further from exact attention than BF16 does, and not far.
    rounding = apart(whole, exact(q, k, v))
    assert 0.005 < rounding < 0.08, f"INT8 attention is {rounding} from exact"


@pytest.mark.parametrize("heads,width,counts", GPU_CASES)
def test_ranks_that_gather_keys_run_ck_int8_attention_over_them(heads, width, counts):
    on = gpu_devices(len(counts))
    if not all(comfy_kitchen.int8_attention_is_available(device) for device in on):
        pytest.skip("needs Comfy Kitchen INT8 attention on every device")
    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    attend = library(library_attention.attention_comfy_kitchen_int8)
    reference = exact(q, k, v)
    with torch.cuda.device(on[0]):
        whole = apart(attend(q, k, v), reference)
    # A rank rounds its own rows of queries, so the bytes can differ from the unsplit
    # call's; the distance from exact attention is that of INT8.
    split = apart(divided("gather", counts, q, k, v, attend, on), reference)
    assert 0.005 < split < 1.25 * whole, f"{split} from exact attention, the unsplit call {whole}"
