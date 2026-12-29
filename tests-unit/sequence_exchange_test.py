"""Attention of a sequence divided among ranks is the attention of the sequence.

Ranks run on the devices named in DINKSTER_EXCHANGE_DEVICES, a comma-separated list such
as "cuda:1,cuda:2", used in turn when a test has more ranks than the list has devices.
Unset, the tests of arithmetic and of failures run on the CPU and the tests of GPU
kernels run with every rank on cuda:0, or are skipped without CUDA. The order in which
a Ring queues its copies between GPUs is tested on the CPU as well, against streams and
events that only record what waits for what (`RecordedGpus`).

Ring with INT8 attention runs dinkster-runtime's part and update kernels through
`tools/torch_ck.py` and `tools/torch_ring.py`, which load the libraries DK_CK_PARTIAL_LIB
and DK_RING_UPDATE_LIB name (`tools/build_ring_kernels.py` builds them); without them
those tests are skipped.
"""

import contextlib
import gc
import math
import os
import sys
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
from dinkster_inference.ldm.modules import sequence_exchange as exchange_module
from dinkster_inference.ldm.modules.sequence_exchange import (
    SequenceExchange,
    SequenceExchangeEnded,
    flash_part,
    packed_rows,
)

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


def double_part(q, k, v, scale=None):
    """A part kernel in double precision: the output over these keys and each row's log weight."""
    scores = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return torch.matmul(torch.softmax(scores, dim=-1), v.double()).to(q.dtype), torch.logsumexp(scores, dim=-1).float()


def torch_update(acc, acc_lse, part, lse, step, out=None):
    """What the runtime's update kernel does, for rows of packed heads on any device."""
    assert acc.is_contiguous() and acc.shape == part.shape and acc_lse.shape == lse.shape
    assert part.stride(3) == 1 and part.stride(2) == part.shape[3], "heads are not packed"
    new = part.float()
    if step > 0:
        most = torch.maximum(acc_lse, lse)
        old_weight, new_weight = torch.exp(acc_lse - most), torch.exp(lse - most)
        total = old_weight + new_weight
        new = (old_weight.transpose(1, 2).unsqueeze(-1) * acc + new_weight.transpose(1, 2).unsqueeze(-1) * new)
        new = new / total.transpose(1, 2).unsqueeze(-1)
        lse = most + torch.log(total)
    acc.copy_(new)
    acc_lse.copy_(lse)
    if out is not None:
        out.copy_(new)


def double_part_of_packed_rows(q, k, v):
    """`double_part` as a kernel that takes [B, S, H, D] rows of packed heads, or for one
    batch views of tensors that hold each head's rows together, all three alike."""
    packed = [rows.stride(3) == 1 and rows.stride(2) == rows.shape[3] for rows in (q, k, v)]
    by_head = [rows.shape[0] == 1 and rows.stride(3) == 1 and rows.stride(1) == rows.shape[3] for rows in (q, k, v)]
    assert all(packed) or all(by_head), "the kernel does not take these rows"
    out, lse = double_part(*(rows.transpose(1, 2) for rows in (q, k, v)))
    return out.transpose(1, 2).contiguous(), lse


# Token counts of the ranks: even, uneven, a rank of one token, a rank without tokens.
COUNTS = [[6, 6], [9, 3], [5, 4, 3], [4, 4, 3, 1], [7, 0, 5]]


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("heads", [1, 5, 8])
def test_ulysses_gives_each_token_the_attention_of_the_whole_sequence(counts, heads):
    # 5 heads leave two, three and four ranks unequal shares, and one head leaves ranks none.
    q, k, v = tokens(heads, 8, sum(counts), torch.float64)
    split = divided("ulysses", counts, q, k, v, double_attention, devices(len(counts), "cpu"))
    assert split.shape == q.shape
    assert apart(split, double_attention(q, k, v)) < 1e-12


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("kernels", [
    {"partial": double_part},
    {"partial": packed_rows(double_part_of_packed_rows)},
    {"partial": double_part, "update": torch_update},
], ids=["part", "part of packed rows", "part and update"])
def test_ring_joins_the_parts_into_the_attention_of_the_whole_sequence(counts, kernels):
    # Keys 2 apart in offset give the ranks' parts unequal weight in a row.
    q, k, v = tokens(3, 8, sum(counts), torch.float32)
    k[:, :, : counts[0]] += 2.0
    split = divided("ring", counts, q, k, v, None, devices(len(counts), "cpu"), **kernels)
    assert split.dtype == q.dtype and split.shape == q.shape
    assert apart(split, exact(q, k, v)) < 1e-5


@pytest.mark.parametrize("explicit", [False, True])
def test_a_model_attention_layer_runs_a_ranks_tokens_through_the_library_hook(explicit):
    # MiniMax H3's attention layer, unchanged, on the first 7 and the last 4 of 11 tokens.
    layer = Attention(24, 3, 8, 1e-6, dtype=torch.float32, device="cpu", operations=nn)
    generator = torch.Generator().manual_seed(11)
    for parameter in layer.parameters():
        parameter.data = torch.randn(parameter.shape, generator=generator) * 0.3
    x = torch.randn(11, 24, generator=generator)
    whole = layer(x, transformer_options={})
    def selected(q, k, v, scale=None):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)

    exchange = SequenceExchange(2, "ulysses", attend=selected if explicit else None)
    shares = [x[:7], x[7:]]

    def work(rank, handle):
        return layer(shares[rank], transformer_options={"optimized_attention_override": handle})

    results, errors = run_ranks(exchange, work)
    assert errors == [None, None]
    torch.testing.assert_close(torch.cat(results), whole, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("counts,heads", [([7, 4], 3), ([0, 3, 8], 1)])
def test_explicit_ulysses_backend_overrides_the_process_backend_and_preserves_scale(counts, heads):
    q, k, v = tokens(heads, 8, sum(counts), torch.float64)
    scale = 0.27
    exchange = SequenceExchange(len(counts), attend=torch.nn.functional.scaled_dot_product_attention)

    def forbidden(*args, **kwargs):
        raise AssertionError("the process backend must not run")

    def work(rank, handle):
        start, stop = sum(counts[:rank]), sum(counts[:rank + 1])
        return handle(forbidden, *(t[:, :, start:stop] for t in (q, k, v)), heads,
                      skip_reshape=True, skip_output_reshape=True, scale=scale)

    results, errors = run_ranks(exchange, work)
    assert errors == [None] * len(counts)
    expected = torch.softmax((q @ k.transpose(-1, -2)) * scale, dim=-1) @ v
    torch.testing.assert_close(torch.cat(results, dim=2), expected, rtol=1e-12, atol=1e-12)


def test_an_attention_function_given_with_a_call_runs_instead_of_the_exchanges():
    q, k, v = tokens(2, 8, 6, torch.float64)

    def forbidden(q, k, v, scale=None):
        raise AssertionError("the exchange's whole attention must not run")

    def work(rank, handle):
        return handle.attention(*(t[:, :, rank * 3:rank * 3 + 3] for t in (q, k, v)), double_attention)

    results, errors = run_ranks(SequenceExchange(2, attend=forbidden), work)
    assert errors == [None, None]
    torch.testing.assert_close(torch.cat(results, dim=2), exact(q, k, v), rtol=1e-12, atol=1e-12)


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


def ring(ranks, **options):
    return SequenceExchange(ranks, "ring", partial=double_part, **options)


@pytest.mark.parametrize("make", [SequenceExchange, ring])
def test_a_rank_that_raises_releases_the_rank_that_waits_for_it(make):
    exchange = make(2)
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


@pytest.mark.parametrize("explicit", [False, True])
def test_an_attention_function_that_raises_ends_the_exchange_for_every_rank(explicit):
    q, k, v = tokens(3, 8, 9, torch.float32)

    def attend(q, k, v, scale=None):
        if threading.current_thread().name == "failing":
            raise RuntimeError("CUDA error: out of memory")
        return double_attention(q, k, v)

    exchange = SequenceExchange(3, "ulysses", attend=attend if explicit else None)

    def work(rank, handle):
        if rank == 2:
            threading.current_thread().name = "failing"
        return handle.attention(*(t[:, :, rank * 3:rank * 3 + 3] for t in (q, k, v)), attend)

    _, errors = run_ranks(exchange, work)
    assert isinstance(errors[2], RuntimeError) and not isinstance(errors[2], SequenceExchangeEnded)
    assert all(isinstance(error, SequenceExchangeEnded) for error in errors[:2])


def test_cancelling_releases_every_waiting_rank():
    exchange = ring(3)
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
    exchange = ring(2)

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


class RecordedGpus:
    """Stands in for the GPUs of a Ring, one to a rank, with tensors on the CPU.

    Every copy is made when it is queued, so the values a rank computes are right only
    if the ranks queue in the right order. What could go wrong on a GPU after that is
    one stream running ahead of another, so streams and events here keep what each has
    been made to wait for, and every use of memory is checked against the uses queued
    before it: a write runs behind every earlier read and write of that memory, a read
    behind every earlier write, and memory is given back only on a stream that waits for
    all of them, or by a rank that failed and waited for everything queued.
    """

    class Device:
        type = "cuda"

        def __init__(self, index):
            self.index = index

        def __eq__(self, other):
            return isinstance(other, RecordedGpus.Device) and other.index == self.index

        def __hash__(self):
            return hash(self.index)

    class Event:
        def __init__(self, behind):
            self.behind = behind

        def synchronize(self):
            pass

    class Stream:
        def __init__(self, gpus, name):
            self.gpus, self.name, self.queued, self.behind = gpus, name, 0, {}

        def queue(self):
            self.queued += 1
            self.behind[self.name] = self.queued
            return self.name, self.queued

        def wait_event(self, event):
            with self.gpus.lock:
                for name, queued in event.behind.items():
                    self.behind[name] = max(self.behind.get(name, 0), queued)

        def record_event(self):
            with self.gpus.lock:
                self.queue()
                return RecordedGpus.Event(dict(self.behind))

        def runs_behind(self, use):
            return self.behind.get(use[0], 0) >= use[1]

    def __init__(self, monkeypatch, shares):
        # shares: each rank's keys and values [B, H, S, D], by which rows are told apart.
        self.lock = threading.RLock()
        self.thread = threading.local()
        self.shares = shares
        self.streams = {}
        self.memory = {}    # address -> [owner, the stream it is given back on, uses]
        self.order = 0
        self.settled = {}   # rank -> the order at which it waited for everything queued
        self.wrong = []
        self.copies = [[] for _ in shares]   # per rank: (owner of the rows read, whose keys, address written, use)
        self.parts = [[] for _ in shares]    # per rank: (whose keys, what the computing stream ran behind)
        self.slots = [0] * len(shares)
        self.changes = [0] * len(shares)     # per rank: the times it changed the streams it queues on
        self.freed = 0
        for name in ("_device", "_compute", "_side", "_queueing", "_blank", "_copy", "_settle"):
            monkeypatch.setattr(exchange_module, name, getattr(self, name[1:]))

    def stream(self, *name):
        with self.lock:
            if name not in self.streams:
                self.streams[name] = RecordedGpus.Stream(self, name)
            return self.streams[name]

    def whose(self, tensor):
        """The rank whose keys or values these rows are, in either layout, or None."""
        for rank, share in enumerate(self.shares):
            for own in share:
                if tensor.numel() and (tensor.shape == own.shape and torch.equal(tensor, own)
                                       or tensor.shape == own.transpose(1, 2).shape and torch.equal(tensor, own.transpose(1, 2))):
                    return rank
        return None

    def held(self, tensor, owner, stream):
        """Notes memory a rank holds, and checks its uses when the tensor that holds it goes."""
        address = tensor.untyped_storage().data_ptr()
        self.memory[address] = [owner, stream, []]
        weakref.finalize(tensor, self.given_back, address, self.memory[address])

    def given_back(self, address, entry):
        with self.lock:
            owner, stream, uses = entry
            for kind, use, by, order in uses:
                if not (stream.runs_behind(use) or order < self.settled.get(owner, 0) or order < self.settled.get(by, 0)):
                    self.wrong.append(f"rank {owner} gave back memory before the {kind} by rank {by} had to have run")
            if self.memory.get(address) is entry:
                del self.memory[address]
            self.freed += 1

    def use(self, stream, tensor, kind):
        """Queues a read or a write of `tensor` on `stream`."""
        with self.lock:
            now = stream.queue()
            self.order += 1
            entry = self.known(tensor)
            if entry is None:
                return now
            for earlier, use, by, _ in entry[2]:
                if "write" in (kind, earlier) and not stream.runs_behind(use):
                    self.wrong.append(f"a {kind} by rank {self.thread.rank} may run before the {earlier} by rank {by} queued ahead of it")
            entry[2].append((kind, now, self.thread.rank, self.order))
            return now

    def known(self, tensor):
        """What is noted of the memory of `tensor`, or None for a rank's tensors of its own.
        A rank's packed copy of its keys is noted when another rank first sees it."""
        if not tensor.numel():
            return None
        entry = self.memory.get(tensor.untyped_storage().data_ptr())
        if entry is None:
            owner = self.whose(tensor)
            if owner is None or owner == self.thread.rank:
                return None
            self.held(tensor, owner, self.stream("compute", owner))
            entry = self.memory[tensor.untyped_storage().data_ptr()]
        return entry

    def device(self, tensor):
        with self.lock:
            entry = self.known(tensor)
            return RecordedGpus.Device(self.thread.rank if entry is None else entry[0])

    def compute(self, device):
        assert device.index == self.thread.rank
        return self.stream("compute", device.index)

    def side(self, device):
        return self.stream("side", self.thread.rank, device.index)

    @contextlib.contextmanager
    def queueing(self, there, here):
        self.changes[self.thread.rank] += 1
        self.thread.queueing = (there, here)
        try:
            yield
        finally:
            self.thread.queueing = None

    def blank(self, like, rows, device):
        with self.lock:
            stream = self.thread.queueing[1]
            assert device.index == self.thread.rank and stream is self.side(device)
            buffer = torch.empty(like.shape[0] * rows * like.shape[2] * like.shape[3], dtype=like.dtype)
            self.held(buffer, device.index, stream)
            self.slots[device.index] += 1
            return buffer

    def copy(self, taken, sent):
        with self.lock:
            there, here = self.thread.queueing
            assert taken.is_contiguous() and sent.is_contiguous(), "a hop is not one copy of memory"
            owner = self.known(sent)[0]
            assert there is self.side(RecordedGpus.Device(owner)) and here is self.side(RecordedGpus.Device(self.thread.rank))
            there.wait_event(RecordedGpus.Event(dict(here.behind)))
            self.use(there, sent, "read")
            wrote = self.use(there, taken, "write")
            here.wait_event(RecordedGpus.Event(dict(there.behind)))
            taken.copy_(sent)
            self.copies[self.thread.rank].append((owner, self.whose(sent), taken.untyped_storage().data_ptr(), wrote))

    def settle(self, device=None):
        with self.lock:
            assert device is not None and device.index == self.thread.rank
            self.order += 1
            self.settled[self.thread.rank] = self.order

    def part(self, q, k, v, scale=None):
        """A part kernel that reads its keys as the rank's computing stream would."""
        with self.lock:
            computing = self.stream("compute", self.thread.rank)
            self.use(computing, k, "read")
            self.use(computing, v, "read")
            self.parts[self.thread.rank].append((self.whose(k), dict(computing.behind)))
        return double_part(q, k, v, scale)

    def ring(self, counts, q, k, v, calls=1, **options):
        """Runs `calls` Ring attention calls of the shares and returns the last outputs and the errors."""
        bounds = [sum(counts[:rank]) for rank in range(len(counts) + 1)]
        exchange = SequenceExchange(len(counts), "ring", partial=self.part, **options)

        def work(rank, handle):
            self.thread.rank = rank
            for _ in range(calls):
                out = handle.attention(*(t[:, :, bounds[rank]:bounds[rank + 1]] for t in (q, k, v)))
            return out

        outs, errors = run_ranks(exchange, work)
        del exchange
        gc.collect()
        return outs, errors


def recorded(monkeypatch, counts, heads=2, width=8):
    q, k, v = tokens(heads, width, sum(counts), torch.float32)
    bounds = [sum(counts[:rank]) for rank in range(len(counts) + 1)]
    shares = [[t[:, :, bounds[rank]:bounds[rank + 1]] for t in (k, v)] for rank in range(len(counts))]
    return RecordedGpus(monkeypatch, shares), q, k, v


@pytest.mark.parametrize("counts", [[6, 6], [5, 4, 3], [4, 4, 3, 1], [3, 0, 5, 2, 4], [2, 3, 2, 3, 2, 3, 2, 3]])
@pytest.mark.parametrize("update", [None, torch_update])
def test_ring_keys_reach_every_rank_through_the_rank_before_it_in_two_slots(monkeypatch, counts, update):
    ranks = len(counts)
    gpus, q, k, v = recorded(monkeypatch, counts)
    outs, errors = gpus.ring(counts, q, k, v, calls=2, update=update)
    assert errors == [None] * ranks
    assert apart(torch.cat(outs, dim=2), exact(q, k, v)) < 1e-6
    assert gpus.wrong == []
    for rank in range(ranks):
        # In each call the keys and the values of every other rank that holds tokens, from
        # the memory of the rank before, the nearest rank's first.
        sources = [(rank - 1 - step) % ranks for step in range(ranks - 1) if counts[(rank - 1 - step) % ranks]]
        assert len(gpus.copies[rank]) == 2 * 2 * len(sources)
        copies = gpus.copies[rank][-2 * len(sources):]
        assert [(owner, whose) for owner, whose, _, _ in copies] == [((rank - 1) % ranks, source) for source in sources for _ in "kv"]
        # They land where the keys of two steps before landed.
        landed = {(rank - 1 - step) % ranks: step for step in range(ranks - 1)}
        for at, source in enumerate(sources):
            for earlier in range(at):
                same = [copy[2] for copy in copies[2 * at:2 * at + 2]] == [copy[2] for copy in copies[2 * earlier:2 * earlier + 2]]
                assert same == ((landed[source] - landed[sources[earlier]]) % 2 == 0)
        # Two slots of keys and values in each call, however many ranks.
        assert gpus.slots[rank] == 2 * 2 * min(ranks - 1, 2)
        # The streams a rank queues on change once a hop, not for each copy or slot.
        assert gpus.changes[rank] == 2 * (ranks - 1)
        # A rank with queries attends over its own keys, then those of each rank before it,
        # and no part waits for the copy that was started beside it.
        attended = [(rank - step) % ranks for step in range(ranks) if counts[rank] and counts[(rank - step) % ranks]]
        parts = gpus.parts[rank][-len(attended):] if attended else []
        assert [whose for whose, _ in parts] == attended
        steps = [step for step in range(ranks) if counts[rank] and counts[(rank - step) % ranks]]
        for step, (_, behind) in zip(steps, parts):
            if step + 1 < ranks and counts[(rank - 1 - step) % ranks]:
                stream, queued = copies[2 * sources.index((rank - 1 - step) % ranks)][3]
                assert behind.get(stream, 0) < queued, "a part waited for the keys of the next step"
    # Nothing is held after the calls, and nothing was given back ahead of a use of it.
    assert gpus.memory == {} and gpus.freed > 0


@pytest.mark.parametrize("failing", [0, 2])
def test_a_ring_rank_that_fails_waits_for_every_copy_before_it_lets_go(monkeypatch, failing):
    counts = [4, 4, 3, 5]
    gpus, q, k, v = recorded(monkeypatch, counts)
    part = gpus.part

    def refusing(q, k, v, scale=None):
        # The second part of one rank: keys are on their way to and from it.
        if gpus.thread.rank == failing and len(gpus.parts[failing]) == 1:
            raise MemoryError("CUDA out of memory")
        return part(q, k, v, scale)

    gpus.part = refusing
    _, errors = gpus.ring(counts, q, k, v)
    assert isinstance(errors[failing], MemoryError)
    assert all(isinstance(error, SequenceExchangeEnded) for rank, error in enumerate(errors) if rank != failing)
    assert sorted(gpus.settled) == [0, 1, 2, 3]
    del errors
    gc.collect()
    assert gpus.wrong == [] and gpus.memory == {} and gpus.freed > 0


def library(function):
    """A library attention function as a rank or one device calls it for [B, H, S, D]."""
    def attend(q, k, v):
        return function(q, k, v, q.shape[1], skip_reshape=True, skip_output_reshape=True)
    return attend


# MiniMax H3's 56 heads of 128, and 24 heads. Two ranks hold uneven counts of the tokens;
# three hold 19, 19 and 18 of the 56 heads. Torch's attention sums a row's keys in parts
# when a call holds few heads and rows for the GPU, in parts that change with the heads
# and rows; every whole-head call here is too large for that on a GPU of up to 256
# multiprocessors.
GPU_CASES = [(56, 128, [1501, 1500]), (56, 128, [1000, 2001]), (56, 128, [751, 750, 1500]), (24, 128, [1536, 3072])]


@pytest.mark.parametrize("heads,width,counts", GPU_CASES)
def test_ulysses_in_bf16_is_the_unsplit_attention_bit_for_bit(heads, width, counts):
    on = gpu_devices(len(counts))
    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    attend = library(library_attention.attention_pytorch)
    with torch.cuda.device(on[0]):
        whole = attend(q, k, v)
    split = divided("ulysses", counts, q, k, v, attend, on)
    assert split.dtype == torch.bfloat16
    assert torch.equal(split, whole), f"{(split != whole).sum().item()} of {whole.numel()} values differ"
    # And it is attention: as near the exact result as BF16 arithmetic comes.
    assert apart(whole, exact(q, k, v)) < 0.01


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
def test_ring_in_bf16_is_as_near_exact_attention_as_the_unsplit_call(heads, width, counts):
    on = gpu_devices(len(counts))
    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    reference = exact(q, k, v)
    with torch.cuda.device(on[0]):
        whole = apart(library(library_attention.attention_pytorch)(q, k, v), reference)
    split = divided("ring", counts, q, k, v, None, on, partial=flash_part)
    assert split.dtype == torch.bfloat16
    ring = apart(split, reference)
    assert ring <= 1.25 * whole, f"Ring is {ring} from exact attention and the unsplit call {whole}"


@pytest.mark.parametrize("heads,width,counts", GPU_CASES)
def test_ring_with_the_runtime_int8_part_kernel_is_as_near_exact_attention_as_int8_is(heads, width, counts):
    on = gpu_devices(len(counts))
    if "DK_CK_PARTIAL_LIB" not in os.environ or "DK_RING_UPDATE_LIB" not in os.environ:
        pytest.skip("needs the runtime's kernel libraries named by DK_CK_PARTIAL_LIB and DK_RING_UPDATE_LIB")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    from torch_ck import ck_int8_partial
    from torch_ring import ring_update

    q, k, v = (t.to(on[0]) for t in tokens(heads, width, sum(counts), torch.bfloat16))
    reference = exact(q, k, v)
    with torch.cuda.device(on[0]):
        rounding = apart(library(library_attention.attention_comfy_kitchen_int8)(q, k, v), reference)
    split = divided("ring", counts, q, k, v, None, on, partial=packed_rows(ck_int8_partial), update=ring_update)
    assert split.dtype == torch.bfloat16
    ring = apart(split, reference)
    # Each part rounds by itself, so Ring is another rounding of the same attention.
    assert ring < 1.5 * rounding, f"Ring is {ring} from exact attention and unsplit INT8 {rounding}"
    # INT8 ran: Ring in BF16 over the same ranks is nearer exact attention.
    bf16 = apart(divided("ring", counts, q, k, v, None, on, partial=flash_part, update=ring_update), reference)
    assert bf16 < 0.5 * ring, f"Ring in BF16 is {bf16} from exact attention and with INT8 {ring}"
    # Rows of packed heads, as a model's projection leaves them, give the bytes that
    # tensors holding each head's rows together give.
    packed = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v)]
    assert torch.equal(divided("ring", counts, *packed, None, on, partial=packed_rows(ck_int8_partial), update=ring_update), split)
    # Joined by Torch operations instead of the runtime's kernel, a value in ten thousand
    # at most rounds the other way.
    by_torch = divided("ring", counts, q, k, v, None, on, partial=packed_rows(ck_int8_partial))
    assert (by_torch != split).sum().item() < split.numel() // 10000


def test_only_ring_takes_a_part_kernel():
    with pytest.raises(ValueError, match="part of a row's keys"):
        SequenceExchange(2, "ring")
    with pytest.raises(ValueError, match="part of a row's keys"):
        SequenceExchange(2, "ulysses", partial=flash_part)
    with pytest.raises(ValueError, match="root of the head width"):
        packed_rows(double_part_of_packed_rows)(*tokens(2, 8, 4, torch.float32), scale=0.5)
