"""Names every copy a Ring queues between ranks, for a profiler to capture.

A Ring passes each rank's keys and values from rank to rank. A trace of the copies
shows which devices they ran between and how large they were, but not whose keys a
copy carried: ranks with equal shares send blocks of equal size. `capture` wraps the
one function of `sequence_exchange` that queues a copy and puts an NVTX range around
every call of it, on the thread that queues the copy, named with what the copy
carries:

    dinkster.ring.copy {"exchange":0,"call":3,"hop":2,"src":1,"dst":2,"owner":0,
                        "kv":"K","copies":2,"bytes":1376256,"chunk":0,"chunks":1,
                        "src_device":"cuda:1","dst_device":"cuda:2",
                        "src_gpu":"<UUID>","dst_gpu":"<UUID>"}

(one line, without spaces, in the trace.)

exchange, call: the exchanges are numbered in the order this capture first saw them and
    `call` is the attention call within one, so the two name one attention call of all
    its ranks.
hop: the step of the Ring the copy was queued in, counted from 1: the ranks of an
    exchange meet before every step, and a copy queued after their k-th meeting in an
    attention call is hop k, whatever it carried.
src, dst: the rank that held the memory copied from, and the rank whose thread queued
    the copy into memory of its own.
owner: the rank whose keys these are.
kv: "K" for keys, "V" for values. The transport copies the two apart; "KV" is kept for
    a copy of memory that holds both, and nothing here gives or checks it.
copies: how many copies these keys have been through since their owner made them,
    this one included. In a Ring that forwards to the next rank it equals `hop`.
bytes, chunk, chunks: the size of this copy, and its place among the copies one
    transfer was split into. The transport queues every transfer as one copy.
src_device, dst_device: the Torch devices of the two ends.
src_gpu, dst_gpu: the UUIDs of the GPUs behind them as Torch gives them, without the
    "GPU-" that nvidia-smi writes before one, or null for a device that is no GPU. With `src` and `dst` they say which GPU
    a rank ran on, in every range, so a trace of part of a run holds them as well.

`src`, `owner`, `kv` and `copies` are not worked out from the route a Ring should take.
They are read from a record kept per block of memory: a rank's own keys are noted when
the rank hands them to the others, and every copy carries the note of the memory it
reads over to the memory it writes. Memory that was never noted in the same attention
call gives null for all four, and `check` reports it.

Nothing here is installed unless `capture` is entered, and `sequence_exchange` is not
changed: outside the `with` it runs as it is written.
"""

import contextlib
import itertools
import json
import threading
import weakref

import torch

from dinkster_inference.ldm.modules import sequence_exchange

PREFIX = "dinkster.ring.copy "


def text(record):
    """The name of the range of one copy."""
    return PREFIX + json.dumps(record, separators=(",", ":"))


def parse(name):
    """The record in the name of a range, or None for a range that is not a copy's."""
    return json.loads(name[len(PREFIX):]) if name.startswith(PREFIX) else None


def gpu(device):
    """The UUID of the GPU behind a Torch device, or None for a device that is no GPU."""
    return str(torch.cuda.get_device_properties(device).uuid) if device.type == "cuda" else None


@contextlib.contextmanager
def capture(records=None, push=None, pop=None):
    """Names the copies of every Ring exchange that runs inside the `with`.

    records: a list every copy's record is appended to, in the order the copies were queued.
    push, pop: what opens a range with a name and closes it; by default Torch's NVTX.
    """
    push = torch.cuda.nvtx.range_push if push is None else push
    pop = torch.cuda.nvtx.range_pop if pop is None else pop
    lock = threading.Lock()
    thread = threading.local()
    # An exchange keeps its number while it lives, and the number is never given again.
    exchanges, numbers = weakref.WeakKeyDictionary(), itertools.count()
    noted = {}   # (device, address) -> (exchange, call, holder, owner, kv, copies)
    copy, meet = sequence_exchange._copy, sequence_exchange.SequenceExchange._meet

    def at(tensor):
        return str(tensor.device), tensor.data_ptr()

    def meeting(exchange, rank, key, value):
        if exchange.mode == "ring" and key[1] == "keys":
            with lock:
                if exchange not in exchanges:
                    exchanges[exchange] = next(numbers)
                thread.now = (exchanges[exchange], key[0], rank, key[2] + 1)
                if key[2] == 0:
                    # A rank hands over its own keys and values.
                    for kv, rows in zip("KV", value[0]):
                        if rows.numel():
                            noted[at(rows)] = (*thread.now[:2], rank, rank, kv, 0)
        return meet(exchange, rank, key, value)

    def copying(taken, sent, there, here):
        with lock:
            exchange, call, rank, hop = thread.now
            source = noted.get(at(sent))
            if source is None or source[:2] != (exchange, call):
                source = (exchange, call, None, None, None, None)
            _, _, holder, owner, kv, copies = source
            record = {
                "exchange": exchange, "call": call, "hop": hop, "src": holder, "dst": rank, "owner": owner, "kv": kv,
                "copies": None if copies is None else copies + 1,
                "bytes": sent.numel() * sent.element_size(), "chunk": 0, "chunks": 1,
                "src_device": str(sent.device), "dst_device": str(taken.device),
                "src_gpu": gpu(sent.device), "dst_gpu": gpu(taken.device),
            }
            noted[at(taken)] = (exchange, call, rank, owner, kv, record["copies"])
            if records is not None:
                records.append(record)
        push(text(record))
        try:
            return copy(taken, sent, there, here)
        finally:
            pop()

    sequence_exchange._copy, sequence_exchange.SequenceExchange._meet = copying, meeting
    try:
        yield records
    finally:
        sequence_exchange._copy, sequence_exchange.SequenceExchange._meet = copy, meet


def by_call(records):
    """The records of each attention call, by (exchange, call)."""
    calls = {}
    for record in records:
        calls.setdefault((record["exchange"], record["call"]), []).append(record)
    return calls


def check(records, rows, row_bytes=None):
    """What is wrong with the copies of one attention call of a Ring, as sentences; none when
    every rank got the keys and values of every other rank that holds tokens, each from
    the rank before it, one hop after another.

    records: the records of that call, from `capture` or parsed from a trace.
    rows: the tokens each rank holds, in rank order.
    row_bytes: the bytes of one token's keys, heads times width times the size of an element;
        when given, the size of every copy is checked as well.
    """
    ranks = len(rows)
    wrong = []
    got = {}
    for record in records:
        if record["owner"] is None:
            wrong.append(f"a copy of {record['bytes']} bytes into rank {record['dst']} read memory nobody was seen to fill")
            continue
        dst, hop = record["dst"], record["hop"]
        got.setdefault((dst, hop, record["kv"]), []).append(record)
        if record["src"] != (dst - 1) % ranks:
            wrong.append(f"hop {hop} into rank {dst} came from rank {record['src']}, not from rank {(dst - 1) % ranks} before it")
        if not 1 <= hop < ranks or record["owner"] != (dst - hop) % ranks:
            expected = f"rank {(dst - hop) % ranks}" if 1 <= hop < ranks else "no rank"
            wrong.append(f"hop {hop} into rank {dst} carried the {record['kv']} of rank {record['owner']}, not of {expected}")
        elif record["copies"] != hop:
            wrong.append(f"hop {hop} into rank {dst} carried the {record['kv']} of rank {record['owner']} after {record['copies']} copies")
    for dst in range(ranks):
        for hop in range(1, ranks):
            owner = (dst - hop) % ranks
            for kv in "KV":
                pieces = got.pop((dst, hop, kv), [])
                if not rows[owner]:
                    if pieces:
                        wrong.append(f"hop {hop} into rank {dst} copied {kv} for rank {owner}, which holds no token")
                    continue
                if not pieces:
                    wrong.append(f"rank {dst} never got the {kv} of rank {owner} (hop {hop})")
                    continue
                if sorted(piece["chunk"] for piece in pieces) != list(range(pieces[0]["chunks"])):
                    wrong.append(f"hop {hop} into rank {dst} has not every piece of the {kv} of rank {owner} once")
                if row_bytes is not None:
                    size = sum(piece["bytes"] for piece in pieces)
                    if size != rows[owner] * row_bytes:
                        wrong.append(f"hop {hop} into rank {dst} copied {size} bytes of {kv}, not the {rows[owner] * row_bytes} of rank {owner}")
    return wrong
