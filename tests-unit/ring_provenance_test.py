"""The names a capture gives a Ring's copies say what each copy carried.

The copies are queued by the transport itself on the stand-in for GPUs of
`sequence_exchange_test.py`; nothing here needs a GPU or a profiler.
"""

import os
import sys

import pytest

from sequence_exchange_test import SequenceExchangeEnded, exchange_module, recorded

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import ring_provenance  # noqa: E402

HEADS, WIDTH = 2, 8
ROW_BYTES = HEADS * WIDTH * 4


def captured(monkeypatch, counts, calls=1, runs=1, spoil=None):
    """The records and range names of `runs` Ring exchanges of `calls` attention calls each, and the last one's errors."""
    gpus, q, k, v = recorded(monkeypatch, counts, HEADS, WIDTH)
    monkeypatch.setattr(ring_provenance, "gpu", lambda device: f"the GPU of {device}")
    if spoil is not None:
        spoil()
    names, depth = [], []
    with ring_provenance.capture([], names.append, lambda: depth.append(len(names))) as records:
        for _ in range(runs):
            _, errors = gpus.ring(counts, q, k, v, calls=calls)
    assert gpus.wrong == [] or spoil is not None
    # One range around every copy, closed before the next opens on that thread.
    assert len(names) == len(records) == len(depth)
    assert sorted(names) == sorted(ring_provenance.text(record) for record in records)
    assert all(ring_provenance.parse(ring_provenance.text(record)) == record for record in records)
    return records, errors


@pytest.mark.parametrize("counts", [[4, 4, 4, 4], [6, 6], [5, 4, 3], [3, 0, 5, 2, 4]])
def test_every_copy_is_named_with_the_rank_it_came_from_and_whose_keys_it_carries(monkeypatch, counts):
    ranks = len(counts)
    records, errors = captured(monkeypatch, counts, calls=2, runs=2)
    assert errors == [None] * ranks
    calls = ring_provenance.by_call(records)
    # Two exchanges, one after the other, each with its own number.
    assert sorted(calls) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for call in calls.values():
        assert ring_provenance.check(call, counts, ROW_BYTES) == []
        # Keys and values of every other rank with tokens, into every rank, from the rank before it.
        expected = sorted((dst, hop, (dst - 1) % ranks, (dst - hop) % ranks, kv, hop, counts[(dst - hop) % ranks] * ROW_BYTES)
                          for dst in range(ranks) for hop in range(1, ranks) for kv in "KV" if counts[(dst - hop) % ranks])
        assert sorted((r["dst"], r["hop"], r["src"], r["owner"], r["kv"], r["copies"], r["bytes"]) for r in call) == expected
        assert all((r["chunk"], r["chunks"], r["src_device"], r["dst_device"]) == (0, 1, "cpu", "cpu") for r in call)
        assert all(r["src_gpu"] == r["dst_gpu"] == "the GPU of cpu" for r in call)


def test_a_copy_of_the_wrong_ranks_keys_is_told_apart_where_sizes_are_equal(monkeypatch):
    counts = [4, 4, 4, 4]
    right, _ = captured(monkeypatch, counts)
    meet = exchange_module.SequenceExchange._meet
    own = {}

    def pass_own_keys_again(exchange, rank, key, value):
        # Rank 1 hands on its own keys a second time instead of the keys that reached it.
        if key[1:] == ("keys", 0) and rank == 1:
            own[1] = value[0]
        if key[1:] == ("keys", 1) and rank == 1:
            value = (own[1], None, value[2])
        return meet(exchange, rank, key, value)

    records, errors = captured(
        monkeypatch, counts, spoil=lambda: monkeypatch.setattr(exchange_module.SequenceExchange, "_meet", pass_own_keys_again))
    assert errors == [None] * 4
    # Seen by devices, sizes and order alone, the copies are those of a Ring that passes the right keys.
    seen = [sorted((r["hop"], r["src"], r["dst"], r["kv"], r["bytes"]) for r in copies) for copies in (records, right)]
    assert seen[0] == seen[1]
    assert ring_provenance.check(right, counts, ROW_BYTES) == []
    wrong = ring_provenance.check(records, counts, ROW_BYTES)
    # Rank 2 got rank 1's keys twice and passed the second lot on to rank 3.
    assert sorted(wrong) == [f"hop {hop} into rank {hop} carried the {kv} of rank 1, not of rank 0" for hop in (2, 3) for kv in "KV"]


def test_memory_nobody_was_seen_to_fill_and_a_copy_from_a_rank_that_is_no_neighbor_are_reported(monkeypatch):
    counts = [4, 4, 4]
    records, _ = captured(monkeypatch, counts)
    assert ring_provenance.check(records, counts) == []
    unknown = [dict(r, src=None, owner=None, kv=None, copies=None) if (r["dst"], r["hop"], r["kv"]) == (0, 2, "V") else r for r in records]
    assert ring_provenance.check(unknown, counts) == [
        "a copy of 256 bytes into rank 0 read memory nobody was seen to fill", "rank 0 never got the V of rank 1 (hop 2)"]
    direct = [dict(r, src=r["owner"], copies=1) if r["hop"] == 2 else r for r in records]
    assert "hop 2 into rank 0 came from rank 1, not from rank 2 before it" in ring_provenance.check(direct, counts)
    assert "hop 2 into rank 0 carried the K of rank 1 after 1 copies" in ring_provenance.check(direct, counts)
    assert "hop 1 into rank 1 copied 256 bytes of K, not the 512 of rank 0" in ring_provenance.check(records, [8, 4, 4], ROW_BYTES)


def test_the_transport_is_as_it_was_outside_a_capture(monkeypatch):
    recorded(monkeypatch, [2, 2], HEADS, WIDTH)
    copy, meet = exchange_module._copy, exchange_module.SequenceExchange._meet
    with ring_provenance.capture():
        assert exchange_module._copy is not copy and exchange_module.SequenceExchange._meet is not meet
        with pytest.raises(SequenceExchangeEnded), ring_provenance.capture():
            raise SequenceExchangeEnded("a capture inside a capture that ends with an error")
        assert exchange_module._copy is not copy
    assert exchange_module._copy is copy and exchange_module.SequenceExchange._meet is meet
