"""CPU control-flow checks only; these do not qualify CUDA allocation lifetime."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

import generic_graph_reclaim_cuda as harness


@pytest.fixture
def diagnostic(tmp_path):
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_available()
    from dinkster_inference.cli_args import args
    args.cpu = True
    from dinkster_inference import memory_reservations as reservations

    state = SimpleNamespace(device=0, complete=False, cycles=[], launches=[])

    @contextlib.contextmanager
    def device(value):
        previous, state.device = state.device, value.index
        try:
            yield
        finally:
            state.device = previous

    stream = SimpleNamespace(cuda_stream=123, synchronize=lambda: None, wait_stream=lambda _: None)
    event = SimpleNamespace(record=lambda _: None, query=lambda: state.complete)
    cuda = SimpleNamespace(device=device, stream=lambda _: contextlib.nullcontext(),
                           current_stream=lambda _: stream, current_device=lambda: state.device,
                           Stream=lambda **_: stream, Event=lambda: event,
                           CUDAGraph=lambda: SimpleNamespace(replay=lambda: state.launches.append(state.device), reset=lambda: None),
                           max_memory_allocated=lambda _: 4 * harness.MIB,
                           graph=lambda *_, **__: contextlib.nullcontext(), _sleep=state.cycles.append)
    item = harness.Diagnostic("race", tmp_path / "report.json")
    item.torch = SimpleNamespace(cuda=cuda, float32=torch.float32, equal=torch.equal, add=torch.add,
                                 arange=lambda size, **_: torch.arange(size, dtype=torch.float32))
    item.reservations = reservations
    item.devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    return item, state


def test_ordinary_race_verifies_worker_owner_before_pending_probe(diagnostic, monkeypatch):
    item, _ = diagnostic
    item.snapshot = lambda _: None

    def pressure(device):
        with item.reservations.LOCK:
            scope = item.reservations.pool_trim(device)
            admitted = scope.__enter__()
        try:
            if admitted:
                if item.trim_pause:
                    item.trim_pause()
                item.graph_calls.append((device.index, "trimmed"))
        finally:
            with item.reservations.LOCK:
                scope.__exit__(None, None, None)

    item.pressure = pressure
    # Neighbor arithmetic stays on CPU while the real shared scopes run.
    item.torch.arange = lambda size, **_: torch.arange(size, dtype=torch.float32)

    class BeforeJobs(Exception):
        pass

    def pending(owner, device):
        assert len(item.graphs) == 2
        assert [entry["replays"] for entry in item.graphs] == [2, 1]
        checks = [row["owner"] for row in item.report["events"] if row["kind"] == "exact_replays"]
        assert checks == [0, 1]
        assert len(item.graph_calls) == 3
        raise BeforeJobs

    monkeypatch.setattr(item, "pending_work", pending)
    with item.reservations.managed_cuda_context(item.devices), pytest.raises(BeforeJobs):
        item.race()
    item.teardown()
    events = item.report["events"]
    for owner in (0, 1):
        rows = [row for row in events if row.get("owner") == owner]
        assert [row["kind"] for row in rows][-7:] == [
            "owner_sync_before", "owner_reset_before", "owner_reset_after",
            "tensor_release_before", "tensor_release_after", "tensor_release_before", "tensor_release_after",
        ]
        assert all(row["owning_device"] == "cuda:1" and row["current_device"] == 0
                   for row in rows if row["kind"].startswith(("owner_reset", "tensor_release")))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("early,completes", [(False, True), (True, True), (False, False)])
def test_pending_probe_requires_pending_entry_and_completed_exit(diagnostic, early, completes):
    item, state = diagnostic
    target = item.devices[1]
    owner = item.capture(target)
    state.complete = early
    calls = []

    def native(index):
        calls.append(index)
        state.complete = completes
        return "trimmed"

    item.real_graph_trim = native
    item.control = SimpleNamespace(trim_graph_pool=item.graph_trim)
    with item.reservations.managed_cuda_context(item.devices):
        if early or not completes:
            with pytest.raises(AssertionError, match="before native fence entry|left queued work incomplete"):
                item.pending_work(owner, target)
        else:
            item.pending_work(owner, target)
            assert owner["replays"] == 2
        assert item.pending_fence is None
        # Failed observations must release the exclusion, without retrying.
        with item.reservations.cuda_graph_replay(target):
            pass
    assert calls == ([] if early else [1])
    assert state.cycles == [100_000_000]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("case", harness.NO_TRIM_CASES)
def test_no_trim_discard_preserves_zero_launch_and_reset_device(diagnostic, case):
    item, state = diagnostic
    item.case, item.no_trim = case, True
    # The control must run without either product reservations or native setup.
    del item.reservations
    item.no_trim_control()
    replayed = "-replayed-" in case
    assert state.launches == ([1] if replayed else [])
    assert not item.graph_calls and not item.default_calls and not item.graphs
    resets = [row for row in item.report["events"] if row["kind"] == "owner_reset_before"]
    assert len(resets) == 1
    assert resets[0]["replays"] == int(replayed)
    assert resets[0]["current_device"] == (1 if case.endswith("-target") else 0)
    assert resets[0]["owning_device"] == "cuda:1"
    preallocated = "-preallocated-" in case
    assert resets[0]["output_storage"] == ("preallocated" if preallocated else "captured")
    assert resets[0]["output_is_input"] is preallocated
    assert resets[0]["output_aliases_input"] is preallocated
    first, second = resets[0]["pointers"]
    assert (first == second) == preallocated
    assert not torch.cuda.is_initialized()
