"""CPU control-flow checks only; these do not qualify CUDA allocation lifetime."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

import generic_graph_reclaim_cuda as harness


def test_mapped_cuda_provenance_hashes_unique_files_with_spaces(tmp_path, monkeypatch):
    root = tmp_path / "torch package"
    root.mkdir()
    entries = []
    expected = {}
    for name, payload in (("libcudart.so.13", b"runtime"), ("libcuda.so.595", b"driver"),
                          ("libtorch_cuda.so", b"torch cuda"), ("libc10_cuda.so", b"c10")):
        path = root / name
        path.write_bytes(payload)
        stat = path.stat()
        line = f"1000-2000 r-xp 0000 {os.major(stat.st_dev):x}:{os.minor(stat.st_dev):x} {stat.st_ino} {path}"
        entries.extend((line, line.replace("1000-2000", "3000-4000")))
        expected[str(path)] = (len(payload), hashlib.sha256(payload).hexdigest())
    entries.append("1000-2000 rw-p 0000 00:00 0 [heap]")
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **kw:
                        "\n".join(entries) if str(path) == "/proc/self/maps" else read_text(path, *a, **kw))
    rows = harness.mapped_cuda_libraries(root)
    assert len(rows) == 4
    assert {row["kind"] for row in rows} == {"runtime", "driver", "torch"}
    assert {row["mapped_path"]: (row["size_bytes"], row["sha256"]) for row in rows} == expected
    assert not any("error" in row for row in rows)


@pytest.mark.parametrize("failure", ["deleted", "identity", "outside"])
def test_mapped_cuda_provenance_preserves_unverifiable_mapping(tmp_path, monkeypatch, failure):
    path = tmp_path / "libtorch_cuda.so"
    path.write_bytes(b"wrong library")
    stat = path.stat()
    inode = stat.st_ino + int(failure == "identity")
    suffix = " (deleted)" if failure == "deleted" else ""
    line = f"1000-2000 r-xp 0000 {os.major(stat.st_dev):x}:{os.minor(stat.st_dev):x} {inode} {path}{suffix}"
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda item, *a, **kw:
                        line if str(item) == "/proc/self/maps" else read_text(item, *a, **kw))
    rows = harness.mapped_cuda_libraries(tmp_path / "other" if failure == "outside" else tmp_path)
    assert len(rows) == 1 and rows[0]["mapped_path"] == str(path) + suffix
    assert {"deleted": "was deleted", "identity": "identity changed", "outside": "outside"}[failure] in rows[0]["error"]
    assert "sha256" not in rows[0]


@pytest.mark.parametrize("incomplete", [False, True])
def test_no_trim_setup_persists_provenance_without_loading_native(tmp_path, incomplete):
    # A fresh interpreter has no product modules from pytest's fixtures. All
    # hardware gates are doubled; this test must never initialize real CUDA.
    report = tmp_path / "report.json"
    script = textwrap.dedent("""
        import ctypes
        import os
        from pathlib import Path
        import sys
        from types import SimpleNamespace
        import generic_graph_reclaim_cuda as h

        report, incomplete = Path(sys.argv[1]), sys.argv[2] == 'True'
        os.environ.update(GENERIC_GRAPH_CLEARANCE='successor-once-only',
                          PYTORCH_ALLOC_CONF='backend:cudaMallocAsync',
                          CUDA_VISIBLE_DEVICES=','.join((h.UUID_5060, h.UUID_3090)),
                          GENERIC_GRAPH_HARNESS_PIN='test-pin')
        for key in ('CUDA_MPS_PIPE_DIRECTORY', 'CUDA_MPS_LOG_DIRECTORY', 'CUDA_INJECTION64_PATH', 'LD_PRELOAD'):
            os.environ.pop(key, None)
        h.socket.gethostname = lambda: 'lesserripperpc'
        h.command = lambda *args: ('595.112.07, 8192' if args[0] == 'nvidia-smi' else
                                   'test-pin' if 'rev-parse' in args else '')
        uuids = [h.UUID_5060, h.UUID_3090]
        sys.modules['torch'] = SimpleNamespace(
            __version__='2.16.0+cu132', __file__=str(Path(sys.prefix) / 'torch/__init__.py'),
            version=SimpleNamespace(git_version=h.TORCH_GIT, cuda='13.2'),
            device=lambda kind, index: index,
            cuda=SimpleNamespace(device_count=lambda: 2,
                get_device_properties=lambda index: SimpleNamespace(uuid=uuids[index]),
                get_allocator_backend=lambda: 'cudaMallocAsync'))
        rows = [dict(kind=kind, path=str(Path(sys.prefix) / name), sha256='test-hash')
                for kind, name in [('runtime', 'libcudart.so.13'), ('driver', 'libcuda.so.595'),
                                   ('torch', 'libtorch_cuda.so'), ('torch', 'libc10_cuda.so')]]
        if incomplete:
            rows[0]['error'] = 'mapped library identity changed'
        h.mapped_cuda_libraries = lambda root: rows
        def forbidden(*args, **kwargs):
            raise RuntimeError('must not load native libraries')
        ctypes.CDLL = forbidden
        item = h.Diagnostic(h.NO_TRIM_CASES[0], report)
        item.no_competitors = lambda: None
        try:
            item.setup()
        except AssertionError as error:
            assert incomplete and str(error) == 'CUDA library provenance is incomplete'
        else:
            assert not incomplete
        assert item.report['mapped_cuda_libraries'] == rows
        assert not any(name.startswith(('dinkster_aimdo', 'dinkster_inference', 'comfy')) for name in sys.modules)
    """)
    env = dict(os.environ, PYTHONPATH=str(Path(harness.__file__).parent), CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([sys.executable, "-c", script, str(report), str(incomplete)],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(report.read_text())["mapped_cuda_libraries"]
    assert len(rows) == 4 and ("error" in rows[0]) is incomplete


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
