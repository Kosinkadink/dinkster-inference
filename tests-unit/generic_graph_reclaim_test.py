"""CPU control-flow checks only; these do not qualify CUDA allocation lifetime."""

import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest
import torch

import generic_graph_reclaim_cuda as harness
from tools import run_generic_graph_reclaim as launcher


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
def qwen_packet(tmp_path, monkeypatch):
    payload = tmp_path / "payload"
    product = tmp_path / "product"
    payload.mkdir()
    product.mkdir()
    entry = payload / "probe.py"
    entry.write_text("def run(case, emit):\n    raise RuntimeError('CPU gate test must not execute payload')\n")
    claim_tool = tmp_path / "claim-tool"
    claim_tool.write_text("CPU fixture, never executed\n")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = checkpoint / "config.json"
    config.write_text('{"hidden_size": 32}\n')
    packet = dict(schema=1, launcher_pin="a" * 40, case_order=list(launcher.QWEN_CASES),
                  python=str(Path(sys.executable).resolve()), claim_tool_sha256=launcher.digest(claim_tool),
                  gpu_uuid=launcher.UUIDS[1], workload=dict(range=[2, 3], dtype="float32",
                      checkpoint=dict(root=str(checkpoint), files={"config.json": launcher.digest(config)})),
                  limits=dict(timeout_seconds=30, device_delta_mib=3072, free_mib=5000, recovery_mib=32),
                  payload=dict(root=str(payload), pin="b" * 40, entrypoint="probe.py", sha256=launcher.digest(entry)),
                  product=dict(root=str(product), pin=launcher.QWEN_PRODUCT, checkout_pin="e" * 40))
    args = SimpleNamespace(case="replayed-control", pin=packet["launcher_pin"], packet=tmp_path / "packet.json",
                           python=Path(sys.executable), claim_tool=claim_tool,
                           clearance="qwen-payload-once-only", packet_sha256=None, validate_packet=False,
                           approval=tmp_path / "approval.json", approval_sha256=None, output_dir=tmp_path)

    def freeze():
        args.packet.write_text(json.dumps(packet))
        args.packet_sha256 = launcher.digest(args.packet)
        approval = dict(id="cpu-only-fixture", packet_sha256=args.packet_sha256, launcher_pin=args.pin,
                        expires_unix=time.time() + 3600, approval_reference="https://ampcode.com/threads/cpu-fixture")
        args.approval.write_text(json.dumps(approval))
        args.approval_sha256 = launcher.digest(args.approval)

    pins = {str(launcher.ROOT): args.pin, str(payload): "b" * 40, str(product): "e" * 40}
    monkeypatch.setattr(launcher, "command", lambda *cmd:
                        pins[cmd[2]] if "rev-parse" in cmd else "probe.py" if "ls-files" in cmd else "")
    monkeypatch.setattr(launcher, "smi", lambda: pytest.fail("CPU gate reached hardware query"))
    monkeypatch.setattr(launcher, "idle", lambda: pytest.fail("CPU gate reached hardware query"))
    freeze()
    return args, packet, freeze


@pytest.mark.parametrize("invalid", [None, "old-clearance", "missing-approval", "expired-approval",
                                     "packet-hash", "payload-hash", "product-pin", "dirty-source",
                                     "product-tree", "checkpoint-hash", "case-order"])
def test_qwen_packet_requires_frozen_source_and_fresh_approval(qwen_packet, monkeypatch, invalid):
    args, packet, freeze = qwen_packet
    if invalid == "old-clearance":
        args.clearance = "successor-once-only"
    elif invalid == "missing-approval":
        args.approval = None
    elif invalid == "expired-approval":
        approval = json.loads(args.approval.read_text())
        approval["expires_unix"] = time.time() - 1
        args.approval.write_text(json.dumps(approval))
        args.approval_sha256 = launcher.digest(args.approval)
    elif invalid == "packet-hash":
        args.packet_sha256 = "0" * 64
    elif invalid == "payload-hash":
        packet["payload"]["sha256"] = "1" * 64
        freeze()
    elif invalid == "product-pin":
        packet["product"]["pin"] = "c" * 40
        freeze()
    elif invalid == "dirty-source":
        command = launcher.command
        monkeypatch.setattr(launcher, "command", lambda *cmd: " M probe.py" if "status" in cmd else command(*cmd))
    elif invalid == "product-tree":
        command = launcher.command
        monkeypatch.setattr(launcher, "command", lambda *cmd: "changed product" if "diff" in cmd else command(*cmd))
    elif invalid == "checkpoint-hash":
        packet["workload"]["checkpoint"]["files"]["config.json"] = "0" * 64
        freeze()
    elif invalid == "case-order":
        packet["case_order"].reverse()
        freeze()
    if invalid:
        with pytest.raises(AssertionError):
            launcher.qwen_packet(args)
    else:
        assert launcher.qwen_packet(args)["approval"]["packet_sha256"] == args.packet_sha256


def test_qwen_validation_and_failed_predecessor_never_query_hardware(qwen_packet, monkeypatch):
    args, _, _ = qwen_packet
    argv = ["launcher", "--case", "cooperative-setup-cancel", "--python", sys.executable, "--claim-tool", str(args.claim_tool),
            "--output-dir", str(args.output_dir), "--pin", args.pin, "--clearance", args.clearance,
            "--packet", str(args.packet), "--packet-sha256", args.packet_sha256]
    monkeypatch.setattr(sys, "argv", [*argv, "--validate-packet"])
    launcher.main()
    previous = dict(status="PASS", harness_pin=args.pin, packet_sha256=args.packet_sha256,
                    approval_sha256=args.approval_sha256)
    (args.output_dir / "replayed-control.json").write_text(json.dumps(previous))
    (args.output_dir / "replayed-control.recovery.json").write_text(json.dumps(dict(within_baseline_64mib=True, exit_code=-6)))
    monkeypatch.setattr(sys, "argv", [*argv, "--approval", str(args.approval), "--approval-sha256", args.approval_sha256])
    with pytest.raises(AssertionError):
        launcher.main()


def test_qwen_approval_cannot_retry_through_new_output_directory(qwen_packet, monkeypatch, tmp_path):
    args, _, _ = qwen_packet
    claims = tmp_path / "gpu-claims"
    claims.mkdir()
    (claims / "qwen-cpu-only-fixture-replayed-control.start.json").write_text("{}")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(launcher, "idle", lambda: None)
    monkeypatch.setattr(launcher, "smi", lambda: [dict(free=8192), dict(free=16384)])
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: pytest.fail("consumed approval attempted a launch"))
    for name in ("first-output", "second-output"):
        output = tmp_path / name
        output.mkdir()
        argv = ["launcher", "--case", "replayed-control", "--python", sys.executable,
                "--claim-tool", str(args.claim_tool), "--output-dir", str(output), "--pin", args.pin,
                "--clearance", args.clearance, "--packet", str(args.packet), "--packet-sha256", args.packet_sha256,
                "--approval", str(args.approval), "--approval-sha256", args.approval_sha256]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(FileExistsError):
            launcher.main()


@pytest.mark.parametrize("mode", ["success", "failure", "warning", "timeout", "memory"])
def test_shared_child_monitor_stops_on_warning_and_timeout(tmp_path, mode):
    script = {"success": "print('ready')", "failure": "raise SystemExit(7)",
              "warning": "import os,time; os.write(2,b'CUDA_WARNING: native diagnostic\\n'); time.sleep(30)",
              "timeout": "import time; time.sleep(30)", "memory": "import time; time.sleep(30)"}[mode]
    cmd = [sys.executable, "-c", script]
    def memory_check():
        raise AssertionError("device memory bound exceeded")

    if mode in ("warning", "timeout", "memory"):
        with pytest.raises(AssertionError, match={"warning": "warning/error", "timeout": "timeout", "memory": "memory bound"}[mode]):
            launcher.run_child(cmd, dict(os.environ, CUDA_VISIBLE_DEVICES=""), tmp_path / "child.log",
                               0.1 if mode == "timeout" else 3, memory_check=memory_check if mode == "memory" else None)
    else:
        assert launcher.run_child(cmd, dict(os.environ, CUDA_VISIBLE_DEVICES=""), tmp_path / "child.log", 3) == (0 if mode == "success" else 7)


@pytest.mark.parametrize("case,invalid", [("replayed-control", ""), ("cooperative-setup-cancel", ""),
                                         ("replay-exception", ""), ("replay-exception", "kv"),
                                         ("replay-exception", "provenance")])
def test_frozen_qwen_adapter_records_provenance_before_payload(tmp_path, case, invalid):
    product = tmp_path / "product"
    (product / "dinkster_inference").mkdir(parents=True)
    (product / "dinkster_inference/__init__.py").write_text("")
    report = tmp_path / f"{case}.json"
    payload = tmp_path / "probe.py"
    payload.write_text(textwrap.dedent(f"""
        import json, os
        from pathlib import Path
        assert json.loads(Path(os.environ['TEST_REPORT']).read_text())['mapped_cuda_libraries']
        assert os.environ['QWEN_GRAPH_CHECKPOINT']
        retained_owner = None
        def run(case, emit):
            global retained_owner
            import torch
            control, uncertain = case == 'replayed-control', case == 'replay-exception'
            captured = control or uncertain
            if uncertain:
                retained_owner = object()
            emit('result', status='PASS', captures=int(captured), setup_forwards=2 * int(captured),
                 replay_entries=int(captured), native_replays=int(control), resets=int(control),
                 kv_advance=int(control) + {int(invalid == 'kv')}, retained=uncertain)
            class NoMoreCUDA:
                def __getattr__(self, name):
                    raise RuntimeError('adapter performed post-payload CUDA work: ' + name)
            torch.cuda = NoMoreCUDA()
    """))
    script = textwrap.dedent("""
        import ctypes, os, sys
        from pathlib import Path
        from types import SimpleNamespace as NS
        from tools import run_generic_graph_reclaim as h
        root, case, invalid = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
        os.environ.pop('PYTHONPATH', None)
        os.environ.update(CUDA_VISIBLE_DEVICES=h.UUIDS[1], PYTORCH_ALLOC_CONF='backend:cudaMallocAsync')
        h.claim_receipt = lambda *args: None
        h.qwen_packet = lambda *args: None
        def forbidden(*args, **kwargs):
            raise RuntimeError('must not load a second runtime')
        ctypes.CDLL = forbidden
        sys.modules['torch'] = NS(__version__='2.16.0+cu132', __file__=str(Path(sys.prefix) / 'torch/__init__.py'),
            version=NS(git_version=h.TORCH_GIT), cuda=NS(device_count=lambda: 1,
                get_device_properties=lambda _: NS(uuid=h.UUIDS[1]), get_allocator_backend=lambda: 'cudaMallocAsync'))
        rows = [dict(kind=kind, path=str(Path(sys.prefix) / name)) for kind, name in [
            ('runtime','libcudart.so.13'), ('driver','libcuda.so.595'), ('torch','libtorch_cuda.so'), ('torch','libc10_cuda.so')]]
        if invalid == 'provenance':
            rows[0]['error'] = 'changed mapping'
        h.mapped_cuda_libraries = lambda _: rows
        args = NS(output_dir=root, case=case, pin='test-pin', packet_sha256='packet', approval_sha256='approval')
        packet = dict(gpu_uuid=h.UUIDS[1], workload=dict(checkpoint=dict(root=str(root))),
                      product=dict(root=str(root / 'product')), payload=dict(root=str(root), entrypoint='probe.py'))
        try:
            h.qwen_payload(args, packet)
        except AssertionError:
            assert invalid
        else:
            assert not invalid
        assert ('frozen_qwen_payload' in sys.modules) == (invalid != 'provenance')
        if case == 'replay-exception' and not invalid:
            assert sys.modules['frozen_qwen_payload'].retained_owner is not None
        assert 'dinkster_aimdo' not in sys.modules
    """)
    env = dict(os.environ, PYTHONPATH=str(launcher.ROOT), CUDA_VISIBLE_DEVICES="", TEST_REPORT=str(report))
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path), case, invalid],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    saved = json.loads(report.read_text())
    assert saved["status"] == ("FAIL" if invalid else "PASS")
    assert len(saved["mapped_cuda_libraries"]) == 4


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
