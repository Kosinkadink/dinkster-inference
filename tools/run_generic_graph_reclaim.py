"""Run one cleared diagnostic once, under the fleet claim and hard limits.

Frozen Qwen payloads expose run(case, emit), with the ordered cases
replayed-control, cooperative-setup-cancel and replay-exception.
emit(kind, **JSON_fields) persists breadcrumbs before the next hazardous action.
Exactly one result event provides status, captures, setup_forwards,
replay_entries, native_replays, resets, kv_advance and retained. Payloads assert
their actual KV/counter/output/intermediate invariants. Only the healthy control
resets under its owning device; the adapter performs no CUDA work after run.
Uncertain owners remain retained through process exit. Import has no CUDA side
effects. QWEN_GRAPH_CHECKPOINT supplies workload.checkpoint.root to the payload.

Packet schema 1 has launcher_pin, case_order, gpu_uuid, workload; payload has
root/pin/entrypoint/sha256, product has root/pin/checkout_pin. Product directories
must be tree-equivalent to the composition pin. Python is the resolved interpreter
path and claim_tool_sha256 freezes the claim tool. Limits are timeout_seconds,
device_delta_mib, free_mib and recovery_mib. The device limit is sampled externally
while the child runs, not a hard VRAM sandbox. Both source checkouts must be clean,
committed trees. Workload checkpoint.files maps file names to SHA256 hashes.
--validate-packet checks source only, without importing payload or Torch.

Launch additionally requires a separately granted approval JSON with id,
packet_sha256, launcher_pin, expires_unix and approval_reference. Its exact SHA256
is supplied separately. Receipt creation does not grant approval. Neither old
generic clearance nor old receipts authorize Qwen, and an approval/case marker
in the standard fleet claim directory prevents retry through a new output path.
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests-unit"))
from generic_graph_reclaim_cuda import NO_TRIM_CASES, TORCH_GIT, command, digest, mapped_cuda_libraries

CASES = (*NO_TRIM_CASES, "generic", "live", "race")
QWEN_CASES = ("replayed-control", "cooperative-setup-cancel", "replay-exception")
QWEN_PRODUCT = "468c83568fa6cbcd0b0c5fd3f0d190df75511745"
THREAD = "T-01a2bb25-1ba1-7081-b9b6-f41b492c4437"
UUIDS = ["GPU-d958ae5c-6055-5992-72cf-49a022f9615a", "GPU-c809aa00-974a-a2ab-8c91-8c53decff0c3"]


def qwen_packet(args):
    """Validate frozen inputs without importing Torch or querying hardware.

    An approval file records a separately granted coordinator approval. Creating
    one is not authorization. Old generic clearance cannot select this path.
    """
    assert args.clearance == "qwen-payload-once-only", "fresh Qwen clearance required"
    assert args.packet and args.packet_sha256, "frozen Qwen packet required"
    assert digest(args.packet) == args.packet_sha256, "packet hash mismatch"
    packet = json.loads(args.packet.read_text())
    assert packet["schema"] == 1 and packet["launcher_pin"] == args.pin
    assert packet["python"] == str(args.python.resolve())
    assert packet["claim_tool_sha256"] == digest(args.claim_tool), "claim tool differs from reviewed packet"
    assert command("git", "-C", str(ROOT), "rev-parse", "HEAD") == args.pin
    assert not command("git", "-C", str(ROOT), "status", "--porcelain")
    assert packet["case_order"] == list(QWEN_CASES)
    assert packet["gpu_uuid"] == UUIDS[1]
    limits = packet["limits"]
    assert type(limits["timeout_seconds"]) is int and 0 < limits["timeout_seconds"] <= 180
    assert type(limits["device_delta_mib"]) is int and 0 < limits["device_delta_mib"] <= limits["free_mib"]
    assert type(limits["free_mib"]) is int and limits["free_mib"] >= 4096
    assert type(limits["recovery_mib"]) is int and 0 <= limits["recovery_mib"] <= 64
    assert isinstance(packet["workload"], dict) and packet["workload"], "workload identity required"
    checkpoint = packet["workload"]["checkpoint"]
    checkpoint_root = Path(checkpoint["root"])
    assert checkpoint_root.is_absolute() and checkpoint["files"]
    for name, sha256 in checkpoint["files"].items():
        path = checkpoint_root / name
        assert path.resolve().is_relative_to(checkpoint_root)
        assert digest(path) == sha256, f"checkpoint hash mismatch: {name}"
    for name in ("payload", "product"):
        source = packet[name]
        root = Path(source["root"])
        assert root.is_absolute() and root.resolve() == root
        assert re.fullmatch("[0-9a-f]{40}", source["pin"])
        checkout_pin = source["checkout_pin"] if name == "product" else source["pin"]
        assert command("git", "-C", str(root), "rev-parse", "HEAD") == checkout_pin
        assert not command("git", "-C", str(root), "status", "--porcelain", "--untracked-files=all")
    assert packet["product"]["pin"] == QWEN_PRODUCT, "Qwen product must remain unchanged"
    product = packet["product"]
    assert not command("git", "-C", product["root"], "diff", product["pin"], product["checkout_pin"],
                       "--", "dinkster_inference", "comfy", "pyproject.toml"), "product tree differs from composition"
    payload = packet["payload"]
    entry = Path(payload["root"]) / payload["entrypoint"]
    assert entry.suffix == ".py" and entry.resolve().is_relative_to(payload["root"])
    assert digest(entry) == payload["sha256"], "payload hash mismatch"
    assert command("git", "-C", payload["root"], "ls-files", "--error-unmatch", payload["entrypoint"])
    if not args.validate_packet:
        assert args.approval and args.approval_sha256, "fresh approval receipt required"
        assert digest(args.approval) == args.approval_sha256, "approval hash mismatch"
        approval = json.loads(args.approval.read_text())
        assert approval["packet_sha256"] == args.packet_sha256 and approval["launcher_pin"] == args.pin
        assert approval["expires_unix"] > time.time(), "approval expired"
        assert approval["approval_reference"].startswith("https://ampcode.com/threads/"), "approval reference required"
        assert re.fullmatch("[A-Za-z0-9_-]{8,80}", approval["id"])
        packet["approval"] = approval
    return packet


def run_child(cmd, env, log_path, timeout, memory_check=None):
    """Stop on native or Python warnings, timeout, or failure; never retry."""
    with log_path.open("x") as log, log_path.open("rb") as reader:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline, tail, next_memory_check = time.monotonic() + timeout, b"", 0
        try:
            while True:
                done = process.poll() is not None
                chunk = tail + reader.read()
                assert not re.search(rb"warning|error|fatal", chunk, re.IGNORECASE), "child diagnostic warning/error"
                tail = chunk[-256:]
                if done:
                    return process.returncode
                if memory_check and time.monotonic() >= next_memory_check:
                    memory_check()
                    next_memory_check = time.monotonic() + 0.5
                assert time.monotonic() < deadline, "child diagnostic timeout"
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def qwen_payload(args, packet):
    """Run a reviewed frozen payload in the claimed child's fresh interpreter."""
    claim_receipt(args, packet)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == packet["gpu_uuid"]
    assert os.environ["PYTORCH_ALLOC_CONF"] == "backend:cudaMallocAsync"
    assert not any(os.environ.get(key) for key in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY",
                                                  "CUDA_INJECTION64_PATH", "LD_PRELOAD", "PYTHONPATH"))
    assert "sitecustomize" not in sys.modules and "usercustomize" not in sys.modules
    assert not any(name.startswith(("dinkster_aimdo", "dinkster_inference", "comfy")) for name in sys.modules)
    output = args.output_dir / f"{args.case}.json"
    report = dict(status="STARTED", case=args.case, harness_pin=args.pin, packet_sha256=args.packet_sha256,
                  approval_sha256=args.approval_sha256, packet=packet, events=[])
    lock = threading.RLock()

    def save():
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)

    def emit(kind, **values):
        with lock:
            report["events"].append(dict(kind=kind, time_ns=time.monotonic_ns(), **values))
            save()

    class StopWarning(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                emit("warning", message=record.getMessage())
                raise RuntimeError("payload logged a warning/error")

    save()
    handler = StopWarning()
    logging.getLogger().addHandler(handler)
    warnings.simplefilter("error")
    try:
        import torch
        assert torch.__version__ == "2.16.0+cu132" and torch.version.git_version == TORCH_GIT
        assert Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        assert torch.cuda.device_count() == 1
        assert str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == packet["gpu_uuid"].removeprefix("GPU-")
        assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
        rows = mapped_cuda_libraries(Path(torch.__file__).resolve().parent)
        report["mapped_cuda_libraries"] = rows
        report["torch"] = dict(version=torch.__version__, git=torch.version.git_version, path=torch.__file__)
        save()
        assert rows and not any("error" in row for row in rows), "CUDA library provenance is incomplete"
        runtimes = [Path(row["path"]) for row in rows if row["kind"] == "runtime"]
        assert len(runtimes) == 1 and runtimes[0].is_relative_to(Path(sys.prefix).resolve())
        assert len([row for row in rows if row["kind"] == "driver"]) == 1
        assert {"libtorch_cuda.so", "libc10_cuda.so"} <= {Path(row["path"]).name for row in rows if row["kind"] == "torch"}
        product, payload = Path(packet["product"]["root"]), Path(packet["payload"]["root"])
        sys.path.insert(0, str(product))
        # Freeze the namespace package to the reviewed tree, excluding wheels.
        package = importlib.import_module("dinkster_inference")
        package.__path__ = [str(product / "dinkster_inference")]
        entry = payload / packet["payload"]["entrypoint"]
        sys.path.insert(1, str(payload))
        spec = importlib.util.spec_from_file_location("frozen_qwen_payload", entry)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        os.environ["QWEN_GRAPH_CHECKPOINT"] = packet["workload"]["checkpoint"]["root"]
        spec.loader.exec_module(module)
        module.run(args.case, emit)
        # Metadata and CPU source checks only from here. In particular, do not
        # wait, inspect device values, replay, reset, collect, or restore owners.
        results = [event for event in report["events"] if event["kind"] == "result"]
        assert len(results) == 1, "payload must emit one result"
        result = results[0]
        expected = {"replayed-control": (1, 2, 1, 1, 1, 1, False),
                    "cooperative-setup-cancel": (0, 0, 0, 0, 0, 0, False),
                    "replay-exception": (1, 2, 1, 0, 0, 0, True)}[args.case]
        assert result["status"] == "PASS"
        assert tuple(result[name] for name in ("captures", "setup_forwards", "replay_entries", "native_replays",
                                                "resets", "kv_advance", "retained")) == expected
        assert not any(event["kind"] == "warning" for event in report["events"])
        for name, item in list(sys.modules.items()):
            if name.startswith(("dinkster_inference.", "comfy.")) and getattr(item, "__file__", None):
                assert Path(item.__file__).resolve().is_relative_to(product), name
        # Recheck file pins after execution; no changes to reviewed sources.
        qwen_packet(args)
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error=repr(error))
        raise
    finally:
        save()
        logging.getLogger().removeHandler(handler)


def smi():
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ], text=True)
    result = []
    for row in rows.splitlines():
        index, uuid, name, driver, used, free = [part.strip() for part in row.split(",")]
        result.append(dict(index=int(index), uuid=uuid, name=name, driver=driver, used=int(used), free=int(free)))
    assert [row["uuid"] for row in result] == UUIDS
    assert all(row["driver"] == "595.112.07" for row in result)
    return result


def idle():
    compute = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader",
    ], text=True).strip()
    assert not compute, f"CUDA competitor: {compute}"
    processes = subprocess.check_output(["ps", "-eo", "comm="], text=True)
    assert "nvidia-cuda-mps" not in processes and not Path("/tmp/nvidia-mps").exists()


def history(index):
    path = Path.home() / "gpu-claims" / f"gpu{index}.claims"
    return path.read_text() if path.exists() else ""


def claim_receipt(args, packet=None):
    receipt = json.loads((args.output_dir / f"{args.case}.start.json").read_text())
    assert time.monotonic() - receipt["started"] < 3, "claim waited; launch refused"
    assert hashlib.sha256(args.claim_tool.read_bytes()).hexdigest() == receipt["claim_tool_sha256"]
    indices = receipt["indices"]
    if packet:
        assert receipt["packet_sha256"] == args.packet_sha256 and receipt["approval_sha256"] == args.approval_sha256
        ledger = Path.home() / "gpu-claims" / f"qwen-{packet['approval']['id']}-{args.case}.start.json"
        assert json.loads(ledger.read_text()) == receipt
        assert indices == [1]
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == [UUIDS[index] for index in indices]
    for index in indices:
        previous = receipt["histories"][str(index)]
        current = history(index)
        assert current.startswith(previous)
        added = current[len(previous):].splitlines()
        assert len(added) == 1 and added[0].startswith("ACQUIRE ")
        assert f"thread={THREAD} gpu={UUIDS[index]} purpose=generic-reclaim-{args.case}" in added[0]
    return receipt


def claimed(args, packet=None):
    receipt = claim_receipt(args, packet)
    indices = receipt["indices"]
    idle()
    before = smi()
    assert all(before[index]["free"] >= (packet["limits"]["free_mib"] if packet else 4096) for index in indices)
    receipt["claimed_baseline"] = before
    (args.output_dir / f"{args.case}.claimed.json").write_text(json.dumps(receipt, indent=2) + "\n")
    env = os.environ.copy()
    env.update(GENERIC_GRAPH_CLEARANCE=args.clearance, GENERIC_GRAPH_HARNESS_PIN=args.pin,
               PYTORCH_ALLOC_CONF="backend:cudaMallocAsync",
               DINKSTER_ACCELERATOR="cuda", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    env.pop("GENERIC_GRAPH_NATIVE_WHEEL", None)
    if args.wheel is not None:
        env["GENERIC_GRAPH_NATIVE_WHEEL"] = str(args.wheel)
    env.pop("PYTHONPATH", None)
    status = None
    samples = []

    def memory_check():
        rows = smi()
        samples.append(dict(time_ns=time.monotonic_ns(), rows=rows))
        (args.output_dir / f"{args.case}.memory.json").write_text(json.dumps(samples, indent=2) + "\n")
        assert rows[1]["used"] <= before[1]["used"] + packet["limits"]["device_delta_mib"], "device memory bound exceeded"

    try:
        cmd = ([str(args.python), str(Path(__file__).resolve()), *sys.argv[1:], "--payload-child"] if packet else [
            str(args.python), str(ROOT / "tests-unit/generic_graph_reclaim_cuda.py"),
            "--case", args.case, "--output", str(args.output_dir / f"{args.case}.json"),
        ])
        status = run_child(cmd, env, args.output_dir / f"{args.case}.log",
                           packet["limits"]["timeout_seconds"] if packet else 180,
                           memory_check=memory_check if packet else None)
    finally:
        # No retry: observe process-exit recovery, including a failed case.
        after = smi()
        recovery = {"before": before, "after": after, "exit_code": status}
        recovery["margin_mib"] = packet["limits"]["recovery_mib"] if packet else 64
        recovery["within_baseline_64mib"] = all(after[index]["used"] <= before[index]["used"] + recovery["margin_mib"] for index in indices)
        (args.output_dir / f"{args.case}.recovery.json").write_text(json.dumps(recovery, indent=2) + "\n")
        idle()
        assert recovery["within_baseline_64mib"], "device usage did not recover"
    assert status == 0, f"diagnostic failed: {status}"
    report = json.loads((args.output_dir / f"{args.case}.json").read_text())
    assert report["status"] == "PASS"


def main():
    if sys.flags.optimize:
        raise RuntimeError("diagnostic gates require Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=(*CASES, *QWEN_CASES))
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--claim-tool", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    # The previous three-once-only clearance was consumed. Never inherit it.
    parser.add_argument("--clearance", required=True, choices=("successor-once-only", "qwen-payload-once-only"))
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--packet-sha256")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--validate-packet", action="store_true", help="CPU/source validation only; never claims or queries GPUs")
    parser.add_argument("--payload-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--claimed", action="store_true")
    args = parser.parse_args()
    packet = None
    if args.case in QWEN_CASES:
        assert args.wheel is None, "Qwen no-trim packet must not select a native wheel"
        assert args.output_dir.is_absolute()
        packet = qwen_packet(args)
        if args.validate_packet:
            assert not args.claimed and not args.payload_child
            print("Qwen packet CPU/source validation passed; no hardware queried")  # noqa: T201
            return
        assert os.uname().nodename.lower() == "lesserripperpc"
        if args.payload_child:
            assert args.claimed, "payload child requires a fleet claim"
            qwen_payload(args, packet)
            return
    else:
        assert args.clearance == "successor-once-only"
        assert not any((args.packet, args.packet_sha256, args.approval, args.approval_sha256,
                        args.validate_packet, args.payload_child)), "payload options require a Qwen case"
        assert args.case in NO_TRIM_CASES or args.wheel is not None, "trim cases require the pinned native wheel"
    if args.claimed:
        claimed(args, packet)
        return
    assert os.uname().nodename.lower() == "lesserripperpc"
    assert args.output_dir.is_dir()
    order = packet["case_order"] if packet else CASES
    for previous in order[:order.index(args.case)]:
        report = json.loads((args.output_dir / f"{previous}.json").read_text())
        assert report["status"] == "PASS" and report["harness_pin"] == args.pin
        if packet:
            assert report["packet_sha256"] == args.packet_sha256 and report["approval_sha256"] == args.approval_sha256
        recovery = json.loads((args.output_dir / f"{previous}.recovery.json").read_text())
        assert recovery["within_baseline_64mib"] and recovery["exit_code"] == 0
    indices = [0, 1] if args.case == "race" or args.case in NO_TRIM_CASES else [1]
    idle()
    baseline = smi()
    for index in indices:
        assert baseline[index]["free"] >= (packet["limits"]["free_mib"] if packet else 4096)
        with (Path.home() / "gpu-claims" / f"gpu{index}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = dict(started=time.monotonic(), indices=indices, baseline=baseline,
                   histories={str(index): history(index) for index in indices},
                   claim_tool_sha256=hashlib.sha256(args.claim_tool.read_bytes()).hexdigest())
    if packet:
        receipt.update(packet_sha256=args.packet_sha256, approval_sha256=args.approval_sha256)
        assert not os.environ.get("GPU_CLAIM_DIR"), "Qwen receipts require the standard fleet claim directory"
        # A persistent approval/case marker prevents retry via another output directory.
        ledger = Path.home() / "gpu-claims" / f"qwen-{packet['approval']['id']}-{args.case}.start.json"
        with ledger.open("x") as marker:
            json.dump(receipt, marker, indent=2)
    # Exclusive creation persists even when a case fails. Hardware retries are forbidden.
    with (args.output_dir / f"{args.case}.start.json").open("x") as marker:
        json.dump(receipt, marker, indent=2)
    selection = ["--count", "2"] if len(indices) == 2 else ["--gpu", "1"]
    cmd = [str(args.claim_tool), "run", "--thread", THREAD, "--purpose", f"generic-reclaim-{args.case}", *selection,
           "--", sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--claimed"]
    with (args.output_dir / f"{args.case}.claim.log").open("x") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 3
            while process.poll() is None and not (args.output_dir / f"{args.case}.claimed.json").exists():
                if "waiting for a free" in (args.output_dir / f"{args.case}.claim.log").read_text():
                    raise RuntimeError("claim contention; stopped")
                assert time.monotonic() < deadline, "claim entry deadline; stopped"
                time.sleep(0.05)
            assert process.wait(timeout=190) == 0, "claimed diagnostic failed"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == "__main__":
    main()
