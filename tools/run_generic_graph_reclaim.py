"""Run one cleared diagnostic once, under the fleet claim and hard limits."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests-unit"))
from generic_graph_reclaim_cuda import NO_TRIM_CASES

CASES = (*NO_TRIM_CASES, "generic", "live", "race")
THREAD = "T-01a2bb25-1ba1-7081-b9b6-f41b492c4437"
UUIDS = ["GPU-d958ae5c-6055-5992-72cf-49a022f9615a", "GPU-c809aa00-974a-a2ab-8c91-8c53decff0c3"]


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


def claimed(args):
    receipt = json.loads((args.output_dir / f"{args.case}.start.json").read_text())
    assert time.monotonic() - receipt["started"] < 3, "claim waited; launch refused"
    assert hashlib.sha256(args.claim_tool.read_bytes()).hexdigest() == receipt["claim_tool_sha256"]
    indices = receipt["indices"]
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == [UUIDS[index] for index in indices]
    for index in indices:
        previous = receipt["histories"][str(index)]
        current = history(index)
        assert current.startswith(previous)
        added = current[len(previous):].splitlines()
        assert len(added) == 1 and added[0].startswith("ACQUIRE ")
        assert f"thread={THREAD} gpu={UUIDS[index]} purpose=generic-reclaim-{args.case}" in added[0]
    idle()
    before = smi()
    assert all(before[index]["free"] >= 4096 for index in indices)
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
    try:
        with (args.output_dir / f"{args.case}.log").open("x") as log:
            status = subprocess.run([
                str(args.python), str(ROOT / "tests-unit/generic_graph_reclaim_cuda.py"),
                "--case", args.case, "--output", str(args.output_dir / f"{args.case}.json"),
            ], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180, check=False).returncode
    finally:
        # No retry: observe process-exit recovery, including a failed case.
        after = smi()
        recovery = {"before": before, "after": after, "exit_code": status}
        recovery["within_baseline_64mib"] = all(after[index]["used"] <= before[index]["used"] + 64 for index in indices)
        (args.output_dir / f"{args.case}.recovery.json").write_text(json.dumps(recovery, indent=2) + "\n")
        idle()
        assert recovery["within_baseline_64mib"], "device usage did not recover"
    assert status == 0, f"diagnostic failed: {status}"
    report = json.loads((args.output_dir / f"{args.case}.json").read_text())
    assert report["status"] == "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--claim-tool", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    # The previous three-once-only clearance was consumed. Never inherit it.
    parser.add_argument("--clearance", required=True, choices=("successor-once-only",))
    parser.add_argument("--claimed", action="store_true")
    args = parser.parse_args()
    assert args.case in NO_TRIM_CASES or args.wheel is not None, "trim cases require the pinned native wheel"
    if args.claimed:
        claimed(args)
        return
    assert os.uname().nodename.lower() == "lesserripperpc"
    assert args.output_dir.is_dir()
    for previous in CASES[:CASES.index(args.case)]:
        report = json.loads((args.output_dir / f"{previous}.json").read_text())
        assert report["status"] == "PASS" and report["harness_pin"] == args.pin
        assert json.loads((args.output_dir / f"{previous}.recovery.json").read_text())["within_baseline_64mib"]
    indices = [0, 1] if args.case == "race" or args.case in NO_TRIM_CASES else [1]
    idle()
    baseline = smi()
    for index in indices:
        assert baseline[index]["free"] >= 4096
        with (Path.home() / "gpu-claims" / f"gpu{index}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = dict(started=time.monotonic(), indices=indices, baseline=baseline,
                   histories={str(index): history(index) for index in indices},
                   claim_tool_sha256=hashlib.sha256(args.claim_tool.read_bytes()).hexdigest())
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
