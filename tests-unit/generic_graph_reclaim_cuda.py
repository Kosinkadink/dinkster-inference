"""Bounded generic graph diagnostics. GPU use requires the recorded clearance.

CPU preflight exercises real shared submission/trim exclusion with host barriers.
Hardware cases use real CUDA graphs and the unchanged shared reclaim entry point.

Hardware launch requires separate clearance. The ordinary race replays both
owners; it does not qualify disposal of cancelled or refused work. The no-trim
controls in fresh processes capture one owner on a worker, then either
replay once or never replay; reset/release on the main thread under either the
target device or the original neighbor ambient device. Each cell compares a
retained captured output with a preallocated in-place output and capture-local
temporaries. The latter models a storage lifetime, not Qwen execution. Retain pointer/owner
breadcrumbs and the same Torch pin, device mapping, allocation/time bounds and
exclusive claims. Do not import AIMDO or call reclaim, empty_cache or unload.
Stop on first failure. This covers model_prefetch interruption after capture
before first replay and Qwen first-replay admission refusal without executing
cancelled work. All-pass does not exonerate trim or two-owner race history.
A matched ordinary two-owner trim-off/trim-on comparison is needed to separate
those effects, with renewed approval before any hardware process.
"""

import argparse
import contextlib
import contextvars
import ctypes
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PRODUCT = "c14c77c5c2522cddc0b22859d8f60c6d4720dd91"
NATIVE = "e76c0caccf6280e546e728225ef60eaab9684e9a"
WHEEL_HASH = "a82e7d533ea8e26851c8fbf9dfde6c14bd6e91a08add6c6cb81377ee92d27c00"
LIB_HASH = "b954e99bcfc821c9a49f1fab6bb0ca6a2987d212332baafd082c74223ebe4082"
TORCH_GIT = "3136e671b6655d0fc6b0ac390914ce030fdb473c"
UUID_3090 = "GPU-c809aa00-974a-a2ab-8c91-8c53decff0c3"
UUID_5060 = "GPU-d958ae5c-6055-5992-72cf-49a022f9615a"
MIB = 2**20
BUDGET = 128 * MIB
QUEUE_CYCLES = 100_000_000
NO_TRIM_CASES = tuple(f"no-trim-{storage}-{replay}-{reset}"
                      for reset in ("target", "neighbor")
                      for replay in ("replayed", "never")
                      for storage in ("preallocated", "captured"))
THREAD = "T-01a2bb25-1ba1-7081-b9b6-f41b492c4437"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mapped_cuda_libraries(torch_root):
    """Identify existing mappings without loading libraries or calling CUDA."""
    libraries = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        mapped = fields[5]
        path = Path(mapped.removesuffix(" (deleted)"))
        name = path.name
        if name.startswith("libcudart.so"):
            kind = "runtime"
        elif name.startswith("libcuda.so"):
            kind = "driver"
        elif name.startswith(("libtorch_cuda", "libc10_cuda")) and ".so" in name:
            kind = "torch"
        else:
            continue
        key = (mapped, fields[3], fields[4])
        if key in libraries:
            continue
        row = libraries[key] = {"kind": kind, "mapped_path": mapped,
                                "device": fields[3], "inode": int(fields[4])}
        try:
            assert not mapped.endswith(" (deleted)"), "mapped library was deleted"
            resolved = path.resolve(strict=True)
            row["path"] = str(resolved)
            if kind == "torch":
                assert resolved.is_relative_to(torch_root), "Torch CUDA library is outside the imported package"
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                major, minor = (int(value, 16) for value in fields[3].split(":"))
                assert (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino) == (major, minor, row["inode"]), "mapped library identity changed"
                row.update(size_bytes=stat.st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        except (OSError, AssertionError) as error:
            row["error"] = str(error)
    return sorted(libraries.values(), key=lambda row: (row["kind"], row["mapped_path"]))


def overlap(first, contender, neighbor):
    """Hold the actual first scope while checking the contender and neighbor."""
    entered, release = threading.Event(), threading.Event()
    errors = []

    def pause():
        entered.set()
        assert release.wait(10), "host barrier release timed out"

    def work():
        try:
            first(pause)
        except BaseException as error:
            errors.append(error)
            entered.set()

    worker = threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True)
    worker.start()
    try:
        assert entered.wait(10), "host barrier entry timed out"
        if errors:
            raise errors[0]
        contender()
        neighbor()
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive(), "diagnostic worker did not finish"
    if errors:
        raise errors[0]


def exclusions(reservations, target, neighbor, capture, replay, trim, progress):
    """Both host orderings of capture/replay against actual shared exclusion."""
    for name, scope, action in (("capture", reservations.cuda_graph_capture, capture),
                                ("replay", reservations.cuda_graph_replay, replay)):
        def submission_first(pause):
            with scope(target):
                action(pause)

        overlap(submission_first, lambda: trim(None, False), lambda: progress(neighbor))

        def rejected():
            try:
                with scope(target):
                    raise AssertionError(f"{name} entered a device being trimmed")
            except reservations.AdmissionRefused as error:
                assert error.reason == reservations.DEVICE_IN_USE and error.temporary

        overlap(lambda pause: trim(pause, True), rejected, lambda: progress(neighbor))


def cpu_preflight(output):
    import torch
    assert torch.cuda.device_count() == 0 and not torch.cuda.is_available()
    from dinkster_inference.cli_args import args
    args.cpu = True
    from dinkster_inference import memory_reservations as reservations
    from dinkster_inference import model_management
    assert not model_management._GRAPH_POOL_RECLAIM_ENABLED
    devices = [torch.device("cuda", index) for index in range(2)]
    counts = {"admitted": 0, "refused": 0, "neighbor": 0, "capture": 0, "replay": 0}

    def trim(pause, expected):
        with reservations.LOCK:
            scope = reservations.pool_trim(devices[0])
            admitted = scope.__enter__()
        try:
            assert admitted == expected
            counts["admitted" if admitted else "refused"] += 1
            if pause is not None:
                pause()
        finally:
            with reservations.LOCK:
                scope.__exit__(None, None, None)

    def capture(pause):
        counts["capture"] += 1
        pause()

    def replay(pause):
        counts["replay"] += 1
        pause()

    def progress(device):
        with reservations.cuda_graph_replay(device):
            counts["neighbor"] += 1

    with reservations.managed_cuda_context(devices):
        exclusions(reservations, *devices, capture, replay, trim, progress)
    assert counts == {"admitted": 2, "refused": 2, "neighbor": 4, "capture": 1, "replay": 1}
    assert not torch.cuda.is_initialized()
    output.write_text(json.dumps({"status": "CPU_PREFLIGHT_PASS", "counts": counts,
                                  "script_sha256": digest(__file__)}, indent=2) + "\n")


class Diagnostic:
    def __init__(self, case, output):
        self.case, self.output = case, output
        self.no_trim = case in NO_TRIM_CASES
        self.lock = threading.RLock()
        self.report = {"case": case, "pid": os.getpid(), "status": "STARTED", "events": [],
                       "product": PRODUCT, "native": NATIVE, "budget_bytes": BUDGET}
        self.graphs = []
        self.graph_calls = []
        self.default_calls = []
        self.trim_pause = None
        self.pending_fence = None
        self.save()

    def save(self):
        with self.lock:
            temporary = self.output.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.report, indent=2) + "\n")
            temporary.replace(self.output)

    def event(self, kind, **values):
        with self.lock:
            self.report["events"].append({"kind": kind, "time_ns": time.monotonic_ns(), **values})
            self.save()

    def no_competitors(self):
        rows = command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader")
        for row in rows.splitlines():
            uuid, pid, _ = row.split(",", 2)
            if uuid.strip() in self.uuids:
                assert int(pid) == os.getpid(), f"competing CUDA process: {row}"
        processes = command("ps", "-eo", "comm=")
        assert "nvidia-cuda-mps" not in processes, "MPS process present"
        assert not Path("/tmp/nvidia-mps").exists(), "MPS pipe directory present"

    def snapshot(self, label):
        rows = []
        self.event("snapshot_start", label=label)
        for device, uuid in zip(self.devices, self.uuids):
            with self.torch.cuda.device(device):
                self.torch.cuda.synchronize(device)
                pool = ctypes.c_void_p()
                self.checked(self.runtime.cudaDeviceGetDefaultMemPool(ctypes.byref(pool), device.index))
                row = {"uuid": uuid, "device": str(device)}
                for name, attr in (("default_used", 7), ("default_reserved", 5)):
                    value = ctypes.c_uint64()
                    self.checked(self.runtime.cudaMemPoolGetAttribute(pool, attr, ctypes.byref(value)))
                    row[name] = value.value
                for name, attr in (("graph_used", 0), ("graph_reserved", 2)):
                    value = ctypes.c_uint64()
                    self.checked(self.runtime.cudaDeviceGetGraphMemAttribute(device.index, attr, ctypes.byref(value)))
                    row[name] = value.value
                row["driver_free"] = self.torch.cuda.mem_get_info(device)[0]
                row["allocated"] = self.torch.cuda.memory_allocated(device)
                row["peak_allocated"] = self.torch.cuda.max_memory_allocated(device)
                rows.append(row)
        # Persist every raw device row before any verdict can fail.
        self.event("snapshot", label=label, rows=rows)
        assert sum(row["peak_allocated"] for row in rows) <= BUDGET, "test tensor budget exceeded"
        self.no_competitors()
        return rows

    @staticmethod
    def checked(code):
        assert code == 0, f"CUDA runtime call failed: {code}"

    def setup(self):
        assert socket.gethostname().lower() == "lesserripperpc"
        assert os.environ.get("GENERIC_GRAPH_CLEARANCE") == "successor-once-only"
        assert os.environ.get("PYTORCH_ALLOC_CONF") == "backend:cudaMallocAsync"
        assert not any(os.environ.get(key) for key in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY",
                                                      "CUDA_INJECTION64_PATH", "LD_PRELOAD"))
        assert "sitecustomize" not in sys.modules and "usercustomize" not in sys.modules
        self.uuids = [UUID_5060, UUID_3090] if self.case == "race" or self.no_trim else [UUID_3090]
        assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == self.uuids
        assert not command("git", "-C", str(ROOT), "status", "--porcelain")
        head = command("git", "-C", str(ROOT), "rev-parse", "HEAD")
        assert head == os.environ["GENERIC_GRAPH_HARNESS_PIN"]
        assert not command("git", "-C", str(ROOT), "diff", PRODUCT, "HEAD", "--", "dinkster_inference", "comfy", "pyproject.toml")
        self.report.update(harness_pin=head, script_sha256=digest(__file__), uuids=self.uuids)
        self.no_competitors()
        for uuid in self.uuids:
            driver, free = command("nvidia-smi", "--id=" + uuid, "--query-gpu=driver_version,memory.free",
                                   "--format=csv,noheader,nounits").split(",")
            assert driver.strip() == "595.112.07" and int(free.strip()) >= 4096
        import torch
        self.torch = torch
        assert torch.__version__ == "2.16.0+cu132" and torch.version.git_version == TORCH_GIT
        assert Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        self.report["torch"] = {"version": torch.__version__, "git": torch.version.git_version,
                                "path": torch.__file__, "cuda": torch.version.cuda}
        assert torch.cuda.device_count() == len(self.uuids)
        self.devices = [torch.device("cuda", index) for index in range(len(self.uuids))]
        for device, uuid in zip(self.devices, self.uuids):
            assert str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-") == uuid.removeprefix("GPU-")
        assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
        # Save the actual mapped-file identities before the no-trim return.
        # Hash through already existing mappings' paths, never a second CDLL.
        libraries = mapped_cuda_libraries(Path(torch.__file__).resolve().parent)
        self.report["mapped_cuda_libraries"] = libraries
        self.save()
        assert libraries and not any("error" in row for row in libraries), "CUDA library provenance is incomplete"
        runtimes = [Path(row["path"]) for row in libraries if row["kind"] == "runtime"]
        drivers = [row for row in libraries if row["kind"] == "driver"]
        assert len(runtimes) == len(drivers) == 1, "expected one mapped CUDA runtime and driver"
        assert runtimes[0].is_relative_to(Path(sys.prefix).resolve()), "CUDA runtime is outside the pinned environment"
        torch_names = {Path(row["path"]).name for row in libraries if row["kind"] == "torch"}
        assert {"libtorch_cuda.so", "libc10_cuda.so"} <= torch_names, "Torch CUDA library mappings are missing"
        if self.no_trim:
            assert not any(name.startswith(("dinkster_aimdo", "dinkster_inference", "comfy"))
                           for name in sys.modules), "no-trim control imported product/native modules"
            self.save()
            return
        from dinkster_aimdo import control
        wheel = Path(os.environ["GENERIC_GRAPH_NATIVE_WHEEL"])
        library = Path(control.__file__).with_name("aimdo.so").resolve()
        assert digest(wheel) == WHEEL_HASH and digest(library) == LIB_HASH
        with zipfile.ZipFile(wheel) as archive:
            assert Path(control.__file__).read_bytes() == archive.read("dinkster_aimdo/control.py")
        assert control.init("cuda") and control.init_devices(list(range(len(self.devices))))
        mappings = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
                    if "aimdo" in line and ".so" in line}
        assert mappings == {library} and digest(library) == LIB_HASH
        self.report["native_identity"] = {"path": str(library), "sha256": digest(library),
                                          "mapped": [str(path) for path in mappings], "wheel_sha256": digest(wheel)}
        self.runtime = ctypes.CDLL(str(runtimes[0]))
        self.runtime.cudaDeviceGetDefaultMemPool.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.runtime.cudaMemPoolGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self.runtime.cudaDeviceGetGraphMemAttribute.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        from dinkster_inference import model_management, memory_reservations, memory_management
        for name, module in list(sys.modules.items()):
            if name == "dinkster_inference" or name.startswith("dinkster_inference."):
                if getattr(module, "__file__", None):
                    assert Path(module.__file__).resolve().is_relative_to(ROOT / "dinkster_inference"), name
        self.mm, self.reservations = model_management, memory_reservations
        assert not model_management._GRAPH_POOL_RECLAIM_ENABLED
        assert not model_management.current_loaded_models
        memory_management.aimdo_enabled = True
        assert memory_management.dinkster_aimdo.control is control
        self.control = control
        self.real_graph_trim, self.real_default_trim = control.trim_graph_pool, control.trim_pool

        def default_trim(index, shortfall):
            result = self.real_default_trim(index, shortfall)
            self.default_calls.append((index, shortfall, result.released, result.status))
            self.event("native_default_trim", index=index, shortfall=shortfall,
                       released=result.released, cached=result.cached, status=result.status)
            assert result.status not in ("failed", "wrong_context", "capturing", "inside_allocation", "unsupported")
            return result

        control.trim_graph_pool, control.trim_pool = self.graph_trim, default_trim
        self.save()

    def graph_trim(self, index):
        if self.trim_pause is not None:
            self.trim_pause()
        if self.pending_fence is not None:
            self.event("native_fence_entry", index=index, pending_required=True)
            # Query last: logging must not consume the pending-work window.
            assert not self.pending_fence.query(), "queued work completed before native fence entry"
        start = time.monotonic_ns()
        status = self.real_graph_trim(index)
        if self.pending_fence is not None:
            assert self.pending_fence.query(), "native fence left queued work incomplete"
            self.event("native_fence_exit", index=index, complete=True)
        self.graph_calls.append((index, status))
        self.event("native_graph_trim", index=index, status=status, elapsed_ns=time.monotonic_ns() - start)
        assert status == "trimmed", f"native graph trim incomplete: {status}"
        return status

    def capture(self, device, pause=None):
        torch = self.torch
        preallocated = self.no_trim and "-preallocated-" in self.case
        with torch.cuda.device(device):
            x = torch.arange(2**20, dtype=torch.float32, device=device)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                eager = (x + 1) * 2
            stream.synchronize()
            expected = eager.cpu()
            del eager
            graph = torch.cuda.CUDAGraph()
            scope = contextlib.nullcontext() if self.no_trim else self.reservations.cuda_graph_capture(device)
            with scope, torch.cuda.graph(
                graph, stream=stream, capture_error_mode="thread_local"
            ):
                if preallocated:
                    # The arithmetic still allocates captured temporaries, but
                    # the only retained result is the pre-capture input buffer.
                    y = torch.add((x + 1) * 2, 0, out=x)
                else:
                    y = (x + 1) * 2
                if pause is not None:
                    pause()
            aliases = x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr()
            assert (y is x) == preallocated and aliases == preallocated
            owner = {"graph": graph, "x": x, "y": y, "expected": expected, "stream": stream,
                     "pointers": [x.data_ptr(), y.data_ptr()], "id": len(self.graphs),
                     "device": device, "replays": 0, "output_storage": "preallocated" if preallocated else "captured",
                     "output_is_input": y is x, "output_aliases_input": aliases}
            self.graphs.append(owner)
            self.event("owner_captured", owner=owner["id"], owning_device=str(device),
                       current_device=torch.cuda.current_device(), stream=stream.cuda_stream,
                       pointers=owner["pointers"], replays=0, output_storage=owner["output_storage"],
                       output_is_input=owner["output_is_input"], output_aliases_input=aliases)
            return owner

    def replay(self, owner, device, pause=None):
        with self.torch.cuda.device(device), self.torch.cuda.stream(owner["stream"]):
            scope = contextlib.nullcontext() if self.no_trim else self.reservations.cuda_graph_replay(device)
            with scope:
                owner["graph"].replay()
                owner["replays"] += 1
                if pause is not None:
                    pause()

    def check(self, owner, device, count=4):
        for _ in range(count):
            self.replay(owner, device)
            owner["stream"].synchronize()
            assert self.torch.equal(owner["y"].cpu(), owner["expected"])
            assert [owner["x"].data_ptr(), owner["y"].data_ptr()] == owner["pointers"]
        self.event("exact_replays", owner=owner["id"], device=str(device), count=count,
                   total_replays=owner["replays"], pointer_identity=True)

    def pressure(self, device, extra=MIB):
        with self.torch.cuda.device(device):
            required = self.torch.cuda.mem_get_info(device)[0] + extra
            assert self.mm.free_memory(required, device) == []

    def teardown(self):
        for owner in self.graphs:
            values = dict(owner=owner["id"], owning_device=str(owner["device"]),
                          pointers=owner["pointers"], replays=owner["replays"],
                          output_storage=owner["output_storage"], output_is_input=owner["output_is_input"],
                          output_aliases_input=owner["output_aliases_input"])
            self.event("owner_sync_before", current_device=self.torch.cuda.current_device(), **values)
            owner["stream"].synchronize()
            self.event("owner_reset_before", current_device=self.torch.cuda.current_device(), **values)
            owner["graph"].reset()
            self.event("owner_reset_after", current_device=self.torch.cuda.current_device(), **values)
            for name in ("x", "y"):
                tensor = dict(tensor=name, tensor_device=str(owner[name].device), pointer=owner[name].data_ptr())
                self.event("tensor_release_before", **tensor,
                           current_device=self.torch.cuda.current_device(), **values)
                del owner[name]
                self.event("tensor_release_after", **tensor,
                           current_device=self.torch.cuda.current_device(), **values)
            owner.clear()
        self.graphs.clear()
        gc.collect()

    def pending_work(self, owner, device):
        """Fence queued work under the real shared exclusion, without a prior default trim."""
        torch = self.torch
        completion = torch.cuda.Event()
        with torch.cuda.device(device), torch.cuda.stream(owner["stream"]):
            with self.reservations.cuda_graph_replay(device):
                # A single bounded delay, not an unbounded device spin or retry.
                torch.cuda._sleep(QUEUE_CYCLES)
                owner["graph"].replay()
                owner["replays"] += 1
                completion.record(owner["stream"])
            with self.reservations.LOCK:
                scope = self.reservations.pool_trim(device)
                admitted = scope.__enter__()
            try:
                assert admitted, "pending-work fence exclusion refused"
                self.event("queued_work", owner=owner["id"], cycles=QUEUE_CYCLES,
                           owning_device=str(device), stream=owner["stream"].cuda_stream)
                self.pending_fence = completion
                self.control.trim_graph_pool(device.index)
            finally:
                self.pending_fence = None
                with self.reservations.LOCK:
                    scope.__exit__(None, None, None)
        self.check(owner, device, 1)

    def no_trim_control(self):
        """Discard one capture without native initialization or any pool trim."""
        neighbor, target = self.devices
        errors = []

        def capture():
            try:
                self.capture(target)
            except BaseException as error:
                errors.append(error)

        worker = threading.Thread(target=capture, daemon=True)
        worker.start()
        worker.join(10)
        assert not worker.is_alive(), "no-trim capture worker timed out"
        if errors:
            raise errors[0]
        assert len(self.graphs) == 1
        owner = self.graphs[0]
        if "-replayed-" in self.case:
            self.check(owner, target, 1)
        assert owner["replays"] == int("-replayed-" in self.case)
        peak = sum(self.torch.cuda.max_memory_allocated(device) for device in self.devices)
        self.event("no_trim_disposal", replayed=bool(owner["replays"]), peak_allocated=peak,
                   reset_device=str(target if self.case.endswith("-target") else neighbor))
        assert peak <= BUDGET, "test tensor budget exceeded"
        with self.torch.cuda.device(target if self.case.endswith("-target") else neighbor):
            self.teardown()

    def generic(self):
        device = self.devices[0]
        before = len(self.graph_calls)
        with self.torch.cuda.device(device):
            assert self.mm.free_memory(MIB, device) == []
        assert len(self.graph_calls) == before
        owner = self.capture(device)
        self.check(owner, device, 1)
        self.snapshot("capture_replay")
        self.teardown()

    def live(self):
        device = self.devices[0]
        owner = self.capture(device)
        self.check(owner, device)
        cached = self.torch.empty(64 * MIB, dtype=self.torch.uint8, device=device)
        del cached
        before = self.snapshot("live_default_cache")[0]
        assert before["default_reserved"] - before["default_used"] >= 64 * MIB
        calls = len(self.graph_calls)
        self.pressure(device, 32 * MIB)
        assert len(self.graph_calls) == calls, "default-sufficient path trimmed graphs"
        self.snapshot("after_default_pressure")
        # Remove unused ordinary cache through the real bounded native operation.
        with self.torch.cuda.device(device):
            result = self.control.trim_pool(device.index, BUDGET)
            assert result.status in ("trimmed", "nothing_cached")
        self.snapshot("before_graph_only_pressure")
        calls = len(self.graph_calls)
        self.pressure(device)
        assert len(self.graph_calls) == calls + 1
        self.check(owner, device)
        self.snapshot("after_live_graph_pressure")
        self.teardown()

    def race(self):
        neighbor, target = self.devices
        owner = self.capture(target)
        self.check(owner, target, 1)

        def capture(pause):
            captured = self.capture(target, pause)
            # This arm tests ordinary reusable owners, not cancelled capture.
            self.check(captured, target, 1)

        def replay(pause):
            self.replay(owner, target)
            pause()

        def trim(pause, expected):
            before = len(self.graph_calls)
            self.trim_pause = pause
            try:
                self.pressure(target)
            finally:
                self.trim_pause = None
            assert len(self.graph_calls) == before + int(expected)

        def progress(device):
            with self.torch.cuda.device(device):
                x = self.torch.arange(1024, device=device)
                assert int(x.sum().item()) == 1023 * 1024 // 2
            self.event("neighbor_progress", device=str(device))

        self.snapshot("before_races")
        exclusions(self.reservations, target, neighbor, capture, replay, trim, progress)
        self.pressure(target)
        # Ordinary pressure may fence in default-pool trim first. Qualify the
        # graph fence separately so it must itself observe unfinished work.
        self.pending_work(owner, target)
        with self.reservations.job():
            finish = self.reservations.hand_over(target, object())
            try:
                trim(None, False)
                progress(neighbor)
            finally:
                finish()
        foreign, stack = contextvars.copy_context(), contextlib.ExitStack()
        foreign.run(stack.enter_context, self.reservations.job())
        try:
            foreign.run(self.reservations.use_devices, [target])
            trim(None, False)
            progress(neighbor)
        finally:
            foreign.run(stack.close)
        for captured in self.graphs:
            self.check(captured, target)
        self.snapshot("after_races")
        self.teardown()

    def run(self):
        self.setup()
        if self.no_trim:
            self.no_trim_control()
            assert not any(name.startswith(("dinkster_aimdo", "dinkster_inference", "comfy"))
                           for name in sys.modules), "no-trim control imported product/native modules"
            assert not self.graph_calls and not self.default_calls
            self.report.update(status="PASS", explicit_trim_calls=0, native_initialized=False)
            self.save()
            return
        self.baseline = self.snapshot("baseline")
        self.mm._GRAPH_POOL_RECLAIM_ENABLED = True
        try:
            with self.reservations.managed_cuda_context(self.devices):
                getattr(self, self.case)()
                before = self.snapshot("pre_cleanup")
                self.report["unassisted_residue"] = [
                    {"uuid": row["uuid"], "graph_reserved_delta": row["graph_reserved"] - base["graph_reserved"],
                     "graph_used_delta": row["graph_used"] - base["graph_used"],
                     "verdict": "PASS" if row["graph_reserved"] <= base["graph_reserved"] else "RESIDUE"}
                    for row, base in zip(before, self.baseline)
                ]
                self.save()
                assert self.mm.unload_all_models() is None
                after = self.snapshot("post_shared_unload")
                for row, base in zip(after, self.baseline):
                    assert row["graph_reserved"] <= base["graph_reserved"]
                    assert row["graph_used"] <= base["graph_used"]
                    assert row["allocated"] <= base["allocated"]
            if self.case == "race":
                calls = len(self.graph_calls)
                self.pressure(self.devices[1])
                self.mm.unload_all_models()
                assert len(self.graph_calls) == calls, "unknown context triggered graph trim"
                assert any("unsupported" in event.get("message", "") for event in self.report["events"])
        finally:
            self.mm._GRAPH_POOL_RECLAIM_ENABLED = False
            self.control.trim_graph_pool, self.control.trim_pool = self.real_graph_trim, self.real_default_trim
        assert not self.mm._GRAPH_POOL_RECLAIM_ENABLED
        assert not any(event.get("level", 0) >= logging.ERROR for event in self.report["events"])
        self.report["status"] = "PASS"
        self.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("generic", "live", "race", *NO_TRIM_CASES))
    parser.add_argument("--cpu-preflight", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cpu_preflight:
        assert not args.case
        cpu_preflight(args.output)
        return
    assert args.case
    diagnostic = Diagnostic(args.case, args.output)

    class Warnings(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                diagnostic.event("warning", message=record.getMessage(), level=record.levelno)

    handler = Warnings()
    logging.getLogger().addHandler(handler)
    try:
        diagnostic.run()
    except BaseException as error:
        diagnostic.report.update(status="FAIL", error=repr(error))
        diagnostic.save()
        raise
    finally:
        logging.getLogger().removeHandler(handler)
        print(json.dumps({"status": diagnostic.report["status"], "output": str(args.output)}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
