"""Bounded split qualification through shared explicit unload; needs clearance."""

import ast
import contextlib
import ctypes
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import weakref
import zipfile
from unittest.mock import patch

ROOT = Path.cwd()
LANES = ROOT.parents[1]
PIN = os.environ["DINKSTER_RECLAIM_INFERENCE_PIN"]
NATIVE = ROOT.parent
NATIVE_PIN = "e76c0caccf6280e546e728225ef60eaab9684e9a"
NATIVE_SHA256 = "b954e99bcfc821c9a49f1fab6bb0ca6a2987d212332baafd082c74223ebe4082"
NATIVE_WHEEL = ROOT / ".amp/in/dinkster_aimdo-0.6.2.post2-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
NATIVE_WHEEL_SHA256 = "a82e7d533ea8e26851c8fbf9dfde6c14bd6e91a08add6c6cb81377ee92d27c00"
NATIVE_SITE = ROOT / ".amp/in/native-wheel-site"
CUDA = LANES / "work-2374-split-replay-20261228/env/lib/python3.12/site-packages/nvidia/cu13"
CHECKPOINT = LANES / "work-2374-split-replay-20261228/Qwen3-0.6B"
UUIDS = ["GPU-d958ae5c-6055-5992-72cf-49a022f9615a", "GPU-c809aa00-974a-a2ab-8c91-8c53decff0c3"]
MODE = sys.argv[1]
assert MODE == "split", "this harness covers only the existing split fixture"
assert os.environ.get("DINKSTER_RECLAIM_CLEARANCE") == "approved-split-only", "no GPU clearance"
COUNTS = [9, 19]
EXPECTED = UUIDS
OUT = ROOT / ".amp/in/artifacts" / (MODE + ".json")
report = {"mode": MODE, "pid": os.getpid(), "counts": COUNTS, "snapshots": [],
          "resets": [], "shared_unload_calls": [], "admission_scopes": [], "requests": [],
          "scope": "shared unload qualification; strict pre-cleanup remains independent"}
refs = []


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def save():
    OUT.write_text(json.dumps(report, indent=2) + "\n")


def checked(code):
    assert code == 0, f"CUDA runtime API failed: {code}"


def native_identity(control):
    wheel_digest = hashlib.sha256(NATIVE_WHEEL.read_bytes()).hexdigest()
    assert wheel_digest == NATIVE_WHEEL_SHA256, "native wheel identity differs"
    with zipfile.ZipFile(NATIVE_WHEEL) as archive:
        packaged = archive.read("dinkster_aimdo/aimdo.so")
        assert hashlib.sha256(packaged).hexdigest() == NATIVE_SHA256
        assert Path(control.__file__).read_bytes() == archive.read("dinkster_aimdo/control.py")
    native_path = Path(control.__file__).with_name("aimdo.so").resolve()
    assert native_path.is_relative_to(NATIVE_SITE.resolve()), "native import escaped isolated wheel install"
    digest = hashlib.sha256(native_path.read_bytes()).hexdigest()
    assert digest == NATIVE_SHA256, "installed native library identity differs"
    report["native"] = {"control": control.__file__, "binary": str(native_path),
                        "sha256": digest, "wheel": str(NATIVE_WHEEL), "wheel_sha256": wheel_digest,
                        "run": 52368290360, "artifact": 18081086354, "source": NATIVE_PIN}
    save()
    return native_path


def drain():
    for device in devices:
        torch.cuda.synchronize(device)
    gc.collect()
    for device in devices:
        torch.cuda.synchronize(device)


def validate_rows(rows):
    for row in rows:
        assert row["allocated"] == row["default_used"] + row["graph_used"]
        assert row["reserved"] == row["default_reserved"] + row["graph_reserved"]
        assert row["graph_reserved"] <= 256 * 2**20, "graph reserved exceeds diagnostic ceiling"


def check_growth(previous, current):
    if previous is not None:
        for before, after in zip(previous, current):
            assert before["uuid"] == after["uuid"]
            for field in ("graph_used", "graph_reserved"):
                assert after[field] <= before[field], f"post-first replay growth: {after['uuid']} {field}"


def snapshot(label, validate=True):
    rows = []
    receipt = {"label": label, "devices": rows}
    report["snapshots"].append(receipt)
    for device, uuid in zip(devices, EXPECTED):
        row = {"device": str(device), "uuid": uuid}
        rows.append(row)
        save()
        with torch.cuda.device(device):
            assert not torch.cuda.is_current_stream_capturing()
            torch.cuda.synchronize(device)
            pool = ctypes.c_void_p()
            checked(runtime.cudaDeviceGetDefaultMemPool(ctypes.byref(pool), device.index))
            for name, attr in (("default_used", 7), ("default_reserved", 5)):
                value = ctypes.c_uint64()
                checked(runtime.cudaMemPoolGetAttribute(pool, attr, ctypes.byref(value)))
                row[name] = value.value
            for name, attr in (("graph_used", 0), ("graph_reserved", 2)):
                value = ctypes.c_uint64()
                checked(runtime.cudaDeviceGetGraphMemAttribute(device.index, attr, ctypes.byref(value)))
                row[name] = value.value
            row.update(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device),
                       driver_free=torch.cuda.mem_get_info(device)[0],
                       peak_allocated=torch.cuda.max_memory_allocated(device),
                       peak_reserved=torch.cuda.max_memory_reserved(device))
        save()
    if validate:
        validate_rows(rows)
    return rows


def no_competitors(allow_self=False):
    apps = command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader")
    for line in apps.splitlines():
        uuid, pid = [s.strip() for s in line.split(",")]
        if uuid in EXPECTED:
            assert allow_self and int(pid) == os.getpid(), f"competing job: {line}"


def bounded_probe():
    # Restrict modes and observe comparisons; leave product code and capture intact.
    source = (ROOT / "tools/qwen_replay_probe.py").read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    assert digest == "aaf6f0ec0a4e985970cebc86d4dd6c047188d0ccb93d58edd1a24078afe6ca69"
    tree = ast.parse(source)
    changes = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "mode":
            assert ast.literal_eval(node.iter) == ("eager", "replay", "transition", "capture_failure", "replay_failure", "callback_failure")
            node.iter = ast.Tuple(elts=[ast.Constant("eager"), ast.Constant("replay")], ctx=ast.Load())
            changes += 1
    assert changes == 1
    hooks = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "request":
            for index, statement in enumerate(node.body):
                if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                        and isinstance(statement.value.func, ast.Attribute)
                        and isinstance(statement.value.func.value, ast.Name)
                        and statement.value.func.value.id == "runs" and statement.value.func.attr == "append"):
                    node.body.insert(index + 1, ast.parse("receipt_hook(mode, request, runs[-1], expected_tokens)").body[0])
                    hooks += 1
                    break
    assert hooks == 1
    report["probe"] = {"source_sha256": digest, "harness_changes": ["mode tuple restricted to eager,replay", "persist and validate request receipt after comparison, before assertions"]}
    namespace = {"__name__": "bounded_qualification_probe", "receipt_hook": request_receipt}
    exec(compile(ast.fix_missing_locations(tree), "bounded-qualification-probe", "exec"), namespace)
    return namespace["check_replay"]


def request_receipt(mode, request, evidence, expected_tokens):
    row = report["admission_scopes"][-1]
    observed = row["requests"][-1]
    observed.update(mode=mode, request=request, evidence=evidence, expected_tokens=expected_tokens,
                    exact_tokens=evidence["tokens"] == expected_tokens,
                    exact_diagnostics=not evidence["diagnostic_differences"])
    if mode == "replay":
        observed["graph_pool_phase"] = "first_capture_footprint" if request == 0 else "post_first_capture"
    save()
    assert observed["exact_tokens"] and observed["exact_diagnostics"], "request parity failure"
    assert observed["stats"]["live_graphs"] == 0, "request retained live graphs"
    validate_rows(observed["memory"])
    if mode == "replay" and request:
        check_growth(row["requests"][-2]["memory"], observed["memory"])
    no_competitors(allow_self=True)
    for memory in observed["memory"]:
        assert memory["driver_free"] > 512 * 2**20, "lost device fit margin"


def verify_aliases(model, placement):
    core = model.model
    assert placement.embed_tokens is core.embed_tokens
    assert placement.groups[placement.devices.index(placement.head_device)].norm is core.norm
    assert not core.config.lm_head
    assert placement.head_device == placement.embedding_device
    for span, view in placement.ranges:
        assert len(view.layers) == span.last - span.first
        assert all(layer is core.layers[span.first + i] for i, layer in enumerate(view.layers))
    return {"shared_layers": sum(len(view.layers) for _, view in placement.ranges),
            "embedding_module_shared": True, "norm_module_shared": True,
            "tied_projection_owner": str(placement.head_device)}


def shared_explicit_unload(model_management):
    assert list(model_management.get_all_torch_devices()) == devices
    assert not model_management.current_loaded_models, "model owners remain before cleanup"
    row = {"devices": [str(d) for d in devices], "warnings": [], "warning_kinds": []}
    report["shared_unload_calls"].append(row)
    save()

    class Warnings(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            row["warnings"].append(message)
            row["warning_kinds"].append("unsupported" if "unsupported" in message.lower()
                                        else "incomplete" if "incomplete" in message.lower()
                                        else "other")
            save()

    handler = Warnings(level=logging.WARNING)
    logger = logging.getLogger()
    logger.addHandler(handler)
    started = time.perf_counter()
    try:
        row["return"] = model_management.unload_all_models()
        row["outcome"] = "reported_non_success" if row["warnings"] else "returned_without_warning"
    except BaseException as error:
        row["error"] = repr(error)
        row["outcome"] = "raised; remaining devices not inferred"
        raise
    finally:
        row["seconds"] = time.perf_counter() - started
        logger.removeHandler(handler)
        save()


def run():
    from dinkster_inference import memory_management, memory_reservations as mr
    from dinkster_inference import model_management, qwen_placement as qp
    from dinkster_inference.text_encoders import llama
    from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint

    report["imports"] = {m.__name__: str(Path(m.__file__).resolve()) for m in (memory_management, mr, model_management, qp, llama)}
    assert all(Path(path).is_relative_to(ROOT) for path in report["imports"].values())
    assert memory_management.dinkster_aimdo.control is control
    assert not memory_management.aimdo_enabled and mr.current() is None
    assert not any(m == "comfy_aimdo" or m.startswith("comfy_aimdo.") for m in sys.modules)
    assert not any(mr.reserved(d) for d in devices)
    check_replay = bounded_probe()
    inventory = checkpoint_inventory(CHECKPOINT, 20)
    assert inventory["weight_bytes"] < 2 * 2**30
    with torch.inference_mode():
        started = time.perf_counter()
        model = load_checkpoint(inventory)
        report["cpu_checkpoint_load_seconds"] = time.perf_counter() - started
        keys = tuple(model.state_dict())
        refs.append(weakref.ref(model))
        memory_management.aimdo_enabled = True
        plan = qp.QwenRanges(model, devices, 20, fixed_kv=True, replay=True, counts=COUNTS)
        report["preload_plan"] = plan.describe()
        for row, baseline in zip(report["preload_plan"]["memory"], report["baseline"]):
            assert row["weight_bytes"] + row["working_bytes"] + 512 * 2**20 < baseline["driver_free"]
        del plan
        original_place = qp.place_qwen_ranges
        original_reset = torch.cuda.CUDAGraph.reset
        original_close = qp._RangeReplay.close
        original_cache = qp.QwenRanges.init_kv_cache
        graph_owners = {}

        def observed_reset(graph):
            original_reset(graph)
            report["resets"].append({"graph_id": id(graph), "device": graph_owners[id(graph)]})

        def observed_close(replay):
            if replay.graph is not None:
                graph_owners[id(replay.graph)] = replay.device.index
            for value in (replay.graph, replay.input, replay.output):
                if value is not None:
                    refs.append(weakref.ref(value))
            return original_close(replay)

        def observed_cache(placement, *args, **kwargs):
            caches = original_cache(placement, *args, **kwargs)
            for cache in caches:
                assert type(cache) is llama.FixedKV
                refs.extend(weakref.ref(t) for t in (cache.key, cache.value, cache.position, cache.seqlen))
            return caches

        @contextlib.contextmanager
        def observed_place(*args, **kwargs):
            with original_place(*args, **kwargs) as pair:
                placed, placement = pair
                job = mr.current()
                row = {"replay": placement.replay_enabled, "aliases": verify_aliases(model, placement),
                       "admitted": placement.describe()["memory"], "requests": []}
                report["admission_scopes"].append(row)
                save()
                for device, amount in zip(devices, placement.working_bytes):
                    assert job.working[device] == amount
                row["job_working"] = {str(k): v for k, v in job.working.items()}
                row["job_weight_shares"] = {str(k): sum(v.values()) for k, v in job.weights.items()}
                row["after_load"] = snapshot("replay_after_load" if placement.replay_enabled else "eager_after_load")
                original_generate = placed.generate

                def observed_generate(*a, **kw):
                    no_competitors(allow_self=True)
                    value = original_generate(*a, **kw)
                    drain()
                    stats = placement.describe()["replay"]
                    current = snapshot(f"{'replay' if placement.replay_enabled else 'eager'}_request_{len(row['requests'])}_done", validate=False)
                    row["requests"].append({"memory": current, "stats": stats})
                    save()
                    return value

                placed.generate = observed_generate
                yield pair
                assert verify_aliases(model, placement) == row["aliases"]
            drain()
            assert not job.active() and mr.current() is None
            assert not any(mr.reserved(d) for d in devices)
            assert all(p.device.type == "cpu" for p in model.parameters())
            assert tuple(model.state_dict()) == keys
            row["after_detach"] = snapshot("placement_detached")
            # The tracked probe still owns its final request embeddings here.
            # The strict zero-default-use check follows complete probe teardown.
            row["reservations_after_detach"] = [mr.reserved(d) for d in devices]
            save()

        with (patch.object(qp, "place_qwen_ranges", observed_place),
              patch.object(torch.cuda.CUDAGraph, "reset", observed_reset),
              patch.object(qp._RangeReplay, "close", observed_close),
              patch.object(qp.QwenRanges, "init_kv_cache", observed_cache)):
            report["comparison"] = check_replay(model, [3, 11, 5, 23], devices,
                                                outputs=16, repeats=4, diagnostics=True, counts=COUNTS)
        assert [r["mode"] for r in report["comparison"]["runs"]] == ["eager", "replay"]
        assert len(report["resets"]) == 4 * len(devices)
        for index in range(len(devices)):
            assert sum(r["device"] == index for r in report["resets"]) == 4
        assert report["comparison"]["token_agreement"]
        del model
    drain()
    assert all(ref() is None for ref in refs), "outstanding model, graph or request tensor"
    assert mr.current() is None and not any(mr.reserved(d) for d in devices)
    with mr.LOCK:
        assert not mr._JOBS and not mr._CAPTURING and not mr._REPLAYING and not mr._TRIMMING
    report["outstanding_observed_refs"] = 0
    report["final_jobs_captures_replay_scopes_trims"] = [0, 0, 0, 0]
    report["final_reservations"] = [mr.reserved(d) for d in devices]
    report["pre_cleanup"] = snapshot("strict_pre_cleanup_teardown")
    report["strict_pre_cleanup"] = []
    for row, baseline in zip(report["pre_cleanup"], report["baseline"]):
        report["strict_pre_cleanup"].append({"uuid": row["uuid"], "expected": baseline["allocated"],
                                         "actual": row["allocated"],
                                         "verdict": "PASS" if row["allocated"] == baseline["allocated"] else "FAIL"})
    report["unassisted_verdict"] = "PASS" if all(r["verdict"] == "PASS" for r in report["strict_pre_cleanup"]) else "FAIL"
    save()
    for row in report["pre_cleanup"]:
        assert row["default_used"] == 0, "unexpected default-pool residue"
        assert row["graph_used"] == row["allocated"]
    check_growth(report["admission_scopes"][-1]["requests"][-1]["memory"], report["pre_cleanup"])
    no_competitors(allow_self=True)
    try:
        shared_explicit_unload(model_management)
    finally:
        drain()
        report["post_cleanup"] = snapshot("after_shared_explicit_unload")
    assert not report["shared_unload_calls"][-1]["warnings"], "explicit cleanup reported incomplete"
    for before, after, baseline in zip(report["pre_cleanup"], report["post_cleanup"], report["baseline"]):
        after["driver_free_delta"] = after["driver_free"] - before["driver_free"]
        after["graph_reserved_recovered"] = before["graph_reserved"] - after["graph_reserved"]
        after["default_reserved_recovered"] = before["default_reserved"] - after["default_reserved"]
        save()
        assert after["allocated"] == baseline["allocated"] == 0
        assert after["graph_used"] == after["graph_reserved"] == 0
        assert after["default_used"] == after["default_reserved"] == 0
    report["shared_cleanup_verdict"] = "PASS"


try:
    report["pin"] = command("git", "rev-parse", "HEAD")
    assert report["pin"] == PIN and not command("git", "status", "--porcelain")
    assert os.environ["CUDA_VISIBLE_DEVICES"].split(",") == EXPECTED
    no_competitors()
    report["driver_before"] = command("nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.used", "--format=csv")
    report["topology"] = command("nvidia-smi", "topo", "-m")
    for uuid in EXPECTED:
        assert int(command("nvidia-smi", "--id=" + uuid, "--query-gpu=memory.free", "--format=csv,noheader,nounits")) > 3072
    assert command("git", "-C", str(NATIVE / "dinkster-aimdo"), "rev-parse", "HEAD") == NATIVE_PIN
    assert not command("git", "-C", str(NATIVE / "dinkster-aimdo"), "diff", "HEAD", "--name-only")
    report["checkpoint_sha256"] = hashlib.sha256((CHECKPOINT / "model.safetensors").read_bytes()).hexdigest()
    assert report["checkpoint_sha256"] == "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
    from dinkster_aimdo import control
    assert callable(control.trim_graph_pool), "selected native graph reclaim API is missing"
    native_path = native_identity(control)
    assert control.init("cuda") and Path(control.lib._name).resolve() == native_path
    import torch
    assert torch.__version__ == "2.16.0+cu132" and torch.version.git_version == "3136e671b6655d0fc6b0ac390914ce030fdb473c"
    devices = [torch.device("cuda", i) for i in range(len(COUNTS))]
    assert torch.cuda.device_count() == len(devices)
    report["torch_uuids"] = [str(torch.cuda.get_device_properties(d).uuid) for d in devices]
    assert [u.removeprefix("GPU-") for u in report["torch_uuids"]] == [u.removeprefix("GPU-") for u in EXPECTED]
    assert control.init_devices(list(range(len(devices)))) and all(control.get_devctx(i) for i in range(len(devices)))
    report["native"]["maps"] = [line for line in Path("/proc/self/maps").read_text().splitlines() if "aimdo.so" in line]
    assert report["native"]["maps"] and all(str(native_path) in line for line in report["native"]["maps"])
    report["allocator"] = torch.cuda.get_allocator_backend()
    assert report["allocator"] == "cudaMallocAsync"
    report["graph_context_source"] = str(Path(torch.cuda.graph.__module__.replace(".", "/")))
    report["peer_access"] = [[a == b or torch.cuda.can_device_access_peer(a, b) for b in devices] for a in devices]
    runtime = ctypes.CDLL(str(CUDA / "lib/libcudart.so.13"))
    runtime.cudaDeviceGetDefaultMemPool.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    runtime.cudaMemPoolGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    runtime.cudaDeviceGetGraphMemAttribute.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    from dinkster_inference import memory_reservations, model_management
    assert not model_management._GRAPH_POOL_RECLAIM_ENABLED, "shipped qualification gate changed"
    report["qualification"] = {"shipped_gate": False, "process_local_override": True,
                               "managed_devices": [str(d) for d in devices]}
    with (patch.object(model_management, "_GRAPH_POOL_RECLAIM_ENABLED", True),
          memory_reservations.managed_cuda_context(devices)):
        drain()
        report["baseline"] = snapshot("startup")
        assert all(r[k] == 0 for r in report["baseline"] for k in ("allocated", "reserved", "graph_used", "graph_reserved"))
        run()
    assert not model_management._GRAPH_POOL_RECLAIM_ENABLED
    report["status"] = "PASS_SHARED_UNLOAD"
    save()
except BaseException as error:
    report["status"] = "FAIL"
    report["error"] = repr(error)
    if hasattr(error, "evidence"):
        report["failure_evidence"] = error.evidence
    save()
    raise
finally:
    print(json.dumps({"status": report.get("status"), "output": str(OUT), "error": report.get("error")}), flush=True)
