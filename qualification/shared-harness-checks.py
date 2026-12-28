"""CPU-only asymmetric controls for the scratch qualification observer."""
import ast
import contextlib
import copy
import ctypes
import hashlib
import json
import logging
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch

assert torch.cuda.device_count() == 0 and not torch.cuda.is_available()
print("CPU preflight: CUDA devices=0 available=False", flush=True)
source = Path(".amp/in/qualify-shared-unload.py").read_text()
tree = ast.parse(source)
names = {"snapshot", "validate_rows", "check_growth", "request_receipt", "bounded_probe", "checked", "shared_explicit_unload", "native_identity"}
ns = dict(ast=ast, ctypes=ctypes, hashlib=hashlib, logging=logging, time=time, zipfile=zipfile, Path=Path, ROOT=Path.cwd(),
          no_competitors=lambda **kw: None)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[]), "observer-controls", "exec"), ns)
saved = []
ns["save"] = lambda: saved.append(copy.deepcopy(ns["report"]))
MiB = 2**20


def row(uuid, used, reserved):
    return dict(uuid=uuid, graph_used=used*MiB, graph_reserved=reserved*MiB,
                default_used=0, default_reserved=0, allocated=used*MiB,
                reserved=reserved*MiB, driver_free=2**30)


def must_fail(call, text):
    try:
        call()
    except AssertionError as error:
        assert text in str(error), repr(error)
    else:
        raise AssertionError("negative control incorrectly passed")


rows = [row("5060", 64, 96), row("3090", 32, 64)]
ns["validate_rows"](rows)
ns["check_growth"](None, rows)
ns["check_growth"](rows, rows)
ns["check_growth"](rows, [row("5060", 32, 64), rows[1]])
for field in ("graph_used", "graph_reserved"):
    larger = copy.deepcopy(rows)
    larger[1][field] += MiB
    must_fail(lambda: ns["check_growth"](rows, larger), field)
print("Growth controls: asymmetric first footprint accepted; later used/reserved increases rejected")

requests = []
ns["report"] = {"admission_scopes": [{"requests": requests}]}
evidence = dict(tokens=[11, 4], diagnostic_differences=[], diagnostics={"positions": [4, 5]})
requests.append(dict(memory=rows, stats={"live_graphs": 0}))
ns["request_receipt"]("replay", 0, evidence, [11, 4])
assert saved[-1]["admission_scopes"][0]["requests"][0]["exact_tokens"]
larger = [rows[0], row("3090", 33, 64)]
requests.append(dict(memory=larger, stats={"live_graphs": 0}))
must_fail(lambda: ns["request_receipt"]("replay", 1, evidence, [11, 4]), "post-first")
assert saved[-1]["admission_scopes"][0]["requests"][-1]["evidence"] == evidence
must_fail(lambda: ns["request_receipt"]("replay", 1, evidence, [11, 9]), "parity")
assert not saved[-1]["admission_scopes"][0]["requests"][-1]["exact_tokens"]
print("Receipt controls: equality and mismatch evidence saved before growth/parity assertions")

active = [0]
snapshot_rows = [row("5060", 64, 257), row("3090", 32, 64)]


@contextlib.contextmanager
def device_context(device):
    active[0] = device.index
    yield


def pool_attr(pool, attr, ptr):
    ptr._obj.value = 0
    return 0


def graph_attr(index, attr, ptr):
    ptr._obj.value = snapshot_rows[index]["graph_used" if attr == 0 else "graph_reserved"]
    return 0


ns["devices"] = [SimpleNamespace(index=0), SimpleNamespace(index=1)]
ns["EXPECTED"] = ["5060", "3090"]
ns["runtime"] = SimpleNamespace(cudaDeviceGetDefaultMemPool=lambda *a: 0,
                                cudaMemPoolGetAttribute=pool_attr,
                                cudaDeviceGetGraphMemAttribute=graph_attr)
ns["torch"] = SimpleNamespace(cuda=SimpleNamespace(
    device=device_context, is_current_stream_capturing=lambda: False,
    synchronize=lambda d: None,
    memory_allocated=lambda d: snapshot_rows[d.index]["allocated"],
    memory_reserved=lambda d: snapshot_rows[d.index]["reserved"],
    mem_get_info=lambda d: (2**30, 8*2**30),
    max_memory_allocated=lambda d: 0, max_memory_reserved=lambda d: 0))
ns["report"] = {"snapshots": []}
must_fail(lambda: ns["snapshot"]("ceiling"), "ceiling")
assert len(saved[-1]["snapshots"][-1]["devices"]) == 2
assert saved[-1]["snapshots"][-1]["devices"][1]["graph_reserved"] == 64*MiB
print("Snapshot control: both UUID rows persisted before first-device ceiling rejection")

ns["report"] = {}
probe = ns["bounded_probe"]()
assert callable(probe)
print("Probe transformation: exact pinned source accepted, one comparison hook inserted")

run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
start = next(i for i, n in enumerate(run.body) if isinstance(n, ast.Assign)
             and ast.unparse(n.targets[0]) == "report['strict_pre_cleanup']")
end = next(i for i in range(start, len(run.body)) if isinstance(run.body[i], ast.Expr)
           and ast.unparse(run.body[i]) == "save()")
ns["report"] = {"pre_cleanup": rows, "baseline": [row("5060", 0, 0), row("3090", 0, 0)]}
exec(compile(ast.Module(body=run.body[start:end+1], type_ignores=[]), "strict-controls", "exec"), ns)
assert ns["report"]["unassisted_verdict"] == "FAIL"
assert [r["verdict"] for r in ns["report"]["strict_pre_cleanup"]] == ["FAIL", "FAIL"]
print("Strict control: flat bounded residue still fails startup-baseline teardown")

calls = []
manager = SimpleNamespace(get_all_torch_devices=lambda: ns["devices"],
                          current_loaded_models=[], unload_all_models=lambda: calls.append(1))
ns["report"]["shared_unload_calls"] = []
ns["shared_explicit_unload"](manager)
assert calls == [1]
assert ns["report"]["unassisted_verdict"] == "FAIL"
assert ns["report"]["shared_unload_calls"][0]["return"] is None
assert not ns["report"]["shared_unload_calls"][0]["warnings"]
manager.unload_all_models = lambda: logging.warning("explicit cleanup incomplete: busy")
ns["shared_explicit_unload"](manager)
assert ns["report"]["shared_unload_calls"][-1]["warnings"] == ["explicit cleanup incomplete: busy"]
assert ns["report"]["shared_unload_calls"][-1]["warning_kinds"] == ["incomplete"]
manager.unload_all_models = lambda: logging.warning("Graph pool cleanup unsupported: no managed context")
ns["shared_explicit_unload"](manager)
assert ns["report"]["shared_unload_calls"][-1]["warning_kinds"] == ["unsupported"]
assert ns["report"]["shared_unload_calls"][-1]["outcome"] == "reported_non_success"

def cancelled():
    raise KeyboardInterrupt("cancelled shared unload")

manager.unload_all_models = cancelled
try:
    ns["shared_explicit_unload"](manager)
except KeyboardInterrupt:
    pass
else:
    raise AssertionError("cancellation was swallowed")
assert "cancelled shared unload" in saved[-1]["shared_unload_calls"][-1]["error"]
assert saved[-1]["unassisted_verdict"] == "FAIL"
print("Shared unload controls: one call, warnings retained, cancellation propagated, strict failure unchanged")
assert not any(isinstance(n, ast.Attribute) and n.attr in ("cudaDeviceGraphMemTrim", "trim_pool") for n in ast.walk(tree))
constants = {"NATIVE_PIN", "NATIVE_SHA256", "NATIVE_WHEEL", "NATIVE_WHEEL_SHA256", "NATIVE_SITE"}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.Assign)
     and isinstance(n.targets[0], ast.Name) and n.targets[0].id in constants], type_ignores=[]), "native-constants", "exec"), ns)
from dinkster_aimdo import control
assert callable(control.trim_graph_pool)
assert control.lib is None, "CPU archive check must not initialize a native device backend"
path = ns["native_identity"](control)
assert path.is_relative_to(ns["NATIVE_SITE"])
ns["NATIVE_WHEEL_SHA256"] = "0" * 64
must_fail(lambda: ns["native_identity"](control), "wheel identity")
assert control.lib is None
print("Native identity controls: exact verified wheel/install matched; changed expected hash rejected; no native initialization")
print("PASS CPU-only shared harness controls")
