"""What one load_models_gpu() call under memory pressure takes from a device: the memory
PyTorch's pool keeps for reuse, or the weights of a model that is on the device.

Run alone on a CUDA device nothing else is using, with the native Aimdo build and the
library tree to measure both on PYTHONPATH, one trial a process:

    python tests-unit/load_cache_first_cuda.py <resident> <case>

tests-unit/load_cache_first_cuda.sh runs every trial against two trees.

A trial loads a resident model of sixteen 32 MiB layers and runs it once, holding the
output on the device. It allocates and frees one tensor, so that the pool keeps that
memory for reuse. It then loads a second model of two layers with a `memory_required`
that leaves the load a chosen number of bytes short of the driver's free memory, read
just before. The number is only planned with: nothing of that size is allocated, and the
device stays mostly empty. The second model is run where the load left it, the resident
is loaded and run again, and last the second model is loaded with room to spare and run
again.

<resident> is where the resident's weights are and what the second model is:

    pool      the resident is a ModelPatcher: its weights are PyTorch tensors
    pooldyn   as pool, and the second model is a ModelPatcherDynamic, whose weights
              come to the device when it runs and not when it is loaded
    vbar      the resident is a ModelPatcherDynamic: Aimdo places its weights
    ondemand  as vbar, and the second model is dynamic too, so the load counts the
              resident's weights as memory an allocation takes when it needs it

<case> is the tensor freed and how short the load is:

    fit       512 MiB freed, 256 MiB short: the kept memory alone covers it
    partial   256 MiB freed, 384 MiB short: the kept memory covers a part

Every trim_pool() call is counted where the library is called, with the pool, the
driver's free memory and the resident's weights read around it, so that calls before and
after an unload can be told apart; the call itself is the library's. The device is
read once more as the load begins to bring the second model's weights. The pool's bytes
are the driver's own attributes and mem_get_info, none of them through the library.

Prints one line, CACHE_FIRST_TRIAL and a JSON object. The exit code is 0 where the trial
measured the load, whatever the load did; 3 where the host, the build or the device is
not what the trial needs, before the measured load; 4 where an output lost its values
or a model computes something else than it did, the cleanup left something behind, or a
call failed.

    python tests-unit/load_cache_first_cuda.py --self-check

checks the arithmetic of the request and a small model on the CPU, with no device.

    python tests-unit/load_cache_first_cuda.py --table <trials.jsonl>

prints the trials of a run side by side, in MiB.
"""
import ctypes
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")

M = 1024 ** 2
WIDTH = 4096
LAYER = WIDTH * WIDTH * 2  # One float16 weight: 32 MiB.
RESIDENT_LAYERS, INCOMING_LAYERS = 16, 2
RESIDENTS = ("pool", "pooldyn", "vbar", "ondemand")
CASES = {"fit": (512 * M, 256 * M), "partial": (256 * M, 384 * M)}
# CUmemPool_attribute
RESERVED_CURRENT, USED_CURRENT = 5, 7

record = {}


def say(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def finish(code, reason=None):
    record["exit"] = code
    if reason:
        record["stopped"] = reason
    say("CACHE_FIRST_TRIAL " + json.dumps(record, sort_keys=True))
    sys.exit(code)


def planned(demand, memory_required, extra_reserved, inference_minimum):
    """The bytes load_models_gpu() wants free on a device before it loads `demand` bytes
    of weights there, with no other job's reservation: its own sum, in its own order."""
    extra = max(inference_minimum, memory_required + extra_reserved)
    return max(demand * 1.1 + extra, extra)


def request_for(short, free, demand, credit, extra_reserved, inference_minimum):
    """The `memory_required` with which a load of `demand` bytes is `short` bytes short of
    `free`, once `credit` bytes of weights that give way are counted as room."""
    near = int(free + short + credit - demand * 1.1 - extra_reserved)
    for memory_required in range(near - 4, near + 5):
        if math.ceil(planned(demand, memory_required, extra_reserved, inference_minimum) - credit - free) == short:
            return memory_required
    raise ArithmeticError("no request leaves the load that short")


def self_check():
    extra, minimum = 400 * M, int(0.8 * 1024 * M) + 400 * M
    for free in (15 * 1024 * M + 12345, 16198205440, 7 * 1024 * M - 1, 3 * 1024 * M + 7):
        for demand in (INCOMING_LAYERS * LAYER, 67108864 + 1234, 1):
            for credit in (0, RESIDENT_LAYERS * LAYER, 536870912 + 4096):
                for short in (1, 32 * M, 256 * M, 384 * M, 384 * M + 5):
                    request = request_for(short, free, demand, credit, extra, minimum)
                    assert math.ceil(planned(demand, request, extra, minimum) - credit - free) == short
                    assert request + extra > minimum
    import torch

    from dinkster_inference.cli_args import args

    args.cpu = True
    from dinkster_inference import memory_management, model_patcher, ops

    cpu = torch.device("cpu")
    outputs = []
    for _ in range(2):
        patcher = patcher_of(2, False, 7, 64, cpu, torch, memory_management, model_patcher, ops)
        assert patcher.model_size() == 2 * 64 * 64 * 2
        memory_management.aimdo_enabled = False
        with torch.inference_mode():
            outputs.append(patcher.model(input_of(64, torch).to(torch.float16)))
    assert torch.equal(outputs[0], outputs[1]) and outputs[0].abs().sum() > 0 and torch.isfinite(outputs[0]).all()
    say("self-check passed")


def input_of(width, torch):
    return torch.randn(1, width, generator=torch.Generator().manual_seed(11))


def patcher_of(layers, dynamic, seed, width, load_device, torch, memory_management, model_patcher, ops):
    """A stack of linear layers with weights of its own, as the library's patcher has it."""
    cpu = torch.device("cpu")
    values = torch.Generator().manual_seed(seed)
    enabled = memory_management.aimdo_enabled
    memory_management.aimdo_enabled = False
    modules = [ops.manual_cast.Linear(width, width, bias=False, dtype=torch.float16, device=cpu) for _ in range(layers)]
    memory_management.aimdo_enabled = enabled
    with torch.no_grad():
        for module in modules:
            # A layer keeps the size of what it is given, so sixteen of them do too.
            module.weight.copy_(torch.randn(width, width, generator=values) / width ** 0.5)
    kind = model_patcher.ModelPatcherDynamic if dynamic else model_patcher.ModelPatcher
    return kind(torch.nn.Sequential(*modules), load_device, cpu)


def table(path):
    say("resident case    tree         ordering     trims asked>released(resident then)  unloaded still-short second:loaded/run reloaded outputs cleanup")
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["exit"] not in (0, 4) or "after_load" not in row:
            say(f"{row['resident']:8} {row['case']:7} {str(row.get('tree_commit'))[:12]:12} stopped: {row.get('stopped')}")
            continue
        asked = " ".join(f"{trim['asked'] / M:.1f}>{trim['pool_gave_back'] / M:.1f}({trim['resident_on_device'] / M:.0f})"
                         for trim in row["trims_in_load"]) or "-"
        outputs = "equal" if all(row.get(name, True) for name in ("held_output_intact", "reloaded_output_equal", "incoming_output_equal")) else "DIFFER"
        second = f"{row['incoming_loaded'] / M:.0f}/{row['incoming_on_device_once_run'] / M:.0f}" if "incoming_on_device_once_run" in row else f"{row['incoming_loaded'] / M:.0f}/-"
        clean = "clean" if row.get("left_loaded") == 0 and row.get("left_jobs") == 0 else "LEFT"
        say(f"{row['resident']:8} {row['case']:7} {str(row.get('tree_commit'))[:12]:12} {row['ordering']:11} "
            f"{len(row['trims_in_load']):5} {asked:30} {row['resident_unloaded'] / M:9.1f} {row['still_short'] / M:11.1f} "
            f"{second:17} {row.get('resident_reloaded', 0) / M:8.1f} {outputs:7} {clean}")


if sys.argv[1:] == ["--self-check"]:
    self_check()
    sys.exit(0)
if len(sys.argv) == 3 and sys.argv[1] == "--table":
    table(sys.argv[2])
    sys.exit(0)
if len(sys.argv) != 3 or sys.argv[1] not in RESIDENTS or sys.argv[2] not in CASES:
    sys.exit(f"usage: {sys.argv[0]} {'|'.join(RESIDENTS)} {'|'.join(CASES)}")
resident_kind, case = sys.argv[1:]
freed_bytes, short = CASES[case]
record.update(resident=resident_kind, case=case, freed=freed_bytes, short=short, tree_commit=os.environ.get("CACHE_FIRST_COMMIT"))

import torch
import dinkster_aimdo.control as aimdo

record["torch"] = torch.__version__
# The build under test, and no other: the module's file, the one library it loaded, its bytes.
library = Path(aimdo.__file__).resolve().parent / "aimdo.so"
record.update(aimdo_module=str(Path(aimdo.__file__).resolve()), library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
expected_library = "86da530346f1cb9c934556911b957c1ce43cca05500cf3d5f31552f2a1fc45cd"
if record["library_sha256"] != expected_library or not callable(getattr(aimdo, "trim_pool", None)):
    finish(3, "the exact candidate binary or trim_pool API is missing")
if os.environ.get("CACHE_FIRST_LIB_SHA256", record["library_sha256"]) != record["library_sha256"]:
    finish(3, "the library beside the module is not the build that was to be tested")
if not torch.cuda.is_available():
    finish(3, "no CUDA device")
if not (aimdo.init("cuda") and aimdo.init_device(0)):
    finish(3, "the library did not start on device 0")
loaded = sorted({line.split()[-1] for line in open("/proc/self/maps") if line.rstrip().endswith("aimdo.so")})
record["library_loaded"] = loaded
if loaded != [str(library)]:
    finish(3, "the library loaded is not the one beside the module")
record["loaded_library_sha256"] = hashlib.sha256(Path(loaded[0]).read_bytes()).hexdigest()
record["trim_pool_callable"] = callable(aimdo.trim_pool)
if record["loaded_library_sha256"] != expected_library:
    finish(3, "the mapped binary is not the exact candidate")

from dinkster_inference import memory_management, memory_reservations, model_patcher, ops
from dinkster_inference import model_management as mm

memory_management.aimdo_enabled = True
record["tree"] = str(Path(mm.__file__).resolve().parents[1])


def strays():
    """Modules of the library or of Aimdo that were not imported from the tree or the build.
    The library is a namespace package: an installed copy is searched after the tree."""
    roots = {"dinkster_inference": Path(record["tree"]), "dinkster_aimdo": library.parents[1]}
    return sorted(name for name, module in list(sys.modules.items())
                  if name.split(".")[0] in roots and getattr(module, "__file__", None)
                  and roots[name.split(".")[0]] not in Path(module.__file__).resolve().parents)


if os.environ.get("CACHE_FIRST_TREE", record["tree"]) != record["tree"] or strays():
    record["strays"] = strays()
    finish(3, "dinkster_inference is not imported from the tree that was to be measured")
if getattr(getattr(memory_management, "dinkster_aimdo", None), "control", None) is not aimdo:
    finish(3, "the library's allocator is not the build that was imported")
# What the tree itself does first, read from its code and not from its name.
record["ordering"] = "cache-first" if hasattr(mm, "_reclaim_cached_memory") else "evict-first"

device, cpu = torch.device("cuda", 0), torch.device("cpu")
anchor = torch.empty(1, device=device)  # The device's CUDA context is current on this thread from here.
record.update(backend=torch.cuda.get_allocator_backend(), device=torch.cuda.get_device_name(device))
if record["backend"] != "cudaMallocAsync":
    finish(3, "PyTorch does not allocate from a memory pool")

cuda = ctypes.CDLL("libcuda.so.1")
cuda.cuDeviceGetDefaultMemPool.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
cuda.cuMemPoolGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
resident = incoming = None


def pool(attribute):
    handle, value, ordinal = ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_int()
    for result in (cuda.cuDeviceGet(ctypes.byref(ordinal), 0), cuda.cuDeviceGetDefaultMemPool(ctypes.byref(handle), ordinal),
                   cuda.cuMemPoolGetAttribute(handle, attribute, ctypes.byref(value))):
        if result:
            raise RuntimeError(f"the driver refused a pool query: CUDA error {result}")
    return value.value


def measure():
    """The pool and the device as the driver has them, and what the library sizes a load from."""
    total, cached = mm.get_free_memory(device, torch_free_too=True)
    return {
        "pool_reserved": pool(RESERVED_CURRENT),
        "pool_used": pool(USED_CURRENT),
        "driver_free": torch.cuda.mem_get_info(device)[0],
        "library_free_for_load": mm.get_free_memory_for_load(device),
        "library_cached": cached,
        "resident_on_device": resident.loaded_size() if resident is not None else 0,
        "incoming_on_device": incoming.loaded_size() if incoming is not None else 0,
    }


phase, trims = "setup", []
library_trim = aimdo.trim_pool


def counted_trim(index, shortfall):
    before = measure()
    result = library_trim(index, shortfall)
    after = measure()
    trims.append({"phase": phase, "device": index, "asked": int(shortfall), "status": result.status, "released": result.released,
                  "pool_gave_back": before["pool_reserved"] - after["pool_reserved"],
                  "driver_free_rose": after["driver_free"] - before["driver_free"],
                  "resident_on_device": before["resident_on_device"],
                  "cached_before": before["library_cached"], "free_for_load_before": before["library_free_for_load"]})
    return result


aimdo.trim_pool = counted_trim
library_model_load = mm.LoadedModel.model_load


def probed_model_load(loaded, *arguments, **named):
    # The device as the measured load left it for the second model's weights.
    if phase == "load" and "before_weights" not in record:
        record["before_weights"] = measure()
    return library_model_load(loaded, *arguments, **named)


mm.LoadedModel.model_load = probed_model_load


def forward(patcher):
    """Runs the model once, which also brings a dynamic model's weights to the device."""
    with torch.inference_mode():
        output = patcher.model(given)
    torch.cuda.synchronize(device)
    return output


def trial():
    global resident, incoming, phase, given
    record["start"] = measure()
    if record["start"]["driver_free"] < 4 * 1024 * M:
        finish(3, "less than 4 GiB of the device is free")

    dynamic = resident_kind in ("vbar", "ondemand")
    resident = patcher_of(RESIDENT_LAYERS, dynamic, 1, WIDTH, device, torch, memory_management, model_patcher, ops)
    incoming = patcher_of(INCOMING_LAYERS, resident_kind in ("ondemand", "pooldyn"), 2, WIDTH, device, torch, memory_management, model_patcher, ops)
    given = input_of(WIDTH, torch).to(device, torch.float16)
    record.update(resident_size=resident.model_size(), incoming_size=incoming.model_size(),
                  resident_patcher=type(resident).__name__, incoming_patcher=type(incoming).__name__)

    with memory_reservations.job():
        mm.load_models_gpu([resident])
        held = forward(resident)
        reference = held.cpu().clone()
    record["resident_loaded"] = measure()
    if not torch.isfinite(reference).all() or reference.abs().sum() == 0:
        finish(3, "the resident's output says nothing about its weights")
    if resident.loaded_size() < resident.model_size():
        finish(3, "the resident is not whole on the device")
    if dynamic:
        record["resident_gives_way_to_allocations"] = bool(memory_reservations.evicted_on_demand(resident))

    scratch = torch.empty(freed_bytes, dtype=torch.uint8, device=device).fill_(1)
    torch.cuda.synchronize(device)
    del scratch
    torch.cuda.synchronize(device)

    phase = "load"
    with memory_reservations.job():
        before = measure()
        if before["library_cached"] < freed_bytes:
            finish(3, "the pool did not keep the freed tensor's memory")
        credit = resident.loaded_size() if resident_kind == "ondemand" else 0
        demand = incoming.model_size()
        memory_required = request_for(short, before["library_free_for_load"], demand, credit,
                                      mm.extra_reserved_memory(), mm.minimum_inference_memory())
        record.update(before_load=before, memory_required=memory_required, credit=credit,
                      trim_expected_to_be_asked=min(before["library_cached"], short))
        mm.load_models_gpu([incoming], memory_required=memory_required)
        torch.cuda.synchronize(device)
        after = record["after_load"] = measure()
        # The model that was asked for, run where the load left it.
        requested = forward(incoming).cpu().clone()
        record["after_incoming_ran"] = measure()
    made = record.get("before_weights", after)
    record.update(
        trims_in_load=[trim for trim in trims if trim["phase"] == "load"],
        resident_unloaded=before["resident_on_device"] - after["resident_on_device"],
        resident_still_listed=any(loaded.model is resident for loaded in mm.current_loaded_models),
        incoming_loaded=after["incoming_on_device"],
        incoming_on_device_once_run=record["after_incoming_ran"]["incoming_on_device"],
        # Before the second model's weights came: what the load made of the device.
        driver_free_rose=made["driver_free"] - before["driver_free"],
        pool_reserved_fell=before["pool_reserved"] - made["pool_reserved"],
        still_short=max(0, short - (made["library_free_for_load"] - before["library_free_for_load"])),
    )
    record["held_output_intact"] = bool(torch.equal(held.cpu(), reference))

    phase = "reload"
    with memory_reservations.job():
        mm.load_models_gpu([resident])
        again = forward(resident)
        record["reloaded_output_equal"] = bool(torch.equal(again.cpu(), reference))
    reloaded = record["after_reload"] = measure()
    record.update(resident_reloaded=reloaded["resident_on_device"] - after["resident_on_device"],
                  trims_in_reload=[trim for trim in trims if trim["phase"] == "reload"])

    phase = "whole"
    with memory_reservations.job():
        mm.load_models_gpu([incoming])
        whole = forward(incoming)
        record["incoming_output_equal"] = bool(torch.equal(whole.cpu(), requested))
    record["after_incoming_whole"] = measure()
    record["incoming_output_says_something"] = bool(torch.isfinite(requested).all() and requested.abs().sum() > 0)

    phase = "cleanup"
    del held, again, whole
    given = None
    mm.free_memory(1e30, device)
    mm.soft_empty_cache()
    record["end"] = measure()
    record["left_loaded"] = len(mm.current_loaded_models)
    record["left_jobs"] = len(memory_reservations._JOBS)
    record["trims_in_cleanup"] = len([trim for trim in trims if trim["phase"] == "cleanup"])
    record["strays"] = strays()
    record["library_modules"] = len([name for name in sys.modules if name.split(".")[0] == "dinkster_inference"])

    if record["strays"]:
        finish(4, "a module was imported from outside the tree or the build")
    if not record["held_output_intact"]:
        finish(4, "the output held across the load lost its values")
    if not record["reloaded_output_equal"]:
        finish(4, "the resident computes something else after the load")
    if not record["incoming_output_equal"] or not record["incoming_output_says_something"]:
        finish(4, "the second model computes something else where the load left it than whole on the device")
    if record["left_loaded"] or record["left_jobs"] or record["end"]["resident_on_device"] or record["end"]["incoming_on_device"]:
        finish(4, "the cleanup left a model or a job behind")
    finish(0)


given = None
try:
    trial()
except SystemExit:
    raise
except BaseException as error:
    record["error"] = f"{type(error).__name__}: {error}"
    record["error_at"] = [f"{entry.name}:{entry.lineno}" for entry in traceback.extract_tb(error.__traceback__)][-6:]
    record["phase"] = phase
    finish(4, "a call failed")
