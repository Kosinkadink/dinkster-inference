"""Bounded ordinary H3/Flux sampling diagnostics; default to CPU preflight.

Run with the retained X570 interpreter and rolling post2 overlay. --run belongs
only to the exclusively claimed machine worker after coordinator clearance.
Only --prepare-flux-conditioning runs a CPU encoder. No decoder, node host,
placement or sequence adapter is imported.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import ctypes
import fcntl
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
STOCK = "798b234e81e0ef4de497c88937c9bacc536d6986"
BUDGET = 10 << 30
EVIDENCE = 1 << 30
FILE_LIMIT = 256 << 20
JSON_LIMIT = 8 << 20
# One child writes at most one trace, one log, four fixed-shape latent files
# (under 32 MiB combined), and one receipt. Reserve the parent summary too.
WRITE_MARGIN = 2 * FILE_LIMIT + (32 << 20) + 2 * JSON_LIMIT
CHECKPOINT_SHA = "7ad4c73e6e378b822ffd1629f27f632d3787d95f5e468e3af958f98c58df96a5"
WORKFLOW_SHA = "c5611d3f5862f5a2cbf5d05dc0eacaf91ae0c1684390a683b66380faa6ec4641"
CONDITIONING_SHA = "6f9a4c909a0d55d3128ffec492c5eb9b74fd916e7a4c214bc30e0c1cea1e7513"
CONTROL_SHA = "f7e597e5e6938161fd59ea7d4a7612e4c836587b721542f313c5c3ec08863deb"
SHAPES = ((1, 24, 17, 48, 84), (1, 32, 2, 93))
FLUX_SHAPE = (1, 16, 128, 128)
FLUX_CHECKPOINT_SHA = "bafdecaeba7b787284142247841a97f26b08185c392065666d6e48c0be9762ce"
FLUX_PROMPT = "A red fox sitting on a mossy log in a misty pine forest at dawn, soft light through the trees, detailed fur, shallow depth of field."
FLUX_ENCODERS = {
    "clip_l.safetensors": "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd",
    "t5xxl_fp16.safetensors": "6e480b09fae049a72d2a8c5fbccb8d3e92febeb233bbe9dfe7256958a9167635",
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    encoded = json.dumps(value, indent=2) + "\n"
    if len(encoded.encode()) > JSON_LIMIT:
        raise RuntimeError("Diagnostic JSON exceeds the bounded writer allowance")
    path.write_text(encoded)


def source_identity(approved_head):
    head, tree = subprocess.check_output(["git", "-C", str(ROOT), "show", "-s", "--format=%H %T", "HEAD"], text=True).strip().split()
    if head != approved_head:
        raise RuntimeError("Checkout is not the exact approved harness HEAD")
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True).strip():
        raise RuntimeError("Approved harness checkout must be clean")
    return {"head": head, "tree": tree, "harness_sha256": digest(__file__),
            "attribution_sha256": digest(ROOT / "tools/compare_block_streaming.py")}


def require_preflight(options, source):
    aggregate = options.output_dir / "preflight.json"
    if not options.approved_preflight_sha256 or digest(aggregate) != options.approved_preflight_sha256:
        raise RuntimeError("Exact approved CPU preflight digest is required")
    approved = json.loads((options.output_dir / (options.child + "-preflight.json")).read_text())
    if json.loads(aggregate.read_text())[options.child] != approved:
        raise RuntimeError("Child preflight differs from the approved aggregate")
    if approved.get("harness") != source:
        raise RuntimeError("Retained preflight harness HEAD/tree/digest changed")
    if (approved.get("product") != (STOCK if options.child == "stock" else options.product)
            or approved.get("stock") != STOCK):
        raise RuntimeError("Retained preflight product or stock revision changed")
    if approved.get("measurement", "legacy") != options.measurement:
        raise RuntimeError("Retained preflight measurement mode changed")
    for path, expected in approved["identity"]["files"].items():
        if digest(path) != expected:
            raise RuntimeError("Retained preflight binary identity changed")
    return approved


def protect_parent(expected_pid):
    """Arm Linux parent-death kill before any device startup, then close its race."""
    if expected_pid is None or expected_pid <= 1:
        raise RuntimeError("A live diagnostic parent PID is required")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "Cannot arm diagnostic parent-death protection")
    if os.getppid() != expected_pid:
        raise RuntimeError("Diagnostic parent exited before the death guard was armed")
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP})


@contextmanager
def stop_signals():
    state = {"number": None, "cleanup": False}

    def stop(number, frame):
        # Keep the first stop, including one delivered while cleanup is reaping.
        if state["number"] is None:
            state["number"] = number
        if not state["cleanup"]:
            raise SystemExit(128 + state["number"])

    previous = {event: signal.signal(event, stop) for event in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        yield state
    finally:
        for event, handler in previous.items():
            signal.signal(event, handler)


@contextmanager
def output_lock(path):
    """Exclude concurrent adapter parents from the entire output lifetime."""
    descriptor = os.open(path / ".adapter.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another adapter owns this output directory") from None
        yield lock.fileno()


def headroom(total):
    if total < BUDGET:
        raise ValueError("Physical memory is smaller than the frozen 10 GiB budget")
    return total - BUDGET


def binary_identity(side):
    package = "comfy_aimdo" if side == "stock" else "dinkster_aimdo"
    control = importlib.import_module(package + ".control")
    kitchen = importlib.import_module("comfy_kitchen")
    import torch

    files = [Path(control.__file__), Path(control.__file__).with_name("aimdo.so"),
             Path(kitchen.__file__).parent / "backends/cuda/_C.abi3.so", Path(torch._C.__file__)]
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "aimdo": importlib.metadata.version(package.replace("_", "-")),
            "kitchen": importlib.metadata.version("comfy-kitchen"),
            "files": {str(path.resolve()): digest(path) for path in files}}


def mapped_native_identity(identity):
    """Attest current mapped files by kernel device/inode and pinned file hash."""
    expected = {path: sha for path, sha in identity["files"].items()
                if path.endswith("/aimdo.so") or path.endswith("/comfy_kitchen/backends/cuda/_C.abi3.so")}
    if len(expected) != 2:
        raise RuntimeError("Expected one pinned AIMDO and one pinned Kitchen native file")
    observed = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        name = fields[5]
        if "/aimdo.so" not in name and "/comfy_kitchen/backends/cuda/_C.abi3.so" not in name:
            continue
        if name not in expected:
            raise RuntimeError("Unexpected or deleted AIMDO/Kitchen native mapping")
        major, minor = (int(value, 16) for value in fields[3].split(":"))
        key = (major, minor, int(fields[4]))
        if name in observed and observed[name] != key:
            raise RuntimeError("Native mapping spans disagree on file identity")
        observed[name] = key
    if observed.keys() != expected.keys():
        raise RuntimeError("Pinned AIMDO/Kitchen native files are not both mapped")
    result = {}
    for name, key in observed.items():
        # Hash the opened inode, not a pathname that can change during hashing.
        with open(name, "rb") as native:
            before = os.fstat(native.fileno())
            if (os.major(before.st_dev), os.minor(before.st_dev), before.st_ino) != key:
                raise RuntimeError("Mapped native inode differs from the pinned path")
            sha = digest(f"/proc/self/fd/{native.fileno()}")
            after = os.fstat(native.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise RuntimeError("Mapped native file changed during attestation")
            if sha != expected[name]:
                raise RuntimeError("Mapped native file hash differs from the approved pin")
            result[name] = {"sha256": sha, "device": list(key[:2]), "inode": key[2], "bytes": before.st_size}
    return result


def load_modules(stock, cpu):
    if stock:
        # A site-installed regular alias would otherwise beat stock's namespace.
        sys.path.insert(0, str(stock))
        spec = importlib.machinery.PathFinder.find_spec("comfy", [str(stock)])
        sys.modules["comfy"] = importlib.util.module_from_spec(spec)
        package = "comfy"
    else:
        sys.path.insert(0, str(ROOT))
        package = "dinkster_inference"
    cli = importlib.import_module(package + ".cli_args")
    args = cli.args
    args.cpu = cpu
    # CK correctly refuses a GPU-less process. CPU checks certify inputs and
    # imports only; the claimed child must pass the real CK availability gate.
    args.use_ck_attention = not cpu
    args.use_pytorch_cross_attention = cpu
    args.disable_xformers = True
    args.disable_comfy_compiler = True
    args.disable_cuda_graphs = True
    args.fast.discard(cli.PerformanceFeature.DiffusionGraphs)
    args.async_offload = 2
    args.deterministic = True
    args.force_non_blocking = True
    # Reserve before model_management caches EXTRA_RESERVED_VRAM at import.
    import torch
    total = 24 << 30 if cpu else torch.cuda.get_device_properties(0).total_memory
    args.reserve_vram = headroom(total) / (1 << 30)
    names = ("model_base", "model_sampling", "supported_models", "sample", "samplers",
             "nested_tensor", "model_management", "model_patcher", "memory_management", "sd")
    modules = {name: importlib.import_module(package + "." + name) for name in names}
    for module in modules.values():
        if not Path(module.__file__).resolve().is_relative_to(stock or ROOT):
            raise RuntimeError(f"Wrong source imported: {module.__file__}")
    if stock and any(name.startswith("dinkster_inference") for name in sys.modules):
        raise RuntimeError("Stock process imported the inference alias")
    return modules


def inputs(modules, assets, family="h3"):
    import torch

    if family == "flux":
        saved = json.loads((assets / "flux-conditioning.json").read_text())
        conditioning = assets / "flux-conditioning.pt"
        if (saved["prompt"] != FLUX_PROMPT or saved["encoders"] != FLUX_ENCODERS
                or saved["guidance"] != 3.5 or digest(conditioning) != saved["sha256"]):
            raise RuntimeError("Flux prompt, encoder or saved conditioning identity changed")
        conds = torch.load(conditioning, map_location="cpu", weights_only=True)
        if len(conds) != 1:
            raise RuntimeError("Expected one Flux conditioning entry")
        tensor, meta = conds[0]
        if (tuple(tensor.shape) != (1, 256, 4096) or tensor.dtype != torch.float32
                or not torch.isfinite(tensor).all() or not torch.count_nonzero(tensor)
                or set(meta) != {"pooled_output", "guidance"} or meta["guidance"] != 3.5
                or tuple(meta["pooled_output"].shape) != (1, 768)
                or meta["pooled_output"].dtype != torch.float32
                or not torch.isfinite(meta["pooled_output"]).all() or not torch.count_nonzero(meta["pooled_output"])):
            raise RuntimeError("Unexpected or nonfinite Flux conditioning")
        latent = torch.zeros(FLUX_SHAPE)
        noise = modules["sample"].prepare_noise(latent, 1064)
        config = modules["supported_models"].Flux({})
        sampling = modules["model_base"].model_sampling(config, modules["model_base"].ModelType.FLUX)
        sigmas = modules["samplers"].calculate_sigmas(sampling, "simple", 20).cpu()
        manifest = {"prompt": FLUX_PROMPT, "conditioning_sha256": saved["sha256"],
                    "encoders": FLUX_ENCODERS, "guidance": 3.5,
                    "noise": [{"shape": list(noise.shape), "dtype": str(noise.dtype),
                               "sha256": hashlib.sha256(noise.numpy().tobytes()).hexdigest()}],
                    "sigmas": sigmas.tolist(), "sampling_settings": config.sampling_settings,
                    "sampling_shift": sampling.shift}
        return conds, latent, noise, sigmas, manifest
    workflow = assets / "inputs/workflow.json"
    conditioning = assets / "text/71ebb3cceec81f5d.pt"
    if digest(workflow) != WORKFLOW_SHA or digest(conditioning) != CONDITIONING_SHA:
        raise RuntimeError("Workflow or conditioning identity changed")
    rows = json.loads(workflow.read_text())
    if (rows["noise"]["inputs"]["noise_seed"] != 1064
            or rows["sigmas"]["inputs"] != {"model": ["unet", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}
            or rows["sampler_select"]["inputs"]["sampler_name"] != "res_multistep"):
        raise RuntimeError("Saved workflow no longer matches the frozen sampler")
    conds = torch.load(conditioning, map_location="cpu", weights_only=True)
    if len(conds) != 1 or tuple(conds[0][0].shape) != (1, 256, 5120):
        raise RuntimeError("Unexpected conditioning geometry")
    tensor, meta = conds[0]
    if (not torch.isfinite(tensor).all() or set(meta) != {"pooled_output", "minimax_token_tags"}
            or meta["pooled_output"] is not None or tuple(meta["minimax_token_tags"].shape) != (256,)
            or not bool((meta["minimax_token_tags"] == 1).all())):
        raise RuntimeError("Conditioning is not the finite saved text-only prompt")
    latent = modules["nested_tensor"].NestedTensor([torch.zeros(shape) for shape in SHAPES])
    noise = modules["sample"].prepare_noise(latent, 1064)
    config = modules["supported_models"].MiniMaxH3({})
    sampling = modules["model_base"].model_sampling(config, modules["model_base"].ModelType.FLOW_AV)
    sigmas = modules["samplers"].calculate_sigmas(sampling, "simple", 20).cpu()
    manifest = {"workflow_sha256": WORKFLOW_SHA, "conditioning_sha256": CONDITIONING_SHA,
                "noise": [{"shape": list(t.shape), "dtype": str(t.dtype),
                           "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest()} for t in noise.unbind()],
                "sigmas": sigmas.tolist(), "sampling_settings": config.sampling_settings}
    return conds, latent, noise, sigmas, manifest


def prepare_flux_conditioning(modules, assets, encoders):
    import torch

    if any((assets / name).exists() for name in ("flux-conditioning.pt", "flux-conditioning.json")):
        raise RuntimeError("Refusing to replace existing Flux conditioning")
    paths = [encoders / name for name in FLUX_ENCODERS]
    if any(digest(path) != FLUX_ENCODERS[path.name] for path in paths):
        raise RuntimeError("Flux encoder files differ from the retained sampling workflow")
    sd = modules["sd"]
    with torch.inference_mode():
        clip = sd.load_clip([str(path) for path in paths], clip_type=sd.CLIPType.FLUX,
                            model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"),
                                           "initial_device": torch.device("cpu"), "dtype": torch.float32},
                            disable_dynamic=True)
        encoded = clip.encode_from_tokens(clip.tokenize(FLUX_PROMPT), return_dict=True)
        conds = [[encoded.pop("cond").cpu(), {"pooled_output": encoded["pooled_output"].cpu(), "guidance": 3.5}]]
    assets.mkdir(parents=True, exist_ok=True)
    with (assets / "flux-conditioning.pt").open("xb") as output:
        torch.save(conds, output)
    write_json(assets / "flux-conditioning.json",
               {"prompt": FLUX_PROMPT, "encoders": FLUX_ENCODERS, "guidance": 3.5,
                "encoding": "CPU float32, local tokenizers, no encoder in sampler rows",
                "sha256": digest(assets / "flux-conditioning.pt")})
    return inputs(modules, assets, "flux")[-1]


@contextmanager
def warm_attribution(modules, model, state):
    """Annotate one forward's call boundaries, without inspecting tensor sources.

    Native ranges name the ctypes entry and retain profiler caller stacks, not
    sampled call chains inside AIMDO. CUDA runtime events retain correlation IDs.
    """
    import torch

    package = modules["model_management"].__package__
    prefetch = importlib.import_module(package + ".model_prefetch")
    ops = importlib.import_module(package + ".ops")
    mm = modules["model_management"]
    units = list(model.blocks) if state["family"] == "h3" else list(model.double_blocks) + list(model.single_blocks)
    indices = {id(unit): index for index, unit in enumerate(units)}
    state["attribution_calls"] = Counter()
    with ExitStack() as stack:
        def annotate(owner, name, label):
            original = getattr(owner, name, None)
            if original is None:
                return

            def call(*args, **kwargs):
                state["attribution_calls"][label] += 1
                if sum(state["attribution_calls"].values()) > 50000:
                    raise RuntimeError("Warm attribution exceeded its call bound")
                if label == "streaming.boundary.prefetch_queue_pop" and hasattr(mm, "graph_state"):
                    owner = mm.graph_state()
                    state["owners"][id(owner)] = owner
                with torch.profiler.record_function(label):
                    return original(*args, **kwargs)

            stack.enter_context(patch.object(owner, name, call))

        for owner, names, category in (
            (prefetch, ("prefetch_queue_pop",), "boundary"),
            (prefetch, ("_staging_key", "_graph_weights"), "key"),
            (prefetch, ("pin_modules", "resolve_pinned_modules"), "transfer"),
            (prefetch, ("cleanup_prefetched_modules",), "retirement"),
            (mm, ("cleanup_cast_module", "release_scratch", "retire_private_casts"), "retirement"),
            (mm, ("get_cast_buffer", "get_aimdo_cast_buffer", "allocate_private_cast"), "allocator"),
            (mm, ("cast_to_gathered", "cast_to"), "transfer"),
            (ops, ("cast_modules_with_vbar",), "transfer"),
            (torch.cuda.Stream, ("synchronize", "wait_stream", "wait_event"), "wait"),
            (torch.cuda.Event, ("synchronize",), "wait"),
        ):
            for name in names:
                annotate(owner, name, f"streaming.{category}.{name}")
        native = state["control"].lib
        for name in ("vbar_fault", "vbar_unpin", "vbar_allocate", "vbar_free_memory",
                     "vrambuf_create", "vrambuf_grow_status", "vrambuf_destroy"):
            annotate(native, name, "streaming.native." + name)
        original_stage = getattr(prefetch, "_stage_next", None)
        if original_stage is not None:
            def stage(queue, device):
                roots = queue[1] if len(queue) > 1 else None
                root = roots[0] if isinstance(roots, (tuple, list)) else roots
                target = indices.get(id(root), -1)
                with torch.profiler.record_function("streaming.admission"):
                    with torch.profiler.record_function(f"next_block_transfer_{target}"):
                        reason = original_stage(queue, device)
                state["admission"][reason] += 1
                return reason

            stack.enter_context(patch.object(prefetch, "_stage_next", stage))
        for index, unit in enumerate(units):
            ranges = []

            def begin(module, values, index=index, ranges=ranges):
                scope = torch.profiler.record_function(f"diffusion_block_{index}")
                scope.__enter__()
                ranges.append(scope)

            def end(module, values, result, ranges=ranges):
                if ranges:
                    ranges.pop().__exit__(None, None, None)

            stack.callback(unit.register_forward_pre_hook(begin).remove)
            stack.callback(unit.register_forward_hook(end, always_call=True).remove)
        yield


@contextmanager
def observe(modules, model, side, state):
    """Observe existing calls; never create queues, pins, slots or enable flags."""
    import torch

    if state["measurement"] != "legacy":
        # Timing controls have no profiler, block hooks, attention counters,
        # native wrappers or SourceDiagnostics. Only normal's control policy
        # differs from packed; safety checks remain at sampler boundaries.
        with ExitStack() as stack:
            if side == "normal":
                prefetch = importlib.import_module(modules["model_management"].__package__ + ".model_prefetch")
                if hasattr(prefetch, "_stage_next"):
                    stack.enter_context(patch.object(prefetch, "_stage_next", lambda *args, **kwargs: "disabled_control"))
            yield
        return

    units = list(model.blocks) if state["family"] == "h3" else list(model.double_blocks) + list(model.single_blocks)
    if len(units) != (50 if state["family"] == "h3" else 57):
        raise RuntimeError("The frozen checkpoint has an unexpected block count")
    indices = {id(unit): index for index, unit in enumerate(units)}
    with ExitStack() as stack:
        kitchen = importlib.import_module("comfy_kitchen")
        for name in ("int8_attention", "prequantize_int8_attention", "int8_attention_from_prequantized"):
            original = getattr(kitchen, name)

            def counted(*args, original=original, name=name, **kwargs):
                state["attention"][name] += 1
                return original(*args, **kwargs)

            stack.enter_context(patch.object(kitchen, name, counted))
        if side != "stock":
            from compare_block_streaming import SourceDiagnostics
            from dinkster_inference import graph_memory, model_prefetch as prefetch

            diagnostics = SourceDiagnostics(model, units)
            state["diagnostics"] = diagnostics
            original_stage = prefetch._stage_next

            def stage(queue, device):
                owner = graph_memory.graph_state()
                state["owners"][id(owner)] = owner
                roots = queue[1] if len(queue) > 1 else None
                root = roots[0] if isinstance(roots, (tuple, list)) else roots
                target = indices.get(id(root), -1)
                children = [s for r in (roots if isinstance(roots, (tuple, list)) else (roots,))
                            if r is not None for s in r.modules() if hasattr(s, "_v")]
                before = getattr(queue, "staged", None)
                with diagnostics.scope("stage", target, children) as row:
                    with torch.profiler.record_function(f"next_block_transfer_{target}"):
                        reason = original_stage(queue, device) if side == "packed" else "disabled_control"
                    admitted = before is None and getattr(queue, "staged", None) is not None
                    if row is not None:
                        row.update(reason=reason, has_next=roots is not None, admitted=admitted)
                state["admission"][reason] += 1
                if admitted:
                    records = [modules["model_management"].PREFETCHED_CASTS[s] for s in queue.staged[1][1]]
                    state["planned_packed"] += sum(bool(r.get("planned_scratch") and r.get("packed_source")) for r in records)
                return reason

            stack.enter_context(patch.object(prefetch, "_stage_next", stage))
        for index, unit in enumerate(units):
            ranges = []

            def begin(module, values, index=index, ranges=ranges):
                usage = state["control"].get_total_vram_usage()
                state["peak"] = max(state["peak"], usage)
                if usage > BUDGET or torch.cuda.max_memory_allocated() > BUDGET:
                    raise RuntimeError("Block usage exceeded the frozen 10 GiB effective budget")
                if state["profiling"]:
                    scope = torch.profiler.record_function(f"diffusion_block_{index}")
                    scope.__enter__()
                    ranges.append(scope)

            def end(module, values, result, ranges=ranges):
                if ranges:
                    ranges.pop().__exit__(None, None, None)

            stack.callback(unit.register_forward_pre_hook(begin).remove)
            stack.callback(unit.register_forward_hook(end, always_call=True).remove)
        yield


def child(options):
    protect_parent(options.parent_pid)
    if options.output_lock_fd is None:
        raise RuntimeError("Child requires the parent's inherited output lock")
    inherited = os.fstat(options.output_lock_fd)
    expected = (options.output_dir / ".adapter.lock").stat(follow_symlinks=False)
    if (inherited.st_dev, inherited.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("Child output lock identity changed")
    fcntl.flock(options.output_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = source_identity(options.approved_head)
    approved = require_preflight(options, source) if options.run else None
    # Bound a single trace/log write as well as the parent's aggregate watchdog.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    cpu = not options.run
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["DINKSTER_ACCELERATOR"] = "cpu"
    else:
        if os.environ.get("DINKSTER_ACCELERATOR") == "cpu" or not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError("Only the exclusively claimed machine worker may execute CUDA")
        limits = subprocess.check_output(["nvidia-smi", "--query-gpu=index,enforced.power.limit",
                                          "--format=csv,noheader,nounits"], text=True)
        rows = [line.split(",") for line in limits.strip().splitlines()]
        if sorted(int(row[0]) for row in rows) != [0, 1] or any(not 0 < float(row[1]) <= 350 for row in rows):
            raise RuntimeError("Both X570 GPU power limits must be readable and at most 350 W")
    os.environ["PYTORCH_ALLOC_CONF"] = "backend:cudaMallocAsync"
    stock = options.stock if options.child == "stock" else None
    if approved is not None:
        # Resolve the actual import paths without executing Torch or native init.
        package = "comfy_aimdo" if stock else "dinkster_aimdo"
        find = importlib.machinery.PathFinder.find_spec
        aimdo_paths = find(package).submodule_search_locations
        control_path = Path(find(package + ".control", aimdo_paths).origin)
        kitchen_path = Path(find("comfy_kitchen").origin).parent / "backends/cuda/_C.abi3.so"
        torch_paths = find("torch").submodule_search_locations
        torch_path = Path(find("torch._C", torch_paths).origin)
        resolved = {str(path.resolve()): digest(path) for path in
                    (control_path, control_path.with_name("aimdo.so"), kitchen_path, torch_path)}
        if resolved != approved["identity"]["files"]:
            raise RuntimeError("Resolved native import identities differ before device startup")
    # AIMDO precedes Torch/allocator initialization, as in the retained small run.
    control = importlib.import_module(("comfy_aimdo" if stock else "dinkster_aimdo") + ".control")
    if not cpu and not control.init("cuda"):
        raise RuntimeError("AIMDO initialization failed")
    import torch

    if cpu and (torch.cuda.device_count() != 0 or torch.cuda.is_available()):
        raise RuntimeError("CPU preflight exposed CUDA")
    if not cpu and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expose exactly one claimed CUDA device")
    modules = load_modules(stock, cpu)
    identity = binary_identity(options.child)
    if identity["torch"] != "2.16.0+cu132" or identity["kitchen"] != "0.2.45":
        raise RuntimeError("Retained Torch/Kitchen versions changed")
    if identity["aimdo"] != ("0.6.2" if stock else "0.6.2.post2"):
        raise RuntimeError("Retained AIMDO version changed")
    if not stock and digest(control.__file__) != CONTROL_SHA:
        raise RuntimeError("Rolling AIMDO control identity changed")
    if options.prepare_flux_conditioning:
        manifest = prepare_flux_conditioning(modules, options.assets, options.encoders)
        write_json(options.output_dir / "normal-preflight.json",
                   {"inputs": manifest, "identity": identity, "harness": source,
                    "cuda_devices": 0, "cuda_available": False, "conditioning_only": True})
        return
    conds, latent, noise, sigmas, manifest = inputs(modules, options.assets, options.family)
    checkpoint_stat = options.checkpoint.stat()
    record = {"side": options.child, "identity": identity, "inputs": manifest, "harness": source,
              "product": STOCK if stock else options.product, "stock": STOCK,
              "measurement": options.measurement,
              "instrumentation": {"source_inspection": options.measurement == "legacy",
                                  "per_block_hooks": options.measurement == "legacy",
                                  "warm_forward_hooks_only": options.measurement == "warm-attribution",
                                  "timing_safety_checks": "forward bound, sampler-boundary synchronization and memory checks"},
              "checkpoint": {"path": str(options.checkpoint), "bytes": checkpoint_stat.st_size,
                             "mtime_ns": checkpoint_stat.st_mtime_ns},
              "cpu_preflight": cpu, "budget_bytes": BUDGET,
              "config": {"family": options.family, "seed": 1064,
                         "geometry": [1344, 768, 56] if options.family == "h3" else [1024, 1024, 1], "cfg": 1.0,
                         "steps": 20, "samplings": 2,
                         "sampler": "res_multistep" if options.family == "h3" else "euler", "scheduler": "simple",
                         "compute": "bfloat16", "attention": "CK INT8", "graphs": False, "compiler": False,
                         "cpu_import_attention": "pytorch" if cpu else None},
              "budget_policy": "AIMDO simple headroom and model-management reserve; not a hard Torch allocation cap",
              "source": {name: str(module.__file__) for name, module in modules.items()}}
    output = options.output_dir / (options.child + ("-preflight.json" if cpu else ".json"))
    if cpu:
        # Exercise the exact budget arithmetic without device initialization.
        if (headroom(24 << 30) != 14 << 30 or headroom(BUDGET) != 0
                or modules["model_management"].extra_reserved_memory() != 14 << 30):
            raise RuntimeError("Budget arithmetic failed")
        try:
            headroom(BUDGET - 1)
        except ValueError:
            pass
        else:
            raise RuntimeError("Oversized budget accepted")
        record["cuda_devices"] = 0
        record["cuda_available"] = False
        record["cpu_budget_control"] = {"hypothetical_total_bytes": 24 << 30,
                                       "model_management_reserve_bytes": 14 << 30,
                                       "aimdo_device_initialized": False,
                                       "native_headroom_readback": "pending claimed-device execution"}
        write_json(output, record)
        return
    if (approved["identity"] != identity or approved["inputs"] != manifest
            or approved["checkpoint"] != record["checkpoint"]):
        raise RuntimeError("CPU-preflight binary or input identities changed")
    record["mapped_native_start"] = mapped_native_identity(identity)
    total = torch.cuda.get_device_properties(0).total_memory
    reserve = headroom(total)
    if not control.init_device(0):
        raise RuntimeError("AIMDO device initialization failed")
    control.set_simple_vram_headroom(reserve)
    mm = modules["model_management"]
    if control.get_simple_vram_headroom() != reserve or mm.extra_reserved_memory() != reserve:
        raise RuntimeError("10 GiB budget was not applied to both memory owners")
    if mm.NUM_STREAMS != 2 or not mm.device_supports_non_blocking(torch.device("cuda:0")):
        raise RuntimeError("Ordinary sampling requires the frozen two nonblocking streams")
    modules["memory_management"].aimdo_enabled = True
    modules["model_patcher"].CoreModelPatcher = modules["model_patcher"].ModelPatcherDynamic
    torch.manual_seed(1064)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    record["headroom_bytes"] = reserve
    record["nvml_pressure"] = False  # Same default init policy as the retained small run.
    record["power_limits"] = limits
    model = modules["sd"].load_diffusion_model(str(options.checkpoint), model_options={"dtype": torch.bfloat16})
    if not stock:
        model.model_options.setdefault("transformer_options", {})["block_streaming"] = options.child == "packed"
    if not model.is_dynamic() or model.model.get_dtype_inference() != torch.bfloat16:
        raise RuntimeError("Expected dynamic BF16 model")
    actual_sigmas = modules["samplers"].calculate_sigmas(model.get_model_object("model_sampling"), "simple", 20).cpu()
    if not torch.equal(sigmas, actual_sigmas):
        raise RuntimeError("Loaded checkpoint sigmas differ from CPU preflight")
    guider = modules["samplers"].CFGGuider(model)
    guider.inner_set_conds({"positive": conds})
    guider.set_cfg(1.0)
    sampler = modules["samplers"].sampler_object(record["config"]["sampler"])
    state = {"profiling": False, "owners": {}, "admission": Counter(), "planned_packed": 0,
             "control": control, "peak": 0, "attention": Counter(), "forward_limit": 20, "family": options.family,
             "measurement": options.measurement}
    trace = options.output_dir / (options.child + "-trace.json")
    record["passes"] = []
    with observe(modules, model.model.diffusion_model, options.child, state), torch.inference_mode():
        original_forward = model.model._apply_model
        forward_count = [0]

        def forward(*args, **kwargs):
            if forward_count[0] >= state["forward_limit"]:
                raise RuntimeError("Refusing a denoiser call beyond the frozen invocation bound")
            forward_count[0] += 1
            profiling = forward_count[0] == (22 if options.measurement == "warm-attribution" else 2) and options.measurement != "timing"
            if not profiling:
                return original_forward(*args, **kwargs)
            state["profiling"] = True
            diagnostics = state.get("diagnostics")
            with ExitStack() as stack:
                measured = stack.enter_context(torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    with_stack=options.measurement == "warm-attribution",
                    experimental_config=torch._C._profiler._ExperimentalConfig(
                        verbose=True, enable_cuda_sync_events=True) if options.measurement == "warm-attribution" else None))
                if options.measurement == "warm-attribution":
                    stack.enter_context(warm_attribution(modules, model.model.diffusion_model, state))
                if diagnostics is not None:
                    stack.enter_context(diagnostics.install())
                result = original_forward(*args, **kwargs)
                torch.cuda.synchronize()
            measured.export_chrome_trace(str(trace))
            state["profiling"] = False
            return result

        with patch.object(model.model, "_apply_model", forward):
            for iteration in range(2):
                state["forward_limit"] = (iteration + 1) * 20
                state["admission"].clear()
                state["attention"].clear()
                state["planned_packed"] = 0
                state["peak"] = 0
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                marks = []
                peaks = []

                def step_done(step, x0, x, total_steps):
                    torch.cuda.synchronize()
                    marks.append(time.perf_counter())
                    usage = control.get_total_vram_usage()
                    peaks.append(usage)
                    if usage > BUDGET or torch.cuda.max_memory_allocated() > BUDGET:
                        raise RuntimeError("Observed usage exceeded the frozen 10 GiB effective budget")

                start_count = forward_count[0]
                started = time.perf_counter()
                result = guider.sample(noise, latent, sampler, actual_sigmas, callback=step_done,
                                       disable_pbar=True, seed=1064)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                if any(hasattr(unit, "_comfy_graph") for unit in model.model.diffusion_model.modules()):
                    raise RuntimeError("Unexpected graph capture in ordinary sampling")
                if len(marks) != 20 or forward_count[0] - start_count != 20:
                    raise RuntimeError("Sampler exceeded the frozen 20-forward invocation bound")
                if options.measurement == "legacy" and options.child == "packed" and not state["planned_packed"]:
                    raise RuntimeError("Ordinary sampling admitted no planned packed stages")
                if options.measurement == "legacy" and not state["attention"]:
                    raise RuntimeError("Sampling did not execute CK INT8 attention")
                if any(len(getattr(owner, field)) for owner in state["owners"].values()
                       for field in ("queues", "prefetches", "casts")):
                    raise RuntimeError("Sampling retained invocation-owned work after return")
                outputs = zip(("video", "audio"), result.unbind(), SHAPES) if options.family == "h3" else [("latent", result, FLUX_SHAPE)]
                for name, tensor, shape in outputs:
                    if tuple(tensor.shape) != shape or not bool(torch.isfinite(tensor).all()):
                        raise RuntimeError("Unexpected or nonfinite sampled latent")
                    import numpy as np
                    np.save(options.output_dir / f"{options.child}-{iteration}-{name}.npy", tensor.float().cpu().numpy())
                profiled_pass = (options.measurement == "legacy" and iteration == 0
                                 or options.measurement == "warm-attribution" and iteration == 1)
                record["passes"].append({"profiled_forward": 2 if profiled_pass else None,
                                         "timing_control": options.measurement == "timing",
                                         "seconds": elapsed, "step_seconds": [b - a for a, b in zip([started, *marks], marks)],
                                         "forwards": forward_count[0] - start_count,
                                         "admission": dict(state["admission"]), "planned_packed": state["planned_packed"],
                                         "ck_calls": dict(state["attention"]),
                                         "torch_peak_bytes": torch.cuda.max_memory_allocated(),
                                         "aimdo_block_and_step_sampled_peak_bytes": max(state["peak"], *peaks)})
                state["owners"].clear()
                del result, tensor
        if "diagnostics" in state:
            record["source_attribution"] = state["diagnostics"].report()
    record["mapped_native_end"] = mapped_native_identity(identity)
    if record["mapped_native_end"] != record["mapped_native_start"]:
        raise RuntimeError("Mapped AIMDO/Kitchen identity changed during sampling")
    record["trace_scope"] = {"legacy": "first sampling forward 2", "timing": "none; separate timing control",
                             "warm-attribution": "second sampling forward 2; not timing control"}[options.measurement]
    if options.measurement == "warm-attribution":
        record["warm_attribution"] = {"calls": dict(state["attribution_calls"]), "source_inspection": False,
                                     "stack_coverage": "Torch/Python caller stacks and named native entry spans; no sampled native internal stacks"}
    record["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(output, record)


def checked_process(command, environment, output, deadline, stops, output_lock_fd=None):
    if stops["number"] is not None:
        raise SystemExit(128 + stops["number"])
    if sum(path.stat().st_size for path in output.parent.rglob("*") if path.is_file()) >= EVIDENCE - WRITE_MARGIN:
        raise RuntimeError("Insufficient evidence room for the maximum child write allowance")
    with output.open("w") as log:
        # Defer stop handlers until the new process has an owner in finally.
        # The child unmasks these signals only after arming its death guard.
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP})
        process = None
        try:
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=() if output_lock_fd is None else (output_lock_fd,))
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
            while True:
                if time.monotonic() > deadline:
                    raise RuntimeError("Diagnostic deadline exceeded; no retries")
                if sum(path.stat().st_size for path in output.parent.rglob("*") if path.is_file()) > EVIDENCE - WRITE_MARGIN:
                    raise RuntimeError("Evidence approached the 1 GiB ceiling; no retries")
                try:
                    result = process.wait(timeout=0.2)
                    if result:
                        raise RuntimeError(f"Diagnostic child exited {result}; see {output}")
                    return
                except subprocess.TimeoutExpired:
                    pass
        finally:
            stops["cleanup"] = True
            try:
                # Pending spawn-time stops are recorded, never discarded.
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            finally:
                stops["cleanup"] = False
                if stops["number"] is not None:
                    raise SystemExit(128 + stops["number"])


def main(stops):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--approved-head", required=True, help="Exact reviewed 40-hex harness commit, for preflight and execution")
    parser.add_argument("--product", required=True, help="Exact 40-hex intended product commit; checked against the source tree")
    parser.add_argument("--approved-preflight-sha256", help="Reviewed aggregate preflight.json digest, required for --run")
    parser.add_argument("--family", choices=("h3", "flux"), default="h3")
    parser.add_argument("--measurement", choices=("legacy", "timing", "warm-attribution"), default="legacy",
                        help="Use separate output directories and fresh preflights for timing and warm attribution")
    parser.add_argument("--prepare-flux-conditioning", action="store_true", help="CPU-only saved-prompt preparation, no diffusion model")
    parser.add_argument("--encoders", type=Path, help="Existing local CLIP-L and T5 FP16 directory for preparation")
    parser.add_argument("--run", action="store_true", help="GPU execution requires separate coordinator clearance")
    parser.add_argument("--child", choices=("normal", "packed", "stock"))
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--output-lock-fd", type=int)
    options = parser.parse_args()
    if options.prepare_flux_conditioning and (options.run or options.family != "flux" or options.encoders is None
                                             or options.child not in (None, "normal")):
        parser.error("Conditioning preparation requires --family flux --encoders and forbids --run or other rows")
    product = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--verify",
                                       options.product + "^{commit}"], text=True).strip()
    if product != options.product:
        parser.error("--product requires the full commit hash")
    if options.child:
        child(options)
        return
    source = source_identity(options.approved_head)
    if subprocess.check_output(["git", "-C", str(options.stock), "rev-parse", "HEAD"], text=True).strip() != STOCK:
        raise RuntimeError("Wrong stock source pin")
    if subprocess.check_output(["git", "-C", str(options.stock), "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Stock source must stay clean")
    if subprocess.check_output(["git", "-C", str(ROOT), "diff", options.product, "--", "dinkster_inference", "comfy", "pyproject.toml"], text=True):
        raise RuntimeError("Product differs from the frozen source")
    if not options.output_dir.exists():
        options.output_dir.mkdir(parents=True)
    with output_lock(options.output_dir) as descriptor:
        parent(options, source, stops, descriptor)


def parent(options, source, stops, output_lock_fd):
    if options.run:
        for side in ("normal", "packed", "stock"):
            require_preflight(argparse.Namespace(output_dir=options.output_dir, child=side,
                                                product=options.product,
                                                measurement=options.measurement,
                                                approved_preflight_sha256=options.approved_preflight_sha256), source)
        # Exclusive creation also prevents retry after a child fails before its receipt.
        with (options.output_dir / "run-started.json").open("x") as marker:
            json.dump({"product": options.product, "stock": STOCK, "harness": source}, marker)
        if digest(options.checkpoint) != (CHECKPOINT_SHA if options.family == "h3" else FLUX_CHECKPOINT_SHA):
            raise RuntimeError("Checkpoint identity changed")
    else:
        if any(path.name != ".adapter.lock" for path in options.output_dir.iterdir()):
            raise RuntimeError("Preflight output must be a new empty directory")
        if options.checkpoint.stat().st_size != (34038892334 if options.family == "h3" else 12327385920):
            raise RuntimeError("Checkpoint size changed")
        if options.family == "flux" and digest(options.checkpoint) != FLUX_CHECKPOINT_SHA:
            raise RuntimeError("Flux CPU preflight requires the exact FP8-new checkpoint")
    outer_deadline = time.monotonic() + 10800
    checkpoint_stat = options.checkpoint.stat()
    records = {}
    for side in (("normal",) if options.prepare_flux_conditioning else ("normal", "packed", "stock")):
        now = options.checkpoint.stat()
        if (now.st_size, now.st_mtime_ns) != (checkpoint_stat.st_size, checkpoint_stat.st_mtime_ns):
            raise RuntimeError("Checkpoint changed between rows")
        environment = dict(os.environ)
        if not options.run:
            environment.update(CUDA_VISIBLE_DEVICES="", DINKSTER_ACCELERATOR="cpu")
        if side == "stock":
            environment.pop("PYTHONPATH", None)
        command = [sys.executable, str(Path(__file__).resolve()), "--child", side,
                   "--family", options.family, "--product", options.product,
                   "--measurement", options.measurement,
                   "--approved-head", options.approved_head, "--parent-pid", str(os.getpid()),
                   "--output-lock-fd", str(output_lock_fd),
                   "--assets", str(options.assets.resolve()), "--stock", str(options.stock.resolve()),
                   "--checkpoint", str(options.checkpoint.resolve()), "--output-dir", str(options.output_dir.resolve())]
        if options.run:
            command.extend(["--run", "--approved-preflight-sha256", options.approved_preflight_sha256])
        if options.prepare_flux_conditioning:
            command.extend(["--prepare-flux-conditioning", "--encoders", str(options.encoders.resolve())])
        suffix = "" if options.run else "-preflight"
        checked_process(command, environment, options.output_dir / f"{side}{suffix}.log",
                        min(outer_deadline, time.monotonic() + 3600), stops, output_lock_fd)
        records[side] = json.loads((options.output_dir / f"{side}{suffix}.json").read_text())
        if records[side]["inputs"] != records["normal"]["inputs"]:
            raise RuntimeError("Initial noise, sigmas or saved inputs differ")
        if side == "packed" and records[side]["identity"] != records["normal"]["identity"]:
            raise RuntimeError("Normal and packed binary identities differ")
        if options.run and side == "packed" and records[side]["mapped_native_start"] != records["normal"]["mapped_native_start"]:
            raise RuntimeError("Normal and packed mapped AIMDO/Kitchen identities differ")
        if options.run and side != "normal":
            import numpy as np
            differences = {}
            for iteration in range(2):
                for name in (("video", "audio") if options.family == "h3" else ("latent",)):
                    left = np.load(options.output_dir / f"normal-{iteration}-{name}.npy")
                    right = np.load(options.output_dir / f"{side}-{iteration}-{name}.npy")
                    exact = left.dtype == right.dtype and left.shape == right.shape and np.array_equal(left, right)
                    if not np.isfinite(left).all() or not np.isfinite(right).all() or (side == "packed" and not exact):
                        raise RuntimeError("Normal/packed output mismatch or nonfinite stock output; no retries")
                    error = left.astype(np.float64) - right.astype(np.float64)
                    differences[f"{iteration}-{name}"] = {"exact": exact, "max_error": float(np.max(np.abs(error))),
                                                           "rms_error": float(np.sqrt(np.mean(error ** 2)))}
            records[side]["normal_output_comparison"] = differences
        if options.run and options.measurement != "timing":
            from compare_block_streaming import trace_summary
            records[side]["trace"] = trace_summary(options.output_dir / f"{side}-trace.json")
            if not records[side]["trace"]["trace_has_cuda_evidence"]:
                raise RuntimeError("Missing physical CUDA trace coverage")
            if side == "packed" and (not records[side]["trace"]["staged_h2d_events"]
                                     or not records[side]["trace"]["staged_h2d_overlapping_current_block_us"]):
                raise RuntimeError("No correlated next-block transfer overlap")
            if side == "packed" and options.measurement == "legacy":
                scopes = records[side]["source_attribution"]["scopes"]
                packed_gathers = {(row["id"], gather["id"]) for row in scopes
                                  if row["phase"] == "stage" and row.get("admitted")
                                  for gather in row["gathers"]
                                  if any(source["category"] == "existing_registered_packed" for source in gather["sources"])}
                copied = sum(row["h2d_bytes"] for row in records[side]["trace"]["source_gather_h2d"]
                             if (row["scope_id"], row["gather_id"]) in packed_gathers)
                records[side]["existing_packed_stage_h2d_bytes"] = copied
                if not copied:
                    raise RuntimeError("No physical H2D linked to existing registered packed stages")
        write_json(options.output_dir / ("summary.json" if options.run else "preflight.json"), records)


if __name__ == "__main__":
    with stop_signals() as stops:
        main(stops)
