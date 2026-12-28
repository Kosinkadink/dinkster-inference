"""Isolated probe: samples MiniMax H3 through dinkster_inference with synthetic text states
and reports step times, weight bytes copied to the device, host memory and device memory.

Not a workflow: no text encoder, no VAE, no references. The text states are seeded noise of
the encoder's shape, so two runs with the same arguments sample the same thing.

Run it with dinkster_inference on PYTHONPATH and a CUDA build of PyTorch. It wraps
model_management.cast_to_gathered, model_management.cast_to and
memory_management.read_tensor_file_slice_into from outside to count weight bytes; the
library is not changed. --governor module:function names a function called with
model_management before the load, such as recording_governor:install (needs the
register_external_cuda_governor hook of the external-cuda-governor-2374 branch).
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help="MiniMax H3 diffusion model file")
p.add_argument("--width", type=int, default=512)
p.add_argument("--height", type=int, default=320)
p.add_argument("--length", type=int, default=39)
p.add_argument("--tokens", type=int, default=256, help="rows of synthetic text states")
p.add_argument("--steps", type=int, default=4)
p.add_argument("--runs", type=int, default=2, help="sampling runs in this process; later runs are warm")
p.add_argument("--seed", type=int, default=7)
p.add_argument("--cfg", type=float, default=1.0)
p.add_argument("--placement", choices=["aimdo", "legacy"], default="aimdo")
p.add_argument("--reserve-gib", type=float, default=None, help="aimdo simple VRAM headroom")
p.add_argument("--headroom-gib", type=float, default=0.0, help="aimdo per-device extra headroom")
p.add_argument("--hold-gib", type=float, default=0.0, help="device memory this process holds outside the model")
p.add_argument("--lora", default=None)
p.add_argument("--lora-strength", type=float, default=1.0)
p.add_argument("--lora-mode", choices=["patch", "bypass", "hook"], default="patch",
               help="patch: weight patches; bypass: added to the forward; hook: a weight hook on the positive conditioning")
p.add_argument("--hook-until", type=float, default=None, help="with hook: the share of sampling after which its strength is 0")
p.add_argument("--context-length", type=int, default=0, help="context window length in latent frames; 0 for none")
p.add_argument("--context-overlap", type=int, default=0)
p.add_argument("--no-graphs", action="store_true", help="disable the comfy compiler and CUDA graphs")
p.add_argument("--aimdo-log", default="warning")
p.add_argument("--governor", default=None, help="module:function called with model_management before the load")
p.add_argument("--ckpt-b", default=None, help="a second diffusion model for --sequence")
p.add_argument("--sequence", default=None, help="models sampled in turn, such as a,b,a; default is a for each run")
p.add_argument("--no-page-lock", action="store_true", help="the library's --disable-pinned-memory")
p.add_argument("--fast-disk", choices=["auto", "on", "off"], default="auto", help="the library's --fast-disk / --disable-fast-disk")
p.add_argument("--idle-s", type=float, default=0.0, help="seconds the process stays idle with its models after the last run")
p.add_argument("--span", type=int, default=0, help="run only the first N blocks; the rest pass their rows through")
p.add_argument("--span-queue", action="store_true", help="with --span: the block loop's prefetch queue holds the span only")
p.add_argument("--split-at", type=int, default=0, help="with --lora: the LoRA model samples the first N steps and the model without it the rest")
p.add_argument("--trace-adapters", type=int, default=0, help="print the first N LoRA adapter calls and count them all")
p.add_argument("--lora-skip", default=None, help="leave out the LoRA tensors whose name contains this")
p.add_argument("--bypass-until", type=int, default=None, help="with --lora-mode bypass: the LoRA paths add nothing after N steps")
p.add_argument("--split-fresh", action="store_true", help="with --split-at: the second part samples a clone whose weights are loaded again")
p.add_argument("--trace-fused", action="store_true", help="count, by step, the fused activation and linear calls that ran and that fell back")
p.add_argument("--log-info", action="store_true", help="print the library's INFO log lines")
p.add_argument("--json", default=None)
p.add_argument("--save", default=None, help="file the last run's latent streams are saved to")
a = p.parse_args()

if a.log_info:
    import logging

    logging.basicConfig(level=logging.INFO)

import torch  # noqa: E402
import psutil  # noqa: E402
import dinkster_inference.options  # noqa: E402
from dinkster_inference.cli_args import args as lib_args  # noqa: E402

if a.fast_disk == "on":
    lib_args.fast_disk = True
elif a.fast_disk == "off":
    lib_args.disable_fast_disk = True
if a.no_page_lock:
    lib_args.disable_pinned_memory = True
if a.no_graphs:
    lib_args.disable_comfy_compiler = True
    lib_args.disable_cuda_graphs = True

import comfy_aimdo.control  # noqa: E402

if a.placement == "aimdo":
    comfy_aimdo.control.init(simple_vram_headroom=None if a.reserve_gib is None else int(a.reserve_gib * 2**30), nvml_pressure=True)

import dinkster_inference.memory_management as memory_management  # noqa: E402
import dinkster_inference.model_management as mm  # noqa: E402
import dinkster_inference.model_patcher as model_patcher  # noqa: E402
import dinkster_inference.nested_tensor as nested_tensor  # noqa: E402
import dinkster_inference.sample  # noqa: E402
import dinkster_inference.sd  # noqa: E402
import dinkster_inference.utils  # noqa: E402

if a.placement == "aimdo":
    ok = comfy_aimdo.control.init_devices((d.index, int(a.headroom_gib * 2**30)) for d in mm.get_all_torch_devices())
    if not ok:
        sys.exit("comfy-aimdo did not initialize")
    getattr(comfy_aimdo.control, "set_log_" + a.aimdo_log)()
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True

device = mm.get_torch_device()
proc = psutil.Process()

# Weight bytes copied to the device, counted where the library gathers a module's weights.
counts = {"device_bytes": 0, "device_calls": 0, "host_bytes": 0, "file_reads": 0}
_gathered = mm.cast_to_gathered
_read_slice = memory_management.read_tensor_file_slice_into


def _nbytes(t):
    if t is None:
        return 0
    q = getattr(t, "_qdata", None)
    if q is not None:
        return q.numel() * q.element_size()
    return t.numel() * t.element_size()


def counted_gathered(tensors, r, non_blocking=False, stream=None, r2=None):
    size = sum(_nbytes(t) for t in tensors if t is not None and not getattr(t, "is_lowvram_patch", False))
    for dest in (r, r2):
        if dest is None:
            continue
        if dest.device.type == "cuda":
            counts["device_bytes"] += size
            counts["device_calls"] += 1
        else:
            counts["host_bytes"] += size
    return _gathered(tensors, r, non_blocking=non_blocking, stream=stream, r2=r2)


def counted_read_slice(tensor, destination, stream=None, destination2=None):
    done = _read_slice(tensor, destination, stream=stream, destination2=destination2)
    if done and getattr(tensor, "_qdata", None) is None:
        counts["file_reads"] += _nbytes(tensor)
    return done


_cast_to = mm.cast_to


def counted_cast_to(weight, dtype=None, device=None, *args, **kwargs):
    # The older patcher copies an offloaded weight to the device here.
    if device is not None and weight.device.type == "cpu" and torch.device(device).type == "cuda":
        counts["device_bytes"] += _nbytes(weight)
        counts["device_calls"] += 1
    return _cast_to(weight, dtype, device, *args, **kwargs)


mm.cast_to_gathered = counted_gathered
mm.cast_to = counted_cast_to
memory_management.read_tensor_file_slice_into = counted_read_slice

# Peaks, sampled beside the work.
peaks = {"rss": 0, "device_used": 0, "torch_reserved": 0}
stop = threading.Event()


def sample_peaks():
    while not stop.is_set():
        peaks["rss"] = max(peaks["rss"], proc.memory_info().rss)
        free, total = torch.cuda.mem_get_info(device)
        peaks["device_used"] = max(peaks["device_used"], total - free)
        peaks["torch_reserved"] = max(peaks["torch_reserved"], torch.cuda.memory_reserved(device))
        stop.wait(0.05)


threading.Thread(target=sample_peaks, daemon=True).start()

held = torch.empty(int(a.hold_gib * 2**30), dtype=torch.uint8, device=device) if a.hold_gib else None

governor = None
if a.governor:
    module, fn = a.governor.split(":")
    governor = __import__(module, fromlist=[fn])
    getattr(governor, fn)(mm)

t0 = time.perf_counter()
model = dinkster_inference.sd.load_diffusion_model(a.ckpt)
load_s = time.perf_counter() - t0
adapter_calls = [0]
if a.trace_adapters:
    from dinkster_inference.weight_adapter.lora import LoRAAdapter

    _h = LoRAAdapter.h

    def traced_h(self, x, base_out):
        out = _h(self, x, base_out)
        if adapter_calls[0] < a.trace_adapters:
            v = self.weights
            print("ADAPTER", json.dumps({
                "call": adapter_calls[0], "x": [list(x.shape), str(x.dtype), float(x.float().norm())],
                "base": float(base_out.float().norm()), "h": float(out.float().norm()),
                "multiplier": getattr(self, "multiplier", None), "alpha": None if v[2] is None else float(v[2]),
                "rank": v[1].shape[0], "up": [list(v[0].shape), str(v[0].dtype), float(v[0].float().norm())],
                "down": [list(v[1].shape), str(v[1].dtype), float(v[1].float().norm())]}))
        adapter_calls[0] += 1
        return out

    LoRAAdapter.h = traced_h

fused = {"ran": 0, "fell_back": 0, "plain": 0, "by_step": []}
if a.trace_fused:
    import dinkster_inference.ops as _ops

    _try = _ops._try_quantized_linear_input_act
    _lia = _ops.linear_input_act

    def traced_try(*args, **kwargs):
        out = _try(*args, **kwargs)
        fused["fell_back" if out is NotImplemented else "ran"] += 1
        return out

    def traced_lia(linear, *args, **kwargs):
        before = fused["ran"] + fused["fell_back"]
        out = _lia(linear, *args, **kwargs)
        if fused["ran"] + fused["fell_back"] == before:
            fused["plain"] += 1
        return out

    _ops._try_quantized_linear_input_act = traced_try
    _ops.linear_input_act = traced_lia

adapters_off = [False]
if a.bypass_until is not None:
    from dinkster_inference.weight_adapter.lora import LoRAAdapter as _Adapter

    _plain_h = _Adapter.h
    _Adapter.h = lambda self, x, base_out: torch.zeros_like(base_out) if adapters_off[0] else _plain_h(self, x, base_out)

hooks = None
base_model = model
if a.lora:
    lora = dinkster_inference.utils.load_torch_file(a.lora, safe_load=True)
    if a.lora_skip:
        lora = {k: v for k, v in lora.items() if a.lora_skip not in k}
    if a.lora_mode == "patch":
        model, _ = dinkster_inference.sd.load_lora_for_models(model, None, lora, a.lora_strength, 0.0)
    elif a.lora_mode == "bypass":
        model, _ = dinkster_inference.sd.load_bypass_lora_for_models(model, None, lora, a.lora_strength, 0.0)
    else:
        import dinkster_inference.hooks

        hooks = dinkster_inference.hooks.create_hook_lora(lora, a.lora_strength, 0.0)
        if a.hook_until is not None:
            keyframes = dinkster_inference.hooks.HookKeyframeGroup()
            keyframes.add(dinkster_inference.hooks.HookKeyframe(strength=1.0, start_percent=0.0))
            keyframes.add(dinkster_inference.hooks.HookKeyframe(strength=0.0, start_percent=a.hook_until))
            hooks.set_keyframes_on_hooks(keyframes)
if a.split_fresh:
    import uuid

    base_model = base_model.clone()
    base_model.patches_uuid = uuid.uuid4()

if a.span:
    import dinkster_inference.model_prefetch as _mp

    model = model.clone()
    _blocks = list(model.get_model_object("diffusion_model").blocks)
    for _i in range(a.span, len(_blocks)):
        model.set_model_patch_replace(lambda args, extra: {"img": args["img"]}, "dit", "double_block", _i)
    if a.span_queue:
        _skipped = set(map(id, _blocks[a.span:]))
        _make, _pop = _mp.make_prefetch_queue, _mp.prefetch_queue_pop

        def _span_make(queue, device, transformer_options):
            return _make([m for m in queue if id(m) not in _skipped], device, transformer_options)

        def _span_pop(queue, device, module, *args, **kwargs):
            if module is not None and id(module) in _skipped:
                return
            return _pop(queue, device, module, *args, **kwargs)

        _mp.make_prefetch_queue, _mp.prefetch_queue_pop = _span_make, _span_pop
if a.context_length:
    import dinkster_inference.context_windows as context_windows

    model = model.clone()
    model.model_options["context_handler"] = context_windows.IndexListContextHandler(
        context_schedule=context_windows.get_matching_context_schedule(context_windows.ContextSchedules.STATIC_STANDARD),
        fuse_method=context_windows.get_matching_fuse_method(context_windows.ContextFuseMethods.PYRAMID),
        context_length=a.context_length, context_overlap=a.context_overlap, context_stride=1, closed_loop=False, dim=2,
        freenoise=False)
    context_windows.create_prepare_sampling_wrapper(model)

frames = a.length
while frames % 17 != 5:
    frames += 1
latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
audio_t = round(frames / 24 * 40)
video = torch.zeros([1, 24, latent_t, a.height // 16, a.width // 16])
audio = torch.zeros([1, 32, 2, audio_t])
latent = nested_tensor.NestedTensor((video, audio))
g = torch.Generator().manual_seed(a.seed + 1)
text = torch.randn([1, a.tokens, 5120], generator=g).to(torch.bfloat16)
positive = [[text, {}]]
negative = [[torch.zeros_like(text), {}]]
if hooks is not None:
    positive = dinkster_inference.hooks.set_hooks_for_conditioning(positive, hooks)

report = {
    "args": vars(a),
    "torch": torch.__version__,
    "device": torch.cuda.get_device_name(device),
    "patcher": type(model).__name__,
    "fast_disk": bool(getattr(model, "fast_disk", False)),
    "model_size": model.model_size(),
    "load_s": round(load_s, 3),
    "video_tokens": latent_t * (a.height // 32) * (a.width // 32),
    "runs": [],
}

models = {"a": model}
if a.ckpt_b:
    models["b"] = dinkster_inference.sd.load_diffusion_model(a.ckpt_b)
sequence = a.sequence.split(",") if a.sequence else ["a"] * a.runs

for run, which in enumerate(sequence):
    model = models[which]
    for k in counts:
        counts[k] = 0
    torch.cuda.reset_peak_memory_stats(device)
    step_at = []

    step_bytes = []

    def callback(step, x0, x, total_steps):
        # Device work is queued; without the wait a step's time is when it was queued.
        torch.cuda.synchronize(device)
        step_at.append(time.perf_counter())
        fused["by_step"].append([fused["ran"], fused["fell_back"], fused["plain"]])
        if a.save:
            for name, value in (("x0", x0), ("x", x)):
                parts = value.unbind() if getattr(value, "is_nested", False) else [value]
                torch.save([t.detach().float().cpu() for t in parts], f"{a.save}.step{len(step_at)}.{name}.pt")
        if a.bypass_until is not None and len(step_at) >= a.bypass_until:
            adapters_off[0] = True
        step_bytes.append(counts["device_bytes"])

    adapters_off[0] = a.bypass_until == 0
    fused["by_step"] = []
    noise = dinkster_inference.sample.prepare_noise(latent, a.seed)
    t0 = time.perf_counter()
    if a.split_at:
        part = dinkster_inference.sample.sample(model, noise, a.steps, a.cfg, "euler", "simple", positive, negative, latent,
                                                start_step=0, last_step=a.split_at, force_full_denoise=False,
                                                callback=callback, disable_pbar=True, seed=a.seed)
        none = nested_tensor.NestedTensor(tuple(torch.zeros_like(t) for t in noise.unbind()))
        out = dinkster_inference.sample.sample(base_model, none, a.steps, a.cfg, "euler", "simple", positive, negative, part,
                                               disable_noise=True, start_step=a.split_at, last_step=a.steps, force_full_denoise=True,
                                               callback=callback, disable_pbar=True, seed=a.seed)
    else:
        out = dinkster_inference.sample.sample(model, noise, a.steps, a.cfg, "euler", "simple", positive, negative, latent,
                                               callback=callback, disable_pbar=True, seed=a.seed)
    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    steps = [round(b - c, 4) for b, c in zip(step_at, [t0] + step_at[:-1])]
    parts = out.unbind() if out.is_nested else [out]
    digest = hashlib.sha256(b"".join(t.to(torch.float32).contiguous().numpy().tobytes() for t in parts)).hexdigest()[:16]
    free, total = torch.cuda.mem_get_info(device)
    report["runs"].append({
        "run": run,
        "model": which,
        "loaded_sizes": {k: m.loaded_size() for k, m in models.items()},
        "total_s": round(t1 - t0, 3),
        "first_step_from_start_s": steps[0] if steps else None,
        "later_steps_s": steps[1:],
        "weight_bytes_to_device": counts["device_bytes"],
        "weight_bytes_to_device_by_step": [b - c for b, c in zip(step_bytes, [0] + step_bytes[:-1])],
        "page_locked_bytes": mm.TOTAL_PINNED_MEMORY,
        "weight_copies_to_device": counts["device_calls"],
        "adapter_calls": adapter_calls[0],
        "fused_calls_ran_fell_back_plain_by_step": list(fused["by_step"]),
        "weight_bytes_to_host": counts["host_bytes"],
        "weight_bytes_read_from_file": counts["file_reads"],
        "torch_peak_allocated": torch.cuda.max_memory_allocated(device),
        "device_used_after": total - free,
        "loaded_size": model.loaded_size(),
        "rss_after": proc.memory_info().rss,
        "digest": digest,
        "finite": all(bool(torch.isfinite(t).all()) for t in parts),
    })
    print(json.dumps(report["runs"][-1]), flush=True)

if a.idle_s:
    time.sleep(a.idle_s)
    free, total = torch.cuda.mem_get_info(device)
    report["after_idle"] = {"device_used": total - free, "loaded_sizes": {k: m.loaded_size() for k, m in models.items()}}
    print("IDLE " + json.dumps(report["after_idle"]), flush=True)
if a.save:
    torch.save([t.to(torch.float32) for t in parts], a.save)
stop.set()
report["peak_rss"] = peaks["rss"]
report["peak_device_used"] = peaks["device_used"]
report["peak_torch_reserved"] = peaks["torch_reserved"]
if governor is not None and hasattr(governor, "report"):
    report["governor"] = governor.report()
if a.placement == "aimdo":
    report["aimdo_total_vram"] = comfy_aimdo.control.get_total_vram_usage()
print("REPORT " + json.dumps(report), flush=True)
if a.json:
    with open(a.json, "w") as f:
        json.dump(report, f, indent=1)
del held
os._exit(0)
