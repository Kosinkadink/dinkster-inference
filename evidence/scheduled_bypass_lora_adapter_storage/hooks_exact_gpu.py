"""Scheduled LoRA hooks on the dynamic (AIMDO) patcher against an exact multi-call reference: MiniMax H3 on one GPU.

A hook whose strength changes over the steps is sampled in one call. Its reference samples the same
steps as one call per strength, each on a model with a static bypass LoRA at that strength (or no LoRA
at zero), and hands the sampler state from call to call bit for bit. For `euler` such a chain equals
one call exactly, so a scheduled hook is expected to equal its reference bit for bit.

Runs against whichever dinkster-inference checkout is first on PYTHONPATH. "reference" runs everything
that needs no hook, so it also runs on a checkout without the adapter path; "candidate" adds the hooked
runs. Both write a digest per model call, so the two checkouts compare run by run.
"""
import comfy_aimdo.control

comfy_aimdo.control.init()

import argparse
import contextlib
import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path

import psutil
import torch

LANE = Path(__file__).resolve().parents[1]
COND = LANE / "gpu-run" / "cond.pt"
DIT = LANE / "models" / "diffusion_models" / "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
WIDTH, HEIGHT, LENGTH, SEED = 480, 832, 56, 2374
PRUNE = 0.7
RANK = 16
COMMIT_LIMIT = 0.92
# Strength of the hook at each of the six steps.
SCHEDULES = {
    "on-off": (1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    "three-strengths": (1.0, 1.0, 0.5, 0.5, 0.0, 0.0),
    "off-on": (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    "first-step-only": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "on-off-on": (1.0, 1.0, 0.0, 0.0, 1.0, 1.0),
}
COUNTED_PATCHER = ("load", "partially_load", "partially_unload", "partially_unload_ram", "patch_model", "unpatch_model",
                   "detach", "patch_hooks", "unpatch_hooks", "clean_hooks", "get_non_dynamic_delegate")
COUNTED_MANAGEMENT = ("load_models_gpu", "free_memory", "unload_all_models")


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def temporal_shape(length):
    frames = max(5, length)
    while frames % 17 != 5:
        frames += 1
    latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    return latent_t, round(frames / 24 * 40)


def flat(value):
    tensors = value.unbind() if hasattr(value, "unbind") and not isinstance(value, torch.Tensor) else [value]
    return [t.detach().to(device="cpu", dtype=torch.float32) for t in tensors]


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(a, b):
    """Per stream: relative L2 difference, largest absolute difference, whether every element is equal."""
    out = []
    for x, y in zip(a, b):
        x, y = x.double(), y.double()
        d, n = (x - y).norm().item(), y.norm().item()
        out.append({"rel": d / n if n else (0.0 if d == 0 else float("inf")), "max_abs": (x - y).abs().max().item(),
                    "identical": bool(torch.equal(x, y))})
    return out


def check_commit():
    swap, ram = psutil.swap_memory(), psutil.virtual_memory()
    used = (ram.total - ram.available + swap.used) / (ram.total + swap.total)
    if used > COMMIT_LIMIT:
        log("stopping: system memory commit", round(used, 3))
        sys.exit(4)
    return used


class DevicePeak:
    """Highest device memory in use while a run samples, polled from a second thread."""

    def __init__(self):
        self.peak = 0.0
        self.samples = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stop.is_set():
            free, total = torch.cuda.mem_get_info()
            self.peak = max(self.peak, (total - free) / 2**20)
            self.samples += 1
            self.stop.wait(0.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("candidate", "reference"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--up-std", type=float, default=0.004)
    parser.add_argument("--no-chains", action="store_true", help="skip every multi-call run (a sampler that keeps history between steps has no exact chain)")
    parser.add_argument("--size", choices=("full", "small"), default="full", help="small: 320x512, 22 frames")
    parser.add_argument("--plan", choices=("comparison", "memory", "guidance", "evaluations", "regional", "contracts", "order", "frames", "frame-schedule", "batched"), default="comparison",
                        help="memory: hooked runs before any static bypass model exists, so no other adapter copies are on the device; "
                             "guidance: CFG 2 with a negative conditioning, hooks on both conditionings and on the positive one only; "
                             "evaluations: every reference is one uninterrupted call whose bypass strengths are fixed per model call, "
                             "with one or two LoRAs, so samplers that keep history and hooks that differ per conditioning have one; "
                             "regional: the same reference for two LoRAs on the model at once and for masked conditionings "
                             "with their own LoRAs whose separate predictions the sampler blends; "
                             "contracts: a checkout with regional_conditioning: masks in picture and source-frame coordinates, "
                             "fractional and overlapping regions, context windows, and the evaluations the library does not run, "
                             "each against a reference and against the same run with every evaluation made; "
                             "order: two LoRAs on every call in both orders, added to the layer output one after the other "
                             "and as one sum, to place the cause of the difference between the orders; "
                             "frames: one step (--steps 1) with a LoRA region weighted per frame, whole and through overlapping and "
                             "strided context windows; the weight every video latent frame got is read back from the result; "
                             "frame-schedule: a region weighted per source frame whose LoRA is scheduled off then on, whole and through "
                             "overlapping context windows, against the per-call reference and the run with every evaluation made; "
                             "batched: CFG 2 with the sampler allowed to put both conditionings in one model call: one hook group on "
                             "both conditionings, and hook groups with different schedules per conditioning")
    parser.add_argument("--cfg", type=float, default=1.0, help="evaluations and regional plans: above 1 adds a negative conditioning")
    parser.add_argument("--pairs", default=None, help="evaluations plan: only these hook and reference pairs, comma separated")
    parser.add_argument("--loader-path", action="store_true",
                        help="each LoRA is written to a safetensors file and read back with utils.load_torch_file inside "
                             "torch.inference_mode(), as the hook LoRA node reads it, and every sampling call runs inside inference mode")
    parser.add_argument("--node-loader", action="store_true",
                        help="each LoRA is written to a safetensors file and every hook group is made by the hook LoRA node "
                             "itself (dinkster_models.hook_lora.CreateHookLora.execute, as its pack exports it); sampling runs "
                             "inside inference mode. Needs the models pack and the engine packages importable")
    parser.add_argument("--tracked-load", action="store_true",
                        help="with --loader-path: the file is read with inference mode switched off inside the node's "
                             "inference mode, so its tensors keep a version counter; sampling stays inside inference mode")
    parser.add_argument("--job", action="store_true",
                        help="every run samples inside a memory job of its own, as a managed caller does, on a checkout with memory_reservations")
    args = parser.parse_args()
    if args.node_loader:
        args.loader_path = True
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = args.mode == "candidate"

    import dinkster_inference.hooks as hooks
    import dinkster_inference.memory_management as memory_management
    import dinkster_inference.model_management as mm
    import dinkster_inference.model_patcher as model_patcher
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd

    device = mm.get_torch_device()
    if not comfy_aimdo.control.init_device(device.index):
        raise RuntimeError("comfy-aimdo did not initialize the device")
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True

    results = {"mode": args.mode, "arguments": vars(args), "library": samplers.__file__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "seed": SEED, "prune_ratio": PRUNE, "rank": RANK,
               "schedules": SCHEDULES, "runs": {}, "comparisons": {}, "checks": {}}
    results_path = out_dir / "results.json"

    def save():
        results_path.write_text(json.dumps(results, indent=1), encoding="ascii")

    model = sd.load_diffusion_model(str(DIT))
    results["patcher"] = type(model).__name__
    log("DiT", type(model).__name__, "dynamic", model.is_dynamic())
    assert model.is_dynamic()
    base_model = model.model

    # The same seeded LoRA as the earlier evidence: rank 16 on every linear layer of the transformer blocks.
    def make_lora(seed):
        state, names = {}, []
        generator = torch.Generator().manual_seed(seed)
        for name, module in base_model.diffusion_model.named_modules():
            if "blocks." in name and getattr(module, "in_features", None) and getattr(module, "out_features", None):
                up = torch.randn(module.out_features, RANK, generator=generator) * args.up_std
                down = torch.randn(RANK, module.in_features, generator=generator) / module.in_features ** 0.5
                if name.startswith("blocks."):
                    state[f"{name}.lora_up.weight"], state[f"{name}.lora_down.weight"] = up, down
                    state[f"{name}.alpha"] = torch.tensor(float(RANK))
                    names.append(name)
        return state, names

    node_assets, node_calls = {}, []

    def node_group(name, state=None):
        """A hook group for the LoRA `name` from the hook LoRA node, whose pack wraps its execute in inference mode."""
        import dinkster_models  # noqa: F401  the pack's export applies the inference boundary
        from dinkster_assets import MountDef, MountTable
        from dinkster_models import hook_lora
        from dinkster_models.hook_lora import CreateHookLora

        if name not in node_assets:
            import safetensors.torch

            directory = out_dir / "node_loras"
            directory.mkdir(exist_ok=True)
            path = directory / f"lora_{name}.safetensors"
            safetensors.torch.save_file(state, str(path))
            mounts = node_assets.setdefault("mounts", MountTable())
            if "mounted" not in node_assets:
                mounts.add(MountDef(id="loras", path=directory), kind="model/lora")
                node_assets["mounted"] = True
            node_assets[name] = mounts.bind_name(path.name, "model/lora")
        assert getattr(CreateHookLora.execute.__func__, "_dinkster_inference_boundary", False)
        group = CreateHookLora.execute(lora_name=node_assets[name], strength_model=1.0, strength_clip=0.0)["HOOKS"]
        raw = group.hooks[0].weights
        node_calls.append({"lora": name, "hooks": len(group.hooks), "raw_dict": id(raw),
                           "same_raw_dict_as_first_call": name not in loras or raw is loras[name],
                           "inference_matrices": sum(1 for k, m in raw.items() if k.endswith(".weight") and m.is_inference()),
                           "matrices": sum(1 for k in raw if k.endswith(".weight")),
                           # The AIMDO reader maps the file and marks each storage it hands out.
                           "aimdo_reader": bool(memory_management.aimdo_enabled),
                           "matrices_on_the_file_mapping": sum(
                               1 for k, m in raw.items() if k.endswith(".weight")
                               and getattr(m.untyped_storage(), "_comfy_tensor_mmap_refs", None) is not None),
                           # What the node reports to the resident registry for this LoRA: the bytes of its CPU storages.
                           "resident_ram_mib": hook_lora._ram_bytes(raw) / 2**20,
                           "process_rss_mib": psutil.Process().memory_info().rss / 2**20,
                           "inference_mode_after_the_call": torch.is_inference_mode_enabled(),
                           "grad_enabled_after_the_call": torch.is_grad_enabled()})
        return group

    loras = {}

    def as_loaded(state, name):
        """The LoRA as the hook LoRA node holds it: read from a file inside the node's inference mode.

        The file stays in the run directory while the process lives, since the reader may map it.
        """
        if not args.loader_path:
            return state
        if args.node_loader:
            group = node_group(name, state)
            loaded = group.hooks[0].weights
            assert set(loaded) == set(state) and all(torch.equal(loaded[key], state[key]) for key in state)
            return loaded
        import safetensors.torch

        import dinkster_inference.utils as utils

        path = out_dir / f"lora_{name}.safetensors"
        safetensors.torch.save_file(state, str(path))
        with torch.inference_mode():
            with torch.inference_mode(not args.tracked_load):
                loaded = utils.load_torch_file(str(path), safe_load=True)
        assert set(loaded) == set(state) and all(torch.equal(loaded[key], state[key]) for key in state)
        return loaded

    lora, targets = make_lora(SEED)
    lora = as_loaded(lora, "A")
    # "A" is that LoRA; the evaluations plan adds a second one, "B", with other values on the same layers.
    loras["A"] = lora
    module_names = {id(m): n for n, m in base_model.diffusion_model.named_modules()}
    target_blocks = sorted({int(n.split(".")[1]) for n in targets})
    results["lora_modules"] = len(targets)
    results["lora_blocks"] = len(target_blocks)
    results["lora_mib"] = sum(t.numel() * t.element_size() for t in lora.values()) / 2**20
    log("LoRA modules", len(targets), "blocks", len(target_blocks), "MiB", round(results["lora_mib"], 1))

    cond = torch.load(COND, weights_only=False)["cond"]
    cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    width, height, length = (WIDTH, HEIGHT, LENGTH) if args.size == "full" else (320, 512, 22)
    results["shape"] = [width, height, length]
    latent_t, audio_t = temporal_shape(length)
    empty = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, height // 16, width // 16]),
                                        torch.zeros([1, 32, 2, audio_t])))
    empty = sample_module.fix_empty_latent_channels(model, empty, None, None)
    noise = sample_module.prepare_noise(empty, SEED)
    no_noise = sample_module.prepare_empty_noise(empty)
    sampler = samplers.sampler_object(args.sampler)
    model_sampling = model.get_model_object("model_sampling")
    sigmas = samplers.calculate_sigmas(model_sampling, "simple", args.steps)
    results["sigmas"] = [float(s) for s in sigmas]
    log("sampler", args.sampler, "sigmas", results["sigmas"])
    assert args.plan == "frames" or all(len(s) == args.steps for s in SCHEDULES.values())

    def percent_between(step):
        """A start percent whose sigma lies between the sigmas of step - 1 and step, so a keyframe starts at `step`."""
        wanted = (float(sigmas[step - 1]) + float(sigmas[step])) / 2
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            if float(model_sampling.percent_to_sigma(middle)) > wanted:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def segments_of(strengths):
        out = []
        for step, strength in enumerate(strengths):
            if out and out[-1][0] == strength:
                out[-1][2] = step + 1
            else:
                out.append([strength, step, step + 1])
        return out

    def hooked(strengths, source=None):
        group = hooks.create_hook_lora(lora, 1.0, 0.0)
        keyframes = hooks.HookKeyframeGroup()
        for strength, start, _ in segments_of(strengths):
            keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=0.0 if start == 0 else percent_between(start)))
        group.set_keyframes_on_hooks(keyframes)
        return hooks.set_hooks_for_conditioning(cond if source is None else source, group)

    static = {}

    def patcher_at(strength):
        if strength == 0.0:
            return model
        if strength not in static:
            static[strength], _ = sd.load_bypass_lora_for_models(model, None, lora, strength, 0.0)
        return static[strength]

    # Every model call: sigma, the adapters on the model it runs on and which of them ran, digests of input and output.
    calls, events, adapter_calls = [], [], {}
    model_class = type(base_model)
    inner_apply = model_class.apply_model

    # The evaluations plan: static bypass forward hooks of a reference model, and the strength each LoRA gets at a model call.
    evaluation = {"hooks": None, "plan": None, "sum_first": False}

    def owner(source):
        """Which LoRA an adapter the hook code applied was built from: its matrices are that LoRA's tensors."""
        return next((name for name, state in loras.items() if any(source.weights[0] is t for t in state.values())), "?")

    owners = {}

    # A conditioning dict may carry a name under "harness_label". The sampler gives every conditioning a fresh
    # uuid per run and passes the uuids of a model call along, so a call is matched to names through them.
    uuid_labels = {}
    inner_area = samplers.get_area_and_mult

    def area_and_mult(conds, x_in, timestep_in):
        if "harness_label" in conds:
            uuid_labels[conds["uuid"]] = conds["harness_label"]
        return inner_area(conds, x_in, timestep_in)

    samplers.get_area_and_mult = area_and_mult

    def applied_of(adapters):
        """The per-layer adapter sets the hook code has on the model for the caller."""
        if adapters is None:
            return []
        if hasattr(adapters, "applied"):
            return adapters.applied
        # A checkout that selects per invocation: the serialized selection, or the current job's.
        import dinkster_inference.memory_reservations as memory_reservations

        job = memory_reservations.current()
        if job is None:
            return list(adapters._serial.values())
        selection = adapters._selection.get()
        return list(selection[1].values()) if selection is not None and selection[0] is job else []

    def in_memory_job():
        try:
            import dinkster_inference.memory_reservations as memory_reservations
        except ImportError:
            return None
        return memory_reservations.current() is not None

    def copies_left(adapters):
        """Device copies the hook code still holds: per ended or running job, and outside any job."""
        if adapters is None or not hasattr(adapters, "_jobs"):
            return None
        return {"jobs_with_copies": len(adapters._jobs), "copies_outside_a_job": len(adapters._serial_weights)}

    lora_casts = {"calls": 0, "bytes": 0}
    inner_cast = mm.cast_to

    def counted_cast(weight, *a, **kw):
        out = inner_cast(weight, *a, **kw)
        if out is not weight and any(weight is matrix for matrix in lora_matrices.get(id(weight), ())):
            lora_casts["calls"] += 1
            lora_casts["bytes"] += out.numel() * out.element_size()
        return out

    mm.cast_to = counted_cast
    lora_matrices = {}

    def note_lora_matrices():
        for state in loras.values():
            for matrix in state.values():
                lora_matrices.setdefault(id(matrix), []).append(matrix)

    def apply_model(self, x, t, *a, **kw):
        adapters = getattr(self, "dynamic_hook_adapters", None)
        applied = applied_of(adapters)
        adapter_calls.clear()
        if not lora_matrices:
            note_lora_matrices()
        lora_casts["calls"], lora_casts["bytes"] = 0, 0
        record = {"sigma": float(t.flatten()[0]), "conds": list(kw.get("transformer_options", {}).get("cond_or_uncond", [])),
                  "batch": int(x.shape[0]),
                  "adapters_on_model": len(applied),
                  "multipliers": sorted({round(float(entry[1].multiplier), 6) for m in applied for entry in m.adapters}),
                  "model_is_base": self is base_model, "in_memory_job": in_memory_job(), "input": flat(x)}
        on_model = set()
        for m in applied:
            for source, adapter in (entry[:2] for entry in m.adapters):
                if id(source) not in owners:
                    owners[id(source)] = (source, owner(source))
                on_model.add((owners[id(source)][1], round(float(adapter.multiplier), 6)))
        record["loras_on_model"] = [list(pair) for pair in sorted(on_model)]
        # Unnamed conditionings are named by their role: 0 positive, 1 negative.
        record["labels"] = [uuid_labels.get(uuid, role) for uuid, role in
                            zip(kw.get("transformer_options", {}).get("uuids", record["conds"]), record["conds"])]
        # A conditioning is evaluated once per step, so its step is how many earlier calls evaluated it.
        record["label_steps"] = [sum(1 for c in calls if label in c["labels"]) for label in record["labels"]]
        injected, summed_on = [], []
        if evaluation["plan"] is not None:
            wanted = [evaluation["plan"](label, step) for label, step in zip(record["labels"], record["label_steps"])]
            if any(w != wanted[0] for w in wanted):
                raise RuntimeError("one model call carries conditionings that need different reference strengths")
            # A LoRA at zero is left off the layers altogether, as on a model without it.
            # In the order the plan names them: the first is nearest the layer, so its path is added first.
            active = [(name, strength) for name, strength in wanted[0].items() if strength != 0.0]
            if evaluation["sum_first"] and len(active) > 1:
                # One addition per layer: the LoRA paths are summed in the named order, and the sum is added to the
                # layer output. A sum of two terms does not depend on their order, so neither does this layer.
                by_module = [{id(h.module): h for h in evaluation["hooks"][name]} for name, _ in active]
                for name, strength in active:
                    for forward_hook in evaluation["hooks"][name]:
                        forward_hook.adapter.multiplier = strength
                        forward_hook.inject()  # puts the matrices on the device
                        forward_hook.eject()
                for forward_hook in evaluation["hooks"][active[0][0]]:
                    layer_adapters = [hooks_of[id(forward_hook.module)].adapter for hooks_of in by_module]

                    def summed(x, base_out, layer_adapters=layer_adapters, module=forward_hook.module):
                        paths = [type(adapter).h(adapter, x, base_out) for adapter in layer_adapters]
                        total = paths[0]
                        for path in paths[1:]:
                            total = total + path
                        if evaluation.get("groupings") is not None and not calls and len(paths) == 2:
                            evaluation["groupings"](module, base_out, paths)
                        return total

                    forward_hook.adapter.h = summed
                    forward_hook.inject()
                    injected.append(forward_hook)
                    summed_on.append(forward_hook)
            else:
                for name, strength in active:
                    for forward_hook in evaluation["hooks"][name]:
                        forward_hook.adapter.multiplier = strength
                        forward_hook.inject()
                        injected.append(forward_hook)
            record["reference_strengths"] = {name: wanted[0].get(name, 0.0) for name in evaluation["hooks"]}
            record["reference_order"] = list(wanted[0])
        try:
            out = inner_apply(self, x, t, *a, **kw)
        finally:
            # Last in, first out: each forward hook restores the forward it replaced.
            for forward_hook in reversed(injected):
                forward_hook.eject()
            for forward_hook in summed_on:
                del forward_hook.adapter.h
        record["output"] = flat(out)
        ran = {module_names.get(key) for key in adapter_calls}
        record["adapters_ran"] = len(adapter_calls)
        record["adapters_ran_are_the_lora_layers"] = ran == set(targets) if ran else None
        record["blocks_with_adapters_run"] = len({int(n.split(".")[1]) for n in ran if n})
        record["adapter_runs_per_layer"] = sorted(set(adapter_calls.values()))
        record["adapter_device_mib"] = 0 if adapters is None else adapters.device_bytes() / 2**20
        record["lora_matrix_casts"] = lora_casts["calls"]
        record["lora_matrix_cast_mib"] = lora_casts["bytes"] / 2**20
        record["torch_allocated_mib"] = torch.cuda.memory_allocated() / 2**20
        record["process_rss_mib"] = psutil.Process().memory_info().rss / 2**20
        calls.append(record)
        return out

    model_class.apply_model = apply_model

    if candidate:
        import dinkster_inference.hook_bypass as hook_bypass

        inner_call = hook_bypass._ModuleAdapters.__call__

        def counted(self, x, *a, **kw):
            adapter_calls[id(self.module)] = adapter_calls.get(id(self.module), 0) + 1
            return inner_call(self, x, *a, **kw)

        hook_bypass._ModuleAdapters.__call__ = counted

    # Loads, unloads and hook switches, each stamped with the number of model calls finished when it happened.
    def count(owner, name):
        inner = getattr(owner, name, None)
        if inner is None:
            return

        def wrapped(*a, **kw):
            events.append((name, len(calls)))
            return inner(*a, **kw)

        setattr(owner, name, wrapped)

    for name in COUNTED_PATCHER:
        count(model_patcher.ModelPatcherDynamic, name)
    for name in COUNTED_MANAGEMENT:
        count(mm, name)

    def one_call(patcher, positive, call_sigmas, call_noise, latent_image, on_step, negative=None, cfg=1.0):
        guider = samplers.CFGGuider(patcher)
        guider.inner_set_conds({"positive": positive} if negative is None else {"positive": positive, "negative": negative})
        guider.set_cfg(cfg)
        out = guider.sample(call_noise, latent_image, sampler, call_sigmas, denoise_mask=None, callback=on_step, disable_pbar=True, seed=SEED)
        return out.to(device="cpu"), guider.model_patcher

    done = {}

    def run(label, chain, negative=None, cfg=1.0, evaluations=None):
        """`chain` is one (patcher, positive, first step, last step) per sampling call; more than one call hands the state over exactly.

        `negative` is one negative conditioning for every call of the chain, or one per call.
        `evaluations` is (forward hooks per LoRA, strengths for a conditioning at a step) for a reference model
        whose bypass strengths are set before every model call.
        """
        negatives = negative if isinstance(negative, tuple) else (negative,) * len(chain)
        check_commit()
        calls.clear()
        events.clear()
        uuid_labels.clear()
        evaluation["hooks"], evaluation["plan"] = evaluations[:2] if evaluations is not None else (None, None)
        evaluation["sum_first"] = evaluations is not None and len(evaluations) > 2 and bool(evaluations[2])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_at_start = torch.cuda.memory_allocated() / 2**20
        stamps, loaded, patchers = [], [], []

        def on_step(step, x0, x, total):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            loaded.append(model.loaded_size() / 2**20)

        handoff = {}
        inverse, scaling = model_sampling.inverse_noise_scaling, model_sampling.noise_scaling

        def keep_state(sigma, latent):
            handoff["state"] = latent.clone()
            return inverse(sigma, latent)

        def take_state(sigma, call_noise, latent_image, max_denoise=False):
            return handoff["state"]

        job_scope = contextlib.nullcontext()
        if args.job:
            import dinkster_inference.memory_reservations as memory_reservations

            job_scope = memory_reservations.job()
        mode_scope = torch.inference_mode() if args.loader_path else contextlib.nullcontext()
        lora_matrices.clear()
        start = time.perf_counter()
        try:
            with mode_scope, job_scope, DevicePeak() as peak:
                part = empty
                for index, (patcher, positive, first, last) in enumerate(chain):
                    model_sampling.noise_scaling = take_state if index > 0 else scaling
                    model_sampling.inverse_noise_scaling = keep_state if index < len(chain) - 1 else inverse
                    part, used = one_call(patcher, positive, sigmas[first:last + 1], noise if index == 0 else no_noise, part, on_step,
                                          negatives[index], cfg)
                    patchers.append(used)
                torch.cuda.synchronize()
        finally:
            model_sampling.inverse_noise_scaling = inverse
            model_sampling.noise_scaling = scaling
            # The reference's device copies go back, so they are not on the device during other runs.
            for forward_hooks in (evaluation["hooks"] or {}).values():
                for forward_hook in forward_hooks:
                    forward_hook.adapter.weights = forward_hook.cpu_weights
            evaluation["hooks"], evaluation["plan"], evaluation["sum_first"] = None, None, False
        end = time.perf_counter()
        tensors = flat(part)
        torch.save(tensors, out_dir / f"latent_{label}.pt")
        step_seconds = [b - a for a, b in zip([start] + stamps[:-1], stamps)]
        total_calls = len(calls)
        placed = {}
        for name, position in events:
            where = "before_first_call" if position == 0 else "after_last_call" if position == total_calls else "between_calls"
            placed.setdefault(name, {"before_first_call": 0, "between_calls": 0, "after_last_call": 0})[where] += 1
        record = {
            "label": label, "cfg": cfg, "sampling_calls": len(chain), "call_steps": [[first, last] for _, _, first, last in chain],
            "sha256": digest(tensors), "model_calls": total_calls,
            "stays_dynamic": all(p.is_dynamic() for p in patchers), "sampled_on_loaded_model": all(c["model_is_base"] for c in calls),
            "seconds": end - start, "step_seconds": step_seconds,
            "loaded_mib_after_each_step": loaded,
            "peak_device_used_mib": peak.peak, "device_polls": peak.samples,
            "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_allocated_at_start_mib": allocated_at_start,
            "peak_adapter_device_mib": max(c["adapter_device_mib"] for c in calls),
            "model_calls_in_a_memory_job": sum(1 for c in calls if c["in_memory_job"]),
            "lora_matrix_casts": sum(c["lora_matrix_casts"] for c in calls),
            "lora_matrix_cast_mib": sum(c["lora_matrix_cast_mib"] for c in calls),
            "lora_matrices_that_are_inference_tensors": [
                sum(1 for k, m in state.items() if k.endswith(".weight") and m.is_inference()) for state in loras.values()],
            "lora_matrices": [sum(1 for k in state if k.endswith(".weight")) for state in loras.values()],
            "adapter_copies_left_after_run": copies_left(getattr(base_model, "dynamic_hook_adapters", None)),
            "process_rss_gib": psutil.Process().memory_info().rss / 2**30, "commit_fraction": check_commit(),
            "events": placed,
            "calls": [dict({k: v for k, v in c.items() if k not in ("input", "output")},
                           input_sha256=digest(c["input"]), output_sha256=digest(c["output"])) for c in calls],
        }
        if args.node_loader:
            results["node_calls"] = node_calls
        results["runs"][label] = record
        save()
        done[label] = {"latent": tensors, "calls": [dict(c) for c in calls]}
        log(label, "sampling calls", len(chain), "model calls", total_calls, "seconds", round(record["seconds"], 1),
            "device MiB", round(peak.peak), record["sha256"][:12])
        return record

    def against(label, reference, calls="index"):
        """Places a difference at the first model call whose input or output is not equal.

        `calls` pairs the model calls of the two runs by position, or by "name": the conditioning a call
        evaluates and its step, for runs that evaluate the same conditionings in another order. None compares
        the final latent only, for runs with different numbers of calls.
        """
        a, b = done[label], done[reference]
        first = None
        if calls == "name":
            def keyed(run):
                return {(tuple(str(n) for n in c["labels"]), tuple(c["label_steps"])): c for c in run["calls"]}
            ours, theirs = keyed(a), keyed(b)
            pairs = [(ours[key], theirs[key]) for key in ours if key in theirs]
            if ours.keys() != theirs.keys() or len(ours) != len(a["calls"]) or len(theirs) != len(b["calls"]):
                first = {"call": -1, "side": "the two runs do not evaluate the same conditionings", "sigma": float("nan"), "difference": []}
        elif calls == "sigma":
            # For runs of which one skips evaluations: the calls both make, by conditioning, sigma and occurrence at that sigma.
            def keyed(run):
                out = {}
                for c in run["calls"]:
                    key = (tuple(str(n) for n in c["labels"]), round(c["sigma"], 6))
                    out[key + (sum(1 for k in out if k[:2] == key),)] = c
                return out
            ours, theirs = keyed(a), keyed(b)
            pairs = [(ours[key], theirs[key]) for key in ours if key in theirs]
        elif calls == "index":
            pairs = list(zip(a["calls"], b["calls"]))
        else:
            pairs = []
        for index, (x, y) in enumerate(pairs):
            for side in ("input", "output"):
                found = compare(x[side], y[side])
                if first is None and not all(c["identical"] for c in found):
                    first = {"call": index, "side": side, "sigma": x["sigma"], "difference": found}
        latent = compare(a["latent"], b["latent"])
        entry = {"reference": reference, "identical": all(c["identical"] for c in latent), "latent": latent,
                 "model_calls": [len(a["calls"]), len(b["calls"])], "calls_paired_by": calls,
                 "same_call_order": [c["labels"] for c in a["calls"]] == [c["labels"] for c in b["calls"]],
                 "first_difference": first}
        results["comparisons"][label] = entry
        save()
        log(" ", label, "against", reference, "identical", entry["identical"], "rel", ["%.3g" % c["rel"] for c in latent],
            "first difference", None if first is None else (first["call"], first["side"]))
        return entry["identical"]

    def whole(patcher, positive=None):
        return [(patcher, cond if positive is None else positive, 0, args.steps)]

    def reference_chain(strengths):
        return [(patcher_at(strength), cond, first, last) for strength, first, last in segments_of(strengths)]

    checks = results["checks"]
    half = args.steps // 2
    chains = not args.no_chains

    if args.plan == "memory":
        run("base", whole(model))
        run("hook-1", whole(model, hooked((1.0,) * args.steps)))
        run("hook-off-on", whole(model, hooked(SCHEDULES["off-on"])))
        run("hook-on-off-on", whole(model, hooked(SCHEDULES["on-off-on"])))
        run("base-again", whole(model))
        checks["base_repeats_at_the_end"] = against("base-again", "base")
        run("static-1", whole(patcher_at(1.0)))
        checks["hook_1_equals_static_1"] = against("hook-1", "static-1")
        save()
        log("checks", json.dumps(checks, indent=1))
        log("done")
        return

    if args.plan == "frames":
        # One step, so the final latent is linear in the blended prediction: with b the result of the plain prompt
        # and l the result of the LoRA on the whole prompt, a region on the same prompt that gives the LoRA the
        # weight w on a frame ends at b + w * (l - b) there. The weight every video latent frame got is read back
        # from the three latents and compared with the intended one, which is worked out here from the frame spans
        # of the family (1, 4, 4, 4, 4 source frames per latent, repeating) and not by the library.
        import dinkster_inference.context_windows as context_windows
        import dinkster_inference.regional_conditioning as regional

        assert candidate and args.steps == 1
        video_shape, audio_shape = [tuple(part.shape) for part in empty.unbind()]
        latent_frames, middle = video_shape[2], video_shape[-1] // 2
        spans = []
        for k in range(latent_frames):
            first = spans[-1][1] if spans else 0
            spans.append((first, first + (1, 4, 4, 4, 4)[k % 5]))
        source_frames = spans[-1][1]
        assert source_frames == length, (source_frames, length)
        per_latent = [k / (latent_frames - 1) for k in range(latent_frames)]
        per_source = [j / (source_frames - 1) for j in range(source_frames)]
        from_source = [sum(per_source[a:b]) / (b - a) for a, b in spans]
        picture_left = torch.zeros(height, width)
        picture_left[:, : width // 2] = 1.0
        # the mask a video of the source's size gives: one picture per source frame, its left half at that frame's weight
        frames_left = torch.tensor(per_source).reshape(-1, 1, 1) * picture_left
        cases = {
            "latent-strengths": ({"frame_strengths": per_latent}, per_latent, False),
            "source-strengths": ({"frame_strengths": per_source}, from_source, False),
            "source-strengths-left": ({"frame_strengths": per_source, "mask": picture_left}, from_source, True),
            "source-mask-left": ({"mask": frames_left}, from_source, True),
        }
        results["frames"] = {"latent_frames": latent_frames, "source_frames": source_frames, "spans": spans, "runs": {}}
        seen = []

        def windowed(schedule, stride):
            patcher = model.clone()
            window_length = (latent_frames + 1) // 2
            handler = context_windows.IndexListContextHandler(
                context_windows.get_matching_context_schedule(schedule), context_windows.get_matching_fuse_method("pyramid"),
                context_length=window_length, context_overlap=window_length // 2, context_stride=stride, dim=2)

            def note(handler, model, x_in, conds, timestep, model_options, window_idx, window, *rest):
                audio = window.get_window_for_modality(1).index_list
                seen.append({"video": [int(i) for i in window.index_list], "frame_before": getattr(window, "causal_anchor_index", None),
                             "audio": [int(audio[0]), int(audio[-1]) + 1]})

            # the handler looks its callbacks up as transformer options hold them, under "callbacks"
            handler.callbacks.setdefault("callbacks", {}).setdefault(context_windows.IndexListCallbacks.EVALUATE_CONTEXT_WINDOWS, {}).setdefault("harness", []).append(note)
            patcher.model_options["context_handler"] = handler
            context_windows.create_prepare_sampling_wrapper(patcher)
            return patcher

        def lora_group():
            return hooks.create_hook_lora(lora, 1.0, 0.0)

        modes = {"whole": lambda: model, "overlapping": lambda: windowed("standard_static", 1), "strided": lambda: windowed("standard_uniform", 2)}
        for mode, make in modes.items():
            try:
                patcher = make()
                seen.clear()
                run(f"base-{mode}", whole(patcher))
                windows = list(seen)
                run(f"lora-{mode}", whole(patcher, hooks.set_hooks_for_conditioning(cond, lora_group())))
                b, l = done[f"base-{mode}"]["latent"], done[f"lora-{mode}"]["latent"]
                effect = (l[0] - b[0]).double()
                results["frames"]["runs"][mode] = {"windows": windows, "windows_holding_each_frame": [
                    sum(1 for w in windows if k in w["video"]) for k in range(latent_frames)], "lora_effect_per_frame": [
                    float(effect[:, :, k].norm() / b[0][:, :, k].double().norm()) for k in range(latent_frames)], "cases": {}}
                for name, (region, intended, left_only) in cases.items():
                    seen.clear()
                    record = run(f"{name}-{mode}", whole(patcher, regional.regions_over_base(cond, [dict(region, hooks=lora_group())])))
                    r = done[f"{name}-{mode}"]["latent"]
                    delta = (r[0] - b[0]).double()
                    columns = slice(0, middle) if left_only else slice(None)
                    recovered, residual = [], []
                    for k in range(latent_frames):
                        e, d = effect[:, :, k][..., columns], delta[:, :, k][..., columns]
                        recovered.append(float((d * e).sum() / (e * e).sum()))
                        residual.append(float((d - intended[k] * e).norm() / e.norm()))
                    entry = {"intended": intended, "recovered": recovered,
                             "largest_weight_error": max(abs(x - y) for x, y in zip(recovered, intended)),
                             "largest_residual": max(residual),
                             "audio_identical_to_base": bool(torch.equal(r[1], b[1])),
                             "model_calls": record["model_calls"], "same_windows": seen == windows and bool(windows) == (mode != "whole")}
                    if left_only:
                        entry["right_half_identical_to_base"] = bool(torch.equal(r[0][..., middle:], b[0][..., middle:]))
                    results["frames"]["runs"][mode]["cases"][name] = entry
                    checks[f"{name}-{mode}_frames_get_their_own_weight"] = (
                        entry["largest_weight_error"] < 1e-3 and entry["largest_residual"] < 1e-3 and entry["audio_identical_to_base"]
                        and entry["same_windows"] and entry.get("right_half_identical_to_base", True))
                    log(" ", name, mode, "weight error", "%.3g" % entry["largest_weight_error"], "residual", "%.3g" % entry["largest_residual"])
                    save()
            except Exception as error:
                checks[f"{mode}_error"] = f"{type(error).__name__}: {error}"
                log(mode, "failed", repr(error))
                save()

        # Frame weights whose count is neither the latent's frames nor the source's are refused before the model runs.
        for name, region in (("one-strength-short", {"frame_strengths": per_source[:-1]}), ("one-picture-short", {"mask": frames_left[:-1]})):
            try:
                run(f"refused-{name}", whole(model, regional.regions_over_base(cond, [dict(region, hooks=lora_group())])))
                checks[f"{name}_is_refused"] = False
            except ValueError as error:
                checks[f"{name}_is_refused"] = len(calls) == 0
                results["frames"][f"{name}_error"] = str(error)
        run("base-again", whole(model))
        checks["base_repeats_at_the_end"] = against("base-again", "base-whole")
        hooked_runs = [r for name, r in results["runs"].items() if not name.startswith("base")]
        checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
        checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters)
        checks["no_hook_patches_left"] = not model.hook_patches and not model.patches
        save()
        log("checks", json.dumps(checks, indent=1, default=str))
        log("done")
        return

    if args.plan in ("evaluations", "regional", "contracts", "order", "frame-schedule", "batched"):
        import dinkster_inference.lora as lora_module
        import dinkster_inference.lora_convert as lora_convert
        import dinkster_inference.weight_adapter as weight_adapter

        POSITIVE, NEGATIVE = 0, 1
        cfg = 2.0 if args.plan == "batched" else args.cfg
        negative = [[torch.zeros_like(c), d] for c, d in cond] if cfg > 1.0 else None
        loras["B"] = as_loaded(make_lora(SEED + 1)[0], "B")

        # The reference model is the loaded model with the library's static bypass forward hooks, which involve no
        # hook code. They are put on the layers for one model call at a time, at the strength that call is to have.
        key_map = lora_module.model_lora_keys_unet(base_model, {})
        forward_hooks = {}
        for name, state in loras.items():
            manager = weight_adapter.BypassInjectionManager()
            for key, adapter in lora_module.load_lora(lora_convert.convert_lora(dict(state)), key_map).items():
                manager.add_adapter(key, adapter, strength=0.0)
            manager.create_injections(base_model)
            forward_hooks[name] = list(manager.hooks)
            assert len(forward_hooks[name]) == len(targets), (name, len(forward_hooks[name]))
            for forward_hook in forward_hooks[name]:
                forward_hook.cpu_weights = forward_hook.adapter.weights

        def strengths_at(spec, which, step):
            return {name: strengths[step] for name, strengths in spec.get(which, {}).items() if strengths[step] != 0.0}

        def group_of(parts):
            group = hooks.HookGroup()
            for name, strengths in parts.items():
                if not any(strengths):
                    continue
                one = node_group(name) if args.node_loader else hooks.create_hook_lora(loras[name], 1.0, 0.0)
                keyframes = hooks.HookKeyframeGroup()
                for strength, start, _ in segments_of(strengths):
                    keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=0.0 if start == 0 else percent_between(start)))
                one.set_keyframes_on_hooks(keyframes)
                for hook in one.hooks:
                    group.add(hook)
            return group

        def with_hooks(conditioning, parts):
            group = group_of(parts or {})
            return hooks.set_hooks_for_conditioning(conditioning, group) if len(group) else conditioning

        def reference(label, spec):
            return run(label, whole(model), negative, cfg, evaluations=(forward_hooks, lambda which, step: strengths_at(spec, which, step)))

        def pair(label, spec):
            """`spec` gives, per conditioning, the strength of each LoRA at each step: the reference fixes it per model call, the hooks schedule it."""
            reference(f"reference-{label}", spec)
            if not candidate:
                return
            hooked_negative = None if negative is None else with_hooks(negative, spec.get(NEGATIVE))
            record = run(f"hook-{label}", whole(model, with_hooks(cond, spec.get(POSITIVE))), hooked_negative, cfg)
            checks[f"{label}_hook_equals_reference"] = against(f"hook-{label}", f"reference-{label}")
            seen, as_intended = {POSITIVE: 0, NEGATIVE: 0}, True
            for call in record["calls"]:
                for which in call["conds"]:
                    wanted = [[name, s] for name, s in sorted(strengths_at(spec, which, seen[which]).items())]
                    as_intended = as_intended and call["loras_on_model"] == wanted
                    seen[which] += 1
            checks[f"{label}_loras_on_the_model_per_call_as_intended"] = as_intended

        def everywhere(parts):
            return {POSITIVE: parts} if negative is None else {POSITIVE: parts, NEGATIVE: parts}

        steps = args.steps
        ones, zeros = (1.0,) * steps, (0.0,) * steps
        odd = tuple(1.0 if step % 2 == 0 else 0.0 for step in range(steps))
        even = tuple(1.0 - s for s in odd)
        first_half = tuple(1.0 if step < half else 0.0 for step in range(steps))
        second_half = tuple(1.0 - s for s in first_half)

        if args.plan == "batched":
            # The sampler puts conditionings in one model call when they carry the same hook group and its fit test
            # passes. On this card the test fails for two conditionings, so every earlier pass made one call per
            # conditioning. Here the fit test is made to pass ("batching on"), which leaves the grouping by hook group
            # to the library: one group on both conditionings must give one call for both, and groups that differ
            # must still give one call each.
            assert candidate
            patcher_class = model_patcher.ModelPatcherDynamic
            library_free = patcher_class.get_free_memory

            def batching(on):
                patcher_class.get_free_memory = (lambda self, device: float("inf")) if on else library_free

            def both_in_every_call(label):
                record = results["runs"][label]
                return record["model_calls"] == steps and all(sorted(c["conds"]) == [0, 1] and c["batch"] == 2 for c in record["calls"])

            def one_in_every_call(label):
                record = results["runs"][label]
                return record["model_calls"] == 2 * steps and all(len(c["conds"]) == 1 and c["batch"] == 1 for c in record["calls"])

            def shared(label, parts):
                """One hook group on both conditionings. The reference fixes the same strengths per call, also batched."""
                spec = everywhere(parts)
                group = group_of(parts)
                batching(True)
                try:
                    reference(f"reference-{label}", spec)
                    record = run(f"hook-{label}", whole(model, hooks.set_hooks_for_conditioning(cond, group)),
                                 hooks.set_hooks_for_conditioning(negative, group), cfg)
                finally:
                    batching(False)
                checks[f"{label}_hook_equals_reference"] = against(f"hook-{label}", f"reference-{label}")
                checks[f"{label}_every_hook_call_carries_both_conditionings"] = both_in_every_call(f"hook-{label}")
                checks[f"{label}_every_reference_call_carries_both_conditionings"] = both_in_every_call(f"reference-{label}")
                checks[f"{label}_loras_on_the_model_per_call_as_intended"] = all(
                    call["loras_on_model"] == [[name, s] for name, s in sorted(strengths_at(spec, POSITIVE, step).items())]
                    for step, call in enumerate(record["calls"]))
                save()

            def separate(label, spec):
                """Hook groups that differ between the conditionings, batching on. The reference runs with the library's
                own fit test, one call per conditioning, since one reference call cannot carry two strengths."""
                reference(f"reference-{label}", spec)
                batching(True)
                try:
                    record = run(f"hook-{label}", whole(model, with_hooks(cond, spec.get(POSITIVE))), with_hooks(negative, spec.get(NEGATIVE)), cfg)
                finally:
                    batching(False)
                checks[f"{label}_hook_equals_reference"] = against(f"hook-{label}", f"reference-{label}", calls="name")
                checks[f"{label}_no_hook_call_carries_both_conditionings"] = one_in_every_call(f"hook-{label}")
                checks[f"{label}_reference_makes_one_call_per_conditioning"] = one_in_every_call(f"reference-{label}")
                seen, as_intended = {POSITIVE: 0, NEGATIVE: 0}, True
                for call in record["calls"]:
                    for which in call["conds"]:
                        wanted = [[name, s] for name, s in sorted(strengths_at(spec, which, seen[which]).items())]
                        as_intended = as_intended and call["loras_on_model"] == wanted
                        seen[which] += 1
                checks[f"{label}_loras_on_the_model_per_call_as_intended"] = as_intended
                save()

            on_off, off_on = SCHEDULES["on-off"], SCHEDULES["off-on"]
            batching(True)
            try:
                run("base", whole(model), negative, cfg)
            finally:
                batching(False)
            checks["base_carries_both_conditionings_in_every_call"] = both_in_every_call("base")
            run("base-one-call-per-conditioning", whole(model), negative, cfg)
            checks["library_alone_makes_one_call_per_conditioning_on_this_card"] = one_in_every_call("base-one-call-per-conditioning")
            against("base", "base-one-call-per-conditioning", calls=None)
            results["observations"] = {"batched_base_against_one_call_per_conditioning": results["comparisons"]["base"]}

            shared("both-A-1", {"A": ones})
            shared("both-A-on-off", {"A": on_off})
            shared("both-A-off-on", {"A": off_on})
            shared("both-A-three-strengths", {"A": SCHEDULES["three-strengths"]})
            shared("both-A-then-B", {"A": first_half, "B": second_half})
            checks["both-A-on-off_differs_from_no_lora"] = results["runs"]["hook-both-A-on-off"]["sha256"] != results["runs"]["base"]["sha256"]

            # The same schedule as two separate groups: not one call, since the sampler groups by the group itself.
            separate("separate-groups-A-on-off", everywhere({"A": on_off}))
            separate("positive-A-on-off-negative-A-off-on", {POSITIVE: {"A": on_off}, NEGATIVE: {"A": off_on}})
            separate("positive-A-three-strengths-negative-A-1", {POSITIVE: {"A": SCHEDULES["three-strengths"]}, NEGATIVE: {"A": ones}})
            separate("positive-only-A-off-on", {POSITIVE: {"A": off_on}})
            separate("crossed-alternating", {POSITIVE: {"A": odd, "B": even}, NEGATIVE: {"A": even, "B": odd}})

            batching(True)
            try:
                run("base-again", whole(model), negative, cfg)
            finally:
                batching(False)
            checks["base_repeats_at_the_end"] = against("base-again", "base")
            modules = list(base_model.modules())
            checks["no_forward_hook_left_on_a_layer"] = all(
                getattr(f, "__self__", None) is m and getattr(f, "__func__", None) is type(m).forward
                for m in modules if "forward" in m.__dict__ for f in (m.__dict__["forward"],))
            hooked_runs = [r for name, r in results["runs"].items() if name.startswith("hook-")]
            checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
            checks["no_load_or_unload_between_model_calls"] = all(
                r["events"].get(name, {}).get("between_calls", 0) == 0 for r in hooked_runs
                for name in COUNTED_PATCHER + COUNTED_MANAGEMENT if name not in ("patch_hooks", "unpatch_hooks", "clean_hooks"))
            checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters)
            checks["no_hook_patches_left"] = not model.hook_patches and not model.patches
            save()
            log("checks", json.dumps(checks, indent=1, default=str))
            log("done")
            return

        if args.plan == "order":
            # The reference model only, so this runs on any checkout: the same two LoRAs at strength one on every
            # call. "one-after-the-other" adds each path to the layer output in turn, as stacked bypass LoRAs do.
            # "one-sum" adds the paths to each other first. If the orders differ only by how the additions round,
            # the two orders of "one-sum" are the same number for number, since a + b equals b + a exactly.
            #
            # The first model call of a run starts from the same latent in every run. The first LoRA layers to run on
            # that call have their input and output digested, in the order the layers run, and the outputs of the
            # first and the last layer to run are kept: where two runs first differ, and by how much there and at the end.
            TRACED_LAYER_RUNS = 16
            trace = {"layers": None, "first": None, "last": None}
            traces = {}

            def exact_digest(t):
                t = t.detach().contiguous()
                bits = t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t.to(torch.float32)
                return hashlib.sha256(bits.cpu().numpy().tobytes()).hexdigest()

            def traced(module, inputs, output):
                if trace["layers"] is None or calls:
                    return
                name = module_names[id(module)]
                if len(trace["layers"]) < TRACED_LAYER_RUNS:
                    trace["layers"].append({"layer": name, "dtype": str(output.dtype),
                                            "input_sha256": exact_digest(inputs[0]), "output_sha256": exact_digest(output)})
                kept = (name, output.detach().clone())
                trace["first"] = trace["first"] or kept
                trace["last"] = kept

            for name, module in base_model.diffusion_model.named_modules():
                if name in targets:
                    module.register_forward_hook(traced)

            def stacked(label, order, sum_first):
                spec = dict.fromkeys(order, 1.0)
                trace.update(layers=[], first=None, last=None)
                record = run(label, whole(model), negative, cfg, evaluations=(forward_hooks, lambda name, step: dict(spec), sum_first))
                traces[label] = {"layers": trace["layers"], "first": (trace["first"][0], trace["first"][1].cpu()),
                                 "last": (trace["last"][0], trace["last"][1].cpu())}
                trace.update(layers=None, first=None, last=None)
                return record

            # Significant bits of each compute dtype: the last place of a value m * 2**e, 0.5 <= m < 1, is 2**(e - bits).
            SIGNIFICANT_BITS = {torch.bfloat16: 8, torch.float16: 11, torch.float32: 24}

            def difference(x, y, largest_term=None):
                """Two CPU tensors of one dtype: how many elements differ, the relative norm of the difference, and the
                difference in last places of the larger of the two values, or of `largest_term` where that is larger:
                the size of the terms a sum was made of, which is what its rounding scales with when they cancel."""
                wide = torch.float64 if x.dtype == torch.float32 else torch.float32  # holds these values and differences exactly
                xd, yd = x.to(wide), y.to(wide)
                d = (xd - yd).abs()
                out = {"dtype": str(x.dtype), "elements": x.numel(), "different_elements": int((d != 0).sum()),
                       "rel": float(torch.linalg.vector_norm(d.double()) / torch.linalg.vector_norm(yd.double()))}
                bits = SIGNIFICANT_BITS.get(x.dtype)
                if bits is not None:
                    size = torch.maximum(xd.abs(), yd.abs())
                    if largest_term is not None:
                        size = torch.maximum(size, largest_term.to(wide))
                    exponent = torch.frexp(size)[1]
                    in_last_places = torch.ldexp(d, bits - exponent)
                    out["largest_difference_in_last_places"] = float(in_last_places.max())
                    out["different_elements_by_last_places"] = {
                        "at most 1": int(((in_last_places > 0) & (in_last_places <= 1)).sum()),
                        "over 1 to 2": int(((in_last_places > 1) & (in_last_places <= 2)).sum()),
                        "over 2": int((in_last_places > 2).sum())}
                return out

            def layer_difference(label, reference):
                a, b = traces[label], traces[reference]
                pairs = list(zip(a["layers"], b["layers"]))
                differing = [i for i, (x, y) in enumerate(pairs) if x["output_sha256"] != y["output_sha256"]]
                same_input = [i for i in differing if pairs[i][0]["input_sha256"] == pairs[i][1]["input_sha256"]]
                out = {"layer_runs": [len(a["layers"]), len(b["layers"])],
                       "same_layers_in_the_same_order": [x["layer"] for x in a["layers"]] == [x["layer"] for x in b["layers"]],
                       "layer_runs_with_a_different_output": len(differing),
                       "first_layer_run_with_a_different_output": differing[0] if differing else None,
                       "layer_runs_with_the_same_input_and_a_different_output": same_input}
                for which in ("first", "last"):
                    (name, x), (other, y) = a[which], b[which]
                    out[f"{which}_layer_to_run"] = dict(difference(x, y), layer=name, same_layer=name == other)
                return out

            # In the one-sum run a layer has its base output and both LoRA paths at hand, so the three ways to add
            # them are compared on one input, where no earlier layer can have made them differ: on the first eight
            # layer runs of the first model call and every 25th after.
            grouping = {"runs": 0, "layers": []}

            def groupings(module, base_out, paths):
                index = grouping["runs"]
                grouping["runs"] += 1
                if index >= 8 and index % 25:
                    return
                entry = {"layer_run": index, "layer": module_names[id(module)]}
                try:
                    base, first, second = base_out.detach(), paths[0].detach(), paths[1].detach()
                    a_b = ((base + first) + second).cpu()
                    b_a = ((base + second) + first).cpu()
                    one = (base + (first + second)).cpu()
                    largest_term = torch.maximum(torch.maximum(base.abs(), first.abs()), second.abs()).cpu()
                except torch.OutOfMemoryError:
                    entry["skipped"] = "out of device memory"
                    grouping["layers"].append(entry)
                    return
                entry["B-A against A-B"] = difference(b_a, a_b, largest_term)
                entry["one sum against A-B"] = difference(one, a_b, largest_term)
                if index < 8:
                    entry["sha256"] = {"A-B": exact_digest(a_b), "B-A": exact_digest(b_a), "one sum": exact_digest(one)}
                grouping["layers"].append(entry)

            run("base", whole(model), negative, cfg)
            stacked("one-after-the-other-A-B", ("A", "B"), False)
            stacked("one-after-the-other-B-A", ("B", "A"), False)
            evaluation["groupings"] = groupings
            try:
                stacked("one-sum-A-B", ("A", "B"), True)
            finally:
                evaluation["groupings"] = None
            stacked("one-sum-B-A", ("B", "A"), True)
            checks["one_sum_is_the_same_in_both_orders"] = against("one-sum-B-A", "one-sum-A-B")
            checks["note_one_after_the_other_is_the_same_in_both_orders"] = against("one-after-the-other-B-A", "one-after-the-other-A-B")
            checks["note_one_sum_equals_one_after_the_other_A_B"] = against("one-sum-A-B", "one-after-the-other-A-B")
            results["comparisons"]["one-sum-A-B against one-after-the-other-A-B"] = results["comparisons"]["one-sum-A-B"]
            checks["note_one_sum_equals_one_after_the_other_B_A"] = against("one-sum-A-B", "one-after-the-other-B-A")
            checks["both_loras_reach_the_result"] = results["runs"]["one-sum-A-B"]["sha256"] != results["runs"]["base"]["sha256"]
            results["layer_trace"] = {f"{label} against {reference}": layer_difference(label, reference) for label, reference in (
                ("one-after-the-other-B-A", "one-after-the-other-A-B"), ("one-sum-A-B", "one-after-the-other-A-B"),
                ("one-sum-B-A", "one-sum-A-B"))}
            orders = results["layer_trace"]["one-after-the-other-B-A against one-after-the-other-A-B"]
            first = orders["first_layer_to_run"]
            # The orders part ways at a layer that got the same input in both, by at most a few last places.
            checks["orders_first_differ_at_a_layer_run_with_the_same_input"] = (
                orders["first_layer_run_with_a_different_output"] is not None
                and orders["first_layer_run_with_a_different_output"] in orders["layer_runs_with_the_same_input_and_a_different_output"])
            checks["note_orders_first_lora_layer_largest_difference_in_last_places"] = first.get("largest_difference_in_last_places")
            checks["note_orders_first_lora_layer_rel"] = first["rel"]
            checks["note_orders_last_lora_layer_rel"] = orders["last_layer_to_run"]["rel"]
            checks["one_sum_layers_are_the_same_in_both_orders"] = (
                results["layer_trace"]["one-sum-B-A against one-sum-A-B"]["layer_runs_with_a_different_output"] == 0)
            # The three ways to add base output and paths, computed beside the one-sum run on each sampled layer.
            results["layer_groupings"] = {"layer_runs_on_the_first_model_call": grouping["runs"], "layers": grouping["layers"]}
            compared = [layer for layer in grouping["layers"] if "skipped" not in layer]
            digested = [layer for layer in compared if "sha256" in layer]
            # The sums computed beside the run are the sums the runs make: the one-sum layer outputs of this run, and
            # the layer outputs of each stacked run wherever that run gave the layer the input this run gave it.
            one_sum_layers = traces["one-sum-A-B"]["layers"]
            checks["computed_one_sum_is_the_layer_output_of_the_one_sum_run"] = bool(digested) and all(
                layer["sha256"]["one sum"] == one_sum_layers[layer["layer_run"]]["output_sha256"] for layer in digested)
            for order in ("A-B", "B-A"):
                stacked_layers = traces[f"one-after-the-other-{order}"]["layers"]
                same_input = [layer for layer in digested
                              if stacked_layers[layer["layer_run"]]["input_sha256"] == one_sum_layers[layer["layer_run"]]["input_sha256"]]
                checks[f"computed_{order}_is_the_layer_output_of_the_stacked_run_on_the_same_input"] = bool(same_input) and all(
                    layer["sha256"][order] == stacked_layers[layer["layer_run"]]["output_sha256"] for layer in same_input)
                checks[f"note_layers_with_the_same_input_as_the_stacked_run_{order}"] = [
                    [layer["layer_run"], layer["layer"], layer["B-A against A-B"]["dtype"]] for layer in same_input]
            largest = [layer[pair].get("largest_difference_in_last_places") for layer in compared for pair in ("B-A against A-B", "one sum against A-B")]
            checks["note_layers_compared_on_one_input"] = len(compared)
            checks["note_largest_difference_between_groupings_on_one_input_in_last_places_of_the_largest_term"] = (
                max(largest) if largest and None not in largest else None)
            checks["note_largest_rel_between_orders_on_one_input"] = max((layer["B-A against A-B"]["rel"] for layer in compared), default=None)
            run("base-again", whole(model), negative, cfg)
            checks["base_repeats_at_the_end"] = against("base-again", "base")
            save()
            log("checks", json.dumps(checks, indent=1, default=str))
            log("done")
            return

        if args.plan in ("regional", "contracts", "frame-schedule"):
            import dinkster_inference.utils as utils

            def named(conditioning, name):
                return [[c, dict(d, harness_label=name)] for c, d in conditioning]

            # The sampler resolves a conditioning mask against the packed latent, video then audio, so the masks
            # are built there: a weight per video latent element, and the audio left to the base conditioning.
            video_shape, audio_shape = [tuple(part.shape) for part in empty.unbind()]

            def packed_mask(fill, audio=0.0):
                video = torch.zeros(video_shape)
                fill(video)
                packed, _ = utils.pack_latents([video, torch.full(audio_shape, audio)])
                return packed[0, 0]

            middle = video_shape[-1] // 2
            masks = {
                "full": torch.ones_like(packed_mask(lambda v: None)),
                "zero": packed_mask(lambda v: None),
                "left": packed_mask(lambda v: v[..., :middle].fill_(1.0)),
                "right": packed_mask(lambda v: v[..., middle:].fill_(1.0)),
                "quarter": packed_mask(lambda v: v.fill_(0.25)),
            }
            results["masks"] = {name: {"elements": mask.numel(), "sum": float(mask.sum())} for name, mask in masks.items()}
            if negative is not None:
                negative = named(negative, "negative")

            def conditionings(regions, shared, with_loras):
                """The library calls the conditioning nodes make: each region is the prompt with a mask and its own
                LoRAs, and the base prompt is the default conditioning that takes what the masks leave.
                `shared` LoRAs go on every conditioning first, as one hook group, and a region's are added after."""
                group = group_of(shared or {}) if with_loras else hooks.HookGroup()
                everywhere_group = group if len(group) else None

                def start(conditioning, name):
                    return hooks.set_hooks_for_conditioning(named(conditioning, name), everywhere_group)

                added, declared = [], []
                for name, mask, parts in regions:
                    own = group_of(parts or {}) if with_loras else hooks.HookGroup()
                    if isinstance(mask, dict):
                        # a region given as the library call takes it, with frame strengths
                        declared.append(dict(mask, conditioning=named(cond, name), hooks=own if len(own) else None))
                        continue
                    added.append(hooks.set_conds_props([start(cond, name)], 1.0, "default", mask=mask if torch.is_tensor(mask) else masks[mask],
                                                       hooks=own if len(own) else None)[0])
                if declared:
                    assert not added
                    positive = regional.regions_over_base(named(cond, "base"), declared, shared_hooks=everywhere_group)
                else:
                    positive = hooks.set_default_conds_and_combine([hooks.combine_conditioning(added)], [start(cond, "base")])[0]
                return positive, None if negative is None else hooks.set_hooks_for_conditioning(negative, everywhere_group)

            def pair_regional(label, regions, shared=None):
                """Reference: the same masked conditionings without hooks, the LoRAs put on per model call by name."""
                spec = {name: dict(shared or {}, **(parts or {})) for name, _, parts in regions}
                spec["base"] = dict(shared or {})
                spec["negative"] = dict(shared or {})
                positive, plain_negative = conditionings(regions, shared, False)
                run(f"reference-{label}", whole(model, positive), plain_negative, cfg,
                    evaluations=(forward_hooks, lambda name, step: strengths_at(spec, name, step)))
                if not candidate:
                    return
                positive, hooked_negative = conditionings(regions, shared, True)
                record = run(f"hook-{label}", whole(model, positive), hooked_negative, cfg)
                checks[f"{label}_hook_equals_reference"] = against(f"hook-{label}", f"reference-{label}", calls="name")
                checks[f"{label}_loras_on_the_model_per_call_as_intended"] = all(
                    call["loras_on_model"] == [[lora_name, s] for lora_name, s in sorted(strengths_at(spec, name, step).items())]
                    for call in record["calls"] for name, step in zip(call["labels"], call["label_steps"]))
                checks[f"{label}_conditionings_per_step"] = sorted({str(name) for call in record["calls"] for name in call["labels"]})
                checks[f"{label}_one_conditioning_per_model_call"] = all(call["batch"] == 1 for call in record["calls"])

            off_on = SCHEDULES["off-on"]
            if args.plan in ("contracts", "frame-schedule"):
                import dinkster_inference.context_windows as context_windows
                import dinkster_inference.regional_conditioning as regional

                library_drop, library_share = regional.drop_unweighted, regional.share_evaluations

                def skipping(on):
                    """Off: every conditioning is evaluated at every model evaluation, as without the candidate's two skips."""
                    regional.drop_unweighted = library_drop if on else (lambda hooked_to_run: None)
                    regional.share_evaluations = library_share if on else (lambda hooked_to_run: regional.SharedEvaluations())

                def case(label, regions, shared=None, reference_regions=None, reference_too=True, every_call=True, patcher=None, per_step=1):
                    """`hook-<label>` is the candidate as it runs. `hook-<label>-every-call` is the same conditionings with no
                    evaluation skipped. `reference-<label>` has no hook code and no skipping: the LoRAs are put on per model
                    call by conditioning name, on `reference_regions` when the reference builds its masks another way."""
                    patcher = model if patcher is None else patcher
                    spec = {name: dict(shared or {}, **(parts or {})) for name, _, parts in regions}
                    spec["base"] = dict(shared or {})
                    spec["negative"] = dict(shared or {})
                    skipping(False)
                    try:
                        if reference_too:
                            positive, plain_negative = conditionings(reference_regions or regions, shared, False)
                            run(f"reference-{label}", whole(patcher, positive), plain_negative, cfg,
                                evaluations=(forward_hooks, lambda name, step: strengths_at(spec, name, min(step // per_step, steps - 1))))
                        if every_call:
                            positive, hooked_negative = conditionings(regions, shared, True)
                            run(f"hook-{label}-every-call", whole(patcher, positive), hooked_negative, cfg)
                    finally:
                        skipping(True)
                    positive, hooked_negative = conditionings(regions, shared, True)
                    record = run(f"hook-{label}", whole(patcher, positive), hooked_negative, cfg)
                    counts = {"hook": record["model_calls"]}
                    if reference_too:
                        checks[f"{label}_hook_equals_reference"] = against(f"hook-{label}", f"reference-{label}", calls="sigma")
                        results["comparisons"][f"hook-{label} against its reference"] = results["comparisons"][f"hook-{label}"]
                        counts["reference"] = results["runs"][f"reference-{label}"]["model_calls"]
                    if every_call:
                        checks[f"{label}_hook_equals_the_run_with_every_evaluation"] = against(f"hook-{label}", f"hook-{label}-every-call", calls="sigma")
                        counts["every_call"] = results["runs"][f"hook-{label}-every-call"]["model_calls"]
                    checks[f"{label}_model_calls"] = counts
                    checks[f"{label}_conditionings_evaluated"] = sorted({str(name) for call in record["calls"] for name in call["labels"]})
                    save()
                    return record

                per_evaluation = 1 if negative is None else 2  # model calls a plain prompt costs per model evaluation
                run("base", whole(model), negative, cfg)

                def finish():
                    run("base-again", whole(model), negative, cfg)
                    checks["base_repeats_at_the_end"] = against("base-again", "base")
                    modules = list(base_model.modules())
                    checks["no_forward_hook_left_on_a_layer"] = all(
                        getattr(f, "__self__", None) is m and getattr(f, "__func__", None) is type(m).forward
                        for m in modules if "forward" in m.__dict__ for f in (m.__dict__["forward"],))
                    hooked_runs = [r for name, r in results["runs"].items() if name.startswith("hook-")]
                    checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
                    checks["no_load_or_unload_between_model_calls"] = all(
                        r["events"].get(name, {}).get("between_calls", 0) == 0 for r in hooked_runs
                        for name in COUNTED_PATCHER + COUNTED_MANAGEMENT if name not in ("patch_hooks", "unpatch_hooks", "clean_hooks"))
                    checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters)
                    checks["no_hook_patches_left"] = not model.hook_patches and not model.patches
                    save()
                    log("checks", json.dumps(checks, indent=1, default=str))
                    log("done")

                if args.plan == "frame-schedule":
                    # A region on the base prompt weighted per source frame, its LoRA off for three steps and then on.
                    # The weights are sixteenths, so the mean over the source frames of a latent is the same number
                    # however it is summed. The reference of the run without windows builds the weight of every
                    # latent element itself, from the frame spans of the family; the windowed reference declares the
                    # same frame strengths, since a weight per packed element has no frames a window could cut.
                    latent_frames = video_shape[2]
                    spans = []
                    for k in range(latent_frames):
                        first = spans[-1][1] if spans else 0
                        spans.append((first, first + (1, 4, 4, 4, 4)[k % 5]))
                    source_frames = spans[-1][1]
                    per_source = [round(16 * j / (source_frames - 1)) / 16 for j in range(source_frames)]
                    from_source = [sum(per_source[a:b]) / (b - a) for a, b in spans]
                    results["frame_schedule"] = {"spans": spans, "per_source": per_source, "per_latent": from_source}

                    def ramp(video):
                        for k, weight in enumerate(from_source):
                            video[:, :, k] = weight

                    declared_ramp = {"frame_strengths": per_source}
                    record = case("ramp-A-off-on", [("ramp", declared_ramp, {"A": off_on})], reference_regions=[("ramp", packed_mask(ramp), {"A": off_on})])
                    checks["ramp-A-off-on_skips_the_three_steps_at_zero"] = record["model_calls"] == steps * per_evaluation + half
                    checks["ramp-A-off-on_differs_from_no_lora"] = results["runs"]["hook-ramp-A-off-on"]["sha256"] != results["runs"]["base"]["sha256"]

                    window_length = (latent_frames + 1) // 2
                    windowed = model.clone()
                    handler = context_windows.IndexListContextHandler(
                        context_windows.get_matching_context_schedule("standard_static"), context_windows.get_matching_fuse_method("pyramid"),
                        context_length=window_length, context_overlap=window_length // 2, dim=2)
                    windowed.model_options["context_handler"] = handler
                    context_windows.create_prepare_sampling_wrapper(windowed)
                    window_lists = [[int(i) for i in w] for w in handler.context_schedule.func(latent_frames, handler, {})]
                    results["context_windows"] = {"latent_frames": latent_frames, "context_length": window_length,
                                                  "context_overlap": window_length // 2, "windows": window_lists}
                    run("base-windows", whole(windowed), negative, cfg)
                    record = case("windows-ramp-A-off-on", [("ramp", declared_ramp, {"A": off_on})], patcher=windowed, per_step=len(window_lists))
                    counts = checks["windows-ramp-A-off-on_model_calls"]
                    # the first latent frame has weight zero and is alone in no window, so every window evaluates the region once its LoRA is on
                    checks["windows-ramp-A-off-on_skips_the_three_steps_at_zero"] = (
                        counts["hook"] == len(window_lists) * (steps * per_evaluation + half))
                    checks["windows-ramp-A-off-on_differs_from_no_lora"] = (
                        results["runs"]["hook-windows-ramp-A-off-on"]["sha256"] != results["runs"]["base-windows"]["sha256"])
                    finish()
                    return

                # A region without weight is not evaluated: the run is the one without any region.
                record = case("zero-A", [("region", "zero", {"A": ones})], reference_too=False)
                checks["zero-A_equals_no_lora"] = against("hook-zero-A", "base", calls=None)
                checks["zero-A_makes_the_calls_of_a_plain_prompt"] = record["model_calls"] == steps * per_evaluation

                # A region on the base prompt whose LoRA is at zero for three steps: those steps evaluate the prompt once.
                record = case("quarter-A-off-on", [("quarter", "quarter", {"A": off_on})])
                checks["quarter-A-off-on_skips_the_three_steps_at_zero"] = record["model_calls"] == steps * per_evaluation + half

                # The same with a LoRA shared by every conditioning: region and base carry it alike while the region's own is at zero.
                record = case("shared-A-left-B-off-on", [("left", "left", {"B": off_on})], shared={"A": ones})
                checks["shared-A-left-B-off-on_skips_the_three_steps_at_zero"] = record["model_calls"] == steps * per_evaluation + half

                # Masks in picture coordinates, mapped by the library; the reference builds the packed weights itself.
                frame_height, frame_width = video_shape[-2] * 16, video_shape[-1] * 16
                picture_left = torch.zeros(1, frame_height, frame_width)
                picture_left[..., : frame_width // 2] = 1.0
                case("picture-left-A", [("left", picture_left, {"A": ones})], reference_regions=[("left", "left", {"A": ones})], every_call=False)

                # A region over the first seven source frames: the first two video latents whole and half of the third,
                # by the frame spans of the family (1, 4, 4, 4, 4 source frames per latent, repeating).
                source_frames = base_model.latent_frame_starts(video_shape[2])[-1]
                results["source_frames"] = source_frames
                first_frames = torch.zeros(source_frames, video_shape[-2], video_shape[-1])
                first_frames[:7] = 1.0

                def first_latents(video):
                    video[:, :, :2] = 1.0
                    video[:, :, 2] = 0.5

                case("frames-A", [("frames", first_frames, {"A": ones})], reference_regions=[("frames", packed_mask(first_latents), {"A": ones})],
                     every_call=False)

                # Fractional regions that overlap: 0.5 everywhere under A, and 0.75 left with 0.25 right under B.
                picture_half = torch.full((1, frame_height, frame_width), 0.5)
                picture_uneven = torch.full((1, frame_height, frame_width), 0.25)
                picture_uneven[..., : frame_width // 2] = 0.75

                def uneven(video):
                    video.fill_(0.25)
                    video[..., :middle] = 0.75

                case("overlap-A-B", [("half", picture_half, {"A": ones}), ("uneven", picture_uneven, {"B": ones})],
                     reference_regions=[("half", packed_mask(lambda v: v.fill_(0.5)), {"A": ones}), ("uneven", packed_mask(uneven), {"B": ones})],
                     every_call=False)

                # Context windows: two windows per model evaluation, and the region lies in the first one only.
                try:
                    window_length = (video_shape[2] + 1) // 2
                    windowed = model.clone()
                    windowed.model_options["context_handler"] = context_windows.IndexListContextHandler(
                        context_windows.get_matching_context_schedule("standard_static"), context_windows.get_matching_fuse_method("pyramid"),
                        context_length=window_length, context_overlap=1, dim=2)
                    context_windows.create_prepare_sampling_wrapper(windowed)
                    results["context_windows"] = {"latent_frames": video_shape[2], "context_length": window_length, "context_overlap": 1}
                    record = case("windows-frames-A", [("frames", first_frames, {"A": ones})], patcher=windowed, per_step=2)
                    counts = checks["windows-frames-A_model_calls"]
                    checks["windows-frames-A_skips_the_region_outside_its_window"] = counts["hook"] < counts["every_call"]
                except Exception as error:
                    checks["windows_error"] = f"{type(error).__name__}: {error}"
                    log("windows failed", repr(error))
                    skipping(True)
                save()
                finish()
                return
            run("base", whole(model), negative, cfg)
            run("static-A-1", whole(patcher_at(1.0)), negative, cfg)
            checks["static_A_differs_from_no_lora"] = results["runs"]["static-A-1"]["sha256"] != results["runs"]["base"]["sha256"]

            # Two LoRAs on the model in the same call, on every conditioning, in stack order.
            def stack(label, parts, reference_too=True):
                spec = {0: parts, 1: parts if negative is not None else {}, "negative": parts}
                if reference_too:
                    run(f"reference-{label}", whole(model), negative, cfg,
                        evaluations=(forward_hooks, lambda name, step: strengths_at(spec, name, step)))
                if not candidate:
                    return
                group = group_of(parts)
                run(f"hook-{label}", whole(model, hooks.set_hooks_for_conditioning(cond, group)),
                    None if negative is None else hooks.set_hooks_for_conditioning(negative, group), cfg)

            stack("stack-A-B", {"A": ones, "B": ones})
            stack("stack-A-B-off-on", {"A": ones, "B": off_on})
            stack("stack-B-A", {"B": ones, "A": ones})
            if candidate:
                checks["stack-A-B_hook_equals_reference"] = against("hook-stack-A-B", "reference-stack-A-B", calls="name")
                checks["stack-A-B-off-on_hook_equals_reference"] = against("hook-stack-A-B-off-on", "reference-stack-A-B-off-on", calls="name")
                checks["stack_differs_from_A_alone"] = results["runs"]["hook-stack-A-B"]["sha256"] != results["runs"]["static-A-1"]["sha256"]
                # The same two LoRAs in the other order: equal to its own reference, and whether the order reaches the result.
                checks["stack-B-A_hook_equals_reference"] = against("hook-stack-B-A", "reference-stack-B-A", calls="name")
                results["comparisons"]["hook-stack-B-A against its own order"] = results["comparisons"]["hook-stack-B-A"]
                checks["stack_in_the_other_order_equals_reference_A_B"] = against("hook-stack-B-A", "reference-stack-A-B", calls="name")
                checks["stack_both_loras_on_every_call"] = all(
                    call["loras_on_model"] == [["A", 1.0], ["B", 1.0]] for call in results["runs"]["hook-stack-A-B"]["calls"])
                save()

                # What a region must give with no reference machinery: a mask of ones leaves nothing to the base
                # prompt, so the region's LoRA acts everywhere, and a mask of zeros leaves everything to it.
                positive, hooked_negative = conditionings([("region", "full", {"A": ones})], None, True)
                run("hook-region-everything-A", whole(model, positive), hooked_negative, cfg)
                positive, hooked_negative = conditionings([("region", "zero", {"A": ones})], None, True)
                run("hook-region-nothing-A", whole(model, positive), hooked_negative, cfg)
                if negative is None:
                    checks["region_of_ones_equals_static_A"] = against("hook-region-everything-A", "static-A-1", calls=None)
                else:
                    # A static LoRA changes the negative conditioning too, so here the region of ones only has to differ.
                    checks["region_of_ones_differs_from_no_lora"] = results["runs"]["hook-region-everything-A"]["sha256"] != results["runs"]["base"]["sha256"]
                checks["region_of_zeros_equals_no_lora"] = against("hook-region-nothing-A", "base", calls=None)
                save()

            pair_regional("left-A", [("left", "left", {"A": ones})])
            pair_regional("quarter-A-off-on", [("quarter", "quarter", {"A": off_on})])
            pair_regional("left-A-right-B", [("left", "left", {"A": ones}), ("right", "right", {"B": ones})])
            pair_regional("shared-A-left-B", [("left", "left", {"B": ones})], shared={"A": ones})
            pair_regional("shared-A-off-on-left-B", [("left", "left", {"B": ones})], shared={"A": off_on})

            # The library's static bypass loader applied twice, as two bypass loader nodes in a row do: whether
            # its second LoRA adds to the first.
            try:
                twice, _ = sd.load_bypass_lora_for_models(patcher_at(1.0), None, loras["B"], 1.0, 0.0)
                run("static-bypass-A-then-B", whole(twice), negative, cfg)
                run("reference-B-1", whole(model), negative, cfg, evaluations=(forward_hooks, lambda name, step: {"B": 1.0}))
                checks["static_bypass_loader_twice_equals_reference_stack_A_B"] = against(
                    "static-bypass-A-then-B", "reference-stack-A-B", calls="name")
                results["comparisons"]["static-bypass-A-then-B against the stack"] = results["comparisons"]["static-bypass-A-then-B"]
                checks["static_bypass_loader_twice_equals_B_alone"] = against("static-bypass-A-then-B", "reference-B-1", calls="name")
            except Exception as error:
                checks["static_bypass_loader_twice_error"] = f"{type(error).__name__}: {error}"
            save()

            run("base-again", whole(model), negative, cfg)
            checks["base_repeats_at_the_end"] = against("base-again", "base")
            distinct = {r["sha256"] for name, r in results["runs"].items() if name.startswith("reference-")}
            checks["every_reference_has_its_own_latent"] = len(distinct) == sum(1 for name in results["runs"] if name.startswith("reference-"))
            modules = list(base_model.modules())
            checks["no_forward_hook_left_on_a_layer"] = all(
                getattr(f, "__self__", None) is m and getattr(f, "__func__", None) is type(m).forward
                for m in modules if "forward" in m.__dict__ for f in (m.__dict__["forward"],))
            if candidate:
                hooked_runs = [r for name, r in results["runs"].items() if name.startswith("hook-")]
                checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
                checks["no_load_or_unload_between_model_calls"] = all(
                    r["events"].get(name, {}).get("between_calls", 0) == 0 for r in hooked_runs
                    for name in COUNTED_PATCHER + COUNTED_MANAGEMENT if name not in ("patch_hooks", "unpatch_hooks", "clean_hooks"))
                checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters)
                checks["no_hook_patches_left"] = not model.hook_patches and not model.patches
                save()
                # Last, because it may fail: a hook group carried by the model alone, on no conditioning.
                carried = model.clone()
                carried.forced_hooks = group_of({"A": ones})
                try:
                    run("hook-on-model-only", whole(carried), negative, cfg)
                    checks["hook_group_on_the_model_alone_equals_no_lora"] = against("hook-on-model-only", "base")
                    checks["hook_group_on_the_model_alone_loras_on_model"] = sorted(
                        {str(call["loras_on_model"]) for call in results["runs"]["hook-on-model-only"]["calls"]})
                except Exception as error:
                    checks["hook_group_on_the_model_alone_error"] = f"{type(error).__name__}: {error}"
            save()
            log("checks", json.dumps(checks, indent=1, default=str))
            log("done")
            return

        # The reference itself: nothing at zero, the library's static bypass LoRA at one, and another result for B.
        run("base", whole(model), negative, cfg)
        run("static-A-1", whole(patcher_at(1.0)), negative, cfg)
        reference("reference-nothing", {})
        checks["reference_with_nothing_equals_no_lora"] = against("reference-nothing", "base")
        reference("reference-A-1", everywhere({"A": ones}))
        checks["reference_A_at_1_equals_static_bypass_A"] = against("reference-A-1", "static-A-1")
        reference("reference-B-1", everywhere({"B": ones}))
        checks["B_differs_from_A_and_from_no_lora"] = results["runs"]["reference-B-1"]["sha256"] not in (
            results["runs"]["reference-A-1"]["sha256"], results["runs"]["base"]["sha256"])
        if chains:
            # Where restarted calls are exact, the uninterrupted reference must equal them.
            run("chain-on-off", reference_chain(SCHEDULES["on-off"]), negative, cfg)
            reference("reference-on-off", everywhere({"A": SCHEDULES["on-off"]}))
            checks["uninterrupted_reference_equals_restarted_calls_on_off"] = against("reference-on-off", "chain-on-off")

        only = None if args.pairs is None else set(args.pairs.split(","))
        planned = [(name, everywhere({"A": strengths})) for name, strengths in SCHEDULES.items()]
        # Two LoRAs that take turns on the same conditioning: by halves, and at every step.
        planned.append(("A-then-B", everywhere({"A": first_half, "B": second_half})))
        planned.append(("A-B-alternating", everywhere({"A": odd, "B": even})))
        if negative is not None:
            # Hooks that differ between the conditionings.
            planned.append(("positive-only-A", {POSITIVE: {"A": ones}}))
            planned.append(("positive-only-A-off-on", {POSITIVE: {"A": SCHEDULES["off-on"]}}))
            planned.append(("positive-A-negative-B", {POSITIVE: {"A": ones}, NEGATIVE: {"B": ones}}))
            planned.append(("crossed-alternating", {POSITIVE: {"A": odd, "B": even}, NEGATIVE: {"A": even, "B": odd}}))
            # One LoRA at a different strength on each conditioning at every step: its matrices are the same tensors.
            planned.append(("A-two-strengths", {POSITIVE: {"A": ones}, NEGATIVE: {"A": (0.5,) * steps}}))
        assert only is None or only <= {name for name, _ in planned}, sorted(only - {name for name, _ in planned})
        for name, spec in planned:
            if only is None or name in only:
                pair(name, spec)

        run("base-again", whole(model), negative, cfg)
        checks["base_repeats_at_the_end"] = against("base-again", "base")
        modules = list(base_model.modules())
        # The library's static bypass restores a layer by assigning its own forward back, which leaves an instance
        # attribute. A layer is clean when that attribute, if any, is its class's forward bound to itself.
        left = [m.__dict__["forward"] for m in modules if "forward" in m.__dict__]
        checks["layers_with_their_own_forward_reassigned"] = len(left)
        checks["no_forward_hook_left_on_a_layer"] = all(
            getattr(f, "__self__", None) is m and getattr(f, "__func__", None) is type(m).forward
            for m in modules if "forward" in m.__dict__ for f in (m.__dict__["forward"],))
        if candidate:
            hooked_runs = [r for label, r in results["runs"].items() if label.startswith("hook-")]
            checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
            checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters)
            checks["no_hook_patches_left"] = not model.hook_patches and not model.patches
        save()
        log("checks", json.dumps(checks, indent=1, default=str))
        log("done")
        return

    if args.plan == "guidance":
        # A negative conditioning that differs from the positive one: the same payload with a zeroed text embedding.
        negative = [[torch.zeros_like(c), d] for c, d in cond]
        cfg = 2.0

        def on_both(strengths):
            # One group on both conditionings, so one model call can carry both.
            group = hooks.create_hook_lora(lora, 1.0, 0.0)
            keyframes = hooks.HookKeyframeGroup()
            for strength, start, _ in segments_of(strengths):
                keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=0.0 if start == 0 else percent_between(start)))
            group.set_keyframes_on_hooks(keyframes)
            return hooks.set_hooks_for_conditioning(cond, group), hooks.set_hooks_for_conditioning(negative, group)

        def nth_call(label, which, step):
            return [c for c in done[label]["calls"] if c["conds"] == [which]][step]

        def same(a, b, side="output"):
            return all(c["identical"] for c in compare(a[side], b[side]))

        def structure(label):
            return [c["conds"] for c in results["runs"][label]["calls"]]

        on_off = SCHEDULES["on-off"]
        run("cfg-base", whole(model), negative, cfg)
        run("cfg-static-1", whole(patcher_at(1.0)), negative, cfg)
        checks["cfg_static_1_differs_from_base"] = results["runs"]["cfg-static-1"]["sha256"] != results["runs"]["cfg-base"]["sha256"]
        positive, hooked_negative = on_both((1.0,) * args.steps)
        run("cfg-hook-both-1", whole(model, positive), hooked_negative, cfg)
        checks["cfg_hook_on_both_1_equals_static_1"] = against("cfg-hook-both-1", "cfg-static-1")
        run("cfg-reference-both-on-off", reference_chain(on_off), negative, cfg)
        positive, hooked_negative = on_both(on_off)
        record = run("cfg-hook-both-on-off", whole(model, positive), hooked_negative, cfg)
        checks["cfg_hook_on_both_on_off_equals_reference"] = against("cfg-hook-both-on-off", "cfg-reference-both-on-off")
        checks["cfg_hook_on_both_on_off_strength_per_call"] = [c["multipliers"] for c in record["calls"]] == [
            [s] if s else [] for s in on_off for _ in range(len(record["calls"]) // args.steps)]
        checks["cfg_call_structure"] = {label: structure(label)[:2] for label in ("cfg-base", "cfg-static-1", "cfg-hook-both-1")}
        save()

        # A hook on the positive conditioning only. A zero-strength hook on the positive conditioning makes the
        # runs it is compared with call the model once per conditioning too, so single calls compare.
        off, off_on = hooked((0.0,) * args.steps), SCHEDULES["off-on"]
        split = segments_of(off_on)[1][1]
        run("cfg-base-separate", whole(model, off), negative, cfg)
        run("cfg-static-1-separate", whole(patcher_at(1.0), off), negative, cfg)
        record = run("cfg-hook-positive-1", whole(model, hooked((1.0,) * args.steps)), negative, cfg)
        checks.update({
            "positive_only_adapters_run_per_call": sorted({(tuple(c["conds"]), c["adapters_ran"]) for c in record["calls"]}),
            "positive_only_adapters_run_on_the_positive_call_only": all(
                c["adapters_ran"] == (len(targets) if c["conds"] == [0] else 0) for c in record["calls"]),
            "positive_only_first_positive_call_equals_static_1": same(nth_call("cfg-hook-positive-1", 0, 0), nth_call("cfg-static-1-separate", 0, 0)),
            "positive_only_first_negative_call_equals_base": same(nth_call("cfg-hook-positive-1", 1, 0), nth_call("cfg-base-separate", 1, 0)),
            "positive_only_first_negative_call_differs_from_static_1": not same(nth_call("cfg-hook-positive-1", 1, 0), nth_call("cfg-static-1-separate", 1, 0)),
            "positive_only_differs_from_hook_on_both": record["sha256"] != results["runs"]["cfg-hook-both-1"]["sha256"],
        })
        save()
        run("cfg-reference-off-on-separate", [(model, off, 0, split), (patcher_at(1.0), off, split, args.steps)], negative, cfg)
        record = run("cfg-hook-positive-off-on", whole(model, hooked(off_on)), negative, cfg)
        checks.update({
            "positive_only_off_on_adapters_run_per_call": [(c["conds"], c["adapters_ran"]) for c in record["calls"]],
            "positive_only_off_on_unhooked_steps_equal_base": all(
                same(nth_call("cfg-hook-positive-off-on", which, step), nth_call("cfg-base-separate", which, step))
                for which in (0, 1) for step in range(split)),
            "positive_only_off_on_switch_step_inputs_equal_reference": all(
                same(nth_call("cfg-hook-positive-off-on", which, split), nth_call("cfg-reference-off-on-separate", which, split), "input")
                for which in (0, 1)),
            "positive_only_off_on_switch_step_positive_call_equals_static_1": same(
                nth_call("cfg-hook-positive-off-on", 0, split), nth_call("cfg-reference-off-on-separate", 0, split)),
            "positive_only_off_on_switch_step_negative_call_equals_base": same(
                nth_call("cfg-hook-positive-off-on", 1, split), nth_call("cfg-base-separate", 1, split)),
            "positive_only_off_on_switch_step_negative_call_differs_from_static_1": not same(
                nth_call("cfg-hook-positive-off-on", 1, split), nth_call("cfg-reference-off-on-separate", 1, split)),
        })
        run("cfg-base-again", whole(model), negative, cfg)
        checks["cfg_base_repeats_at_the_end"] = against("cfg-base-again", "cfg-base")
        hooked_runs = [r for label, r in results["runs"].items() if "hook" in label]
        checks["hooked_runs_stay_dynamic_on_the_loaded_model"] = all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs)
        checks["no_adapter_device_copies_left"] = base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters)
        save()
        log("checks", json.dumps(checks, indent=1, default=str))
        log("done")
        return

    # No hook: one call, and the same steps as two calls with the exact handoff.
    run("base", whole(model))
    if chains:
        run("base-two-calls", [(model, cond, 0, half), (model, cond, half, args.steps)])
        checks["no_hook_two_calls_equal_one_call"] = against("base-two-calls", "base")

    # Constant strength: the static bypass LoRA in one call and in two, then the hook.
    run("static-1", whole(patcher_at(1.0)))
    checks["static_1_differs_from_base"] = results["runs"]["static-1"]["sha256"] != results["runs"]["base"]["sha256"]
    if chains:
        run("static-1-two-calls", [(patcher_at(1.0), cond, 0, half), (patcher_at(1.0), cond, half, args.steps)])
        checks["static_1_two_calls_equal_one_call"] = against("static-1-two-calls", "static-1")
    run("static-0.5", whole(patcher_at(0.5)))
    if candidate:
        run("hook-1", whole(model, hooked((1.0,) * args.steps)))
        checks["hook_1_equals_static_1"] = against("hook-1", "static-1")
        run("hook-0.5", whole(model, hooked((0.5,) * args.steps)))
        checks["hook_0.5_equals_static_0.5"] = against("hook-0.5", "static-0.5")
        run("hook-0", whole(model, hooked((0.0,) * args.steps)))
        checks["hook_0_equals_base"] = against("hook-0", "base")

    # Changed schedules: the hook in one call against one call per strength.
    for name, strengths in SCHEDULES.items():
        if chains:
            run(f"reference-{name}", reference_chain(strengths))
        if candidate:
            record = run(f"hook-{name}", whole(model, hooked(strengths)))
            applied = [c["multipliers"] for c in record["calls"]]
            ran = [c["adapters_ran"] for c in record["calls"]]
            checks[f"{name}_strength_per_step"] = applied == [[s] if s else [] for s in strengths]
            checks[f"{name}_every_lora_layer_ran_on_hooked_steps_only"] = (
                ran == [len(targets) if s else 0 for s in strengths]
                and all(c["adapters_ran_are_the_lora_layers"] for c, s in zip(record["calls"], strengths) if s)
                and all(c["blocks_with_adapters_run"] == (len(target_blocks) if s else 0) for c, s in zip(record["calls"], strengths)))
            if chains:
                checks[f"{name}_hook_equals_reference"] = against(f"hook-{name}", f"reference-{name}")
            constants = [results["runs"][k]["sha256"] for k in ("base", "static-1", "static-0.5")]
            checks[f"{name}_differs_from_constant_strengths"] = record["sha256"] not in constants

    run("base-again", whole(model))
    checks["base_repeats_at_the_end"] = against("base-again", "base")
    if candidate:
        modules = list(base_model.modules())
        hooked_runs = [r for label, r in results["runs"].items() if label.startswith("hook-")]
        checks.update({
            "hooked_runs_stay_dynamic_on_the_loaded_model": all(r["stays_dynamic"] and r["sampled_on_loaded_model"] for r in hooked_runs),
            "no_adapter_forward_left": not any(isinstance(m.__dict__.get("forward"), hook_bypass._ModuleAdapters) for m in modules),
            "no_adapter_device_copies_left": base_model.dynamic_hook_adapters.device_bytes() == 0 and not applied_of(base_model.dynamic_hook_adapters),
            "no_hook_patches_left": not model.hook_patches and not model.patches,
        })
    save()
    log("checks", json.dumps(checks, indent=1))
    log("done")


if __name__ == "__main__":
    main()
