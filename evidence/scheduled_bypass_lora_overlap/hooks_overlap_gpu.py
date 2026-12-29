"""Two memory jobs that sample one loaded MiniMax H3 model at once, each with its own scheduled LoRA hooks.

Diagnostic, small size, one process on one GPU. Each of two hooked runs is first sampled alone, in a memory
job of its own. Then both are started together from two threads, each in its own memory job, on the same
patcher. The script records what the library does: whether a job is refused, whether a job raises, and for
every job that finishes whether its result and every model call equal the run made alone. Nothing is
bypassed: a refusal or an error is recorded and the script goes on to the closing serialized runs.

Runs against whichever dinkster-inference checkout is first on PYTHONPATH.
"""
import argparse
import json
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import psutil
import torch

from hooks_exact_gpu import COMMIT_LIMIT, COND, DIT, PRUNE, RANK, SEED, DevicePeak, check_commit, compare, digest, flat, log, temporal_shape

STEPS, CFG = 6, 2.0
WIDTH, HEIGHT, LENGTH = 320, 512, 22
JOIN_SECONDS = 900


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--up-std", type=float, default=0.004)
    parser.add_argument("--patchers", choices=("shared", "clones"), default="shared",
                        help="shared: both jobs sample on the one patcher object; clones: each on a clone of it made before the jobs start")
    parser.add_argument("--stagger-calls", type=int, default=0,
                        help="the second job starts once the first has finished this many model calls; 0 starts both together")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)

    from hooks_exact_gpu import aimdo_control

    import dinkster_inference.hooks as hooks
    import dinkster_inference.memory_management as memory_management
    import dinkster_inference.memory_reservations as memory_reservations
    import dinkster_inference.model_management as mm
    import dinkster_inference.model_patcher as model_patcher
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd

    device = mm.get_torch_device()
    if not aimdo_control.init_device(device.index):
        raise RuntimeError("comfy-aimdo did not initialize the device")
    model_patcher.CoreModelPatcher = model_patcher.ModelPatcherDynamic
    memory_management.aimdo_enabled = True

    results = {"library": samplers.__file__, "offloader": aimdo_control.__name__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
               "arguments": vars(args), "shape": [WIDTH, HEIGHT, LENGTH], "steps": STEPS, "cfg": CFG, "seed": SEED, "runs": {}, "overlap": {}, "checks": {}}

    def save():
        (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="ascii")

    model = sd.load_diffusion_model(str(DIT))
    assert model.is_dynamic()
    base_model = model.model
    results["patcher"] = type(model).__name__

    def make_lora(seed):
        state = {}
        generator = torch.Generator().manual_seed(seed)
        for name, module in base_model.diffusion_model.named_modules():
            if "blocks." in name and getattr(module, "in_features", None) and getattr(module, "out_features", None):
                up = torch.randn(module.out_features, RANK, generator=generator) * args.up_std
                down = torch.randn(RANK, module.in_features, generator=generator) / module.in_features ** 0.5
                if name.startswith("blocks."):
                    state[f"{name}.lora_up.weight"], state[f"{name}.lora_down.weight"] = up, down
                    state[f"{name}.alpha"] = torch.tensor(float(RANK))
        return state

    # The same two seeded LoRAs as the serialized evidence, as ordinary tensors.
    loras = {"A": make_lora(SEED), "B": make_lora(SEED + 1)}
    results["lora_mib"] = sum(t.numel() * t.element_size() for t in loras["A"].values()) / 2**20

    cond = torch.load(COND, weights_only=False)["cond"]
    cond = [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=PRUNE) for b in d["minimax_refs"]])] for c, d in cond]
    negative = [[torch.zeros_like(c), d] for c, d in cond]
    latent_t, audio_t = temporal_shape(LENGTH)
    empty = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, HEIGHT // 16, WIDTH // 16]),
                                        torch.zeros([1, 32, 2, audio_t])))
    empty = sample_module.fix_empty_latent_channels(model, empty, None, None)
    noise = sample_module.prepare_noise(empty, SEED)
    sampler = samplers.sampler_object("euler")
    model_sampling = model.get_model_object("model_sampling")
    sigmas = samplers.calculate_sigmas(model_sampling, "simple", STEPS)

    def percent_between(step):
        wanted = (float(sigmas[step - 1]) + float(sigmas[step])) / 2
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            if float(model_sampling.percent_to_sigma(middle)) > wanted:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def with_hooks(conditioning, parts):
        group = hooks.HookGroup()
        for name, strengths in parts.items():
            one = hooks.create_hook_lora(loras[name], 1.0, 0.0)
            keyframes = hooks.HookKeyframeGroup()
            previous = None
            for step, strength in enumerate(strengths):
                if strength != previous:
                    keyframes.add(hooks.HookKeyframe(strength=strength, start_percent=0.0 if step == 0 else percent_between(step)))
                previous = strength
            one.set_keyframes_on_hooks(keyframes)
            for hook in one.hooks:
                group.add(hook)
        return hooks.set_hooks_for_conditioning(conditioning, group)

    ones = (1.0,) * STEPS
    odd = tuple(1.0 if step % 2 == 0 else 0.0 for step in range(STEPS))
    even = tuple(1.0 - s for s in odd)
    # The two hooked runs of the serialized evidence. They select different LoRAs at most model calls.
    specs = {
        "crossed-alternating": ({"A": odd, "B": even}, {"A": even, "B": odd}),
        "A-two-strengths": ({"A": ones}, {"A": (0.5,) * STEPS}),
    }

    def owner(source):
        return next((name for name, state in loras.items() if any(source.weights[0] is t for t in state.values())), "?")

    # Every model call is recorded with the thread and the memory job that made it, when it began and ended,
    # the LoRAs the calling execution has selected, and digests of its input and output.
    lock = threading.Lock()
    calls = []
    in_flight = {"now": 0, "most": 0}
    first_job_calls = {"wanted": 0, "thread": None, "done": 0, "reached": threading.Event()}
    model_class = type(base_model)
    inner_apply = model_class.apply_model

    def apply_model(self, x, t, *a, **kw):
        adapters = getattr(self, "dynamic_hook_adapters", None)
        job = memory_reservations.current()
        selected = []
        if adapters is not None:
            selection = adapters._selection.get() if job is not None else None
            per_layer = (adapters._serial if job is None else selection[1] if selection is not None and selection[0] is job else {}).values()
            # an entry is (source, adapter) and, on later checkouts, an output slice after them
            selected = sorted({(owner(entry[0]), round(float(entry[1].multiplier), 6)) for layer in per_layer for entry in layer.adapters})
        record = {"thread": threading.current_thread().name, "job": None if job is None else id(job),
                  "sigma": float(t.flatten()[0]), "conds": list(kw.get("transformer_options", {}).get("cond_or_uncond", [])),
                  "loras_selected": [list(pair) for pair in selected], "input_sha256": digest(flat(x))}
        with lock:
            in_flight["now"] += 1
            in_flight["most"] = max(in_flight["most"], in_flight["now"])
            record["model_calls_in_flight_at_start"] = in_flight["now"]
            calls.append(record)
        record["start"] = time.perf_counter()
        try:
            out = inner_apply(self, x, t, *a, **kw)
        finally:
            record["end"] = time.perf_counter()
            with lock:
                in_flight["now"] -= 1
                if record["thread"] == first_job_calls["thread"]:
                    first_job_calls["done"] += 1
                    if first_job_calls["done"] >= first_job_calls["wanted"]:
                        first_job_calls["reached"].set()
        record["output_sha256"] = digest(flat(out))
        if adapters is not None:
            record["job_device_copies_mib"] = adapters.device_bytes() / 2**20
            record["jobs_with_copies"] = len(adapters._jobs)
        record["torch_allocated_mib"] = torch.cuda.memory_allocated() / 2**20
        return out

    model_class.apply_model = apply_model

    def sample(label, patcher=None):
        """One sampling call of the hooked run `label` (or of the unhooked model) in a memory job of the calling thread."""
        patcher = model if patcher is None else patcher
        positive, hooked_negative = cond, negative
        if label in specs:
            positive, hooked_negative = with_hooks(cond, specs[label][0]), with_hooks(negative, specs[label][1])
        with torch.inference_mode(), memory_reservations.job() as job:
            guider = samplers.CFGGuider(patcher)
            guider.inner_set_conds({"positive": positive, "negative": hooked_negative})
            guider.set_cfg(CFG)
            out = guider.sample(noise, empty, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=True, seed=SEED)
            torch.cuda.synchronize()
            return flat(out.to(device="cpu")), id(job)

    def copies_left():
        adapters = getattr(base_model, "dynamic_hook_adapters", None)
        if adapters is None:
            return None
        return {"jobs_with_copies": len(adapters._jobs), "copies_outside_a_job": len(adapters._serial_weights),
                "serialized_selection": len(adapters._serial)}

    def describe(error):
        record = {"type": type(error).__name__, "message": str(error)[:600],
                  "traceback": traceback.format_exception(type(error), error, error.__traceback__)[-12:]}
        if isinstance(error, memory_reservations.AdmissionRefused):
            record["refused"] = {"reason": error.reason, "device": str(error.device), "requested": error.requested,
                                 "available": error.available, "temporary": error.temporary}
        return record

    def call_digests(records):
        return [(c["conds"], c["loras_selected"], c["input_sha256"], c.get("output_sha256")) for c in records]

    alone = {}

    def run_alone(label, name=None):
        name = name or label
        calls.clear()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with DevicePeak() as peak:
            latent, job = sample(label)
        seconds = time.perf_counter() - start
        mine = [dict(c) for c in calls]
        alone[name] = {"latent": latent, "calls": mine}
        results["runs"][name] = {
            "sha256": digest(latent), "seconds": seconds, "model_calls": len(mine), "job": job,
            "peak_device_used_mib": peak.peak, "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "copies_left_after_run": copies_left(), "hook_patches_left": bool(model.hook_patches),
            "process_rss_gib": psutil.Process().memory_info().rss / 2**30, "commit_fraction": check_commit(),
            "calls": [{k: v for k, v in c.items()} for c in mine]}
        save()
        log(name, "alone: model calls", len(mine), "seconds", round(seconds, 1), "device MiB", round(peak.peak), digest(latent)[:12])

    run_alone(None, "base")
    for label in specs:
        run_alone(label)

    # Both hooked runs at once: two threads, each in a memory job of its own, on the same patcher.
    calls.clear()
    in_flight["most"] = 0
    barrier = threading.Barrier(2)
    outcomes = {}
    first_label, second_label = list(specs)
    first_job_calls.update(wanted=args.stagger_calls, thread=first_label)
    patchers = {label: model if args.patchers == "shared" else model.clone() for label in specs}

    def worker(label):
        try:
            if args.stagger_calls == 0:
                barrier.wait(60)
            elif label == second_label:
                # Also released when the first job ends early, so a failure there does not leave this one waiting.
                first_job_calls["reached"].wait(JOIN_SECONDS)
            start = time.perf_counter()
            outcomes.setdefault("started", {})[label] = start
            latent, job = sample(label, patchers[label])
            outcomes[label] = {"latent": latent, "job": job, "seconds": time.perf_counter() - start}
        except BaseException as error:  # recorded, not handled: a refusal or a failure is the result
            outcomes[label] = {"error": describe(error)}
        finally:
            if label == first_label:
                first_job_calls["reached"].set()

    def watch_commit(stop):
        # The process ends itself before the machine runs out of memory to commit.
        while not stop.wait(0.5):
            swap, ram = psutil.swap_memory(), psutil.virtual_memory()
            used = (ram.total - ram.available + swap.used) / (ram.total + swap.total)
            if used > COMMIT_LIMIT:
                log("stopping during the overlap: system memory commit", round(used, 3))
                results["overlap"]["stopped_at_commit_fraction"] = used
                save()
                os._exit(4)

    stop_watch = threading.Event()
    threading.Thread(target=watch_commit, args=(stop_watch,), daemon=True).start()
    torch.cuda.reset_peak_memory_stats()
    threads = [threading.Thread(target=worker, args=(label,), name=label) for label in specs]
    started = time.perf_counter()
    with DevicePeak() as peak:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(max(1.0, JOIN_SECONDS - (time.perf_counter() - started)))
    stop_watch.set()
    hung = [thread.name for thread in threads if thread.is_alive()]
    overlap = results["overlap"]
    overlap.update({"seconds": time.perf_counter() - started, "threads_still_running": hung,
                    "most_model_calls_in_flight": in_flight["most"],
                    "second_job_started_seconds_after_the_first": (
                        outcomes["started"][second_label] - outcomes["started"][first_label] if len(outcomes.get("started", {})) == 2 else None),
                    "hook_patches_on_the_patchers_after": {label: len(patchers[label].hook_patches) for label in specs}, "peak_device_used_mib": peak.peak,
                    "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "process_rss_gib": psutil.Process().memory_info().rss / 2**30, "jobs": {}})
    both = [dict(c) for c in calls]
    overlap["calls_in_order"] = [{k: v for k, v in c.items()} for c in both]
    # Two model calls overlap in time when one starts before the other has ended.
    finished = [c for c in both if "end" in c]
    overlap["pairs_of_model_calls_that_overlap_in_time"] = sum(
        1 for i, a in enumerate(finished) for b in finished[i + 1:]
        if a["thread"] != b["thread"] and a["start"] < b["end"] and b["start"] < a["end"])
    for label in specs:
        outcome = outcomes.get(label, {"error": {"type": "none", "message": "the thread did not finish"}})
        mine = [c for c in both if c["thread"] == label]
        record = {"model_calls": len(mine)}
        if "error" in outcome:
            record["error"] = outcome["error"]
        else:
            record.update({
                "sha256": digest(outcome["latent"]), "seconds": outcome["seconds"], "job": outcome["job"],
                "equals_the_run_alone": all(c["identical"] for c in compare(outcome["latent"], alone[label]["latent"])),
                "difference_from_the_run_alone": compare(outcome["latent"], alone[label]["latent"]),
                "every_model_call_equals_the_run_alone": call_digests(mine) == call_digests(alone[label]["calls"]),
                "selection_per_call_equals_the_run_alone":
                    [c["loras_selected"] for c in mine] == [c["loras_selected"] for c in alone[label]["calls"]]})
            first = next((i for i, (a, b) in enumerate(zip(call_digests(mine), call_digests(alone[label]["calls"]))) if a != b), None)
            record["first_model_call_that_differs"] = first
            torch.save(outcome["latent"], out_dir / f"latent_overlap_{label}.pt")
        overlap["jobs"][label] = record
        log("overlap", label, json.dumps({k: v for k, v in record.items() if k not in ("difference_from_the_run_alone",)}, default=str)[:900])
    overlap["copies_left_after_overlap"] = copies_left()
    overlap["hook_patches_left"] = bool(model.hook_patches) or any(patcher.hook_patches for patcher in patchers.values())
    first_job_calls["thread"] = None
    save()
    if hung:
        log("a thread is still inside the library after", JOIN_SECONDS, "seconds; ending the process without the closing runs")
        results["checks"]["overlap_ended"] = False
        save()
        os._exit(3)

    # The model alone again, after the overlap.
    closing = {}
    for label, name in ((list(specs)[0], f"{list(specs)[0]}-again"), (None, "base-again")):
        try:
            run_alone(label, name)
            first = "base" if label is None else label
            closing[name] = results["runs"][name]["sha256"] == results["runs"][first]["sha256"]
        except BaseException as error:
            results["runs"][name] = {"error": describe(error)}
            closing[name] = False
            log(name, "raised", type(error).__name__, str(error)[:300])
    jobs = overlap["jobs"]
    results["checks"] = {
        "both_jobs_were_admitted": all("error" not in jobs[label] or "refused" not in jobs[label]["error"] for label in specs),
        "both_jobs_finished": all("error" not in jobs[label] for label in specs),
        "model_calls_of_the_two_jobs_overlapped_in_time": overlap["pairs_of_model_calls_that_overlap_in_time"] > 0,
        "each_finished_job_equals_its_run_alone": all(jobs[label].get("equals_the_run_alone", True) for label in specs)
        and any("sha256" in jobs[label] for label in specs),
        "each_finished_job_equals_its_run_alone_at_every_model_call":
            all(jobs[label].get("every_model_call_equals_the_run_alone", True) for label in specs)
            and any("sha256" in jobs[label] for label in specs),
        "no_copies_left_after_overlap": overlap["copies_left_after_overlap"] in (
            None, {"jobs_with_copies": 0, "copies_outside_a_job": 0, "serialized_selection": 0}),
        "no_hook_patches_left_after_overlap": not overlap["hook_patches_left"],
        "hooked_run_alone_repeats_after_overlap": closing[f"{list(specs)[0]}-again"],
        "base_repeats_after_overlap": closing["base-again"],
    }
    save()
    log("checks", json.dumps(results["checks"], indent=1))
    log("done")


if __name__ == "__main__":
    main()
