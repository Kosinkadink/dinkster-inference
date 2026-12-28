"""Prints facts of an evaluations pass that the summary tables do not: equal latents, reloads, switches, time and memory."""
import json
import sys

r = json.load(open(sys.argv[1]))
runs = r["runs"]
RELOADS = ("load", "partially_load", "partially_unload", "patch_model", "unpatch_model", "detach", "load_models_gpu",
           "free_memory", "unload_all_models")

print("== runs with the same final latent")
seen = {}
for label, run in runs.items():
    seen.setdefault(run["sha256"][:12], []).append(label)
for sha, labels in seen.items():
    print(" ", sha, ", ".join(labels))
print("  distinct latents", len(seen), "of", len(runs), "runs")


def between(run, names):
    return sum(run["events"].get(n, {}).get("between_calls", 0) for n in names)


hooked = {label: run for label, run in runs.items() if label.startswith("hook-")}
print()
print("== hooked runs: loads and unloads between model calls", sorted({between(run, RELOADS) for run in hooked.values()}))
print()
print("== label | step seconds | torch peak MiB | adapter copies MiB | hook switches between model calls | loaded MiB after each step")
for label, run in runs.items():
    print("  " + " | ".join(str(v) for v in (
        label, [round(s, 2) for s in run["step_seconds"]], round(run["peak_torch_allocated_mib"]),
        round(run["peak_adapter_device_mib"]), between(run, ("patch_hooks",)),
        sorted({round(v) for v in run["loaded_mib_after_each_step"]}))))
print()
print("== hooked runs: per conditioning, how many LoRA layers ran and how often each, over the calls")
for label, run in hooked.items():
    print(" ", label, sorted({("pn"[c["conds"][0]] if len(c["conds"]) == 1 else str(c["conds"]), c["adapters_ran"],
                               tuple(c.get("adapter_runs_per_layer", []))) for c in run["calls"]}))
