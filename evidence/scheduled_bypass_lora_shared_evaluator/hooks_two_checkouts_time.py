import json, sys, statistics
pairs = [("run13-regional-small", "run16-shared-regional-small"), ("run14-regional", "run17-shared-regional"), ("run15-regional-guidance-small", "run18-shared-regional-guidance-small")]
for old, new in pairs:
    a = json.load(open(f"gpu-run-hooks-exact/{old}/results.json"))["runs"]
    b = json.load(open(f"gpu-run-hooks-exact/{new}/results.json"))["runs"]
    print("==", old, "->", new, "| label | median step 2-6 s old, new | first step old, new | torch peak MiB old, new | adapter MiB old, new | hook switches between calls old, new")
    worst = 0.0
    for label in b:
        if label not in a:
            print("  ", label, "only on new"); continue
        ma, mb = statistics.median(a[label]["step_seconds"][1:]), statistics.median(b[label]["step_seconds"][1:])
        worst = max(worst, abs(mb - ma) / ma)
        sw = lambda r: r["events"].get("patch_hooks", {}).get("between_calls", 0)
        if label.startswith("hook-") or label in ("base", "base-again", "static-A-1"):
            print(f"  {label} | {ma:.2f}, {mb:.2f} | {a[label]['step_seconds'][0]:.2f}, {b[label]['step_seconds'][0]:.2f} | {a[label]['peak_torch_allocated_mib']:.0f}, {b[label]['peak_torch_allocated_mib']:.0f} | {a[label]['peak_adapter_device_mib']:.0f}, {b[label]['peak_adapter_device_mib']:.0f} | {sw(a[label])}, {sw(b[label])}")
    print(f"  largest relative change of the median step time over all runs: {worst:.4f}")