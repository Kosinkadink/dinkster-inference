"""Device copies the hook code holds after each model call, for two harness run directories, and whether their results agree.

Usage: hooks_storage_calls.py <run directory> <run directory>
"""
import json
import sys
from pathlib import Path

runs = []
for directory in sys.argv[1:3]:
    directory = Path(directory)
    head = (directory / "library-head.txt").read_text().strip()[:8]
    runs.append((f"{directory.name.split('-')[0]} {head}", json.loads((directory / "results.json").read_text())["runs"]))
(tag_a, a), (tag_b, b) = runs

print("Device copies the hook code holds after each model call, MiB, and the LoRAs on the model at that call.")
print()
for label in a:
    if not label.startswith("hook-"):
        continue
    for tag, records in runs:
        calls = records[label]["calls"]
        print(f"{label} | {tag} | copies:", " ".join(str(round(call["adapter_device_mib"])) for call in calls))
        print(f"{label} | {tag} | LoRAs: ", " ".join("+".join(f"{name}@{strength:g}" for name, strength in call["loras_on_model"]) or "none" for call in calls))
print()
common = [label for label in a if label in b]
latents = all(a[label]["sha256"] == b[label]["sha256"] for label in common)
calls = all([(c["input_sha256"], c["output_sha256"]) for c in a[label]["calls"]] == [(c["input_sha256"], c["output_sha256"]) for c in b[label]["calls"]]
            for label in common)
print(f"{tag_a} against {tag_b}, {len(common)} runs in both: final latents equal {latents}; input and output of every model call equal {calls}")
