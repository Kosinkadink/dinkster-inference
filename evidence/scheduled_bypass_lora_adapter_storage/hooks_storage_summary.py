"""Adapter device copies, torch peak, loaded model bytes and step time per run, for one or more harness run directories.

Usage: hooks_storage_summary.py <run directory>...
"""
import json
import sys
from pathlib import Path

for directory in sys.argv[1:]:
    directory = Path(directory)
    results = json.loads((directory / "results.json").read_text())
    head = (directory / "library-head.txt").read_text().strip()
    arguments = results["arguments"]
    print(f"== {directory.name}: library {head}, sampler {arguments['sampler']}, cfg {arguments['cfg']}, size {arguments['size']}")
    print("   LoRA", results["lora_modules"], "layers,", round(results["lora_mib"], 1), "MiB for the two LoRAs A and B")
    failed = [name for name, value in results["checks"].items() if value is False]
    print("   checks:", sum(1 for v in results["checks"].values() if v is True), "pass,", len(failed), "fail", failed or "")
    print("   run | hooks' device copies MiB (peak) | torch peak MiB | model loaded MiB, least and most over the steps | seconds per step after the first | latent")
    for label, run in results["runs"].items():
        loaded = run["loaded_mib_after_each_step"]
        steps = run["step_seconds"][1:]
        print(f"   {label} | {run['peak_adapter_device_mib']:.1f} | {run['peak_torch_allocated_mib']:.0f} | {min(loaded):.0f} to {max(loaded):.0f} | "
              f"{sum(steps) / len(steps):.2f} | {run['sha256'][:12]}")
    print()
