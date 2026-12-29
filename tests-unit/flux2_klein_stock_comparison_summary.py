"""Compares the processes of flux2_klein_stock_comparison_cuda.sh: outputs per prompt, the time
of each job and of its steady steps, and the device's memory while each job ran.

Usage: flux2_klein_stock_comparison_summary.py <output directory>
"""
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy

out = Path(sys.argv[1])
MIB = 1024 ** 2
reports = {(pair, arm): json.loads((out / f"pair{pair}-{arm}.json").read_text())
           for pair in (1, 2, 3) for arm in ("stock", "candidate") if (out / f"pair{pair}-{arm}.json").exists()}
device = []
for line in (out / "device.csv").read_text().splitlines():
    fields = [field.strip() for field in line.split(",")]
    try:
        device.append((datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(fields[1])))
    except (ValueError, IndexError):
        continue


def used(start, end):
    seen = [value for at, value in device if start <= at <= end]
    after = [value for at, value in device if at > end]
    return (max(seen) if seen else None), (after[0] if after else None)


print(f"{len(reports)} of 6 processes reported; {len(device)} readings of the device")
for arm in ("stock", "candidate"):
    setup = next(report["setup"] for (pair, side), report in sorted(reports.items()) if side == arm)
    print(f"setup {arm}: " + ", ".join(f"{key} {setup[key]}" for key in (
        "torch", "allocator", "reserve_vram_argument", "extra_reserved_memory", "minimum_inference_memory",
        "offloader_headroom", "nvml_pressure", "device_total", "library_total")))

rows = {}
print("\nprocess          job      workflow s  encode s  sample s  steady step s  device peak MiB  after MiB  torch peak MiB  patchers")
for (pair, arm), report in sorted(reports.items()):
    for job in report["jobs"]:
        peak, after = used(job["began_at"], job["ended_at"])
        steady = statistics.median(job["step_s"][1:])
        rows.setdefault((arm, job["label"]), []).append({"workflow": job["workflow_s"], "step": steady, "peak": peak, "after": after,
                                                         "sample": job["sampled_s"] - job["encoded_s"]})
        print(f"pair{pair}-{arm:<10} {job['label']:<8} {job['workflow_s']:10.3f} {job['encoded_s']:9.3f} "
              f"{job['sampled_s'] - job['encoded_s']:9.3f} {steady:14.5f} {str(peak):>16} {str(after):>10} "
              f"{job['memory'].get('torch_peak_allocated', 0) / MIB:15.0f}  {job['patchers']['model']}/{job['patchers']['text']}")

print("\ndevice MiB by part of the job, and at its end as the process saw it")
print("process          job      encode peak  sample peak  decode peak  used  PyTorch pool  offloader  on the device of each model")
for (pair, arm), report in sorted(reports.items()):
    for job in report["jobs"]:
        start, seen = job["began_at"], job["memory"]
        marks = (start, start + job["encoded_s"], start + job["sampled_s"], job["ended_at"])
        parts = " ".join(f"{str(used(a, b)[0]):>12}" for a, b in zip(marks, marks[1:]))
        loaded = seen["loaded"] if isinstance(seen["loaded"], str) else " ".join(
            f"{entry['model']} {entry['on_device'] // MIB}/{entry['size'] // MIB}" for entry in seen["loaded"])
        print(f"pair{pair}-{arm:<10} {job['label']:<8} {parts} {seen.get('device_used', 0) // MIB:>5} "
              f"{seen.get('torch_reserved', 0) // MIB:>13} {seen.get('offloader_total', 0) // MIB:>10}  {loaded}")

print("\nmedians of three        stock    candidate   candidate against stock")
for label in ("cold", "changed"):
    for key, unit in (("workflow", "s"), ("sample", "s"), ("step", "s"), ("peak", "MiB"), ("after", "MiB")):
        values = [row[key] for arm in ("stock", "candidate") for row in rows[(arm, label)]]
        if None in values:
            print(f"{label:<8} {key:<9} no reading of the device for {values.count(None)} of {len(values)} jobs")
            continue
        stock = statistics.median(row[key] for row in rows[("stock", label)])
        candidate = statistics.median(row[key] for row in rows[("candidate", label)])
        print(f"{label:<8} {key:<9} {unit:<3} {stock:10.4f} {candidate:10.4f}   {(candidate / stock - 1) * 100:+.2f}%")

print("\noutputs")
for label in ("cold", "changed"):
    for what in ("conditioning", "latent", "image"):
        seen = {}
        for (pair, arm), report in sorted(reports.items()):
            job = next(job for job in report["jobs"] if job["label"] == label)
            seen.setdefault(job[what]["sha256"], []).append(f"pair{pair}-{arm}")
        verdict = "one value in every process" if len(seen) == 1 else f"{len(seen)} values"
        print(f"{label:<8} {what:<13} {verdict}")
        for value, where in seen.items():
            print(f"    {value[:16]} {' '.join(where)}")
for what in ("latent", "image"):
    for label in ("cold", "changed"):
        stock = numpy.load(out / f"pair1-stock-{label}-{what}.npy")
        candidate = numpy.load(out / f"pair1-candidate-{label}-{what}.npy")
        difference = numpy.abs(stock.astype(numpy.float64) - candidate)
        print(f"pair 1 {label} {what}: stock against candidate, largest difference {difference.max():.6g}, mean {difference.mean():.6g}, "
              f"values range {stock.min():.4g} to {stock.max():.4g}")
    stock = numpy.load(out / f"pair1-stock-cold-{what}.npy")
    changed = numpy.load(out / f"pair1-stock-changed-{what}.npy")
    print(f"pair 1 stock {what}: cold against changed prompt, mean difference {numpy.abs(stock.astype(numpy.float64) - changed).mean():.6g}")
