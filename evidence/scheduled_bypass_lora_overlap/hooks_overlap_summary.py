"""What happened to each of the two jobs in a run of hooks_overlap_gpu.py, for one or more run directories.

Usage: hooks_overlap_summary.py <run directory>...
"""
import json
import sys
from pathlib import Path

for directory in sys.argv[1:]:
    directory = Path(directory)
    results = json.loads((directory / "results.json").read_text())
    head = (directory / "library-head.txt").read_text().strip()
    arguments = results.get("arguments", {"patchers": "shared", "stagger_calls": 0})
    overlap = results["overlap"]
    print(f"== {directory.name}: library {head}, patchers {arguments['patchers']}, "
          f"second job starts after {arguments['stagger_calls']} model calls of the first, shape {results['shape']}, cfg {results['cfg']}")
    for name, run in results["runs"].items():
        if "error" in run:
            print(f"   alone | {name} | raised {run['error']['type']}: {run['error']['message'][:160]}")
        else:
            print(f"   alone | {name} | latent {run['sha256'][:12]} | model calls {run['model_calls']} | seconds {run['seconds']:.1f} | "
                  f"torch peak {run['peak_torch_allocated_mib']:.0f} MiB | copies left {run['copies_left_after_run']}")
    started = overlap.get("second_job_started_seconds_after_the_first")
    print(f"   overlap | seconds {overlap['seconds']:.1f} | second job started {'not recorded' if started is None else f'{started:+.1f} s after the first'} | "
          f"most model calls in flight {overlap['most_model_calls_in_flight']} | pairs of model calls of the two jobs that overlap in time "
          f"{overlap['pairs_of_model_calls_that_overlap_in_time']} | torch peak {overlap['peak_torch_allocated_mib']:.0f} MiB | "
          f"device peak {overlap['peak_device_used_mib']:.0f} MiB | threads still running {overlap['threads_still_running']}")
    for label, job in overlap["jobs"].items():
        calls = [c for c in overlap["calls_in_order"] if c["thread"] == label]
        selected = " ".join("+".join(f"{name}@{strength:g}" for name, strength in c["loras_selected"]) or "none" for c in calls)
        if "error" in job:
            error = job["error"]
            refused = f" | refusal {error['refused']}" if "refused" in error else ""
            print(f"   overlap | {label} | raised {error['type']}: {error['message'][:200]}{refused} | model calls made {job['model_calls']}")
        else:
            print(f"   overlap | {label} | finished | latent {job['sha256'][:12]} | equals the run alone {job['equals_the_run_alone']} | "
                  f"every model call equals the run alone {job['every_model_call_equals_the_run_alone']} | "
                  f"selection per call equals the run alone {job['selection_per_call_equals_the_run_alone']} | "
                  f"first model call that differs {job['first_model_call_that_differs']} | seconds {job['seconds']:.1f}")
        print(f"   overlap | {label} | LoRAs selected per model call: {selected or 'no model call'}")
        alone = results["runs"].get(label, {}).get("calls", [])
        print(f"   alone   | {label} | LoRAs selected per model call: "
              + " ".join("+".join(f"{name}@{strength:g}" for name, strength in c["loras_selected"]) or "none" for c in alone))
    print("   after the overlap: copies", overlap["copies_left_after_overlap"], "| hook patches left", overlap["hook_patches_left"])
    print("   checks:", json.dumps(results["checks"]))
    print()
