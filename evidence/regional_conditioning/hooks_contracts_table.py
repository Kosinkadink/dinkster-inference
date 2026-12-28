"""Prints, per case of the `contracts` plan, the model calls and sampling seconds of the candidate, the same
conditionings with no evaluation skipped, and the reference, and whether the latents are the same."""
import json
import sys
from pathlib import Path

CASES = ("zero-A", "quarter-A-off-on", "shared-A-left-B-off-on", "picture-left-A", "frames-A", "overlap-A-B", "windows-frames-A")


def cell(run):
    return "-" if run is None else f"{run['model_calls']} calls, {sum(run['step_seconds']):.1f} s"


for folder in sys.argv[1:]:
    r = json.loads(Path(folder, "results.json").read_text())
    runs, checks = r["runs"], r["checks"]
    passed = [v for k, v in checks.items() if isinstance(v, bool) and not k.startswith("note_")]
    print(f"== {Path(folder).name}: size {r['arguments']['size']}, cfg {r['arguments']['cfg']}, latent {r['shape']},"
          f" source frames {r.get('source_frames')}, context windows {r.get('context_windows')}")
    print(f"   checks passed {sum(passed)}, failed {len(passed) - sum(passed)}; no LoRA: {cell(runs['base'])}")
    print("   case | candidate | every evaluation made | reference | candidate latent equals: every evaluation, reference")
    for case in CASES:
        hook, every, reference = (runs.get(f"{prefix}{case}{suffix}") for prefix, suffix in (("hook-", ""), ("hook-", "-every-call"), ("reference-", "")))
        same = [None if other is None else hook["sha256"] == other["sha256"] for other in (every, reference)]
        print(f"   {case} | {cell(hook)} | {cell(every)} | {cell(reference)} | {same[0]}, {same[1]} | {hook['sha256'][:12]}")
    print()
