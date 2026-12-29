"""Summarizes the four reports of apply_lora_curve_support.ps1 and checks what they must show.

    python apply_lora_curve_support_summary.py <folder>
"""
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
runs = {name: json.loads((folder / f"{name}.json").read_text(encoding="ascii"))
        for name in ("base_with_curve", "candidate_with_curve", "base_without_curve", "candidate_without_curve")}
reference = runs["base_with_curve"]["cases"]
lines = [f"{name}: strength_curve_found={run['strength_curve_found']} supports_model_hooks={run['supports_model_hooks']}"
         for name, run in runs.items()]
checks = {}


def scale(entry):
    # predictions are x * scale for x = (1, 2)
    return [float.fromhex(pair[0]) for pair in entry["predictions"]]


lines.append("")
lines.append("case | run | result | adapter files read | keyframe groups")
for case in reference:
    for name, run in runs.items():
        entry = run["cases"][case]
        result = entry["error"].split(":")[0] if "error" in entry else "scales " + " ".join(f"{value:g}" for value in scale(entry))
        lines.append(f"{case} | {name} | {result} | {len(entry['files_read'])} | {' '.join(entry.get('keyframe_groups', [])) or '-'}")
    needs_curve = "scheduled" in case and case != "scheduled_with_zero_strength"
    checks[f"{case}: candidate equals base on the library with the curve"] = (
        runs["candidate_with_curve"]["cases"][case].get("predictions") == reference[case]["predictions"])
    missing = runs["candidate_without_curve"]["cases"][case]
    old = runs["base_without_curve"]["cases"][case]
    if needs_curve:
        checks[f"{case}: candidate without the curve reports the update"] = missing.get("error", "").startswith("RuntimeError: Apply LoRA model schedules require") and "Update dinkster-inference" in missing["error"]
        before = case.split("_then_")[0] == "ones"
        checks[f"{case}: candidate without the curve reads no file of the scheduled row"] = missing["files_read"] == (["A.safetensors"] if before else [])
        checks[f"{case}: base without the curve fails with ModuleNotFoundError after reading a file"] = old.get("error", "").startswith("ModuleNotFoundError") and len(old["files_read"]) == 1
    else:
        checks[f"{case}: candidate without the curve equals base with the curve"] = missing.get("predictions") == reference[case]["predictions"]
        if reference[case]["keyframe_groups"]:
            checks[f"{case}: base without the curve fails with ModuleNotFoundError"] = old.get("error", "").startswith("ModuleNotFoundError")
lines.append("")
for name, passed in checks.items():
    lines.append(f"{'PASS' if passed else 'FAIL'} {name}")
lines.append("")
lines.append(f"{sum(checks.values())} of {len(checks)} checks pass")
(folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
print("\n".join(lines))
sys.exit(0 if all(checks.values()) else 1)
