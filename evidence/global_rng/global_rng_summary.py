"""Prints the global random stream audit: one line per result class, per library checkout."""
import json
import sys
from pathlib import Path

for path in sys.argv[1:]:
    j = json.loads(Path(path).read_text())
    print("==", Path(path).name, j["library_head"], j["device"], "cases", len(j["cases"]))
    groups = {}
    for row in j["cases"]:
        if "error" in row:
            key = ("ERROR " + row["error"][:70],)
        else:
            key = (("finite" if row["finite"] else "NOT FINITE"), ("repeatable" if row["repeatable"] else "NOT REPEATABLE"),
                   ("unchanged when disturbed" if row["same_when_disturbed"] else "CHANGES WHEN GLOBAL STREAM IS RESEEDED AFTER NOISE"),
                   ("same for another prior state" if row["same_for_other_prior_state"] else "DEPENDS ON PRIOR GLOBAL STATE"),
                   ("noise same" if row["noise_same_for_other_prior_state"] else "NOISE DIFFERS"))
        groups.setdefault(key, {}).setdefault(row["seed"], []).append(row["sampler"])
    for key, by_seed in groups.items():
        print(" ", " | ".join(key))
        for seed, names in by_seed.items():
            print("     ", seed, f"({len(names)}):", ", ".join(names))
    print("  noise sums", sorted({row.get("noise_sum") for row in j["cases"] if "noise_sum" in row}))
