"""Prints what one run of the suite gave, for each test file and in all, from its JUnit file."""
import collections
import sys
import xml.etree.ElementTree as ET

path, mode = sys.argv[1], sys.argv[2]
files = collections.defaultdict(collections.Counter)
bad = []
for case in ET.parse(path).getroot().iter("testcase"):
    name = case.get("classname", "").split(".")
    file = next((part for part in name if part.endswith("_test") or part.endswith("_cuda")), ".".join(name[:2]))
    if name and name[0] in ("comfy_test", "comfy_quant"):
        file = name[0]
    kinds = {child.tag for child in case}
    kind = "failed" if "failure" in kinds else "error" if "error" in kinds else "skipped" if "skipped" in kinds else "passed"
    files[file][kind] += 1
    if kind in ("failed", "error"):
        bad.append(f"{kind.upper()} {mode} {case.get('classname')}::{case.get('name')}")
total = collections.Counter()
for file in sorted(files):
    total.update(files[file])
    print(f"FILE {mode} {file}: " + ", ".join(f"{count} {kind}" for kind, count in sorted(files[file].items())))
print(f"TOTAL {mode}: " + ", ".join(f"{count} {kind}" for kind, count in sorted(total.items())))
for line in sorted(bad):
    print(line)
