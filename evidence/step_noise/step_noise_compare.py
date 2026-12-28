"""Compares step noise outputs of other checkouts with main's, case by case.

Usage: step_noise_compare.py <directory> <device> <main tag> <tag>...
"""
import json
import sys
from pathlib import Path

import torch

directory, device, main_tag, *tags = sys.argv[1:]
directory = Path(directory)


def load(tag):
    return (json.loads((directory / f"{device}_{tag}.json").read_text()), torch.load(directory / f"{device}_{tag}.pt"))


def flags(row):
    """The conditions under which a case kept its serial value."""
    if "error" in row:
        return "ERROR " + row["error"][:60]
    names = (("repeatable", "repeat"), ("differs_for_other_seed", "seed changes it"), ("same_for_other_prior_state", "prior state"),
             ("same_with_unrelated_draws_before_noise", "draws before"), ("same_with_unrelated_draws_after_noise", "draws after"))
    held = [short if row[key] else f"NOT {short}" for key, short in names]
    held.append("parallel" if all(row["parallel_equals_serial"]) else "NOT parallel")
    return ", ".join(held)


main_rows, main_tensors = load(main_tag)
print(f"device {device}; main: inference {main_rows['library_head'][:8]}, sampling pack {main_rows['sampling_pack_head'][:8]}, torch {main_rows['torch']}")
print("holds: repeat = repeated call equal; seed changes it; prior state = other global seed before noise; draws before/after = unrelated global draws before/after noise preparation; parallel = two threads equal their serial values")
print()
print(f"== {main_tag}")
groups = {}
for row in main_rows["cases"]:
    groups.setdefault(flags(row), []).append(f"{row['sampler']} | {row['noise']}")
for held, labels in groups.items():
    print(f"  {len(labels)} cases hold: {held}")
    if len(groups) > 1:
        for label in labels:
            print("     ", label)

for tag in tags:
    rows, tensors = load(tag)
    print()
    print(f"== {tag}: inference {rows['library_head'][:8]}, sampling pack {rows['sampling_pack_head'][:8]}")
    groups = {}
    for row in rows["cases"]:
        label = f"{row['sampler']} | {row['noise']}"
        if "error" in row or label not in main_tensors:
            verdict = "no comparison"
        else:
            ours, theirs = tensors[label], main_tensors[label]
            same = torch.equal(ours["serial"], theirs["serial"]) and torch.equal(ours["serial_other_seed"], theirs["serial_other_seed"])
            rel = ((ours["serial"].double() - theirs["serial"].double()).norm() / theirs["serial"].double().norm()).item()
            verdict = "serial values EQUAL main" if same else "serial values DIFFER from main"
            if not torch.equal(ours["noise"], theirs["noise"]):
                verdict += ", INITIAL NOISE DIFFERS"
            row["rel"] = rel
        groups.setdefault((verdict, flags(row)), []).append((label, row.get("rel")))
    for (verdict, held), labels in groups.items():
        print(f"  {len(labels)} cases: {verdict}; hold: {held}")
        for label, rel in labels:
            print("     ", label, "" if not rel else f"(relative difference {rel:.3g})")
