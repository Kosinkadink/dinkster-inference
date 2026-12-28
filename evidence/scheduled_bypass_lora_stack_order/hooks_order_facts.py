"""Prints, per pass of the `order` plan, how far the runs are apart at the end and after the first model call,
their times, and the range over the sampled layers of how the three ways to add a layer's terms differ on one input."""
import json
import sys
from pathlib import Path

for folder in sys.argv[1:]:
    r = json.loads(Path(folder, "results.json").read_text())
    print("==", Path(folder).name, "size", r["arguments"]["size"], "cfg", r["arguments"]["cfg"], "latent", r["shape"],
          "library", Path(folder, "library-head.txt").read_text().strip())
    for label, c in r["comparisons"].items():
        first = c["first_difference"]
        print("  ", label, "| final latent rel per stream", ["%.3g" % s["rel"] for s in c["latent"]], "| first model call that differs",
              None if first is None else (first["call"], first["side"], ["%.3g" % d["rel"] for d in first["difference"]]))
    for label, run in r["runs"].items():
        print("  ", label, run["sha256"][:12], "%.1f s" % sum(run["step_seconds"]), "torch peak %d MiB" % run["peak_torch_allocated_mib"])
    g = r["layer_groupings"]
    compared = [layer for layer in g["layers"] if "skipped" not in layer]
    print("   layer runs on the first model call", g["layer_runs_on_the_first_model_call"], "compared", len(compared),
          "skipped", [layer["layer_run"] for layer in g["layers"] if "skipped" in layer])
    for dtype in ("torch.bfloat16", "torch.float32"):
        group = [layer for layer in compared if layer["B-A against A-B"]["dtype"] == dtype]
        for pair in ("B-A against A-B", "one sum against A-B"):
            share = [layer[pair]["different_elements"] / layer[pair]["elements"] for layer in group]
            rel = [layer[pair]["rel"] for layer in group]
            print("  ", dtype, len(group), "layer runs,", pair + ":", "share of elements that differ %.4f to %.4f," % (min(share), max(share)),
                  "rel %.3g to %.3g," % (min(rel), max(rel)),
                  "largest difference in last places of the largest term", max(layer[pair]["largest_difference_in_last_places"] for layer in group))
    print()
