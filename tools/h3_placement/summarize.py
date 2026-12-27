"""Prints one block for each probe report (a file written by h3_probe.py --json) named on the command line."""
import json
import sys

for f in sys.argv[1:]:
    r = json.load(open(f))
    print(f, r["patcher"], "peak_rss %.1f GB peak_dev %.2f GiB" % (r["peak_rss"] / 1e9, r["peak_device_used"] / 2**30))
    for x in r["runs"]:
        print("  ", x.get("model"), "first %.2f" % x["first_step_from_start_s"], "later", [round(v, 2) for v in x["later_steps_s"]],
              "to_dev GB/step", [round(b / 1e9, 2) for b in x["weight_bytes_to_device_by_step"]],
              "loaded", {k: round(v / 1e9, 2) for k, v in x.get("loaded_sizes", {}).items()},
              "pinned %.2f" % (x["page_locked_bytes"] / 1e9), "rss %.1f" % (x["rss_after"] / 1e9),
              "file %.1f" % (x["weight_bytes_read_from_file"] / 1e9), x["digest"])
    if r.get("governor"):
        print("   governor", json.dumps(r["governor"])[:600])
