"""Prints the scheduled hook comparison: checks, the two checkouts run by run, switches, loads, time and memory."""
import json
import sys
from pathlib import Path

candidate = json.loads(Path(sys.argv[1], "results.json").read_text())
reference = json.loads(Path(sys.argv[2], "results.json").read_text()) if len(sys.argv) > 2 else None

print("sampler", candidate["arguments"]["sampler"], "sigmas", [round(s, 5) for s in candidate["sigmas"]])
print("LoRA layers", candidate["lora_modules"], "in", candidate["lora_blocks"], "blocks,", round(candidate["lora_mib"], 1), "MiB")
print()
# Observations about the library, where neither answer is a failure of the candidate.
OBSERVATIONS = ("stack_in_the_other_order_equals_reference_A_B", "static_bypass_loader_twice_equals_reference_stack_A_B",
                "static_bypass_loader_twice_equals_B_alone", "hook_group_on_the_model_alone_equals_no_lora")
print("== checks (candidate); 'note' marks an observation about the library, not a pass or fail")
for name, value in candidate["checks"].items():
    mark = "note" if name in OBSERVATIONS or name.startswith("note_") else "ok  " if value is True else "FAIL" if value is False else "    "
    print(f"  {mark} {name}: {value}")

print()
print("== comparisons (candidate), latent rel per stream")
for label, c in candidate["comparisons"].items():
    first = c["first_difference"]
    print(f"  {label} against {c['reference']}: identical {c['identical']}, rel {['%.3g' % s['rel'] for s in c['latent']]},",
          "first difference", None if first is None else f"call {first['call']} {first['side']} at sigma {first['sigma']:.5f}")

if reference is not None:
    print()
    print("== the same run on both checkouts: latent and every model call's input and output digest")
    for label, r in reference["runs"].items():
        c = candidate["runs"].get(label)
        if c is None:
            print(f"  {label}: not run on candidate")
            continue
        same_calls = [a["input_sha256"] == b["input_sha256"] and a["output_sha256"] == b["output_sha256"] for a, b in zip(c["calls"], r["calls"])]
        print(f"  {label}: latent {'same' if c['sha256'] == r['sha256'] else 'DIFFERENT'} ({r['sha256'][:12]}),"
              f" model calls same {sum(same_calls)}/{len(r['calls'])}")

print()
print("== runs (candidate)")
print("  label | sampling calls | strength per model call | LoRA layers run per call | step seconds | peak device MiB | torch MiB at start | torch peak MiB | adapter copies MiB | loaded MiB after each step")
for label, r in candidate["runs"].items():
    start = r.get("torch_allocated_at_start_mib")
    print("  " + " | ".join(str(v) for v in (
        label, r["sampling_calls"], [c["multipliers"][0] if c["multipliers"] else 0 for c in r["calls"]],
        [c["adapters_ran"] for c in r["calls"]], [round(s, 2) for s in r["step_seconds"]], round(r["peak_device_used_mib"]),
        "-" if start is None else round(start), round(r["peak_torch_allocated_mib"]), round(r["peak_adapter_device_mib"]),
        [round(v) for v in r["loaded_mib_after_each_step"]])))

if candidate["arguments"].get("plan") in ("evaluations", "regional"):
    def on_call(c):
        """The LoRAs on the model at one call: set by the reference per call, or applied by the hook code."""
        strengths = c.get("reference_strengths")
        pairs = [[n, s] for n, s in sorted(strengths.items()) if s] if strengths is not None else c.get("loras_on_model", [])
        return "+".join(f"{n}{s:g}" for n, s in pairs) or "-"

    def evaluated(c):
        """The conditionings of one call: p positive, n negative, or the name the plan gave them."""
        return ",".join("pn"[name] if isinstance(name, int) else name for name in c.get("labels", c["conds"]))

    print()
    print("== LoRAs on the model at each model call (conditioning: LoRA and strength); reference runs set them per call, hook runs schedule them")
    for label, r in candidate["runs"].items():
        if label.startswith(("reference-", "hook-")):
            print(f"  {label}: " + " ".join(f"{evaluated(c)}:{on_call(c)}" for c in r["calls"]))

if "layer_trace" in candidate:
    print()
    print("== the LoRA layers on the first model call, which starts from the same latent in every run")
    for label, t in candidate["layer_trace"].items():
        print(f"  {label}: layer runs {t['layer_runs']}, same layers in the same order {t['same_layers_in_the_same_order']},"
              f" with a different output {t['layer_runs_with_a_different_output']}, first of them {t['first_layer_run_with_a_different_output']},"
              f" same input and a different output at {t['layer_runs_with_the_same_input_and_a_different_output']}")
        for which in ("first", "last"):
            e = t[f"{which}_layer_to_run"]
            print(f"    {which} layer to run {e['layer']} ({e['dtype']}): {e['different_elements']} of {e['elements']} elements differ, rel {e['rel']:.3g},"
                  f" largest difference {e.get('largest_difference_in_last_places')} last places, elements by last places {e.get('different_elements_by_last_places')}")

if "layer_groupings" in candidate:
    g = candidate["layer_groupings"]
    print()
    print(f"== the three ways to add a layer's base output and two LoRA paths, on one input: sampled from the {g['layer_runs_on_the_first_model_call']}"
          " layer runs of the first model call of one-sum-A-B; last places are those of the largest term")
    for layer in g["layers"]:
        if "skipped" in layer:
            print(f"  {layer['layer_run']} {layer['layer']}: skipped, {layer['skipped']}")
            continue
        for pair in ("B-A against A-B", "one sum against A-B"):
            e = layer[pair]
            print(f"  {layer['layer_run']} {layer['layer']} ({e['dtype']}) {pair}: {e['different_elements']} of {e['elements']} elements differ, rel {e['rel']:.3g},"
                  f" largest difference {e.get('largest_difference_in_last_places')} last places, elements by last places {e.get('different_elements_by_last_places')}")

print()
print("== loads, unloads and hook switches: before the first model call / between model calls / after the last")
for label, r in candidate["runs"].items():
    print("  " + label + ": " + ", ".join(f"{name} {e['before_first_call']}/{e['between_calls']}/{e['after_last_call']}" for name, e in sorted(r["events"].items())))
