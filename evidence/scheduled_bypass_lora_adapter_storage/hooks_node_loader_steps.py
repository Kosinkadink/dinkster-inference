"""The hook LoRA node's source tensors and, per model call, the LoRA matrix conversions of the hooked runs.

Usage: hooks_node_loader_steps.py <run directory>...
"""
import json
import sys
from pathlib import Path

for directory in sys.argv[1:]:
    directory = Path(directory)
    results = json.loads((directory / "results.json").read_text())
    head = (directory / "library-head.txt").read_text().strip()
    nodes = (directory / "nodes-head.txt").read_text().strip() if (directory / "nodes-head.txt").exists() else "none"
    arguments = results["arguments"]
    print(f"== {directory.name}: library {head}, nodes {nodes}, sampler {arguments['sampler']}, cfg {arguments['cfg']}, size {arguments['size']}")
    failed = [name for name, value in results["checks"].items() if value is False]
    print("   checks:", sum(1 for v in results["checks"].values() if v is True), "pass,", len(failed), "fail", failed or "")
    node_calls = results.get("node_calls", [])
    print("   hook LoRA node calls:", len(node_calls))
    for name in sorted({call["lora"] for call in node_calls}):
        mine = [call for call in node_calls if call["lora"] == name]
        print(f"   LoRA {name}: {len(mine)} node calls, source dicts {len({call['raw_dict'] for call in mine})}, "
              f"matrices that are inference tensors {sorted({call['inference_matrices'] for call in mine})} of {mine[0]['matrices']}, "
              f"inference mode after the call {sorted({call['inference_mode_after_the_call'] for call in mine})}, "
              f"grad after the call {sorted({call['grad_enabled_after_the_call'] for call in mine})}"
              + (f", resident RAM the node reports {mine[0]['resident_ram_mib']:.1f} MiB" if "resident_ram_mib" in mine[0] else "")
              + (f", AIMDO reader {mine[0]['aimdo_reader']}, matrices on the file mapping {mine[0]['matrices_on_the_file_mapping']}"
                 if "aimdo_reader" in mine[0] else ""))
    for label, run in results["runs"].items():
        calls = run["calls"]
        steps = run["step_seconds"]
        print(f"   {label}: latent {run['sha256'][:12]}, torch peak {run['peak_torch_allocated_mib']:.0f} MiB, "
              f"copies left after the run {run['adapter_copies_left_after_run']}, process RSS after the run {run['process_rss_gib']:.2f} GiB, "
              f"seconds per step after the first {sum(steps[1:]) / len(steps[1:]):.2f}")
        if not label.startswith("hook-"):
            continue
        reference = results["runs"]["reference-" + label[len("hook-"):]]
        mean = lambda seconds: sum(seconds[1:]) / len(seconds[1:])  # noqa: E731
        print(f"     against its reference: latent equal {run['sha256'] == reference['sha256']}, "
              f"seconds per step after the first {mean(steps) - mean(reference['step_seconds']):+.2f}, "
              f"torch peak {run['peak_torch_allocated_mib'] - reference['peak_torch_allocated_mib']:+.0f} MiB, "
              f"conversions in the run {run['lora_matrix_casts']}, MiB converted in the run {run['lora_matrix_cast_mib']:.0f}")
        print("     model call | conversions | MiB converted | device copies held MiB"
              + (" | torch allocated MiB | process RSS MiB" if "torch_allocated_mib" in calls[0] else "") + " | LoRAs on the model")
        for index, call in enumerate(calls):
            loras = "+".join(f"{name}@{strength:g}" for name, strength in call["loras_on_model"]) or "none"
            print(f"     {index} | {call['lora_matrix_casts']} | {call['lora_matrix_cast_mib']:.1f} | {call['adapter_device_mib']:.1f}"
                  + (f" | {call['torch_allocated_mib']:.0f} | {call['process_rss_mib']:.0f}" if "torch_allocated_mib" in call else "")
                  + f" | {loras}")
    print()
