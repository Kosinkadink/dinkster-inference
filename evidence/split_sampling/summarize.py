"""Prints each run's digests and its call-by-call comparison from the results.json files beside this script."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for run in sorted(p for p in root.iterdir() if p.is_dir()):
    j = json.loads((run / "results.json").read_text())
    a = j["arguments"]
    print(f"== {run.name}: placement={a['placement']} sampler={a['sampler']} no_refs={a['no_refs']} force_forward={a['force_forward']} patcher={j['patcher']}")
    for label, r in j["runs"].items():
        extra = ""
        if r.get("handoff"):
            h = r["handoff"]
            extra = f" handoff changed {h['elements_changed']}/{h['elements']} rel {h['rebuilt_vs_state'][0]['rel']:.3g} max_abs {h['rebuilt_vs_state'][0]['max_abs']:.3g}"
        print(f"  {label}: sha {r['sha256'][:12]} calls {r['model_calls']} seconds {r['seconds']:.1f}{extra}")
        if r.get("perturbation"):
            for s, c in zip(r["call_sigmas"], r["perturbation"]):
                print(f"     sigma {s:.5f}: every +1ulp in {c['input_every_ulp'][0]['rel']:.3g} out {c['output_every_ulp'][0]['rel']:.3g} cos {c['output_every_ulp'][0]['cos']:.6f}"
                      f" | one +1ulp in {c['input_one_ulp'][0]['rel']:.3g} out {c['output_one_ulp'][0]['rel']:.3g}")
    for label, c in j["comparisons"].items():
        steps = " ".join(f"[{s['sigma']:.3f} in {s['input'][0]['rel']:.3g} out {s['output'][0]['rel']:.3g}]" for s in c["calls"])
        lat = " ".join(f"{x['rel']:.3g}/{'same' if x['identical'] else 'diff'}/cos {x['cos']:.5f}" for x in c["latent"])
        print(f"  {label}: {steps} latent(video,audio) {lat}")
