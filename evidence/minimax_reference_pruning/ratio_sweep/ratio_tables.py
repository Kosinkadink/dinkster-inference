"""Prints the tables for the MiniMax H3 reference pruning ratio sweep (scratch, CPU).

Reads, per seed, the sweep's results_ratios.json and quality.json and the earlier
chain's results_branch.json that produced the disabled and 0.7 controls.
"""

import json
from pathlib import Path

LANE = Path(__file__).resolve().parents[1]
OUT = LANE / "gpu-run"
SEEDS = {2374: OUT, 41: OUT / "seed-41"}
LABELS = {"dense_1": "disabled (saved control)", "r30_1": "0.3", "r50_1": "0.5", "r70_1": "0.7 (repeat)",
          "pruned_1": "0.7 (saved control)"}


def load(path):
    return json.loads(path.read_text(encoding="ascii"))


def main():
    for seed, control_dir in SEEDS.items():
        run = OUT / f"ratios-seed-{seed}"
        sweep, quality, control = load(run / "results_ratios.json"), load(run / "quality.json"), load(control_dir / "results_branch.json")
        timings = {}
        for record in control["runs"]:
            if record["label"] in ("dense-1", "pruned-1"):
                timings[record["label"].replace("-", "_")] = record
        for record in sweep["runs"]:
            if record["label"].startswith("r"):
                timings[record["label"].replace("-", "_")] = record
        kept = {"dense_1": sweep["reference_rows"], "pruned_1": control["kept_reference_rows"]}
        for ratio, count in sweep["kept_reference_rows_by_ratio"].items():
            kept[f"r{round(float(ratio) * 100):02d}_1"] = count
        pairs = {tuple(c["pair"]): c for c in quality["comparisons"]}
        pairs.update({(b, a): c for (a, b), c in list(pairs.items())})
        similarity = quality["reference_similarity"]
        dense_seconds = timings["dense_1"]["total_seconds"]
        print(f"\nSeed {seed}: 0.7 repeat bit-identical to the saved control: {sweep.get('control_bit_identical')}"
              f" (decode check: {pairs[('r70_1', 'pruned_1')]['bit_identical_latents']})\n")
        print("| Ratio | Reference rows kept | Total rows | Sampling s | Speedup | SSIM to reference, all / first half / second half"
              " | PSNR to disabled dB | PSNR to 0.7 dB | Audio corr. to 0.7 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name in ("dense_1", "r30_1", "r50_1", "pruned_1"):
            t, s = timings[name], similarity[name]
            to_dense = "-" if name == "dense_1" else f"{pairs[(name, 'dense_1')]['psnr_db_mean']:.2f}"
            to_pruned = "-" if name == "pruned_1" else f"{pairs[(name, 'pruned_1')]['psnr_db_mean']:.2f}"
            audio = "-" if name == "pruned_1" else f"{pairs[(name, 'pruned_1')]['audio_correlation']:.2f}"
            print(f"| {LABELS[name]} | {kept[name]:,} of {sweep['reference_rows']:,} | {t['sequence_lengths'][0]:,} "
                  f"| {t['total_seconds']:.1f} | {dense_seconds / t['total_seconds']:.2f}x "
                  f"| {s['ssim_mean']:.3f} / {s['ssim_first_half']:.3f} / {s['ssim_second_half']:.3f} "
                  f"| {to_dense} | {to_pruned} | {audio} |")
        print(f"\n0.3 against 0.5: PSNR {pairs[('r30_1', 'r50_1')]['psnr_db_mean']:.2f} dB, "
              f"SSIM {pairs[('r30_1', 'r50_1')]['ssim_mean']:.3f}")
        print("SSIM to reference by frame:")
        for name in ("dense_1", "r30_1", "r50_1", "pruned_1"):
            print(f"  {LABELS[name]}: {similarity[name]['ssim_by_frame'][::5]}")


if __name__ == "__main__":
    main()
