import json, sys
r = json.load(open(sys.argv[1]))
f = r["frames"]
print("shape", r["shape"], "latent frames", f["latent_frames"], "source frames", f["source_frames"], "spans", f["spans"])
for mode, m in f["runs"].items():
    print(mode, "windows", [(w["video"], w["frame_before"], w["audio"]) for w in m["windows"]])
    print("  windows holding each frame", m.get("windows_holding_each_frame"))
    print("  lora effect per frame (rel)", ["%.3f" % v for v in m["lora_effect_per_frame"]])
    for name, c in m["cases"].items():
        print("  ", name, "calls", c["model_calls"], "max weight err %.2e" % c["largest_weight_error"], "max residual %.2e" % c["largest_residual"],
              "audio==base", c["audio_identical_to_base"], "right==base", c.get("right_half_identical_to_base"), "same windows", c["same_windows"])
        print("     intended ", ["%.4f" % v for v in c["intended"]])
        print("     recovered", ["%.4f" % v for v in c["recovered"]])
for k in ("one-strength-short_error", "one-picture-short_error"):
    print(k, "|", f.get(k))
for name, run in r["runs"].items():
    print(name, "calls", run["model_calls"], "sec %.1f" % run["seconds"], "peak MiB %.0f" % run["peak_device_used_mib"], run["sha256"][:12])
failed = [k for k, v in r["checks"].items() if v is not True]
print("checks", len(r["checks"]), "not true", failed)
