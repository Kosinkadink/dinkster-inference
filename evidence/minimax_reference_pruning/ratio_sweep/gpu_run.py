"""MiniMax H3 reference pruning on the Python path: GPU timing and output comparison (scratch).

Mirrors the Python branch of the MiniMax H3 Reference to Video node and the stock
sampling settings (res_multistep, simple, 20 steps, positive-only guider) with the
library called directly. Stages run as separate processes so each model's memory is
released before the next loads.
"""
import argparse
import os
import json
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

LANE = Path(__file__).resolve().parents[1]
OUT = LANE / "gpu-run"
# A tagged rerun keeps its own latents and results and reuses the encoded reference.
RUN = OUT / os.environ["GPU_RUN_TAG"] if os.environ.get("GPU_RUN_TAG") else OUT
SHARED = Path(r"C:\dinkster-win-lane\e2e_2374\Models")
TEXT_ENCODER = SHARED / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = SHARED / "vae" / "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = SHARED / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
DIT = LANE / "models" / "diffusion_models" / "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
REFERENCE = Path(r"C:\Users\kosin\comfy-vibe-station\workflow_templates\input\woman_holding_the_pipeapple.mp4")
PROMPT = "The woman from <Video 1> holds a pineapple in a bright kitchen, smiles at the camera and says hello."
WIDTH, HEIGHT, LENGTH = 480, 832, 56
SEED = int(os.environ.get("GPU_RUN_SEED", "2374"))
STEPS = 20
RATIO = 0.7
# Ratios the "ratios" mode samples once each, in order.
RATIOS = [float(r) for r in os.environ.get("GPU_RUN_RATIOS", "0.7,0.3,0.5").split(",")]


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1), encoding="ascii")


def temporal_shape(length):
    frames = max(5, length)
    while frames % 17 != 5:
        frames += 1
    latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
    return frames, latent_t, round(frames / 24 * 40)


def video_size(w, h):
    ratio = w / h
    cw, ch = (768 * ratio, 768.0) if ratio >= 1 else (768.0, 768 / ratio)
    scale = min(1.0, math.sqrt(768 * 1344 / (cw * ch)))
    width = max(32, round(cw * scale / 32) * 32)
    height = max(32, round(ch * scale / 32) * 32)
    if w * h < width * height:
        return max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)
    return width, height


def reference_pixels(limit):
    import av
    from PIL import Image

    frames = []
    with av.open(str(REFERENCE)) as container:
        for frame in container.decode(video=0):
            rgb = frame.to_ndarray(format="rgb24")
            if not frames:
                width, height = video_size(rgb.shape[1], rgb.shape[0])
            frames.append(np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS)))
            if len(frames) == limit:
                break
    count = len(frames)
    count -= (count - 5) % 17
    return np.stack(frames[:count])


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(v) for v in value)
    return value


def load_vae(path):
    import dinkster_inference.sd as sd
    import dinkster_inference.utils as utils

    state, metadata = utils.load_torch_file(str(path), return_metadata=True)
    return sd.VAE(sd=state, metadata=metadata)


def encode():
    import dinkster_inference.sd as sd

    frame_count, _, _ = temporal_shape(LENGTH)
    pixels_u8 = reference_pixels(frame_count)
    count, ch, cw = pixels_u8.shape[:3]
    log("reference frames", pixels_u8.shape)
    pixels = torch.from_numpy(pixels_u8).float() / 255.0
    indices = list(range(0, count, 12))
    items = [{"type": "video", "data": pixels[indices], "timestamps": [i / 2.0 for i in range(len(indices))]}]

    t0 = time.perf_counter()
    clip = sd.load_clip([str(TEXT_ENCODER)], clip_type=sd.CLIPType.MINIMAX)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT, minimax_ref_items=items))
    text_seconds = time.perf_counter() - t0
    log("text encode seconds", round(text_seconds, 1), "cond", tuple(cond[0][0].shape))
    cond = to_cpu(cond)
    del clip
    import dinkster_inference.model_management as mm

    mm.unload_all_models()
    mm.soft_empty_cache()

    t0 = time.perf_counter()
    vae = load_vae(VIDEO_VAE)
    latent = vae.encode(pixels)
    vae_seconds = time.perf_counter() - t0
    log("reference latent", tuple(latent.shape), "seconds", round(vae_seconds, 1))
    block = {
        "kind": "video",
        "latent_t": latent.shape[2],
        "latent_h": ch // 16,
        "latent_w": cw // 16,
        "ref_audio_t": 0,
        "latent": latent.detach().cpu(),
        "audio_latent": None,
    }
    cond = [[c, dict(d, minimax_refs=[block])] for c, d in cond]
    OUT.mkdir(exist_ok=True)
    torch.save({"cond": cond, "reference_u8": pixels_u8}, OUT / "cond.pt")
    write_json(OUT / "encode.json", {
        "reference": str(REFERENCE), "reference_frames": count, "reference_width": cw, "reference_height": ch,
        "reference_latent": list(latent.shape), "cond_shape": list(cond[0][0].shape), "prompt": PROMPT,
        "text_encode_seconds": text_seconds, "reference_vae_encode_seconds": vae_seconds,
    })


def sample(mode, budget_minutes):
    import dinkster_inference
    import dinkster_inference.ldm.minimax.model as minimax_model
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as sample_module
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd

    # The package has no __init__, so the model module's path names the checkout in use.
    log("library", minimax_model.__file__, list(dinkster_inference.__path__))
    RUN.mkdir(exist_ok=True)
    results_path = RUN / f"results_{mode}.json"
    results = {"mode": mode, "library": minimax_model.__file__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "width": WIDTH, "height": HEIGHT, "length": LENGTH,
               "seed": SEED, "steps": STEPS, "ratio": RATIO, "runs": []}

    # Records the packed sequence length of every layout the model builds.
    seq_lens = []
    original_init = minimax_model.PackedLayout.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        seq_lens.append(int(self.seq_len))

    minimax_model.PackedLayout.__init__ = recording_init

    cond = torch.load(OUT / "cond.pt", weights_only=False)["cond"]

    def conditioning(ratio):
        if not ratio:
            return cond
        return [[c, dict(d, minimax_refs=[dict(b, sparse_prune_ratio=ratio) if b["kind"] in ("video", "video_audio") else b
                                           for b in d["minimax_refs"]])] for c, d in cond]

    block = cond[0][1]["minimax_refs"][0]
    reference_rows = block["latent_t"] * (block["latent_h"] // 2) * (block["latent_w"] // 2)
    results["reference_rows"] = reference_rows
    if mode in ("branch", "ratios"):
        from dinkster_inference.ldm.minimax import reference_pruning

        results["kept_reference_rows"] = len(reference_pruning.kept_reference_rows(dict(block, sparse_prune_ratio=RATIO)))
    if mode == "ratios":
        results["ratios"] = RATIOS
        results["kept_reference_rows_by_ratio"] = {
            str(r): len(reference_pruning.kept_reference_rows(dict(block, sparse_prune_ratio=r))) for r in RATIOS}

    t0 = time.perf_counter()
    model = sd.load_diffusion_model(str(DIT))
    results["dit_load_seconds"] = time.perf_counter() - t0
    log("DiT loaded seconds", round(results["dit_load_seconds"], 1))

    _, latent_t, audio_t = temporal_shape(LENGTH)
    latent = nested_tensor.NestedTensor((torch.zeros([1, 24, latent_t, HEIGHT // 16, WIDTH // 16]),
                                         torch.zeros([1, 32, 2, audio_t])))
    latent = sample_module.fix_empty_latent_channels(model, latent, None, None)
    noise = sample_module.prepare_noise(latent, SEED)
    results["target_rows"] = latent_t * (HEIGHT // 32) * (WIDTH // 32)
    sampler = samplers.sampler_object("res_multistep")
    model_sampling = model.get_model_object("model_sampling")

    def run(label, ratio, steps):
        guider = samplers.CFGGuider(model)
        guider.inner_set_conds({"positive": conditioning(ratio)})
        sigmas = samplers.calculate_sigmas(model_sampling, "simple", steps)
        seq_lens.clear()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamps = []

        def callback(step, x0, x, total):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())

        start = time.perf_counter()
        out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=None, callback=callback, disable_pbar=True, seed=SEED)
        torch.cuda.synchronize()
        end = time.perf_counter()
        step_seconds = [b - a for a, b in zip([start] + stamps[:-1], stamps)]
        later = sorted(step_seconds[1:])
        free, total = torch.cuda.mem_get_info()
        record = {
            "label": label, "ratio": ratio, "steps": steps, "total_seconds": end - start,
            "first_step_seconds": step_seconds[0], "step_seconds": step_seconds,
            "median_later_step_seconds": later[len(later) // 2] if later else None,
            "sum_later_step_seconds": sum(step_seconds[1:]),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "device_used_after_mib": (total - free) / 2**20,
            "sequence_lengths": sorted(set(seq_lens)),
        }
        try:
            record["dit_loaded_mib"] = model.loaded_size() / 2**20
            record["dit_size_mib"] = model.model_size() / 2**20
        except Exception as error:  # scratch diagnostics only
            record["dit_loaded_error"] = repr(error)
        results["runs"].append(record)
        write_json(results_path, results)
        log(label, "total", round(record["total_seconds"], 1), "first", round(step_seconds[0], 1),
            "median later", record["median_later_step_seconds"], "peak MiB", round(record["peak_allocated_mib"]),
            "seq", record["sequence_lengths"])
        return out, record

    _, warm_dense = run("warmup-dense", 0.0, 2)
    per_pair = warm_dense["median_later_step_seconds"] * STEPS
    if mode == "base":
        out, _ = run("base-1", 0.0, STEPS)
        torch.save([t.cpu() for t in out.unbind()], RUN / "latent_base_1.pt")
        return
    if mode == "ratios":
        # One 20-step run per ratio; the disabled and 0.7 controls come from the earlier chain.
        for ratio in RATIOS:
            name = f"r{round(ratio * 100):02d}"
            out, _ = run(f"{name}-1", ratio, STEPS)
            parts = [t.cpu() for t in out.unbind()]
            torch.save(parts, RUN / f"latent_{name}_1.pt")
            control = RUN / "latent_pruned_1.pt"
            if ratio == RATIO and control.exists():
                # The saved 0.7 latent must repeat exactly, or the saved controls do not match this session.
                saved = torch.load(control)
                same = all(torch.equal(a, b) for a, b in zip(parts, saved))
                results["control_bit_identical"] = same
                write_json(results_path, results)
                log("0.7 control bit-identical to the saved latent:", same)
                if not same:
                    sys.exit(3)
        return
    _, warm_pruned = run("warmup-pruned", RATIO, 2)
    per_pair += warm_pruned["median_later_step_seconds"] * STEPS
    repeats = max(1, min(3, int(budget_minutes * 60 // per_pair)))
    results["repeats"] = repeats
    results["estimated_pair_seconds"] = per_pair
    log("estimated seconds per dense+pruned pair", round(per_pair), "repeats", repeats)
    for i in range(1, repeats + 1):
        for name, ratio in (("dense", 0.0), ("pruned", RATIO)):
            out, _ = run(f"{name}-{i}", ratio, STEPS)
            torch.save([t.cpu() for t in out.unbind()], RUN / f"latent_{name}_{i}.pt")


def ssim_frames(a, b):
    # Luma SSIM per frame with an 11x11 Gaussian window (sigma 1.5); a, b are [T, H, W, 3] in 0..1.
    weights = torch.tensor([0.299, 0.587, 0.114], device=a.device)
    a, b = (a * weights).sum(-1)[:, None], (b * weights).sum(-1)[:, None]
    x = torch.arange(11, dtype=torch.float32, device=a.device) - 5
    g = torch.exp(-x * x / (2 * 1.5**2))
    g /= g.sum()

    def blur(v):
        v = torch.nn.functional.conv2d(v, g.view(1, 1, 11, 1))
        return torch.nn.functional.conv2d(v, g.view(1, 1, 1, 11))

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mu_a**2, blur(b * b) - mu_b**2, blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return value.mean(dim=(1, 2, 3))


def write_mp4(path, frames):
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        stream.options = {"crf": "14"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_wav(path, waveform, rate):
    data = (waveform.clamp(-1, 1).T.contiguous().numpy() * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(waveform.shape[0])
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(data.tobytes())


def decode():
    from PIL import Image

    names = sorted(p.stem[len("latent_"):] for p in RUN.glob("latent_*.pt"))
    latents = {n: torch.load(RUN / f"latent_{n}.pt") for n in names}
    log("latents", names)
    vae = load_vae(VIDEO_VAE)
    videos = {}
    for name, (video, _) in latents.items():
        image = vae.decode(video)
        videos[name] = image.reshape(-1, *image.shape[-3:]).clamp(0, 1).float().cpu()
        log("decoded video", name, tuple(videos[name].shape))
    del vae
    import dinkster_inference.model_management as mm

    mm.unload_all_models()
    mm.soft_empty_cache()
    audio_vae = load_vae(AUDIO_VAE)
    rate = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100))
    audios = {}
    for name, (_, audio) in latents.items():
        waveform = audio_vae.decode(audio).movedim(-1, 1)
        std = torch.std(waveform, dim=[1, 2], keepdim=True) * 5.0
        std[std < 1.0] = 1.0
        audios[name] = (waveform / std)[0].float().cpu()
        log("decoded audio", name, tuple(audios[name].shape), rate)

    def compare(a, b):
        va, vb = videos[a].cuda(), videos[b].cuda()
        mse = ((va - vb) ** 2).mean(dim=(1, 2, 3))
        psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))
        ssim = ssim_frames(va, vb)
        la, lb = latents[a], latents[b]
        wa, wb = audios[a], audios[b]
        n = min(wa.shape[-1], wb.shape[-1])
        wa, wb = wa[..., :n], wb[..., :n]
        error = ((wa - wb) ** 2).sum()
        return {
            "pair": [a, b],
            "bit_identical_latents": bool(torch.equal(la[0], lb[0]) and torch.equal(la[1], lb[1])),
            "video_latent_max_abs_diff": float((la[0] - lb[0]).abs().max()),
            "video_latent_relative_l2": float((la[0] - lb[0]).norm() / lb[0].norm()),
            "audio_latent_relative_l2": float((la[1] - lb[1]).norm() / lb[1].norm()),
            "psnr_db_mean": float(psnr.mean()), "psnr_db_min": float(psnr.min()),
            "ssim_mean": float(ssim.mean()), "ssim_min": float(ssim.min()),
            "audio_snr_db": float(10 * torch.log10((wb**2).sum() / error.clamp_min(1e-20))),
            "audio_correlation": float(torch.corrcoef(torch.stack([wa.flatten(), wb.flatten()]))[0, 1]),
        }

    sweep = sorted(n for n in names if n.startswith("r"))
    pairs = [(n, "dense_1") for n in names if n != "dense_1"]
    pairs += [(n, "pruned_1") for n in names if (n.startswith("pruned_") or n in sweep) and n != "pruned_1"]
    pairs += [(a, b) for i, a in enumerate(sweep) for b in sweep[i + 1:]]
    report = {"sample_rate": rate, "frames": int(videos["dense_1"].shape[0]), "comparisons": [compare(a, b) for a, b in pairs]}
    reference = torch.load(OUT / "cond.pt", weights_only=False)["reference_u8"]
    if sweep:
        # How closely each output follows the reference clip, frame by frame. The reference is
        # stretched to the output size, as the contact sheet shows it.
        stretched = torch.nn.functional.interpolate(
            torch.from_numpy(reference).cuda().float().div(255).movedim(-1, 1),
            size=tuple(videos["dense_1"].shape[1:3]), mode="bilinear", antialias=True).movedim(1, -1)
        report["reference_similarity"] = {}
        for name in names:
            video = videos[name].cuda()
            count = min(len(video), len(stretched))
            mse = ((video[:count] - stretched[:count]) ** 2).mean(dim=(1, 2, 3))
            psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))
            ssim = ssim_frames(video[:count], stretched[:count])
            report["reference_similarity"][name] = {
                "psnr_db_mean": float(psnr.mean()), "ssim_mean": float(ssim.mean()),
                "ssim_first_half": float(ssim[: count // 2].mean()), "ssim_second_half": float(ssim[count // 2:].mean()),
                "ssim_by_frame": [round(float(v), 3) for v in ssim],
            }
            log("reference similarity", name, {k: round(v, 4) for k, v in report["reference_similarity"][name].items()
                                               if k != "ssim_by_frame"})
    write_json(RUN / "quality.json", report)
    for row in report["comparisons"]:
        log(row)

    for name in ["dense_1", "pruned_1"] + sweep:
        if name in videos:
            write_mp4(RUN / f"{name}.mp4", (videos[name] * 255).round().byte().numpy())
            write_wav(RUN / f"{name}.wav", audios[name], rate)
    if sweep:
        # Rows: reference, disabled, then each ratio in rising order; the last row is the 0.7 control.
        order = ["dense_1"] + [n for n in sweep if n != "r70_1"] + ["pruned_1"]
        picks = [0, 11, 22, 33, 44, 55]
        cell_w, cell_h = 240, 416
        sheet = Image.new("RGB", (cell_w * len(picks), cell_h * (1 + len(order))))
        rows = [[Image.fromarray(reference[i]) for i in picks]]
        rows += [[Image.fromarray((videos[n][i] * 255).round().byte().numpy()) for i in picks] for n in order]
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                sheet.paste(cell.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (c * cell_w, r * cell_h))
        sheet.save(RUN / "ratio_contact_sheet.png")
        log("sheet rows", ["reference"] + order)
    elif "pruned_1" in videos:
        picks = [0, 11, 22, 33, 44, 55]
        cell_w, cell_h = 240, 416
        sheet = Image.new("RGB", (cell_w * len(picks), cell_h * 4))
        dense, pruned = videos["dense_1"], videos["pruned_1"]
        rows = [
            [Image.fromarray(reference[i]) for i in picks],
            [Image.fromarray((dense[i] * 255).round().byte().numpy()) for i in picks],
            [Image.fromarray((pruned[i] * 255).round().byte().numpy()) for i in picks],
            [Image.fromarray((((dense[i] - pruned[i]).abs() * 4).clamp(0, 1) * 255).round().byte().numpy()) for i in picks],
        ]
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                sheet.paste(cell.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (c * cell_w, r * cell_h))
        sheet.save(RUN / "contact_sheet.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["encode", "sample", "decode"])
    parser.add_argument("--mode", choices=["branch", "base", "ratios"], default="branch")
    parser.add_argument("--budget-minutes", type=float, default=120)
    options = parser.parse_args()
    # The library parses its own arguments only when asked; keep ours out of its way.
    sys.argv = sys.argv[:1]
    with torch.no_grad():
        if options.stage == "encode":
            encode()
        elif options.stage == "sample":
            sample(options.mode, options.budget_minutes)
        else:
            decode()
