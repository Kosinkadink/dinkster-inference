# MiniMax H3 placement probe

Diagnostic for Kosinkadink/comfy-vibe-station#2374. Not for merging.

`h3_probe.py` samples the MiniMax H3 diffusion model through this library with seeded
synthetic text states and reports, for each run: step times (the device is waited for at
each step), weight bytes copied to the device by step, bytes read from the file,
page-locked host bytes, resident weights, process RSS, device memory and a digest of the
latent. It changes nothing in the library; the counters wrap three library functions from
outside.

```
PYTHONPATH=<this repository> python tools/h3_placement/h3_probe.py --ckpt <h3 diffusion file> \
    --width 832 --height 480 --length 124 --steps 5 --runs 2 --json report.json
```

- `--placement aimdo` (default) initializes comfy-aimdo as ComfyUI's `main.py` does, so
  the model loads as `ModelPatcherDynamic`; `--placement legacy` leaves it out.
- Pressure: `hold_vram.py` is a second holder of the card; `run_set.sh` starts it before
  or beside the probe (`HOLD=`, `HOLD_AFTER=`) and can limit host memory (`MEMMAX=`).
  `--no-page-lock` turns page-locked host copies off. `--ckpt-b` with `--sequence a,b,a`
  alternates two models on the device.
- Hooks: `--lora FILE --lora-mode patch|bypass|hook`, `--context-length N`.
- Scheduled LoRA: `--lora-mode hook --hook-until P` puts the LoRA on the conditioning as a
  weight hook that ends at share P of sampling. References for it: `--lora-mode bypass
  --bypass-until N` (the bypass paths add nothing after N steps), `--split-at N` (the LoRA
  model samples N steps and the model without it the rest, as two sampling calls) and
  `--lora-skip NAME` (leave out LoRA tensors, such as `token_refiner`, which a hook never
  reaches). `--save FILE` also writes each step's input and denoised latents beside FILE.
  `--trace-adapters N` and `--trace-fused` count LoRA and fused linear calls.
  `count_lora_layers.py` lists the layers a LoRA reaches.
- `--span N` runs only the first N blocks (the rest pass their rows through); with
  `--span-queue` the block loop's prefetch queue holds that span only, which shows what a
  device keeps when it executes part of the model. `--log-info` prints the library's log.
- `--governor recording_governor:install` records what the three calls of
  `register_external_cuda_governor` (branch `external-cuda-governor-2374`) are handed.
  `--governor ring_governor:install` installs dinkster-runtime's
  `pytorch_streamer.Governor` (branch `pytorch-fallback-streamer-2374`), which needs that
  branch's `python/` on `PYTHONPATH` and its library in `DINKSTER_FFI_LIB`.
- `compare_latents.py a.pt b.pt` compares latents saved with `--save`;
  `summarize.py report.json ...` prints reports.

A set file for `run_set.sh` has one case a line, `<label> [NAME=value ...] <arguments>`:

```
aimdo-832 --ckpt /models/h3.safetensors --width 832 --height 480 --length 124 --steps 5 --runs 2
hold4 HOLD=4 --ckpt /models/h3.safetensors --width 832 --height 480 --length 124 --steps 5 --runs 2
```
