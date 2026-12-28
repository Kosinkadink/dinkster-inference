# Ordinary Flux sampling preflight

`tools/compare_h3_sampling.py --family flux` uses the existing H3 supervisor for three sequential rows: normal, packed and clean stock. The library remains frozen at 1d36d9751a9e39899d7ed22c96a846055c9ad5f2. This document authorizes no hardware execution.

## Keep the model assets on X570

Use the existing Flux.1-dev FP8-new file at `/home/kosin/ComfyUI-Shared/models/diffusion_models/flux1-dev-fp8-new.safetensors`, 12327385920 bytes, SHA256 bafdecaeba7b787284142247841a97f26b08185c392065666d6e48c0be9762ce. Do not substitute Schnell or the historical BF16 Dev file. The CPU preflight verifies the full checkpoint digest without loading diffusion weights.

The prompt and full sampling settings come from the retained X570 `lanes/flux-workspace-2374/fcmp1/workload/flux/workflow.json`, SHA256 69b7e800921b34307dbe2850844a4c92d339f02d3d770744942fa2dba95ae3a1. It describes a red fox on a mossy log, 1024x1024, batch 1, seed 1064, distilled guidance 3.5, CFG 1, Euler/simple, 20 steps and denoise 1. The new FP8 comparison is a fresh baseline; that historical workflow used BF16 diffusion weights and another stock revision.

The fixed encoder digests are CLIP-L 660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd and T5 XXL FP16 6e480b09fae049a72d2a8c5fbccb8d3e92febeb233bbe9dfe7256958a9167635. Both exist in `/home/kosin/ComfyUI-Shared/models/text_encoders`. Tokenizers come from the frozen library's local files. No network access is needed.

## Prepare conditioning once, under the same CPU supervisor

Use a new owned checkout and separate output directories, never the frozen H3 checkout. Set APPROVED_HEAD to the externally supplied full adapter commit, ROOT to that clean checkout, ASSETS to a new owned conditioning directory and PY to the retained X570 interpreter. Source the lane environment first. The retained stock source is `/home/kosin/comfy-vibe-station/lanes/work-2374-two-gpu-20261228/admission-6e453b47/reference`, clean at 798b234e81e0ef4de497c88937c9bacc536d6986. The retained rolling native overlay is `/home/kosin/comfy-vibe-station/lanes/work-2374-two-gpu-20261228/post2-target`.

```bash copy Copy CPU Conditioning
export CUDA_VISIBLE_DEVICES='' DINKSTER_ACCELERATOR=cpu
export PYTHONPATH="$ROOT:/home/kosin/comfy-vibe-station/lanes/work-2374-two-gpu-20261228/post2-target"
"$PY" -B "$ROOT/tools/compare_h3_sampling.py" --family flux \
  --prepare-flux-conditioning \
  --encoders /home/kosin/ComfyUI-Shared/models/text_encoders \
  --approved-head "${APPROVED_HEAD:?Exact reviewed adapter commit required}" \
  --assets "$ASSETS" --stock "$STOCK" \
  --checkpoint /home/kosin/ComfyUI-Shared/models/diffusion_models/flux1-dev-fp8-new.safetensors \
  --output-dir "$ROOT/.amp/in/artifacts/flux-conditioning"
```

Preparation runs one CPU child through the existing lock, deadline, bounded writer and signal cleanup. It hashes both encoders, loads them on CPU in float32 and saves only the selected prompt's conditioning plus pooled CLIP output and guidance. It refuses existing conditioning files. It never initializes AIMDO devices or loads the diffusion model. Plan for the FP32 encoder and checkpoint state memory on X570; do not run concurrently with H3 preparation or sampling.

## Compare CPU inputs in three isolated children

```bash copy Copy CPU Preflight
"$PY" -B "$ROOT/tools/compare_h3_sampling.py" --family flux \
  --approved-head "${APPROVED_HEAD:?Exact reviewed adapter commit required}" \
  --assets "$ASSETS" --stock "$STOCK" \
  --checkpoint /home/kosin/ComfyUI-Shared/models/diffusion_models/flux1-dev-fp8-new.safetensors \
  --output-dir "$ROOT/.amp/in/artifacts/flux-preflight"
```

Each final child forces empty CUDA visibility and the CPU accelerator and checks zero CUDA devices and unavailable CUDA. Normal and packed must have identical native import identities. Stock resolves only the separate stock source and native namespace, with the rolling PYTHONPATH removed. All three must agree on saved conditioning bytes, encoder digests, latent shape, complete initial noise bytes and all 21 sigma values. The schedule comes from each source's ordinary Flux sampling object, not H3 FLOW_AV or Schnell parameters. A future loaded model must reproduce that exact schedule.

The manifest also freezes latent dtype, seed, sampler, scheduler, step count, denoise, compute dtype, sampling shift and planned CK INT8 attention. The rows must agree on actual CLI fast flags, asynchronous offload, deterministic and non-blocking settings. GPU rows must execute the same CK attention entry points.

The supervisor pins Torch 2.16.0+cu132, Kitchen 0.2.45, rolling AIMDO 0.6.2.post2 and stock AIMDO 0.6.2. Current binary hashes are retained in the receipts, including the rolling control hash inherited from the corrected H3 supervisor. Stop on any mismatch rather than substituting a binary. CPU preflight certifies no physical capacity, transfer overlap, output quality or sampling performance.

## Hardware remains a separate approval

Flux receipts inventory loaded weight module classes, logical and quantized storage dtypes and quantization formats. During each sampling pass, an observer counts completed Torch dispatch operations whose names contain `mm`, including scaled matrix multiplies, and records operand logical/storage dtypes and devices. Failed operations are recorded separately and rethrown; the observer changes no math or fallback policy and retains no tensor operands. Both passes require nonempty completed matrix-multiply and CK attention receipts with no failed matrix multiplies. These are dispatch observations, not proof of a particular physical FP8 GPU kernel or its performance; inspect the retained CUDA trace for that claim.

The preflight digest and exact clean adapter pin require review before any later hardware request. The existing supervisor retains no-retry execution, parent-death and stop handling, native mapping attestation, full 20-forward sampling bounds, finite outputs, exact normal/packed equality before stock, separate stock error reporting, packed-source physical H2D attribution and cleanup gates. No alternate launcher or step truncation is introduced. GPU execution has not been qualified by the CPU adapter controls.
