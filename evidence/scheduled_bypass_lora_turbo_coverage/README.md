# H3 Turbo adapter as a scheduled hook: 200 block sites covered by construction, 8 token-refiner sites dropped, inputs missing

Coverage check only. No Turbo fidelity run was made: the adapter file and both reference
checkpoints are absent from SidePC, and a scheduled hook does not reach 8 of the adapter's
208 sites. Both are stated here before any unmatched run.

## The reference this would be compared against

Read from dinkster-runtime origin/main 4ea21ddbb31f8bae3c96b9d3332abe0101428b51,
`benches/results/comfy_server/minimax_h3_lora_bypass_fidelity` and
`benches/comfy_server/fidelity.py`:

- adapter `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` through
  `LoraLoaderModelOnly` at strength 1.0;
- reference: stock ComfyUI on `minimax_h3_fl2va_bf16.safetensors` started with
  `--fp32-unet`;
- compared: stock ComfyUI and the runtime on `minimax_h3_fl2va_int8_convrot.safetensors`
  (the name in the receipts; `benches/comfy_server/workflows/minimax_h3.json` itself names
  `minimax_h3_fl2va_pruned_int8_convrot.safetensors`);
- text to video with audio, 1344x768, length 56 at 24 fps, `res_multistep`, `simple`,
  seed 1064, one step;
- the receipts hold cosine similarity and relative RMS error of the video and audio
  latents only. For the Turbo adapter, 1024 rows, refiner pairs beside the weights:
  runtime 0.99435 / 0.97861, stock ComfyUI on int8 0.79794 / 0.83637. The reference
  latent itself is not in the repository.

The adapter (from `minimax_h3_lora_cost` and the runtime's site list): 416 BF16 tensors,
1,956,118,528 bytes, sha256
2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e. 200 sites are
`qkv_proj`, `out_proj`, `fc1`, `fc2` in each of the 50 blocks; 8 sites are the same four
layers in `token_refiner.blocks.0` and `token_refiner.blocks.1`. Ranks 128 and 384.

## Unsupported: the 8 token-refiner sites do nothing as a hook

run69, SidePC RTX 3090, dinkster-inference ae9c4c17971438e6ebf733b77d3ad0b946861e58,
MiniMax H3 ref2va (pruned int8) at the small size, 6 steps, CFG 2, seed 2374
(`hooks_refiner_sites_gpu.py`). A synthetic rank-16 LoRA targets only the 8 linear layers
of the token refiner.

| Run | Result | Refiner layers acted on when the refiner ran | Hook adapter calls on refiner layers |
| --- | --- | --- | --- |
| no LoRA | 7a36af9f39fe | 0 | 0 |
| static bypass loader, strength 1 | 3efa936700ad | 8 bypass forwards | 0 |
| hook group on both conditionings, strength 1 | 7a36af9f39fe | 0 selected adapters, 0 dispatch hooks | 0 |
| no LoRA again | 7a36af9f39fe | 0 selected (8 dispatch hooks left installed, none selected) | 0 |

- The hooked run equals no LoRA bit for bit. The static bypass run differs from no LoRA
  by a relative 0.444 on video and 0.185 on audio, so the LoRA is not a no-op.
- Cause: H3 runs its text projection and token refiner while the conditioning is encoded,
  once per conditioning (twice per sampling at CFG 2), with 0 model calls made so far and
  outside any model call. A weight hook is selected around model calls, so nothing is
  selected on the refiner's layers when they run. The dispatch hooks are installed on the
  8 layers afterwards and are never entered.
- It is a silent drop, not a refusal: `hook_runs_as_adapter` returned True for this hook
  before sampling and nothing was logged or raised.

So a scheduled-hook run of the Turbo adapter would apply 200 of its 208 sites, while the
reference applies all 208 (the refiner's pairs merged or beside the weights).

## The 200 block sites

The four layer kinds are among the 250 block linear layers that the synthetic rank-16
LoRA of the earlier runs drives through hook adapters with results bit-identical to the
reference (`../scheduled_bypass_lora_exact`, `../scheduled_bypass_lora_adapter_storage`).
That covers the sites by construction. It does not cover the Turbo file's own key names,
alpha, ranks 128 and 384 or BF16 storage: not checked, the file is absent.

## Missing on SidePC

Searched by name over the whole C: drive.

| Input | State |
| --- | --- |
| `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | absent |
| `minimax_h3_fl2va_bf16.safetensors` (reference checkpoint) | absent |
| `minimax_h3_fl2va_int8_convrot.safetensors` (receipts' checkpoint) | absent |
| seed 1064 reference latent, video and audio | not stored anywhere read; the bench deletes its output directory |
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | present in other threads' lanes only |
| Qwen text encoders (int8, nvfp4_awq), video and audio VAEs | present |

Where the adapter is, by reading only: dinkster-runtime `benches/comfy_server/lora_merge_modes_test.py` defaults to
`/mnt/data3/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` on RipperPC, and the
receipts ran with `--models-dir /home/kosin/Dinkster/Models` there. No download address for it is in
the workspace's ComfyUI, workflow_templates, docs or embedded-docs checkouts. Nothing on RipperPC was read.

SidePC has a 24 GiB RTX 3090 and 61.6 GiB of RAM. Whether the bf16 checkpoint with
`--fp32-unet` runs there at 1344x768 was not tested.

## Requirements before a full fidelity launch

Read again later from the same receipts and from a name search of `minimax_h3_*.safetensors`
over the whole C: drive. Nothing was copied, downloaded or run for this.

The prior recipe, from `turbo_rows1024_refiner_beside.json` (2026-12-13, RipperPC):

```
benches/comfy_server/fidelity.py --comfy-dir <ComfyUI> --models-dir /home/kosin/Dinkster/Models
  --workflow benches/comfy_server/workflows/minimax_h3.json
  --reference minimax_h3_fl2va_bf16.safetensors --set sigmas.steps=1
  --set 'unet.unet_name="minimax_h3_fl2va_int8_convrot.safetensors"'
  --lora /mnt/data3/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
  --lora-strength 1.0 --reference-server-args=--fp32-unet
```

Seed 1064 is the script's default. The cost receipts of the same adapter name ComfyUI
9088485f9e8b7df968a10e4a5d6b80266285e596 and dinkster-runtime
a9a896be95912c422c5d12751560bccc8b538cd8, and map `loras` to
`/home/kosin/Dinkster/Models/loras/research-data3` as well.

| Needed | On SidePC | Requirement |
| --- | --- | --- |
| Turbo adapter, sha256 2339acdf...b111e, 1.82 GiB of matrices | absent | an approved route from RipperPC `/mnt/data3/models/loras/`; no download address is known |
| Reference: `minimax_h3_fl2va_bf16.safetensors` with `--fp32-unet` | absent; its size is in no receipt | the file and a way to run it in fp32 on a 24 GiB card, untested; or a saved seed 1064 one-step reference latent, video and audio, exported where the reference already runs |
| `minimax_h3_fl2va_int8_convrot.safetensors`, the name in the fidelity command | absent | the file, or a ruling that the pruned checkpoint stands in |
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, 19.53 GiB | 10 paths, all in other threads' lanes or lane-like folders, none in this lane | leave to use one in place, or an approved copy route. The copy under `C:\dinkster-win-lane\e2e_2374\Models` has sha256 e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a, the checkpoint hash in the cost receipts |
| Text encoder and VAEs of the workflow | present, in other lanes | the same leave |
| Disk | 179.6 GiB free on C: | enough for the adapter and one 19.53 GiB checkpoint; the bf16 file's size is unknown |
| GPU | no claim held | a SidePC 3090 claim |

This lane holds only `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (19.53 GiB) and a
saved conditioning.

## The refiner fix

The 8 refiner sites have a fix on the integration line:
c22625b03a39d0ea2377faed4f1cd8d2ff84641a, "Run H3 text hooks with each conditioning's
selected strength" (`model_base.py`, tests in `hook_bypass_test.py`), an ancestor of
7c55e36b1edd7a23e8250287fd014b3f06ed2171. The small refiner-only control of run69 has not
been repeated on it. It needs nothing this lane lacks except a 3090 claim.

## Other differences from the earlier scheduled-bypass evidence

- Those runs use the ref2va pruned checkpoint with a reference clip; the bench is fl2va
  text to video.
- Those runs compare a hooked run with a multi-call reference of the same library on the
  same checkpoint, bit for bit. The bench compares an int8 run with an fp32 run of
  another checkpoint by cosine similarity. The two answer different questions and should
  stay separate.

## Files

- `hooks_refiner_sites_gpu.py`: the check; run through `../scheduled_bypass_lora_exact/hooks_exact_chain.ps1 -Script`.
- `run69-refiner-sites-ae9c4c17-small/`: `results.json`, `run.txt`, GPU state before and
  after, library head.
