# Device copies of scheduled bypass LoRA matrices: one per hook before, one per LoRA after

Scheduled bypass LoRA hooks keep device copies of their matrices from first use to the
end of the sampling run. On the prototype each hook kept its own, so one LoRA on two
conditionings was copied twice and two LoRAs on two conditionings four times
(`../scheduled_bypass_lora_exact`, run10: 1159 MiB of copies, about 900 MiB less of the
model loaded). Matrix sharing by source tensor entered with
5a9d68b534090743f3321bf3a585eb2e460e66ff (`serialized-adapter-matrices-2374`).

This is a controlled replay on the SidePC RTX 3090 of the same hooked runs before and
after that change, with the harness of the earlier passes.

| Revision | What keeps the copies |
| --- | --- |
| cedff0ea8eee1adec29b8ff5692db2ac647b9c65 (parent of 5a9d68b5; same storage code as the prototype 165990ac) | `HookAdapters.device_weights`, keyed by the adapter object of one hook on one layer. Filled at the layer's first forward with that hook, kept across hook switches, cleared by `release()` from `ModelPatcherDynamic.clean_hooks()`. |
| 5a9d68b534090743f3321bf3a585eb2e460e66ff (`serialized-adapter-matrices-2374`, one commit on cedff0ea) | Keyed by (matrix tensor identity, device, dtype) with the tensor's version counter; alpha and strength are not stored. One store per model, cleared by `release()`. The revision has no memory jobs. |
| 0cc9d6798f3c5743adc4a472f1f0b7b431028197 (`compose/controls-output-slices-2374`, the newest commit on the remote that changes `hook_bypass.py`) | The same key. The copies belong to the memory job of the calling context and go when that job is released; a caller in no job uses a store that `release()` clears. |

## Result

Full size (480x832, 56 frames), `euler`, 6 steps, CFG 2, so 12 model calls that
alternate positive and negative conditioning. A and B are two rank 16 LoRAs on the same
250 linear layers, 290 MiB each on the device. Each conditioning has its own hook group.
"Reference" is the run without hook code that the hooked run is compared with.

| Hooked run | Hooks, LoRAs | Copies before | Copies after | Torch peak before | Torch peak after | Reference torch peak | Least model loaded before | after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| on-off: A on both conditionings, steps 1 to 3 | 2, 1 | 580 MiB | 290 MiB | 3131 | 2841 | 2840 | 19425 | 19585 |
| A-B-alternating: A and B take turns, same on both conditionings | 4, 2 | 1159 MiB | 580 MiB | 3712 | 3132 | 3131 | 18529 | 19425 |
| crossed-alternating: A then B on positive, B then A on negative | 4, 2 | 1159 MiB | 580 MiB | 3712 | 3131 | 3131 | 18529 | 19425 |
| A-two-strengths: A at 1 on positive and at 0.5 on negative, every step | 2, 1 | 580 MiB | 290 MiB | 3131 | 2841 | 2840 | 19425 | 19585 |

Before is run44 on cedff0ea, after is run45 on 0cc9d679. Peaks and loaded sizes are MiB.

run47 is the sharing commit 5a9d68b5 alone, the same four pairs. Its copies and torch
peaks equal run45's in every row (290, 580, 580, 290 MiB; 2841, 3132, 3131, 2841), and
the least model loaded is 19553, 19425, 19425 and 19585 MiB. So the whole reduction
comes from that one commit, and the later commits up to 0cc9d679 do not change it.

- After the change the copies are one per LoRA, the torch peak equals the reference's,
  and the two runs with four hooks no longer push about 900 MiB of the model off the
  device (18529 MiB before, 19425 after, which is what their references keep).
- Nothing else changed: all 14 runs give the same final latent on the three revisions,
  and the input and output of every model call are the same (`copies_per_call.txt`).
- Every hooked run is bit-identical to its reference on the three revisions, with the
  intended LoRA and strength on the model at every call. That includes A-two-strengths,
  where the two conditionings use the same matrices at different strengths in
  alternating calls: the shared copy carries no strength.
- Step times of a hooked run equal its reference's within 0.07 s on every revision.
  run47 as a whole ran about 0.3 s per step slower than run44 and run45, references
  included, so that is the machine and not the revision. One sample each.
- After each pass no copies are left, no hook patches remain, and the no-LoRA run
  repeats bit for bit. All checks pass: 16 of 16 in run44, run45 and run47.

`copies_per_call.txt` has the copies after each model call. Before, a hook's copy
appears at its first call (290, 580, 870, 1159 for four hooks). After, a second hook on
the same LoRA adds nothing.

## Whose job holds the copies

On 0cc9d679 `CFGGuider.sample` runs inside a memory job: `_runs_its_model` wraps it in
`memory_reservations.exclusive` and `executing`, and both give a caller that has no job
one for the block. So in run45 the copies belong to the job of each sampling call and
go when that call returns. That is read from the source; run45 did not record it.

run46 records it, and widens the job: three pairs on 0cc9d679 at the small size
(320x512, 22 frames) with the harness opening `memory_reservations.job()` around each
sampling call, as a managed caller does, so the library joins the caller's job. run43 is
the same runs without that.

- All 12 model calls of every run in run46 are inside a job.
- The copies are 290 MiB for on-off and A-two-strengths and 580 MiB for
  crossed-alternating, in run43 and in run46.
- When the caller's job ends, no job holds copies and none are held outside a job,
  after every one of the 12 runs.
- The 10 runs that run43 and run46 share give the same latents and the same input and
  output for every model call. All checks pass (12 of 12 in run43, 14 of 14 in run46).

## How the harness builds the hooks

`hooks_exact_gpu.py --plan evaluations` builds one hook group per conditioning with
`hooks.create_hook_lora(loras[name], 1.0, 0.0)` from one state dict per LoRA, and
attaches it with `hooks.set_hooks_for_conditioning`. Two groups for the same LoRA are
therefore separate hook and adapter objects whose matrices are the same tensors. That is
the case sharing by tensor identity covers.

## Limits

- Sharing is by tensor identity. A LoRA file loaded twice into two state dicts has
  different tensors and would be copied twice. The harness does not test that, and no
  node path was run.
- The harness is one process with one loaded model and makes one sampling call at a
  time. It shows nothing about jobs that run at once. 5a9d68b5 keeps one store and one
  set of applied adapters per model, which this replay does not stress.
- H3 runs the two conditionings as separate model calls; no call carried both.
- Synthetic LoRAs, the int8 checkpoint, Windows, one sample per timing.
- `regional-conditioning-2374` at 1d9a5a9b2d87aa99357bdd4e55242c933d54290a is based on
  cedff0ea and does not contain the sharing.

## Method

SidePC, RTX 3090 (GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under the exclusive claim,
one process at a time, torch 2.16.0+cu132, MiniMax H3 ref2va int8 checkpoint on the
dynamic patcher. `../scheduled_bypass_lora_exact/hooks_exact_chain.ps1` takes the claim
and runs `hooks_exact_gpu.py candidate` with the checkout under test first on
`PYTHONPATH`:

- run44, run45, run47: `--plan evaluations --cfg 2 --no-chains --pairs on-off,A-B-alternating,crossed-alternating,A-two-strengths`
- run43: the same with `--size small --pairs crossed-alternating,A-two-strengths`
- run46: `--size small --job --pairs on-off,crossed-alternating,A-two-strengths`

The harness gained `--pairs` (a subset of the hooked pairs), the A-two-strengths pair,
`--job`, and reads the adapters on the model from either revision's `HookAdapters`.
`--job` and the per-call job record were added after run44 and run45 had started; 5a9d68b5
has no `memory_reservations` module, so run47 has no memory job.
`hooks_storage_summary.py` prints `summary_storage.txt`; `hooks_storage_calls.py` prints
`copies_per_call.txt`. Each run directory has `results.json`, the log, the checkout's
head and the device state before and after.
