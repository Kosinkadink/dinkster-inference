# Two memory jobs with scheduled LoRA hooks on one loaded model: refused with clones, unsafe on a shared patcher

Diagnostic on the SidePC RTX 3090 with dinkster-inference
f7d57e7513b48182a93a13e92e473c313993b3d6 (`overlap-removal-cpu-2374`; ae9c4c17 plus one
test). Two hooked runs of MiniMax H3 at the small size are each sampled alone, then both
are started from two threads of one process, each in a memory job of its own, on the same
loaded model. Nothing in the library was switched off or worked around: what a job met
is recorded and the process went on to the closing serialized runs.

No two model calls of different jobs were ever in flight together in any of the three
runs, so this shows nothing about the adapter selection, the matrix copies or the
numbers of overlapping forwards.

| Run | Patchers | Start | First job (crossed-alternating) | Second job (A-two-strengths) |
| --- | --- | --- | --- | --- |
| run67 | a clone of the patcher per job | together | refused: `AdmissionRefused`, `model_in_use`, temporary, before any model call | finished; equals its run alone at every model call |
| run68 | a clone per job | second job 10.2 s after the first, once the first had made 2 model calls | finished; equals its run alone at every model call | refused the same way, before any model call |
| run66 | the one patcher object for both | together | admitted, then raised `KeyError: 'xfer_dest'` while encoding its conditioning, before any model call | admitted and finished with no LoRA at any of its 12 model calls; its result is the unhooked model's (7a36af9f39fe), not its own (9b420564609f) |

## With a clone per job the library refuses the second job

`model_management.load_models_gpu` asks `memory_reservations.join_held`. The model is
held by the job that loaded it, the other job's clone carries other hook patches, and the
load is refused: "MiniMaxH3 is in use by another job with other patches, and loading it
would patch it under that job; it may load when that job ends" (`reason` `model_in_use`,
`temporary` true, 0 bytes available of 20967535680 requested). The refused job made no
model call. The job that held the model was not disturbed: its result and the input and
output of each of its 12 model calls equal its run alone, and so do the LoRAs selected
per call. Which job is refused is decided by which loads first (run67 and run68 differ).

That refusal is what prevents an overlap here. It was not bypassed.

## On one shared patcher object nothing refuses, and both jobs go wrong

`join_held` joins a job to a held model when the job's patcher is the loaded one
(`using.model is patcher`). Two jobs that sample on the same patcher object with
different hook groups are therefore both admitted. In run66:

- The first job raised `KeyError: 'xfer_dest'` in `ops.resolve_cast_module_with_vbar`,
  reached from `extra_conds` through `condition_proj` (traceback in `results.json`).
  `_prefetch` is a dict on the layer, written by one weight cast and read by the next
  step of the same cast; two threads cast the same layer at once. This is the dynamic
  weight cast, not hook code.
- The second job finished without error and without any LoRA. Its 12 model calls show an
  empty selection, torch peaked at 790 MiB as in the unhooked run, and its latent equals
  the unhooked model's exactly. Alone, the same job selects A at 1 and A at 0.5 in turn.
  Nothing reported the loss.

Why the second job lost its hooks was not isolated. Read, not run: the guider registers
hook patches on the patcher it is given (`sampler_helpers.prepare_model_patcher` calls
`register_all_hook_patches`, which starts with `restore_hook_patches`) and restores them
when its sampling ends
(`samplers.py`, `restore_hook_patches` in the `finally` of `CFGGuider.sample`), so two
samplings on one patcher object share one set of registered hook patches and either can
remove the other's.

After each of the three runs: no job holds device copies, none are held outside a job,
no hook patches are left on any patcher, and the hooked run and the unhooked run sampled
alone afterwards equal the ones before (01c13bf13647, 7a36af9f39fe).

## Limits

- One process, two Python threads, the library called directly: no graph, engine
  executor, worker process or copied worker context. A refusal that lives above the
  library was not in the path.
- No overlapping model calls happened, so nothing here supports lifting a refusal, and
  nothing here measures adapter errors, retries or selection removal under overlap.
- One run of each variant. The failure in run66 is a race; another run may fail
  differently or not at all.
- The two LoRAs are ordinary tensors built in the harness (not the node loader), rank 16
  on 250 layers, 579.7 MiB each. MiniMax H3 ref2va int8, 320x512, 22 frames, euler,
  6 steps, CFG 2, hooks on both conditionings.

## Method

`../scheduled_bypass_lora_exact/hooks_exact_chain.ps1 -Script hooks_overlap_gpu.py` takes
the exclusive claim on GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7 and runs
`hooks_overlap_gpu.py` with the checkout first on `PYTHONPATH`; torch 2.16.0+cu132.

- run66: no arguments. It ran before `--patchers` and `--stagger-calls` existed; the
  script then did what `--patchers shared --stagger-calls 0` does now, and did not yet
  record when each job started.
- run67: `--patchers clones`
- run68: `--patchers clones --stagger-calls 2`

`hooks_overlap_summary.py` prints `summary.txt`. Each run directory has `results.json`
(every model call with its thread, memory job, selected LoRAs, start and end times and
digests), the log, the checkout's head and the device state before and after.
`tests-unit/hook_bypass_test.py` at f7d57e75 on Windows with the device hidden: 51 passed.
