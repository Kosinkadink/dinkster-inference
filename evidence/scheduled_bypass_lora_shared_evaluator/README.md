# Stacked and regional LoRA checks on the shared-evaluator hook head (`run16` to `run18`)

The composed head cedff0ea8eee1adec29b8ff5692db2ac647b9c65 (branch
`hook-shared-evaluator-2374`: hook keyframes evaluated through
`strength_schedule.evaluate_schedule`, with keyframe holds owned by each sampling job)
gives the results of the scheduled bypass candidate
165990acda9c74d2cfc79ecc271c2e014531134d bit for bit on every stacked and regional
check, at the same step times and memory.

The baseline is `run13` to `run15` in `../scheduled_bypass_lora_exact`, described in the
README there. These passes repeat it with nothing changed but the checkout under test:
the same harness (`hooks_exact_gpu.py` as committed beside the baseline), `--plan
regional`, the same model file, conditioning, seed, synthetic LoRAs A and B, masks and
sizes, on the same RTX 3090 (GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under the
exclusive claim, one pass after the other.

| Pass | Baseline pass | Sampler | CFG | Size |
| --- | --- | --- | --- | --- |
| `run16-shared-regional-small` | `run13-candidate-regional-small` | `euler` | 1 | 320x512, 22 frames |
| `run17-shared-regional` | `run14-candidate-regional` | `euler` | 1 | 480x832, 56 frames |
| `run18-shared-regional-guidance-small` | `run15-candidate-regional-guidance-small` | `euler` | 2 | 320x512, 22 frames |

## Results

| | run16 | run17 | run18 |
| --- | --- | --- | --- |
| Checks passed, failed | 30, 0 | 30, 0 | 30, 0 |
| Runs made on both checkouts | 21 | 24 | 24 |
| Of those, final latent bit-identical to the baseline's | 21 | 24 | 24 |
| Of those, input and output of every model call bit-identical to the baseline's | 21 | 24 | 24 |
| Loads, unloads or repatches of the model between model calls in hooked runs | 0 | 0 | 0 |
| Hook switches between model calls, per run, against the baseline | equal | equal | equal |

The checks are the baseline's: every hooked stack and region equals its reference (the
LoRAs put on per model call with the library's static bypass forward hooks, no hook
code), a region of ones equals the static LoRA and a region of zeros equals no LoRA,
nothing is left on the model, and the run without a LoRA repeats at the end. `run13`
lacks three runs that were added to the plan after it, so `run16` has three runs without
a baseline; they pass their own checks.

The four observations about the library are unchanged on this head: stack order reaches
the result, the static bypass loader applied twice gives the second LoRA alone, and a
hook group on the model patcher alone does nothing.

`summary_*.txt` holds each pass with its run-by-run comparison against the baseline
(section "the same run on both checkouts"), `facts_*.txt` the latent groups and times.

## Time and memory

Median of steps 2 to 6 in seconds, baseline then this head (`two_checkouts_time.txt`
has every hooked run and the first step).

| Run | run14 | run17 | run15 | run18 |
| --- | --- | --- | --- | --- |
| no LoRA | 7.61 | 7.64 | 7.53 | 7.52 |
| hook stack A then B | 9.05 | 9.05 | 9.35 | 9.35 |
| hook left A | 16.05 | 16.05 | 11.80 | 11.81 |
| hook 0.25 everywhere, A off then on | 16.05 | 16.04 | 11.79 | 11.80 |
| hook left A, right B | 24.43 | 24.45 | 16.05 | 16.07 |
| hook shared A, left adds B | 17.43 | 17.44 | 13.18 | 13.20 |

- The largest relative change of a median step time over all runs is 0.5 percent in
  `run17` and 0.2 percent in `run18`.
- The device copies of the adapter matrices are the same in every hooked run of all
  three passes (290 MiB for one LoRA, 580 MiB for two). torch peak memory is the same
  number in every run of `run17` and `run18`. In `run16` it is the same up to the three
  runs its baseline did not make; the two runs after them start with 581 MiB allocated
  instead of 291 and peak 290 MiB higher (1337 against 1047 MiB).
- `run16` is up to 2.1 percent slower than `run13` in the runs of its first ten
  minutes and equal after that. During those minutes Git and file commands for other
  work ran on the host. Its times are therefore not a measurement of this head; its
  results are. `run17` and `run18` ran with the host otherwise idle.
- One sample per run, so these are not medians over repeats.

## Limits

- The limits of the baseline hold: synthetic LoRAs, one model (MiniMax H3, the int8
  checkpoint), Windows, one GPU, `euler` only, CFG 2 at the small size only, masks in
  the packed coordinates the sampler resolves them against.
- Only the `regional` plan ran on this head. The `comparison`, `guidance` and
  `evaluations` plans of the baseline (schedules on the whole model, `res_multistep`,
  hooks that differ between positive and negative) were not repeated here.
- Not run: context windows, multi-GPU clones, two conditionings in one model call, a
  trained LoRA, convolution or DoRA adapters.
