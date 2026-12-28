# What a hook keyframe hold counts in real samplers

A hook keyframe's `guarantee_steps` counts model calls whose sigma differs from the
sigma of the call before, not sampler steps. How many sampler steps a hold covers
therefore depends on the sampler, and a hold that is pending when sampling is split is
dropped by the resumed pass. This is the behavior of ComfyUI's
`HookKeyframeGroup.prepare_current_keyframe` and of the shared evaluator alike; the
check records it so that a change to the evaluator can be compared against it.

## What ran

`hook_schedule_sampler_semantics.py`, CPU only (`CUDA_VISIBLE_DEVICES=-1`,
`DINKSTER_ACCELERATOR=cpu`), on dinkster-inference
1d9a5a9b2d87aa99357bdd4e55242c933d54290a, whose `strength_schedule.py` is
a21dd15a89b271ae62b287bb288148e7948523d3 and whose `hooks.py` is
cedff0ea8eee1adec29b8ff5692db2ac647b9c65. Output: `semantics_1d9a5a9b.json`.

The script runs the real k-diffusion samplers on a stand-in model that returns zeros
and records the sigma of every call. It then gives that sequence to
`HookKeyframeGroup.prepare_current_keyframe` the way the patcher does: the sigma of
the call and the job's `sample_sigmas`. The stand-in reports discrete (not flow)
sampling. No LoRA, patcher or guider is involved. `res_multistep`, `lcm`, `dpmpp_sde`
and `dpmpp_3m_sde` need a patcher on the stand-in and did not run.

Six Karras steps, sigmas 14.6, 6.09, 2.24, 0.70, 0.17, 0.03. Keyframe 0 starts before
the job, B starts inside step 1 (sigma 4.17) with `guarantee_steps` 2, C starts inside
step 2 (sigma 1.47) with 1.

## A guarantee of 2 covers two steps, one step, or one and a half

| sampler | model calls | calls that advance the hold | B selected at |
| --- | --- | --- | --- |
| euler, dpmpp_2m | 6 | 6 | steps 2 and 3 |
| heun | 11 | 6 | steps 2 and 3 |
| dpm_2 | 11 | 11 | the midpoint call of step 1 and the first call of step 2 |
| dpmpp_2s_ancestral | 11 | 10 | the second call of step 1 and the first call of step 2 |

Without the guarantee B would give way to C at step 3 (sigma 0.70).

- heun calls the model a second time at the next step's sigma, and the next step
  starts at that same sigma, so every second call is a repeat and the hold counts
  steps.
- dpm_2 calls the model at a sigma inside the step. That call selects B half a step
  before euler does, and each step uses up two guaranteed calls.
- dpmpp_2s_ancestral with eta 1 calls the model at a sigma that equals the next
  step's sigma mathematically and differs from it by 2 to 7 float32 units in four of
  five steps here (6.0926328 against 6.0926337), and not at all in the fifth. The
  repeat test is exact equality, so rounding decides whether the second call uses up
  a guaranteed call.
- euler with `s_churn` 3 calls the model at 20.6, above the job's largest sigma 14.6.
  By the suppression rule a keyframe that starts between the two loses its guarantee
  although the model is called above its start (read from the code, not run).

## A resumed pass drops a pending hold

Suppression of guarantees for keyframes that start before the job's largest sigma
makes a resumed pass select what an uninterrupted run selects only when no hold is
pending at the split.

| case | uninterrupted, steps 2 to 5 | resumed at step 2 |
| --- | --- | --- |
| B guaranteed 2 calls | B B C C | B C C C |
| two keyframes start inside step 1, each guaranteed 1 | first, second, second, second | second on all four |

## Other facts the output records

- A first keyframe that starts exactly at the job's largest sigma keeps its guarantee
  and is selected for the first call; one that starts above it loses the guarantee and
  is skipped when a second keyframe is eligible (`first_keyframe_at_job_start`,
  `first_keyframe_before_job_start`). A keyframe at 0 percent starts at 999999999.9 on
  discrete models and at 1.0 on flow models, so the two families differ here.
- With rising sigmas the selection only moves forward: the first call selects up to
  the first guaranteed keyframe that has started, and later, larger sigmas never go
  back (`rising_sigmas`).
- A transition between keyframes of equal strength reports no change
  (`same_strength_transition_changed`). ComfyUI at
  acd718598eca0b944a1a7a82072a9dec40d3d4f7 reports a change for the first transition
  away from keyframe 0 whatever the strengths, because it compares against a strength
  it has not recorded yet. The weights are the same either way; ComfyUI rebuilds them
  once more.

## The shared evaluator at 569619a1 selects what HookKeyframeGroup selects

`strength_schedule_sampler_parity.py` gives the same sampler sigma sequences to two things
on dinkster-inference 569619a13ffd88157d123ad2fd81119be9bcff03
(`feature/2374-shared-strength-schedule`): the unmodified `HookKeyframeGroup`, called as the
patcher calls it, and `evaluate_schedule` with the hooks policy, called as its docstring asks
(schedule compiled in the call sigma's dtype, host sigma, the job's largest sigma, state kept
by the caller).

Ten sequences (euler, euler with churn, heun, dpm_2, dpmpp_2m, dpmpp_2s_ancestral, euler
and heun resumed mid-schedule, rising sigmas, and a sequence that goes back and forth) times
eight schedules (guarantees of 0 to 5, two starts in one step, a start exactly at the job's
largest sigma, a start exactly on a step sigma and one a hair above it in float64, equal
strengths) make 80 cases and 584 model calls.

| run | selected keyframe or strength differs | only `changed` differs |
| --- | --- | --- |
| `evaluator_parity_569619a1.json` | 0 | 0 |
| `evaluator_parity_569619a1_mutated.json`, guarantees before the job start not dropped | 106 | 28 |

The second run shows the comparison can fail. On this commit the evaluator also reports
`changed` exactly as ComfyUI does, including the first transition between equal strengths;
the difference noted above belongs to the evaluator at a21dd15a89b271ae62b287bb288148e7948523d3.

Not covered: sample sigmas and call sigmas of different dtypes, and anything through a
patcher, guider or GPU.

## The branch head 571e5e2c differs only in `changed` for equal strengths

569619a1 is an ancestor of a21dd15a89b271ae62b287bb288148e7948523d3, which changes the
evaluator's `changed` rule, and of the branch head
571e5e2c8adbd194e428d2408618d695d4ec6e6a, which adds documentation only. The regional
candidate 1d9a5a9b2d87aa99357bdd4e55242c933d54290a carries the same evaluator file as that
head. The same comparison on 571e5e2c (`evaluator_parity_571e5e2c.json`): 0 of 584 calls
differ in the selected keyframe or strength, and 9 differ in `changed`, all in the
equal-strengths schedule and all at a transition where the strength stays the same. There
ComfyUI reports a change and the evaluator does not.

## A curve read statelessly differs from the same curve read through hook state

`schedule_rewind_probe.py` reads one step curve with no minimum uses two ways at the
sigma of every model call: the evaluator's `control` policy, a pure function of sigma,
and its `hooks` policy, which keeps a cursor. The unmodified `HookKeyframeGroup` is read
beside them (`schedule_rewind_1d9a5a9b.json`, CPU, evaluator file of a21dd15a).

- The cursor never moves back. With starts 10, 8, 5, values 2, 3, 7 and call sigmas 10,
  4, 9, the stateless reading gives 2, 7, 2 and both hook readings give 2, 7, 7. This is
  the evaluator owner's probe, reproduced.
- Real samplers do return to a higher sigma. Of 33 samplers driven on 8 Karras steps, 6
  make model calls above a sigma they already passed: `heunpp2` (6 of 21 calls),
  `dpm_2_ancestral`, `dpmpp_2s_ancestral` and `dpmpp_2s_ancestral_cfg_pp` (5 of 15 each),
  `exp_heun_2_x0` and `exp_heun_2_x0_sde` (2 of 15 each). The other 27 never do.
- With a curve point in the middle of every step interval, the two readings differ in
  `heunpp2` at 6 of 21 calls: it evaluates the step after next and then returns, so the
  cursor keeps the later value where the stateless reading gives the earlier one. In the
  other five samplers the return is smaller than the distance to a point of this curve
  and the readings agree; a point between the two sigmas would separate them.
- The evaluator's hook policy equals `HookKeyframeGroup` at every call of all 33.

So a new curve that is to be a pure function of sigma cannot be fed through
`HookKeyframeGroup`: a point at percent 0 removes the difference before the first point,
not this one. Ten samplers were not driven by the stand-in model (the `cfg_pp` variants,
`lcm`, `dpm_fast`, `dpm_adaptive`); the file lists them.
