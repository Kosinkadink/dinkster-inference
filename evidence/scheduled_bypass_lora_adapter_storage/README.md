# Device copies of scheduled bypass LoRA matrices: one per hook before, one per LoRA after

**With the hook LoRA node of dinkster-nodes main (7c89f12b), the sharing does not apply:
the matrices are inference tensors, nothing is kept, and every model call transfers them
again. With the node of 3ed1332eef27b4ad729f52262a5692f33f3f79a6
(`hook-lora-tracked-load-2374`) it does: one copy per LoRA, converted once.** See "The
node's loader path" and "The node itself" below. The first sections describe sources
that are ordinary tensors, which is what the harness used until then.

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
| 6b2324d45bcf5e0add55c71737528b6ad9c1342d (`execution-local-matrices-2374`; contains 5a9d68b5) | The same key and the job ownership of 0cc9d679. A layer gets one registered forward hook that stays; which adapters run is chosen per invoking execution, and each call fills and clears its own copy of the adapter object. See "The combined pin" below. |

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

## The node's loader path: inference tensors, no copies kept, a transfer at every call

The hook LoRA node reads its file with `utils.load_torch_file(path, safe_load=True)`
inside `torch.inference_mode()`: the models pack exports its nodes through
`inference_nodes`, which wraps every `execute`, and so does the sampling pack
(dinkster-nodes main 7c89f12bafcaab4bf8bca2dd79755fd7e3c50b27, read). Tensors made
there are inference tensors. They have no version counter, and from 5a9d68b5 on the
hook code does not keep a copy of such a matrix: it casts it at every use.

`--loader-path` makes the harness do what the node does: each synthetic LoRA is written
to a safetensors file, read back with that call inside inference mode (with AIMDO on,
so through the mapped reader), and every sampling call runs inside inference mode. All
500 matrices of each LoRA are then inference tensors. The harness counts every
`model_management.cast_to` whose input is one of those matrices and whose result is a
new tensor, per model call. `lora_source_tensor_kind.py` shows the same on CPU for the
reader without AIMDO: inside inference mode 2 of 2 matrices are inference tensors,
outside none, and the hook carries the same tensor objects either way.

Small size, CFG 2, 12 model calls (`summary_loader_path.txt`). Casts are per model call;
350 layer forwards run per call, because some of the 250 layers run twice.

| Hooked run | Revision | Copies kept | Casts per model call | MiB cast in the run | Step time against reference, after step 1 |
| --- | --- | --- | --- | --- | --- |
| crossed-alternating (4 hooks, 2 LoRAs) | cedff0ea, run48 | 1159 MiB | 500 at each hook's first call, then 0 | 1159 | +0.03 s |
| | 5a9d68b5, run49 | 0 | 700 at every call | 4463 | +0.11 s |
| | 0cc9d679, run50 | 0 | 700 at every call | 4463 | +0.11 s |
| A-two-strengths (2 hooks, 1 LoRA) | cedff0ea, run48 | 580 MiB | 500 at each hook's first call, then 0 | 580 | +0.03 s |
| | 5a9d68b5, run49 | 0 | 700 at every call | 4463 | +0.14 s |
| | 0cc9d679, run50 | 0 | 700 at every call | 4463 | +0.11 s |
| on-off (2 hooks, 1 LoRA, on for 3 of 6 steps) | cedff0ea, run48 | 580 MiB | 500, 500, then 0 | 580 | 0.00 s |
| | 5a9d68b5, run49 | 0 | 700 at each of the 6 calls with the LoRA | 2231 | +0.10 s on steps 2 and 3 |
| | 0cc9d679, run50 | 0 | 700 at each of the 6 calls with the LoRA | 2231 | +0.11 s on steps 2 and 3 |

- From 5a9d68b5 on, a model call with a LoRA transfers 372 MiB (700 casts), every call.
  Before, each hook transferred its 290 MiB once.
- That costs about 0.11 s per step of two model calls at this size, 1.3 percent of a
  step, where the parent's hooked steps equal the reference's after the first copies.
  `step_seconds_loader_path.txt` has every step. One sample each.
- The torch peak drops to 1725 MiB (2304 and 2883 on the parent) because nothing is
  kept.
- Results do not change: the 12 runs are the same on the three revisions at every model
  call, they equal the runs with ordinary tensors (run43), and every hooked run is
  bit-identical to its reference. All checks pass (14 of 14 in each).

Full size, crossed-alternating only (run51 on cedff0ea, run52 on 5a9d68b5):

| Revision | Copies kept | Casts per model call | Torch peak | Model loaded, least to most | Step time against reference, after step 1 |
| --- | --- | --- | --- | --- | --- |
| cedff0ea | 1159 MiB | 500 at each hook's first call, then 0 | 3712 | 18529 to 19457 | +0.16 s |
| 5a9d68b5 | 0 | 700 at every call | 2550 | 19841 to 19873 | +0.12 s |

At this size the parent's four copies push part of the model off the device, which
costs it as much per step as the transfers cost the pin, so the pin is not slower here.
Both are slower than the reference (16.80 s per step). Sharing the copies while keeping
them, which is what the sections above measure for ordinary tensors, would remove both
costs; on this path the pin does not do that.

### Reading the file with inference mode off restores the sharing

run53 is the pin at the small size with one difference from run49: the file is read
with `torch.inference_mode(False)` inside the node's inference mode (`--tracked-load`),
still through the mapped AIMDO reader, and sampling stays inside inference mode. This is
the storage owner's CPU diagnostic, repeated on the device. It is a harness setting, not
a product change.

| Hooked run on 5a9d68b5 | Inference tensors | Copies kept | Casts per model call | MiB cast in the run | Step time against reference, after step 1 |
| --- | --- | --- | --- | --- | --- |
| crossed-alternating, run49 | 500 of 500 per LoRA | 0 | 700 at every call | 4463 | +0.11 s |
| crossed-alternating, run53 | 0 | 580 MiB | 500 at each LoRA's first call, then 0 | 580 | +0.01 s |
| A-two-strengths, run49 | 500 of 500 | 0 | 700 at every call | 4463 | +0.14 s |
| A-two-strengths, run53 | 0 | 290 MiB | 500 at the first call, then 0 | 290 | 0.00 s |

With tracked sources the pin keeps one copy per LoRA, casts each matrix once and adds no
step time. The 10 runs run53 shares with run49 are the same at every model call, and all
12 checks pass.

So the saving measured above for ordinary tensors is not what a workflow built from the
nodes gets today; it is what it would get if the file were read outside inference mode. Whether a copy of an inference tensor may be kept is the storage owner's
decision; this replay only measures the two behaviors.

## The node itself: base 7c89f12b against the pin 3ed1332e

`--node-loader` replaces the harness's read call with the node: each synthetic LoRA is
written to a safetensors file in a mounted directory, and every hook group comes from
`dinkster_models.hook_lora.CreateHookLora.execute(lora_name=<LocalAssetRef>,
strength_model=1.0, strength_clip=0.0)`, as the models pack exports it (the harness
asserts that the exported `execute` carries the pack's inference boundary). The node
takes its weights from `obtain_resident` and reads the file through the mapped AIMDO
reader. Sampling runs inside inference mode. The library is
5a9d68b534090743f3321bf3a585eb2e460e66ff in every run; the models pack and
`dinkster-pack-helpers` come from the dinkster-nodes checkout named in `nodes-head.txt`.

3ed1332e differs from its base 7c89f12bafcaab4bf8bca2dd79755fd7e3c50b27 in one product
line: `hook_lora._weights` reads the file under `torch.inference_mode(False),
torch.no_grad()`.

| | Base 7c89f12b, run55 | Pin 3ed1332e, run56 (run54 the same in the rows it recorded) |
| --- | --- | --- |
| Source matrices that are inference tensors, per LoRA | 500 of 500 | 0 of 500 |
| Source matrices on the AIMDO file mapping | not recorded | 500 of 500 |
| Source dicts per LoRA over the node calls (5 for A, 3 for B) | 1 | 1 |
| RAM the node reports to the resident registry, per LoRA | 579.7 MiB | 579.7 MiB |
| Inference mode and grad after each node call | off, on | off, on |

Conversions are calls of `model_management.cast_to` on a source matrix that return a
new tensor. Small size (320x512, 22 frames), euler, 6 steps, CFG 2, so 12 model calls
per run. `node_loader_steps.txt` has every call.

| Hooked run, model call | Base: conversions, MiB converted, copies held, torch allocated | Pin: conversions, MiB converted, copies held, torch allocated |
| --- | --- | --- |
| crossed-alternating, call 0 (LoRA A) | 700, 371.9, 0, 357 MiB | 500, 289.9, 289.9, 647 MiB |
| crossed-alternating, call 1 (LoRA B) | 700, 371.9, 0, 357 MiB | 500, 289.9, 579.7, 937 MiB |
| crossed-alternating, calls 2 to 11 | 700, 371.9, 0, 357 to 358 MiB at each | 0, 0, 579.7, 937 MiB at each |
| crossed-alternating, whole run | 8400 conversions, 4463 MiB | 1000 conversions, 580 MiB |
| A-two-strengths, call 0 | 700, 371.9, 0, 357 MiB | 500, 289.9, 289.9, 647 MiB |
| A-two-strengths, calls 1 to 11 | 700, 371.9, 0, 357 to 358 MiB at each | 0, 0, 289.9, 647 to 648 MiB at each |
| A-two-strengths, whole run | 8400 conversions, 4463 MiB | 500 conversions, 290 MiB |

| Hooked run against its reference | Base, run55 | Pin, run56 |
| --- | --- | --- |
| crossed-alternating: seconds per step after the first | +0.10 | +0.01 |
| crossed-alternating: torch peak | 1725 MiB, 579 below | 2304 MiB, equal |
| A-two-strengths: seconds per step after the first | +0.10 | +0.00 |
| A-two-strengths: torch peak | 1725 MiB, 290 below | 2014 MiB, equal |
| Process RSS at the model calls of the hooked runs | 1720 to 1779 MiB | 1742 to 1812 MiB |

"Torch allocated" is `torch.cuda.memory_allocated()` after the model call; the model's
own weights are placed by AIMDO and are not in it. The reference keeps its device
copies too, which is why the pin's peak equals the reference's and the base's is lower.

At full size (480x832, 56 frames, run57, pin only, crossed-alternating): call 0 converts 500
matrices (289.9 MiB), call 1 the other LoRA's 500, calls 2 to 11 none; 579.7 MiB of
copies held from call 1 on; torch allocated 658 MiB after call 0 and 951 to 953 MiB
after the others; torch peak 3131 MiB, equal to the reference; model loaded 19457 MiB
at every step, as in the reference; 16.80 s per step after the first against 16.79 s
(+0.02 s on the unrounded means); process RSS 1718 to 1985 MiB at the model calls. The
same library with inference-tensor sources (run52, the harness's read call) converted
700 matrices at every call and ran +0.12 s per step.

The results do not depend on any of this. run54, run55 and run56 equal each other and
run49 and run53 at every model call of the 10 runs they share, run57 equals run52 at
every model call of its 8 runs, every hooked run equals its reference bit for bit, and
all checks pass (12 at the small size, 10 at full size), including no device copies and
no hook patches left after a run.

### The pin's own test file fails by test order

`tests/first_party_runtime/test_hook_lora.py` at 3ed1332e, in the environment its lock
gives (`uv sync --locked --all-packages`, engine 0.0.25, CPU): 1 failed, 5 passed
(`nodes_pin_test.txt`). `test_lora_hooks_execute_through_fixture_pack_on_both_hosts[True-True]`
receives `lora_up` as `[[11.125], [0.625]]` instead of `[[11.0], [0.5]]`. The assertion
the pin adds to the first test, `matrix.add_(0.125)`, writes into the resident weights,
and a verified asset is keyed by its digest, so the later in-process case on the same
file content gets the changed matrix. The case passes when run alone, the base's file
passes (6 of 6), and a scratch copy with `matrix.add_(0)` passes (6 of 6): that still
raises the version counter and changes no value. The test file is the nodes owner's;
nothing was changed there.

## The combined pin 6b2324d4 with the nodes pin 3ed1332e

The same node-loader runs on dinkster-inference
6b2324d45bcf5e0add55c71737528b6ad9c1342d (`execution-local-matrices-2374`: execution-local
selection 5577f06d, matrix sharing 5a9d68b5, per-call temporary adapter weights b8dcad3e),
with the models pack and helper library of dinkster-nodes 3ed1332e. One process and one
sampling call at a time. run58 and run60 sample outside a memory job, run59 and run61
with every run inside a memory job of its own (`--job`), as a managed caller does: 144 of
144 and 96 of 96 model calls ran inside a job.

| Run on 6b2324d4 | Hooked pairs | Checks | Conversions per model call | Copies held | Torch allocated after a call | Torch peak against reference | Seconds per step against reference, after step 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| run58, small | crossed-alternating | 12 pass | 500, 500, then 0 | 289.9 then 579.7 MiB | 647, then 937 MiB | 2304 MiB, equal | +0.01 |
| run58, small | A-two-strengths | | 500, then 0 | 289.9 MiB | 647 to 648 MiB | 2014 MiB, equal | 0.00 |
| run59, small, memory jobs | on-off | 14 pass | 500, then 0 | 289.9 MiB | 647 to 648 MiB | 2014 MiB, equal | 0.00 |
| run59, small, memory jobs | crossed-alternating | | 500, 500, then 0 | 289.9 then 579.7 MiB | 647, then 937 MiB | 2304 MiB, equal | 0.00 |
| run59, small, memory jobs | A-two-strengths | | 500, then 0 | 289.9 MiB | 647 to 648 MiB | 2014 MiB, equal | 0.00 |
| run60, full | crossed-alternating | 10 pass | 500, 500, then 0 | 289.9 then 579.7 MiB | 658, then 951 to 953 MiB | 3131 MiB, equal | -0.02 (16.78 s against 16.79 s) |
| run61, full, memory jobs | crossed-alternating | 10 pass | 500, 500, then 0 | 289.9 then 579.7 MiB | 658, then 951 to 953 MiB | 3131 MiB, equal | 0.00 (16.82 s against 16.81 s) |

In every run 0 of 500 source matrices per LoRA are inference tensors, all 500 are on the
AIMDO file mapping, each LoRA has one source dict over all node calls, and the node
reports 579.7 MiB per LoRA to the resident registry. Process RSS at the model calls of
the hooked runs is 1235 to 1781 MiB at the small size and 1787 to 2088 MiB at full size.
At full size the model has 19457 MiB loaded at every step of the hooked run and
19425 MiB in its reference. After every run no job holds copies and none are held
outside a job; in the memory-job runs that is after the job ended. No hook patches are
left. `node_loader_steps_local_matrices.txt` has every model call.

The numbers are those of 5a9d68b5 with the same nodes pin (run56, run57), and so are the
results: run58 equals run56 and run59 equals run56 and run46 (0cc9d679, memory jobs) at
every model call of the runs they share (10, 10 and 12), run60 and run61 equal run57 at
every model call of their 8 runs, and every hooked run equals its reference bit for bit.

`tests-unit/hook_bypass_test.py` at 6b2324d4 on Windows with the device hidden: 46 passed.

What these runs do not touch: two executions selecting adapters on one model at once, a
copied worker context, an adapter that raises, a retry on the same cache, removal of a
selection while another execution runs, and graph capture or replay after removal. The
harness never has two calls in flight, so it exercises the registered forward hook only
with the selection of the one caller.

### The reconciled pin ae9c4c17

The same four runs on ae9c4c17971438e6ebf733b77d3ad0b946861e58 (the later head of
`execution-local-matrices-2374`; 359bc098 and 6b2324d4 are its parents). Against 6b2324d4
the library differs in one place: the per-call copy of the adapter object is made after
the matrices are resolved instead of before.

| Run on ae9c4c17 | Checks | Model calls inside a memory job | Same as, at every model call |
| --- | --- | --- | --- |
| run62, small | 12 pass | 0 of 120 | run58 (6b2324d4), run56 (5a9d68b5) |
| run63, small, memory jobs | 14 pass | 144 of 144 | run59 (6b2324d4), run46 (0cc9d679) |
| run64, full | 10 pass | 0 of 96 | run60 (6b2324d4), run57 (5a9d68b5) |
| run65, full, memory jobs | 10 pass | 96 of 96 | run61 (6b2324d4) |

The counters are those of 6b2324d4: 0 of 500 source matrices per LoRA are inference
tensors, each LoRA converts 500 matrices (289.9 MiB) at its first model call and none
after, 289.9 MiB of copies per LoRA are held for the run and none after it, torch peak
equals the reference (2014 or 2304 MiB small, 3131 MiB full), and the step time is within
0.00 to +0.01 s of the reference. `node_loader_steps_reconciled_pin.txt` has every model
call. `tests-unit/hook_bypass_test.py` at ae9c4c17 on Windows with the device hidden:
48 passed.

### The nodes successor b7203afd passes its test file

`tests/first_party_runtime/test_hook_lora.py` at dinkster-nodes
b7203afd384899efb796d2f6e52f05b05ca07822 (`tracked-hook-load-successor-2374`) in its
locked environment on Windows CPU: 6 passed (`nodes_successor_test.txt`). It replaces
the value-changing write of 3ed1332e's test with `matrix.add_(0)`. No GPU run used this
nodes head; its `hook_lora.py` is identical to 3ed1332e's (empty `git diff`), so the
runs above used the same node source.

What two jobs on one model do at once is in `../scheduled_bypass_lora_overlap`.

## How the harness builds the hooks

`hooks_exact_gpu.py --plan evaluations` builds one hook group per conditioning with
`hooks.create_hook_lora(loras[name], 1.0, 0.0)` from one state dict per LoRA, and
attaches it with `hooks.set_hooks_for_conditioning`. Two groups for the same LoRA are
therefore separate hook and adapter objects whose matrices are the same tensors. That is
the case sharing by tensor identity covers.

## Limits

- Sharing is by tensor identity. A LoRA file loaded twice into two state dicts has
  different tensors and would be copied twice. The hook LoRA node takes its weights from
  a resident cache keyed by the asset (`obtain_resident`), so two nodes on one file get
  the same tensors: in the `--node-loader` runs every call of the node for one LoRA
  returned the same source dict. `--loader-path` alone reproduces the node's read call
  and inference mode inside the harness without the node.
- The `--node-loader` runs call the node's exported `execute` directly, in the harness
  process. No graph, engine executor or worker process is involved, and the environment
  has engine 0.0.24, not the 0.0.25 the pin locks; only the models pack and the helper
  library come from the pin.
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
- run48 to run50: `--size small --loader-path --pairs on-off,crossed-alternating,A-two-strengths`
- run51, run52: `--loader-path --pairs crossed-alternating`
- run53: `--size small --loader-path --tracked-load --pairs crossed-alternating,A-two-strengths`
- run54 to run56: `--size small --node-loader --pairs crossed-alternating,A-two-strengths`, with
  `-Venv venv-nodes-gpu -Nodes <dinkster-nodes checkout>` on the chain script
- run57: `--node-loader --pairs crossed-alternating`, the same way
- run58: as run56, on 6b2324d4
- run59: `--size small --node-loader --job --pairs on-off,crossed-alternating,A-two-strengths`, on 6b2324d4
- run60: as run57, on 6b2324d4; run61: the same with `--job`
- run62 to run65: as run58 to run61, on ae9c4c17

The harness gained `--pairs` (a subset of the hooked pairs), the A-two-strengths pair,
`--job`, `--loader-path` with the cast counters, and reads the adapters on the model from either revision's `HookAdapters`.
`--job` and the per-call job record were added after run44 and run45 had started; 5a9d68b5
has no `memory_reservations` module, so run47 has no memory job.
The per-call torch allocation and process RSS, the RAM the node reports and the
file-mapping count were added to the harness after run54 had started, and the
file-mapping count after run55 had started.
`hooks_storage_summary.py` prints `summary_storage.txt`; `hooks_storage_calls.py` prints
`copies_per_call.txt`; `hooks_node_loader_steps.py` prints `node_loader_steps.txt`. Each run directory has `results.json`, the log, the checkout's
head and the device state before and after.
