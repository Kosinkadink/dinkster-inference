# Two hooked samplings on one patcher object, on CPU

The shared-patcher safety case, with the retry after release that run73 on the GPU did not
show. CPU only, on Windows. No guard of the library is bypassed.

## What runs

`hooks_same_patcher_cpu.py` (it imports `hook_loader_cpu.py` from
`../../scheduled_bypass_lora_adapter_storage/node_loader_cpu`). LoRA A at +0.75 and LoRA B
at -0.25 come from the real Create Hook LoRA (MO) node of dinkster-nodes
b7203afd384899efb796d2f6e52f05b05ca07822. Every sampling builds a `CFGGuider` on the same
dynamic patcher object and runs euler, 12 steps, inside `torch.inference_mode()`.

1. Plain, A and B are sampled alone.
2. A thread samples A and is held inside its 4th model call. While it is held, B and then
   plain are tried on the same patcher, each in a thread and a memory job of its own.
3. A is let go and finishes. B and plain are sampled again.

Every model call records its thread, its job, the adapter multipliers on one layer and a
digest of its output. What the patcher and model hold for hooks (registered hook patches
and their backup, current hooks, forward hooks, converted copies, weights) is compared
before and after each refused try.

The harness switches off one library choice, the one that gives a CPU caller the ordinary
patcher when a dynamic one is constructed, and checks every sampling ran on
`ModelPatcherDynamic`. `hooks_same_patcher_cpu.ps1` is the runner.

## Results

| dinkster-inference | Second job while the incumbent is held | Incumbent | Retry after release | Checks |
| --- | --- | --- | --- | --- |
| e9103b277f23a8cc755e36b9b4a70ad0a6057f81 | `AdmissionRefused`, reason `model_in_use`, `temporary` true, 0 model calls, holdings unchanged | finishes, +0.75 at all 12 calls, every call bit-identical to its run alone | B and plain run, every call bit-identical to their runs alone | 12 of 12 |
| 7c55e36b1edd7a23e8250287fd014b3f06ed2171 | the same | the same | the same | 12 of 12 |
| f7d57e7513b48182a93a13e92e473c313993b3d6 | admitted: 12 model calls each; B's run removes the incumbent's registered hook patches and its 6 converted copies | raises `AttributeError` after 4 calls | B and plain run and equal their runs alone | 8 of 12 |

- The refusal message on the two guarded heads: "Model is run by another job, or by another
  run of this job, and one model is not run twice at once; it may run when that run is
  over". Both a hooked second job and a plain one are refused.
- f7d57e75 is the head without the guard on `CFGGuider.sample`. It is here as the control
  that shows the harness sees the unsafe case; on the GPU it was run66.
- After the last sampling nothing is left on any head: no copies, no selected adapters,
  weights as loaded.

## Not covered

- No GPU: no device copies, no streams, no MiniMax H3 model. Run73 remains the GPU record
  of the refusal on e9103b27.
- A second job that fails or is cancelled after being admitted, and concurrent streaming.
