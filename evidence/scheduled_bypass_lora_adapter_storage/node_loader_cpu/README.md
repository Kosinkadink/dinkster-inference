# The corrected Create Hook LoRA loader on CPU

The loader-path rerun with the real node in place of a raw `load_torch_file` inside
inference mode. CPU only, on Windows. Nothing is merged.

## Pins

- dinkster-inference a22c0feb58bdbb3f0e3da4f0e7cc0af9eab0be6d, a checkout first on
  `PYTHONPATH`.
- dinkster-nodes control f0bddb1198ee82170e84b2fe9e783eb7e9e2ce21.
- dinkster-nodes corrected 98a6156241d2c64bcb3b2b6dfca423757d326347, the head of
  `tracked-hook-load-composed-2374` on the remote: one commit on f0bddb11 that reads the
  file with inference mode off and grad off. Its `hook_lora.py` has no difference from
  3ed1332eef27b4ad729f52262a5692f33f3f79a6.
- torch 2.15.0+cpu, dinkster-aimdo 0.6.2.post2, comfy-kitchen 0.2.45.

## What runs

`hook_loader_cpu.py` calls `CreateHookLoraModelOnly.execute` as its pack exports it, with
the pack's inference boundary, for LoRA A at +0.75 and, chained with `prev_hooks`, LoRA B
at -0.25, alpha 1.5. The group goes on both conditionings of a small flow model sampled with
`CFGGuider.sample`, euler, 12 steps, inside `torch.inference_mode()`. The files hold float64
matrices and the layers are float32, so a source matrix not served from a kept copy is
really converted. 12 source matrices: an up and a down matrix on 3 layers for 2 LoRAs.

The harness switches off one library choice, the one that gives a CPU caller the ordinary
patcher whenever a dynamic one is constructed or cloned, and asserts that every sampling
ran on `ModelPatcherDynamic`. `hook_loader_cpu.ps1` is the runner.

## Results

| | Control f0bddb11 | Corrected 98a61562 |
| --- | --- | --- |
| Source matrices that are inference tensors | 12 of 12 | 0 of 12 |
| Same source dict on a second node call | yes | yes |
| Conversions per sampling of 12 calls | 144 (12 at every call), 7968 bytes | 12 (all at the first call), 664 bytes |
| Converted copies kept during the job | 0 | 12 |
| One matrix changed in place, same job | 144 conversions | 1 conversion, 96 bytes, at the next call |
| Next job after the change | 144 conversions | 12 conversions |
| Left after each job | no copies, no adapters, weights as loaded | the same |
| Corrupt file | `SafetensorError`, modes as found, a good file loads after | the same |

- 16 of 16 checks pass on each (`control_summary.txt`, `corrected_summary.txt`).
- Every hooked output is within 5.5e-07 of float64 weight math with both LoRAs merged at
  their strengths; the hooked and unhooked references differ by 1.8.
- The six outputs of control and corrected are bit-identical (`compare_with_control.txt`).
- The change is made inside inference mode, as a node would make it. The matrix's version
  goes from 0 to 1 on the corrected loader, and the output after it matches the reference
  computed from the changed matrix (0.27 away from the one before the change) on both.
- A sampling with no memory job around it opens one of its own at this library head, so
  every model call of every stage ran inside a memory job. Two samplings in one job opened
  by the caller share the copies.

## The successor pin

98a61562 was followed by `tracked-hook-load-successor-2374` at
b7203afd384899efb796d2f6e52f05b05ca07822: 808ba27dbeb602cf9cceda61417c2ac1e79528bd on
f0bddb11 without the pack version change, then a change to `test_hook_lora.py` only. Its
`hook_lora.py` has no difference from 3ed1332e or 98a61562.

The same run with b7203afd as the corrected node, on a22c0feb: 16 of 16 checks, the same
counts as the corrected column above (`corrected_b7203afd_summary.txt`), outputs
bit-identical to the control (`compare_b7203afd_with_control.txt`) and to the 98a61562 run
(`compare_b7203afd_with_98a61562.txt`).

The same run again with 808ba27d itself as the corrected node: 16 of 16 checks, the same
counts (`corrected_808ba27d_summary.txt`), outputs bit-identical to the control
(`compare_808ba27d_with_control.txt`) and to the b7203afd run
(`compare_808ba27d_with_b7203afd.txt`). 808ba27d differs from 98a61562 in the pack version
and lock only.

The whole test file of b7203afd in the locked environment is recorded one folder up, in
`nodes_successor_test.txt`: 6 passed, twice.

## Not covered

- Device copy bytes on a GPU and the AIMDO mapped reader. On CPU the reader is the plain
  safetensors one.
- Two jobs at once, and an adapter that raises during a forward.
