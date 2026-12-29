# Fractional shares on binary and integer masks

`regional-conditioning-2374` at d27ec49b9da4e1d3ff55bb996e2608059d4cefdf (draft pull
request 488) and, as the same commit on integration head 253d619c,
`regional-conditioning-integration-2374` at bf75a9a52ea876802723ca6423bb2ced4872dcda.

CPU only. A successor of the measured pins efc3c862 and 1d9a5a9b; not run on a GPU.

## The defect

`_with_frame_strengths` multiplied a region's mask by its frame strengths after
converting the strengths to the mask's type, and the mapping of source frames built its
span means in the mask's type. With a mask that is not floating point the shares were
rounded to that type. Through `regions_over_base` and one sampling evaluation on
22be070d8adc614418f1adf3ab5cb0bfe4153ec8 (`before_22be070d.txt`), where a region with
its own prompt shows its weight:

| Region | float32 | bool | uint8 | int64 |
| --- | --- | --- | --- | --- |
| binary picture, frame strengths 0.25 | 0.25 | 1.0: all of it | 0: the region is dropped | 0: dropped |
| binary picture, no frame strengths | 1.0 | raises `NotImplementedError` in the resize | 1.0 | raises `NotImplementedError` in the resize |
| source-frame pictures, a latent frame half masked | 0.5 | raises `NotImplementedError` in the product | 0 or 1, never 0.5 | 0 or 1, never 0.5 |

## The change

A region's mask is read as floating-point weights where it enters: in
`regions_over_base` before frame strengths are multiplied in, and in `resolve_masks`
for a conditioning that was built elsewhere. A boolean or integer mask keeps its values
as float32; a floating-point mask keeps its type. A complex mask raises a `ValueError`.
Nothing clamps or rescales: a share is still between 0 and 1 because frame strengths
are checked to be, and LoRA and ControlNet strengths are not touched.

After the change every row gives the float32 column for all four types (`after.txt`).

`test_a_binary_mask_of_any_type_keeps_fractional_shares`, three types: a quarter share
on the masked half of every frame through the entry point, and source-frame pictures
of that type mapped to exactly the weights of the float32 mask. Without the change all
three cases fail.

## The CI pytest list on this host

Windows, device hidden (`cpu_test_lists.txt` names every failing test;
`../regional_frame_space/cpu_test_lists_frame_space.ps1`).

| Checkout | Passed | Failed | Errors | Skipped | Failing IDs |
| --- | --- | --- | --- | --- | --- |
| `regional-conditioning-2374` d27ec49b | 1059 | 16 | 22 | 19 | the same 38 as its parent 9114db18 |
| `regional-conditioning-integration-2374` bf75a9a5 | 1485 | 21 | 23 | 19 | the same 44 as its base 253d619c |

Hosted CI on Linux passed on 22be070d, the commit before this one on the pull request.

## Files

`regional_mask_dtype_probe.py` (run with the checkout on `PYTHONPATH` and its
`tests-unit` directory as argument), `before_22be070d.txt`, `after.txt`.
