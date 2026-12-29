# A region's frame space stays as internal metadata

`regional-conditioning-2374` at 127df228c96334c8fbf75b36ca84a072f5d77cef (draft pull
request 488) and `regional-conditioning-integration-2374` at
9290fca0de850a804b107bbbea90c8d6245f4c54.

CPU only. Successors of the measured pins efc3c862 and 1d9a5a9b; not run on a GPU.

## The contract

`frame_space` on a region, carried as `mask_frame_space` on its conditioning, is
internal metadata. It is not a user-facing selector: no node input or interface
exposes it. `../regional_frame_space` describes it.

- Tagged `'source'` or `'latent'`: a count that is not that space's raises before a
  model call. A single picture weights every frame in either space. Any other tag
  raises.
- Untagged: a count equal to the latent's frames is read as latent frames, by
  identity, also when the source has as many frames; any other count is read as
  source frames.
- The share of a region stays between 0 and 1, and a binary or integer mask keeps
  fractional shares (`../regional_mask_types`).

## History of the two branches

The tag was removed and restored by forward commits; nothing was rewritten.

| Branch | Tag removed | Tag restored | Tree of the restoring commit |
| --- | --- | --- | --- |
| `regional-conditioning-2374` | 55aa036857c1c38bef6fe9bebf634f04f5359067 | 127df228c96334c8fbf75b36ca84a072f5d77cef | equal to d27ec49b9da4e1d3ff55bb996e2608059d4cefdf |
| `regional-conditioning-integration-2374` | 0789ee23ed23539592c9c293194b5fdff2eb5db0 | e7e0acb9 | equal to bf75a9a52ea876802723ca6423bb2ced4872dcda |

The integration branch then merges `cached-hook-empty-whitelist-2374` at
68b6e49071b657f95a8b8a23036734c7868f8a91 (its head 9290fca0). The merge was clean and
adds only that commit's three files to the tree of bf75a9a5:
`dinkster_inference/model_patcher.py`, `tests-unit/configuration_hooks_test.py` and
`tools/fork_differences.txt`. The pull request branch does not contain it.

## Tests

`tests-unit/regional_conditioning_test.py`: 61 cases on the pull request branch and 63
on the integration branch, as on d27ec49b and bf75a9a5. With
`tests-unit/configuration_hooks_test.py` of the merged commit the two files give 87
passed on the integration branch.

## The CI pytest list on this host

Windows, device hidden (`cpu_test_lists.txt` names every failing test;
`../regional_frame_space/cpu_test_lists_frame_space.ps1`).

| Checkout | Passed | Failed | Errors | Skipped | Failing IDs |
| --- | --- | --- | --- | --- | --- |
| `regional-conditioning-2374` 127df228 | 1059 | 16 | 22 | 19 | the same 38 as its parent 9114db18 |
| `regional-conditioning-integration-2374` 9290fca0 | 1487 | 21 | 23 | 19 | the same 44 as its base 253d619c |

The integration branch passes 2 more than bf75a9a5 did (1485): the tests the merged
commit adds. Hosted CI on Linux passed on d27ec49b, whose tree 127df228 has.
