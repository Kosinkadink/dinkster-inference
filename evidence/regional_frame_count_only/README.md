# A region's frames are told by their count alone

`regional-conditioning-2374` at 55aa036857c1c38bef6fe9bebf634f04f5359067 (draft pull
request 488) and, as the same commit on integration head 253d619c,
`regional-conditioning-integration-2374` at 0789ee23ed23539592c9c293194b5fdff2eb5db0.

CPU only. A successor of the measured pins efc3c862 and 1d9a5a9b; not run on a GPU.

## The change

The `frame_space` key of a region and the `mask_frame_space` key it left on a
conditioning are removed, with their error paths. `../regional_frame_space` describes
the tag as it was on 22be070d8adc614418f1adf3ab5cb0bfe4153ec8.

The rule that remains has no caller switch:

- a count equal to the latent's frames is read as latent frames, by identity, also when
  the source has as many frames;
- any other count is read as source frames, and every latent frame takes the mean over
  the source frames it spans;
- a count that is neither raises before a model call, and a single picture weights
  every frame.

A `frame_space` key that a caller still passes is not read.

## The case where the two readings differ

Source and latent counts are equal with different results only when a span is empty.
`test_frames_whose_count_is_both_the_source_and_the_latent_count_are_latent_frames`
uses a synthetic family with three latent frames from three source frames (starts
0, 0, 1, 3) and weights 1, 0, 0.5, given as frame strengths and as a mask of three
pictures. Each latent frame takes its own weight. Read as source frames the weights
would be 0, 1 and 0.25, and the test would fail.

`tests-unit/regional_conditioning_test.py`: 50 cases on the pull request branch and 52
on the integration branch, 11 fewer than before on each (the tag's 4 refused counts,
1 unknown space, 4 of its 6 equal-count cases and 2 single-picture cases). One
assertion on an unknown space inside another test went with them.

## The CI pytest list on this host

Windows, device hidden (`cpu_test_lists.txt` names every failing test;
`../regional_frame_space/cpu_test_lists_frame_space.ps1`).

| Checkout | Passed | Failed | Errors | Skipped | Failing IDs |
| --- | --- | --- | --- | --- | --- |
| `regional-conditioning-2374` 55aa0368 | 1048 | 16 | 22 | 19 | the same 38 as its parent 9114db18 |
| `regional-conditioning-integration-2374` 0789ee23 | 1474 | 21 | 23 | 19 | the same 44 as its base 253d619c |

Hosted CI on Linux passed on d27ec49b9da4e1d3ff55bb996e2608059d4cefdf, the commit
before this one on the pull request.
