# Explicit frame space for a region's frames

`regional-conditioning-2374` at 22be070d8adc614418f1adf3ab5cb0bfe4153ec8 (draft pull
request 488 against `hook-shared-evaluator-2374`) and, as the same commit on integration
head 253d619c, `regional-conditioning-integration-2374` at
b30af1c89e776879b03ea3377a57d3f026fe29c4.

CPU tests only. These heads are successors of the measured pins: the GPU passes are on
efc3c862 (`../regional_conditioning`) and 1d9a5a9b (`../regional_frame_strengths`), and
nothing here was run on a GPU.

## Contract

A region of `regions_over_base` may carry `frame_space`. It is stored on the region's
conditioning entries as `mask_frame_space` and read when masks are mapped onto the
latent.

| `frame_space` | What the frames are | Accepted counts | Mapping |
| --- | --- | --- | --- |
| `'source'` | frames of a picture or video mask | the source frame count, or one picture | each latent frame takes the mean over the source frames the family says it spans (`latent_frame_starts`) |
| `'latent'` | weights indexed by latent frame | the latent frame count, or one picture | each latent frame takes its own |
| absent | told by the count, as before | the latent frame count (read as latent frames), the source frame count, or one picture | as the space the count names |

- A count that is not the stated space's raises a `ValueError` when sampling starts,
  before any model call: six frames tagged `'source'` on a latent of six frames made from
  eighteen source frames are refused, where untagged they are read as latent frames; and
  eighteen frames tagged `'latent'` are refused, where untagged they are read as source
  frames.
- One picture weights every frame in either space. One frame strength for a latent of
  several frames is still refused: a frame strength is a weight for one frame.
- The tag covers the region's `mask` and `frame_strengths` together; they multiply into
  one mask of one space.
- A value other than `'source'`, `'latent'` or absent raises when the region is built,
  and when a conditioning that carries it is mapped.
- Where frames are the batch (a latent without a frame dimension) the two spaces are the
  same frames and the tag changes nothing.
- No new input and no selector: the caller that builds the region knows which kind of
  input it has. Callers that do not tag keep the count rule until they are migrated.

## Where the two spaces differ at equal counts

With spans of at least one source frame per latent frame, the source count equals the
latent count only when every span is one frame, and then both spaces give the same
weights. The test family `LeadingReference` has three latent frames from three source
frames with spans of 0, 1 and 2 (a leading latent frame that holds no source frame).
Frames `[1.0, 0.0, 0.5]`, as frame strengths and as a mask of three pictures:

| `frame_space` | Weight of the region on latent frames 0, 1, 2 |
| --- | --- |
| `'source'` | 0.0, 1.0, 0.25 |
| `'latent'` | 1.0, 0.0, 0.5 |
| absent | 1.0, 0.0, 0.5 |

`test_frame_space_decides_frames_whose_count_is_both_the_source_and_the_latent_count`
(6 cases), `test_one_picture_weights_every_frame_in_either_frame_space` (2), five
refusals in `test_frame_weights_that_do_not_name_the_frames_of_the_latent_raise`, and a
conditioning with an unknown space in
`test_source_frame_mask_follows_the_family_frame_spans_on_the_picture_stream_only`.

Six single-line mutations of the module each fail at least one case (run in the lane,
not kept): the tag not read from the conditioning, the tag ignored when the count is the
latent's, a latent count not validated, the tag not stored by `regions_over_base`, and
each of the two checks of the value.

## The CI pytest list on this host

`cpu_test_lists_frame_space.ps1`, Windows, device hidden; `cpu_test_lists.txt` names
every failing test.

| Checkout | Passed | Failed | Errors | Skipped | Failing IDs against its earlier head |
| --- | --- | --- | --- | --- | --- |
| `regional-conditioning-2374` 22be070d | 1056 | 16 | 22 | 19 | the same 38 as 1d9a5a9b |
| `regional-conditioning-integration-2374` b30af1c8 | 1482 | 21 | 23 | 19 | the same 44 as b780260d and as base 253d619c |

The failing tests are this host's and are described in `../regional_integration`.
`ruff`, `check_library_files.py` and `check_dependencies.py` pass on both.
