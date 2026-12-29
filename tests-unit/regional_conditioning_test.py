"""Regions over a default base: masks on latent streams, the blend, and which model calls are made.

The model here returns one constant per prompt, plus 100 for every unit of LoRA strength
on the call, so a blended value shows the weight each conditioning got. Expected values
are worked out by hand from the masks.
"""

from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import conds as conds_module, context_windows, hooks, latent_formats, model_base, regional_conditioning, sampler_helpers, samplers

BASE, FIRST, SECOND = 2.0, 10.0, 20.0


class Patcher:
    current = None

    def prepare_hook_patches_current_keyframe(self, t, group, model_options):
        for hook in group.hooks:
            hook.hook_keyframe.prepare_current_keyframe(curr_t=t[0], transformer_options=model_options["transformer_options"])

    def prepare_state(self, *a):
        pass

    def get_additional_models_with_key(self, key):
        return []

    def apply_hooks(self, hooks):
        self.current = hooks
        return {}

    def get_free_memory(self, device):
        return 0


def make_model(kind, latent_shapes=None):
    model = kind.__new__(kind)
    torch.nn.Module.__init__(model)
    model.latent_format = latent_formats.LatentFormat()
    model.model_sampling = SimpleNamespace(percent_to_sigma=lambda percent: 1.0 - percent)
    model.current_patcher = Patcher()
    model.calls = []
    model.memory_required = lambda shape, cond_shapes={}: 1

    def extra_conds(cross_attn=None, **kwargs):
        out = {"c_crossattn": conds_module.CONDRegular(cross_attn)}
        if latent_shapes is not None:
            out["latent_shapes"] = conds_module.CONDConstant(latent_shapes)
        return out

    def apply_model(x, t, c_crossattn=None, **kwargs):
        group = model.current_patcher.current
        lora = sum(hook.strength_model for hook in group.hooks) if group is not None else 0.0
        model.calls.append(float(c_crossattn.flatten()[0]) + 100.0 * lora)
        return (c_crossattn.reshape((x.shape[0],) + (1,) * (x.ndim - 1)) + 100.0 * lora).expand_as(x).clone()

    model.extra_conds = extra_conds
    model.apply_model = apply_model
    return model


def prompt(value):
    return [[torch.full((1, 1, 1), value), {}]]


def lora(points):
    group = hooks.create_hook_lora({}, 1.0, 0.0)
    for hook in group.hooks:
        hook.hook_keyframe = regional_conditioning.curve_keyframes(points)
    return group


def predict(model, positive, x, sigma=1.0, latent_shapes=None, handler=None):
    processed = samplers.process_conds(model, x, {"positive": sampler_helpers.convert_cond(positive)}, "cpu", latent_shapes=latent_shapes)
    options = {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.4, 0.0])}}
    if handler is not None:
        options["context_handler"] = handler
    return samplers.calc_cond_batch(model, [processed["positive"]], x, torch.tensor([sigma]), options)[0]


def halves(left, right):
    mask = torch.full((1, 8, 8), float(left))
    mask[..., 4:] = float(right)
    return mask


def windows(index_lists, dim=2):
    return context_windows.IndexListContextHandler(
        context_windows.ContextSchedule("test", lambda *a: index_lists),
        context_windows.ContextFuseMethod(context_windows.ContextFuseMethods.FLAT, context_windows.create_weights_flat),
        context_length=len(index_lists[0]), context_overlap=0, dim=dim)


@pytest.mark.parametrize("regions,sigma,left,right,calls", [
    # fractional masks that overlap: above full coverage the weights are normalized, below it the base takes the rest
    (lambda: [{"conditioning": prompt(FIRST), "mask": halves(0.5, 0.5)}, {"conditioning": prompt(SECOND), "mask": halves(0.75, 0.25)}],
     1.0, (0.5 * FIRST + 0.75 * SECOND) / 1.25, 0.5 * FIRST + 0.25 * SECOND + 0.25 * BASE, [FIRST, SECOND, BASE]),
    # a region without weight is not evaluated, and the other region and the base are unchanged
    (lambda: [{"conditioning": prompt(FIRST), "mask": halves(0, 0)}, {"conditioning": prompt(SECOND), "mask": halves(1, 0)}],
     1.0, SECOND, BASE, [SECOND, BASE]),
    # a LoRA region on the base prompt at strength zero is the base: one call serves both weights
    (lambda: [{"mask": halves(1, 0), "hooks": lora([(0.0, 0.0), (0.5, 1.0)])}, {"conditioning": prompt(SECOND), "mask": halves(0, 0.5)}],
     1.0, BASE, 0.5 * SECOND + 0.5 * BASE, [BASE, SECOND]),
    # the same region once its LoRA is on
    (lambda: [{"mask": halves(1, 0), "hooks": lora([(0.0, 0.0), (0.5, 1.0)])}, {"conditioning": prompt(SECOND), "mask": halves(0, 0.5)}],
     0.4, BASE + 100.0, 0.5 * SECOND + 0.5 * BASE, [BASE + 100.0, SECOND, BASE]),
    # a curve whose first point comes later holds that point's value from the start, not full strength
    (lambda: [{"mask": halves(1, 0), "hooks": lora([(0.5, 0.25)])}],
     1.0, BASE + 25.0, BASE, [BASE + 25.0, BASE]),
    # a region with its own prompt is evaluated whatever the strength of its LoRA
    (lambda: [{"conditioning": prompt(FIRST), "mask": halves(1, 0), "hooks": lora([(0.0, 0.0)])}],
     1.0, FIRST, BASE, [FIRST, BASE]),
])
def test_regions_blend_over_the_base_and_skip_calls_that_change_nothing(regions, sigma, left, right, calls):
    model = make_model(model_base.BaseModel)
    out = predict(model, regional_conditioning.regions_over_base(prompt(BASE), regions()), torch.zeros(1, 4, 8, 8), sigma)
    torch.testing.assert_close(out[..., :4], torch.full((1, 4, 8, 4), left))
    torch.testing.assert_close(out[..., 4:], torch.full((1, 4, 8, 4), right))
    assert sorted(model.calls) == sorted(calls)


@pytest.mark.parametrize("sigma,left,calls", [
    # the region's own LoRA is at zero: one call with the model's LoRA serves the region and the base
    (1.0, BASE + 50.0, [BASE + 50.0]),
    # the region's LoRA is on: it adds to the model's on the region, and the base keeps the model's alone
    (0.4, BASE + 150.0, [BASE + 50.0, BASE + 150.0]),
])
def test_hooks_carried_by_the_model_act_on_the_base_and_on_every_region(sigma, left, calls):
    class GuiderPatcher:
        model_options = {}

        def get_attachment(self, key):
            return lora([(0.0, 0.5)]) if key == "model_hooks" else None

        def is_dynamic(self):
            return False

    model = make_model(model_base.BaseModel)
    guider = samplers.CFGGuider(GuiderPatcher())
    guider.inner_set_conds({"positive": regional_conditioning.regions_over_base(
        prompt(BASE), [{"mask": halves(1, 0), "hooks": lora([(0.0, 0.0), (0.5, 1.0)])}])})
    x = torch.zeros(1, 4, 8, 8)
    processed = samplers.process_conds(model, x, dict(guider.original_conds), "cpu")
    options = {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.4, 0.0])}}
    out = samplers.calc_cond_batch(model, [processed["positive"]], x, torch.tensor([sigma]), options)[0]
    torch.testing.assert_close(out[..., :4], torch.full((1, 4, 8, 4), left))
    torch.testing.assert_close(out[..., 4:], torch.full((1, 4, 8, 4), BASE + 50.0))
    assert sorted(model.calls) == calls


def test_source_frame_mask_follows_the_family_frame_spans_on_the_picture_stream_only():
    # six video latents span source frames 0, 1-4, 5-8, 9-12, 13-16 and 17
    shapes = ((1, 3, 6, 2, 4), (1, 2, 2, 5))
    mask = torch.zeros(18, 2, 4)
    mask[16:, :, :2] = 1.0
    per_element = torch.rand(1, 3 * 6 * 2 * 4 + 2 * 2 * 5)
    conds = [{"mask": mask}, {"mask": per_element}]
    regional_conditioning.resolve_masks(make_model(model_base.MiniMaxH3), conds, torch.zeros(1, 1, per_element.shape[1]), shapes, "cpu")
    # a mask that already has one weight per element of the packed latent stays as it is
    assert conds[1]["mask"] is per_element
    video = torch.zeros(3, 6, 2, 4)
    video[:, 4, :, :2] = 0.25
    video[:, 5, :, :2] = 1.0
    torch.testing.assert_close(conds[0]["mask"], torch.cat([video.flatten(), torch.zeros(20)]).unsqueeze(0))
    # a conditioning that names a frame space the mapping does not know is not read as either
    with pytest.raises(ValueError):
        regional_conditioning.resolve_masks(make_model(model_base.MiniMaxH3), [{"mask": mask, "mask_frame_space": "pixel"}],
                                            torch.zeros(1, 1, per_element.shape[1]), shapes, "cpu")


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("windowed", [False, True])
def test_region_follows_video_frames_through_context_windows(packed, windowed):
    # the region weighs latent frames 0 and 1 fully and frame 2 by half
    if packed:
        shapes = ((1, 1, 6, 2, 2), (1, 1, 2, 18))
        model = make_model(model_base.MiniMaxH3, shapes)
        mask = torch.zeros(18, 2, 2)
        mask[:7] = 1.0  # source frames 0 to 6: all of latents 0 and 1, two of the four frames of latent 2
        x = torch.zeros(1, 1, 24 + 36)
    else:
        shapes = None
        model = make_model(model_base.BaseModel)
        mask = torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0, 0.0]).reshape(6, 1, 1).expand(6, 2, 2).clone()
        x = torch.zeros(1, 1, 6, 2, 2)
    handler = windows([[0, 1, 2], [3, 4, 5]]) if windowed else None
    positive = regional_conditioning.regions_over_base(prompt(BASE), [{"conditioning": prompt(FIRST), "mask": mask}])
    out = predict(model, positive, x, latent_shapes=shapes, handler=handler)

    frames = torch.tensor([FIRST, FIRST, 0.5 * FIRST + 0.5 * BASE, BASE, BASE, BASE])
    video = out[..., :24].reshape(1, 1, 6, 2, 2)
    torch.testing.assert_close(video, frames.reshape(1, 1, 6, 1, 1).expand_as(video))
    if packed:
        torch.testing.assert_close(out[..., 24:], torch.full((1, 1, 36), BASE))
    # the second window holds no frame of the region, so only the base is evaluated there
    assert sorted(model.calls) == ([BASE, BASE, FIRST] if windowed else [BASE, FIRST])


LATENT_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0, 0.125]
# one weight per source frame of a packed video whose six latents span frames 0, 1-4, 5-8, 9-12, 13-16 and 17:
# the means over those spans are LATENT_WEIGHTS
SOURCE_WEIGHTS = [0.0] + [0.0, 0.0, 0.5, 0.5] + [0.5] * 4 + [0.5, 0.5, 1.0, 1.0] + [1.0] * 4 + [0.125]


@pytest.mark.parametrize("layout", ["video", "packed", "batch"])
@pytest.mark.parametrize("index_lists", [None, [[0, 1, 2, 3], [2, 3, 4, 5]], [[0, 2, 4], [1, 3, 5]]])
@pytest.mark.parametrize("masked", [False, True])
def test_frame_strengths_weight_a_lora_on_their_own_frames_through_overlapping_and_strided_windows(layout, index_lists, masked):
    shapes, strengths, dim = None, LATENT_WEIGHTS, 2
    if layout == "video":
        model, x = make_model(model_base.BaseModel), torch.zeros(1, 1, 6, 2, 2)
    elif layout == "packed":
        shapes, strengths = ((1, 1, 6, 2, 2), (1, 1, 2, 18)), SOURCE_WEIGHTS
        model, x = make_model(model_base.MiniMaxH3, shapes), torch.zeros(1, 1, 24 + 36)
    else:
        # pictures of a batch as the frames
        model, x, dim = make_model(model_base.BaseModel), torch.zeros(6, 1, 2, 2), 0
    region = {"frame_strengths": strengths, "hooks": lora([(0.0, 0.0), (0.5, 0.5)])}
    if masked:
        region["mask"] = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    positive = regional_conditioning.regions_over_base(prompt(BASE), [region])
    out = predict(model, positive, x, sigma=0.4, latent_shapes=shapes, handler=windows(index_lists, dim) if index_lists else None)

    # the LoRA is scheduled to half strength by now, where its prediction is the base's plus 50: every frame shows its own weight
    frames = (BASE + 50.0 * torch.tensor(LATENT_WEIGHTS)).reshape(6, 1).expand(6, 2)
    video = out.flatten()[:24].reshape(6, 2, 2)
    torch.testing.assert_close(video[..., 0], frames)
    torch.testing.assert_close(video[..., 1], torch.full((6, 2), BASE) if masked else frames)
    if layout == "packed":
        torch.testing.assert_close(out[..., 24:], torch.full((1, 1, 36), BASE))


@pytest.mark.parametrize("x", [torch.zeros(1, 1, 6, 32, 20), torch.zeros(6, 1, 32, 20)])
def test_full_frame_strengths_leave_nothing_to_the_base(x):
    # a frame strength is the weight of every element of its frame exactly, at a size where resizing a mask is not exact
    model = make_model(model_base.BaseModel)
    region = {"frame_strengths": [1.0] * 6, "hooks": lora([(0.0, 1.0)])}
    out = predict(model, regional_conditioning.regions_over_base(prompt(BASE), [region]), x)
    assert torch.equal(out, torch.full_like(x, BASE + 100.0))
    assert model.calls == [BASE + 100.0]


@pytest.mark.parametrize("layout,region", [
    # neither one weight per latent frame nor one per source frame
    ("video", lambda: {"frame_strengths": [1.0] * 5}),
    ("packed", lambda: {"frame_strengths": [1.0] * 12}),
    ("batch", lambda: {"frame_strengths": [1.0] * 8}),
    # one frame strength is a weight for one frame, not for all of them
    ("video", lambda: {"frame_strengths": [0.5]}),
    # a mask with frames that are not the latent's is not stretched over it
    ("video", lambda: {"mask": torch.ones(5, 2, 2)}),
    ("packed", lambda: {"mask": torch.ones(12, 2, 2)}),
    ("batch", lambda: {"mask": torch.ones(8, 2, 2)}),
    # a stream of pictures without frames
    ("pictures", lambda: {"frame_strengths": [1.0] * 6}),
    ("video", lambda: {"frame_strengths": [0.5] * 6, "mask": torch.ones(3, 2, 2)}),
    ("video", lambda: {"frame_strengths": [0.0, 0.5, 1.0, 1.5, 1.0, 0.0]}),
    ("video", lambda: {"frame_strengths": [0.0, 0.5, float("nan"), 1.0, 1.0, 0.0]}),
    ("video", lambda: {"frame_strengths": []}),
    ("video", lambda: {}),
    # a stated frame space takes no count of the other one: six latents here are eighteen source frames
    ("packed", lambda: {"frame_strengths": [1.0] * 6, "frame_space": "source"}),
    ("packed", lambda: {"frame_strengths": [1.0] * 18, "frame_space": "latent"}),
    ("packed", lambda: {"mask": torch.ones(6, 2, 2), "frame_space": "source"}),
    ("packed", lambda: {"mask": torch.ones(18, 2, 2), "frame_space": "latent"}),
    # a frame space that is neither is refused when the region is built, also where frames are a batch
    ("batch", lambda: {"frame_strengths": [1.0] * 6, "frame_space": "pixel"}),
])
def test_frame_weights_that_do_not_name_the_frames_of_the_latent_raise(layout, region):
    shapes = None
    if layout == "video":
        model, x = make_model(model_base.BaseModel), torch.zeros(1, 1, 6, 2, 2)
    elif layout == "packed":
        shapes = ((1, 1, 6, 2, 2), (1, 1, 2, 18))
        model, x = make_model(model_base.MiniMaxH3, shapes), torch.zeros(1, 1, 24 + 36)
    elif layout == "pictures":
        shapes = ((1, 1, 2, 2), (1, 1, 2, 18))
        model, x = make_model(model_base.MiniMaxH3, shapes), torch.zeros(1, 1, 4 + 36)
    else:
        model, x = make_model(model_base.BaseModel), torch.zeros(6, 1, 2, 2)
    with pytest.raises(ValueError):
        predict(model, regional_conditioning.regions_over_base(prompt(BASE), [region()]), x, latent_shapes=shapes)
    assert model.calls == []


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int64])
def test_a_binary_mask_of_any_type_keeps_fractional_shares(dtype):
    # a quarter share of the masked half on every frame, not all of it (bool) or none of it (integers)
    region = {"conditioning": prompt(FIRST), "mask": torch.tensor([[1, 0], [1, 0]]).to(dtype), "frame_strengths": [0.25] * 6}
    out = predict(make_model(model_base.BaseModel), regional_conditioning.regions_over_base(prompt(BASE), [region]), torch.zeros(1, 1, 6, 2, 2))
    torch.testing.assert_close(out[..., 0], torch.full((1, 1, 6, 2), 0.25 * FIRST + 0.75 * BASE))
    torch.testing.assert_close(out[..., 1], torch.full((1, 1, 6, 2), BASE))
    # source frames given as pictures of that type: a latent frame with half of its frames masked gets half
    shapes = ((1, 1, 6, 2, 2), (1, 1, 2, 18))
    source = torch.zeros(18, 2, 2)
    source[:7] = 1.0
    conds = [{"mask": source.to(dtype)}, {"mask": source}]
    regional_conditioning.resolve_masks(make_model(model_base.MiniMaxH3), conds, torch.zeros(1, 1, 24 + 36), shapes, "cpu")
    assert conds[0]["mask"][0, :24].reshape(6, 4)[:, 0].tolist() == [1.0, 1.0, 0.5, 0.0, 0.0, 0.0]
    assert torch.equal(conds[0]["mask"], conds[1]["mask"])


class LeadingReference(model_base.BaseModel):
    """Three latent frames from three source frames: one that holds none of them, then spans of one and of two."""

    def latent_frame_starts(self, latent_frames):
        return [0, 0, 1, 3]


@pytest.mark.parametrize("frame_space,weights", [
    # as source frames, the first latent frame holds none of them and the last the mean of two
    ("source", [0.0, 1.0, 0.25]),
    # as latent frames, every latent frame has its own
    ("latent", [1.0, 0.0, 0.5]),
    # a caller that does not say gets latent frames, because the count is the latent's
    (None, [1.0, 0.0, 0.5]),
])
@pytest.mark.parametrize("as_mask", [False, True])
def test_frame_space_decides_frames_whose_count_is_both_the_source_and_the_latent_count(frame_space, weights, as_mask):
    values = [1.0, 0.0, 0.5]
    region = {"conditioning": prompt(FIRST), "frame_space": frame_space}
    if as_mask:
        region["mask"] = torch.tensor(values).reshape(3, 1, 1).expand(3, 2, 2).clone()
    else:
        region["frame_strengths"] = values
    x = torch.zeros(1, 1, 3, 2, 2)
    out = predict(make_model(LeadingReference), regional_conditioning.regions_over_base(prompt(BASE), [region]), x)
    weights = torch.tensor(weights).reshape(1, 1, 3, 1, 1)
    torch.testing.assert_close(out, (weights * FIRST + (1.0 - weights) * BASE).expand_as(x))


@pytest.mark.parametrize("frame_space", ["source", "latent"])
def test_one_picture_weights_every_frame_in_either_frame_space(frame_space):
    region = {"conditioning": prompt(FIRST), "mask": halves(1, 0), "frame_space": frame_space}
    out = predict(make_model(LeadingReference), regional_conditioning.regions_over_base(prompt(BASE), [region]), torch.zeros(1, 1, 3, 8, 8))
    torch.testing.assert_close(out[..., :4], torch.full((1, 1, 3, 8, 4), FIRST))
    torch.testing.assert_close(out[..., 4:], torch.full((1, 1, 3, 8, 4), BASE))


def test_curve_holds_from_each_point_and_before_the_first_with_no_guaranteed_step():
    model = make_model(model_base.BaseModel)
    options = {"sample_sigmas": torch.tensor([1.0, 0.0])}

    def strength_at(points, sigma):
        keyframes = regional_conditioning.curve_keyframes(points)
        keyframes.initialize_timesteps(model)
        keyframes.prepare_current_keyframe(torch.tensor(sigma), options)
        return keyframes.strength

    # the first point's value holds before it; nothing is 1 unless a point says so
    assert strength_at([(0.5, 0.25)], 0.75) == 0.25
    assert strength_at([(0.5, 0.25)], 0.5) == 0.25
    assert strength_at([(0.5, 0.25)], 0.25) == 0.25
    assert [strength_at([(0.75, 2.0), (0.5, 0.25)], sigma) for sigma in (0.75, 0.5, 0.375, 0.25, 0.125)] == [0.25, 0.25, 0.25, 2.0, 2.0]
    # a curve that starts off says so with a point of zero at the start
    assert [strength_at([(0.0, 0.0), (0.5, 0.25)], sigma) for sigma in (0.75, 0.5)] == [0.0, 0.25]
    assert strength_at([], 0.75) == 1.0
    # the first model call is already past the second point: the first point gets no step of its own
    assert strength_at([(0.0, 1.0), (0.125, 0.0)], 0.75) == 0.0
