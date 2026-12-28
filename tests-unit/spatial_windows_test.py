from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.conds import CONDNoiseShape, CONDCrossAttn
from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.samplers import calc_cond_batch
from dinkster_inference.spatial_windows import SpatialContextHandler


class LocalModel:
    """A real CPU convolution through the ordinary conditioning/model path."""

    def __init__(self):
        self.current_patcher = SimpleNamespace(
            prepare_state=lambda *a: None, get_free_memory=lambda *a: 10**9,
            apply_hooks=lambda **kw: {},
        )

    def memory_required(self, *a, **kw):
        return 1

    def apply_model(self, x, timestep, c_concat, c_crossattn, transformer_options):
        kernel = x.new_tensor([[1, 2, 0], [-1, 3, 1], [0, 1, -2]])[None, None]
        shape = x.shape
        rows = x.reshape(-1, 1, *shape[-2:])
        filtered = F.conv2d(rows, kernel, padding=1).reshape(shape)
        prompt = c_crossattn.sum(dim=(1, 2)).reshape((-1,) + (1,) * (x.ndim - 1))
        return filtered + c_concat + prompt


@pytest.mark.parametrize("fuse", ["flat", "pyramid"])
@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("video", [False, True])
def test_spatial_model_execution_and_out_of_order_assembly(fuse, wrap, video):
    x = torch.arange(77, dtype=torch.float32).reshape(1, 1, 7, 11) / 17
    if video:
        x = torch.stack((x, x + 5), dim=2)
    spatial = x * 0.3 + 2
    # Deliberately match the latent H/W: prompt tokens must not be cropped.
    text = torch.full((1, 7, 11), 3.0)
    conditions = [[{"uuid": "positive", "model_conds": {
        "c_concat": CONDNoiseShape(spatial), "c_crossattn": CONDCrossAttn(text),
    }}], [{"uuid": "negative", "model_conds": {
        "c_concat": CONDNoiseShape(-spatial), "c_crossattn": CONDCrossAttn(-text),
    }}], None]
    handler = SpatialContextHandler(4, 5, 1, 2, wrap, wrap, fuse)
    options = {"context_handler": handler, "transformer_options": {"keep": 7}}
    model, sigma = LocalModel(), torch.tensor([0.5])
    actual = calc_cond_batch(model, conditions, x, sigma, options)

    # Independent scalar convolution and weighted scatter on fixed reference
    # coordinates. Uneven edges shift back; seam windows wrap modulo the extent.
    hs = [list(range(4)), list(range(3, 7))]
    ws = [list(range(5)), list(range(3, 8)), list(range(6, 11))]
    if wrap:
        hs.append([6, 0, 1, 2])
        ws.append([9, 10, 0, 1, 2])
    expected = [torch.zeros_like(x, dtype=torch.float64) for _ in range(3)]
    counts = torch.zeros((7, 11), dtype=torch.float64)
    kernel = [[1, 2, 0], [-1, 3, 1], [0, 1, -2]]
    for hi in hs:
        for wi in ws:
            for r, h in enumerate(hi):
                for c, w in enumerate(wi):
                    weight = 1 if fuse == "flat" else min(r + 1, 4 - r) * min(c + 1, 5 - c)
                    conv = torch.zeros_like(x[..., h, w], dtype=torch.float64)
                    for kr in range(3):
                        for kc in range(3):
                            rr, cc = r + kr - 1, c + kc - 1
                            if 0 <= rr < 4 and 0 <= cc < 5:
                                conv += x[..., hi[rr], wi[cc]].double() * kernel[kr][kc]
                    for ci, sign in enumerate((1, -1)):
                        expected[ci][..., h, w] += (conv + sign * (spatial[..., h, w].double() + 231)) * weight
                    counts[h, w] += weight
    for out, reference in zip(actual, expected):
        torch.testing.assert_close(out.double(), reference / counts, atol=4e-6, rtol=2e-6)

    windows = handler.get_context_windows(model, x, options)
    assert [(list(w.height_indices), list(w.width_indices)) for w in windows] == [(h, w) for h in hs for w in ws]
    # Use the existing worker pool on CPU, then assemble in reverse order.
    device = torch.device("cpu")
    pool = MultiGPUThreadPool([device])
    try:
        pool.submit(device, handler.evaluate_context_windows,
                    lambda m, c, a, t, o: calc_cond_batch(m, c, a, t, {k: v for k, v in o.items() if k != "context_handler"}),
                    model, x, conditions, sigma, list(enumerate(windows)), options, device)
        results, error = pool.get_result(device)
        assert error is None, error
    finally:
        pool.shutdown()
    accum = [torch.zeros_like(x) for _ in conditions]
    count = torch.zeros((7, 11))
    for result in reversed(results):
        handler.combine_context_window_results(result, accum, count)
    for out, full in zip(actual, accum):
        torch.testing.assert_close(out, full / count)
    assert options["transformer_options"] == {"keep": 7}
    assert conditions[0][0]["model_conds"]["c_concat"].cond is spatial
    assert conditions[0][0]["model_conds"]["c_crossattn"].cond is text


def test_regional_conditioning_masks_and_disabled_axes():
    x = torch.arange(77, dtype=torch.float32).reshape(1, 1, 7, 11)
    handler = SpatialContextHandler(4, 5, 1, 2)
    window = handler.get_context_windows(None, x, {})[-1]
    original = {"area": (4, 5, 2, 4), "mask": x[:, 0] + 1, "model_conds": {
        "c_concat": CONDNoiseShape(x + 10),
    }}
    resized = handler.get_resized_cond([original], x, window)[0]
    assert resized["area"] == (3, 3, 0, 0)
    torch.testing.assert_close(resized["mask"], original["mask"][:, 3:7, 6:11])
    processed = resized["model_conds"]["c_concat"].process_cond(1, resized["area"]).cond
    torch.testing.assert_close(processed, x[:, :, 3:6, 6:9] + 10)
    assert handler.get_resized_cond([{**original, "area": (1, 2, 0, 0)}], x, window) == []
    assert original["area"] == (4, 5, 2, 4)
    for kwargs in ({}, {"tile_h": 12, "overlap_h": 0}):
        whole = SpatialContextHandler(**kwargs)
        assert not whole.should_use_context(None, [], x, None, {})
    one_axis = SpatialContextHandler(tile_w=5, overlap_w=0)
    assert len(one_axis.get_context_windows(None, x, {})) == 3
    # FP16 fusion accumulates in FP32, avoiding overflow from overlap sums.
    half = torch.full_like(x, 60000, dtype=torch.float16)
    output = handler.execute(lambda m, c, a, t, o: [a], None, [None], half, torch.ones(1), {})[0]
    torch.testing.assert_close(output, half, rtol=0, atol=0)


def test_spatial_invalid_geometry_and_unsupported_conditioning():
    for kwargs in ({"tile_h": -1}, {"tile_w": 3, "overlap_w": 3}, {"fuse_method": "relative"}):
        with pytest.raises(ValueError):
            SpatialContextHandler(**kwargs)
    handler = SpatialContextHandler(4, 5, 1, 2)
    with pytest.raises(ValueError, match="BCHW or BCTHW"):
        handler.get_context_windows(None, torch.zeros(1, 1, 20), {})
    x = torch.zeros(1, 1, 7, 11)
    w = handler.get_context_windows(None, x, {})[0]
    for item, message in (({"control": object()}, "ControlNet"),
                          ({"model_conds": {"latent_shapes": object()}}, "multimodal"),
                          ({"mask": torch.zeros(2, 3)}, "mask must match")):
        with pytest.raises(ValueError, match=message):
            handler.get_resized_cond([item], x, w)
