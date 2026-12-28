from types import SimpleNamespace
from contextlib import closing
import threading
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.conds import CONDNoiseShape, CONDCrossAttn, CONDConstant, CONDRegular, CONDList
from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.samplers import calc_cond_batch
from dinkster_inference.spatial_windows import SpatialContextHandler
from dinkster_inference.window_dispatch import ordered_device_jobs
from dinkster_inference.context_windows import (
    ContextSchedule, IndexListContextHandler, get_matching_fuse_method,
)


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
    results = handler.evaluate_context_windows(
        lambda m, c, a, t, o: calc_cond_batch(m, c, a, t, {k: v for k, v in o.items() if k != "context_handler"}),
        model, x, conditions, sigma, list(enumerate(windows)), options)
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
    temporal = IndexListContextHandler(
        ContextSchedule("reference", lambda *args: [[0, 1, 2], [2, 3, 4]]),
        get_matching_fuse_method("pyramid"), context_length=3, context_overlap=1,
        dim=0, causal_window_fix=False,
    )
    composite = SpatialContextHandler(4, 5, 1, 2, temporal_handler=temporal)
    video = half.repeat(5, 1, 1, 1)
    model = SimpleNamespace(latent_format=SimpleNamespace(temporal_downscale_ratio=1))
    output, = composite.execute(lambda m, c, a, t, o: [a], model, [None], video,
                                torch.ones(1), {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])}})
    torch.testing.assert_close(output, video, rtol=0, atol=0)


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


class CountingPool(MultiGPUThreadPool):
    def __init__(self, devices):
        self.pending = 0
        self.maximum = 0
        self.lock = threading.Lock()
        super().__init__(devices)

    def submit(self, device, fn, *args, **kwargs):
        with self.lock:
            self.pending += 1
            self.maximum = max(self.maximum, self.pending)
            assert self.pending <= len(self.devices), "Recursive or unbounded pool submission"
        super().submit(device, fn, *args, **kwargs)

    def submit_each(self, calls):
        with self.lock:
            self.pending += len(calls)
            self.maximum = max(self.maximum, self.pending)
            assert self.pending <= len(self.devices), "Recursive or unbounded pool submission"
        super().submit_each(calls)

    def get_result(self, device):
        result = super().get_result(device)
        with self.lock:
            self.pending -= 1
        return result


class MappingModel(LocalModel):
    def __init__(self, full, dim, barrier=None):
        super().__init__()
        self.full, self.dim, self.barrier = full, dim, barrier
        self.latent_format = SimpleNamespace(temporal_downscale_ratio=1)
        self.calls = []
        self.fail = False

    def resize_cond_for_context_window(self, *args, **kwargs):
        return None

    def apply_model(self, x, timestep, c_concat, c_crossattn, c_list, c_constant, transformer_options, control=None):
        if self.barrier is not None and not self.calls:
            self.barrier.wait()
        assert threading.current_thread() is not threading.main_thread()
        prompt = torch.arange(28, dtype=x.dtype).reshape(1, 7, 4).expand(x.shape[0], -1, -1)
        torch.testing.assert_close(c_crossattn, prompt)
        torch.testing.assert_close(c_list[0], prompt + 2)
        torch.testing.assert_close(c_constant["tensor"], torch.tensor([11.0]))
        torch.testing.assert_close(transformer_options["sample_sigmas"], torch.tensor([1.0, 0.0]))
        assert transformer_options["nested"]["list"][0].item() == 3
        # A worker callback may update its call-local inputs without poisoning
        # the next job, another worker, or the caller's source tensors.
        c_constant["tensor"].add_(10)
        transformer_options["sample_sigmas"].zero_()
        transformer_options["nested"]["list"][0].add_(10)
        mapping, = transformer_options["context_window_mapping"]
        assert mapping.full_shape == tuple(self.full.shape)
        expected = self.full
        for axis in mapping.axes:
            assert axis.full_length == self.full.shape[axis.dim]
            expected = expected.index_select(axis.dim, torch.tensor(axis.indices))
        labels = transformer_options["cond_or_uncond"]
        outputs = []
        for label, chunk, cond in zip(labels, x.chunk(len(labels)), c_concat.chunk(len(labels))):
            torch.testing.assert_close(chunk, expected)
            torch.testing.assert_close(cond, (1 if label == 0 else -1) * (expected + 10))
            top_left = chunk[..., :1, :1]
            outputs.append(chunk * 2 + chunk.roll(1, dims=self.dim) + top_left + cond)
        self.calls.append(mapping)
        if self.fail:
            self.fail = False
            raise RuntimeError("window forward failed")
        return torch.cat(outputs)


@pytest.mark.parametrize("dim", [0, 2])
@pytest.mark.parametrize("kind", ["temporal", "spatial", "composite"])
def test_sampler_dispatch_composition_and_per_call_mapping(dim, kind):
    frames = torch.arange(75, dtype=torch.float32).reshape(5, 1, 3, 5) / 16
    full = frames if dim == 0 else frames.permute(1, 0, 2, 3).unsqueeze(0)
    # Reordered windows, cross-window overlap, and a repeated index within one window.
    temporal_indices = [[3, 1, 2], [4, 0, 2], [2, 2, 0]]
    temporal = IndexListContextHandler(
        ContextSchedule("reference", lambda *args: temporal_indices),
        get_matching_fuse_method("pyramid"), context_length=3, context_overlap=1,
        dim=dim, causal_window_fix=False,
    )
    spatial = SpatialContextHandler(2, 3, 1, 1, temporal_handler=temporal if kind == "composite" else None)
    handler = temporal if kind == "temporal" else spatial
    text = torch.arange(28, dtype=full.dtype).reshape(1, 7, 4)
    constant = {"tensor": torch.tensor([11.0])}
    conds = [[{"uuid": str(sign), "model_conds": {
        "c_concat": CONDNoiseShape(sign * (full + 10)),
        "c_crossattn": CONDCrossAttn(text), "c_list": CONDList([text + 2]),
        "c_constant": CONDConstant(constant),
    }}]
             for sign in (1, -1)]
    devices = [torch.device("cpu:0"), torch.device("cpu:1")]
    barrier = threading.Barrier(2, timeout=10)
    models = [MappingModel(full, dim, barrier) for _ in devices]
    primary = MappingModel(full, dim)
    options = {"context_handler": handler, "transformer_options": {
        "sample_sigmas": torch.tensor([1.0, 0.0]), "nested": {"list": [torch.tensor(3)]},
    },
               "multigpu_clones": {d: SimpleNamespace(model=m) for d, m in zip(devices, models)}}
    pool = CountingPool(devices)
    options["multigpu_thread_pool"] = pool
    cleanups = []
    temporal.callbacks = {"callbacks": {"execute_cleanup": {None: [lambda *args: cleanups.append(pool.pending)]}}}
    try:
        if kind in ("temporal", "composite"):
            # An exception must drain the other worker's result before the next call.
            models[0].fail = True
            with pytest.raises(RuntimeError, match="window forward failed"):
                calc_cond_batch(primary, conds, full, torch.ones(1), options)
            assert pool.pending == 0
            assert cleanups == [0]
        actual = calc_cond_batch(primary, conds, full, torch.ones(1), options)
        assert pool.maximum == len(devices)
        assert pool.pending == 0
        assert cleanups == ([0, 0] if kind != "spatial" else [])
        assert all(m.calls for m in models)
        assert not primary.calls
    finally:
        pool.shutdown()
    # Independent scalar Cartesian reference, including context-dependent
    # previous-frame and tile-origin terms that expose wrong window ordering.
    tids = temporal_indices if kind != "spatial" else [list(range(5))]
    hs = [[0, 1], [1, 2]] if kind != "temporal" else [list(range(3))]
    ws = [[0, 1, 2], [2, 3, 4]] if kind != "temporal" else [list(range(5))]
    expected = [torch.zeros_like(frames) for _ in conds]
    counts = torch.zeros_like(frames)
    for ts in tids:
        for hi in hs:
            for wi in ws:
                for ti, t in enumerate(ts):
                    prev = ts[ti - 1]
                    for ri, h in enumerate(hi):
                        for ci, w in enumerate(wi):
                            tw = min(ti + 1, len(ts) - ti) if kind != "spatial" else 1
                            sw = min(ri + 1, len(hi) - ri) * min(ci + 1, len(wi) - ci) if kind != "temporal" else 1
                            weight = tw * sw
                            v = 2 * frames[t, 0, h, w] + frames[prev, 0, h, w] + frames[t, 0, hi[0], wi[0]]
                            for out, sign in zip(expected, (1, -1)):
                                out[t, 0, h, w] += (v + sign * (frames[t, 0, h, w] + 10)) * weight
                            counts[t, 0, h, w] += weight
    for out, reference in zip(actual, expected):
        wanted = reference / counts
        if dim == 2:
            wanted = wanted.permute(1, 0, 2, 3).unsqueeze(0)
        torch.testing.assert_close(out, wanted)
    torch.testing.assert_close(constant["tensor"], torch.tensor([11.0]))
    torch.testing.assert_close(options["transformer_options"]["sample_sigmas"], torch.tensor([1.0, 0.0]))
    assert options["transformer_options"]["nested"]["list"][0].item() == 3
    assert set(options["transformer_options"]) == {"sample_sigmas", "nested"}


@pytest.mark.parametrize("wrapped", [False, True])
def test_temporal_active_control_prepares_on_caller_and_preserves_short_window(monkeypatch, wrapped):
    from dinkster_inference.controlnet import ControlNet

    caller = threading.get_ident()
    full = torch.arange(30.0).reshape(5, 1, 2, 3)
    effect_mask = torch.arange(30.0).reshape_as(full) / 32
    strengths = (1, 2, 3, 4, 5)
    parallel = [False]
    fail = [0]
    prepared_effects = []
    forwards, preparations, wrappers = [], [], []
    original_prepare = ControlNet._prepare_inputs

    def prepare(control, x, t, cond, chunks, options):
        assert threading.get_ident() == caller, "ControlNet preparation ran on a window worker"
        preparations.append((x.shape[0], options["context_window_mapping"][0].axes[0].indices))
        if fail[0]:
            fail[0] -= 1
            if fail[0] == 0:
                raise RuntimeError("control preparation failed")
        result = original_prepare(control, x, t, cond, chunks, options)
        prepared_effects.append(weakref.ref(result["effect"]))
        return result

    monkeypatch.setattr(ControlNet, "_prepare_inputs", prepare)

    class ResidualModel(torch.nn.Module):
        dtype = torch.float32

        def forward(self, x, hint, **kwargs):
            assert (threading.get_ident() != caller) == (parallel[0] and not wrapped)
            forwards.append(x.shape[0])
            return {"output": [hint * 3 + 1]}

    class Model(LocalModel):
        latent_format = SimpleNamespace(temporal_downscale_ratio=1)
        model_sampling = SimpleNamespace(timestep=lambda t: t, calculate_input=lambda t, x: x)

        def resize_cond_for_context_window(self, *args, **kwargs):
            return None

        def apply_model(self, x, timestep, c_crossattn, control, transformer_options):
            return 2 * x + control["output"][0] + c_crossattn.reshape(-1, 1, 1, 1)

    def make_control(device):
        control = ControlNet(compression_ratio=1, load_device=device)
        control.control_model = ResidualModel()
        control.set_cond_hint(torch.full((1, 1, 2, 3), 2.0))
        control.set_frame_strengths(strengths).set_effect_mask(effect_mask)
        control.pre_run(Model(), lambda p: 1 - p)
        return control

    devices = [torch.device("cpu:0"), torch.device("cpu:1")]
    source = make_control(torch.device("cpu"))
    source.multigpu_clones.update({device: make_control(device) for device in devices})
    conditions = [[{"uuid": str(value), "control": source,
                    "model_conds": {"c_crossattn": CONDRegular(torch.tensor([[[value]]]))}}]
                  for value in (1.0, 4.0)]
    handler = IndexListContextHandler(
        ContextSchedule("short", lambda *args: [[3, 1, 2], [4, 0]]),
        get_matching_fuse_method("flat"), context_length=3, dim=0, causal_window_fix=False)
    options = {"context_handler": handler, "transformer_options": {"sample_sigmas": torch.tensor([0.5, 0.0])}}

    def wrapper(executor, model, conds, x, t, options):
        assert threading.get_ident() == caller
        wrappers.append(tuple(options["transformer_options"]["context_window"].index_list))
        return executor(model, conds, x + 5, t, options)

    if wrapped:
        options["transformer_options"]["wrappers"] = {"calc_cond_batch": {None: [wrapper]}}
    expected = [2 * full + 7 * effect_mask * torch.tensor(strengths).reshape(5, 1, 1, 1) + value
                + (10 if wrapped else 0) for value in (1, 4)]
    serial = calc_cond_batch(Model(), conditions, full, torch.tensor([0.5]), options)
    for actual, wanted in zip(serial, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    forwards.clear()
    preparations.clear()
    wrappers.clear()
    cleanups = []
    pool = CountingPool(devices)
    options.update(multigpu_thread_pool=pool,
                   multigpu_clones={device: SimpleNamespace(model=Model()) for device in devices})
    handler.callbacks = {"callbacks": {"execute_cleanup": {None: [lambda *args: cleanups.append(pool.pending)]}}}
    parallel[0] = True
    try:
        fail[0] = 2
        with pytest.raises(RuntimeError, match="control preparation failed") as error:
            calc_cond_batch(Model(), conditions, full, torch.tensor([0.5]), options)
        assert pool.pending == 0 and cleanups == [0]
        assert forwards == ([6] if wrapped else [])
        assert all(effect() is None for effect in prepared_effects)
        del error
        forwards.clear()
        preparations.clear()
        wrappers.clear()
        actual = calc_cond_batch(Model(), conditions, full, torch.tensor([0.5]), options)
        for output, wanted in zip(actual, serial):
            torch.testing.assert_close(output, wanted, rtol=0, atol=0)
        assert cleanups == [0, 0] and pool.pending == 0
        assert [indices for _, indices in preparations] == [(3, 1, 2), (4, 0)]
        assert sorted(forwards) == [4, 6]
        assert wrappers == ([(3, 1, 2), (4, 0)] if wrapped else [])
        assert pool.maximum == (0 if wrapped else 2)
        assert "control_inputs" not in options["transformer_options"]
        assert all(effect() is None for effect in prepared_effects)
    finally:
        pool.shutdown()
        source.cleanup()


@pytest.mark.parametrize("retain", ["", "0"])
def test_control_mapping_includes_anchor_retained_rows_and_guide_suffix(retain):
    full = torch.arange(36, dtype=torch.float32).reshape(1, 1, 6, 2, 3)
    seen = []

    class Control:
        load_device = torch.device("cpu")

        def get_instance_for_device(self, device):
            return self

        def prepare_inputs(self, *args):
            return {}

        def get_control(self, x_noisy, timestep, cond, batched_number, transformer_options):
            mapping, = transformer_options["context_window_mapping"]
            axis, = mapping.axes
            assert axis.axis == "temporal" and axis.dim == 2 and axis.full_length == 6
            assert mapping.full_shape == tuple(full.shape)
            assert axis.input_frame_roles == (
                (("frame" if retain else "anchor"), "frame", "frame", "frame", "guide")
                if len(axis.indices) == 5 else ("frame", "frame", "frame")
            )
            expected = full.index_select(2, torch.tensor(axis.indices))
            assert len(transformer_options["cond_or_uncond"]) == batched_number
            for chunk in x_noisy.chunk(batched_number):
                torch.testing.assert_close(chunk, expected)
            seen.append(axis.indices)
            return None

    class IdentityModel(LocalModel):
        latent_format = SimpleNamespace(temporal_downscale_ratio=1)

        def resize_cond_for_context_window(self, *args, **kwargs):
            return None

        def apply_model(self, x, timestep, **kwargs):
            return x

    handler = IndexListContextHandler(
        ContextSchedule("reference", lambda *args: [[2, 3, 4], [0, 1, 2]]),
        get_matching_fuse_method("flat"), context_length=3, context_overlap=1,
        dim=2, latent_retain_index_list=retain, causal_window_fix=True,
    )
    keyframes = torch.zeros((1, 3, 1, 2))
    keyframes[0, 0, 0, 0] = 3
    control = Control()
    conds = [[{"uuid": "control", "control": control, "model_conds": {
        "guide_attention_entries": CONDConstant([{"latent_shape": (1, 2, 3), "pre_filter_count": 1}]),
        "keyframe_idxs": CONDRegular(keyframes),
    }}]]
    device = torch.device("cpu")
    model = IdentityModel()
    pool = CountingPool([device])
    options = {"context_handler": handler, "multigpu_thread_pool": pool,
               "multigpu_clones": {device: SimpleNamespace(model=model)},
               "transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])}}
    try:
        actual, = calc_cond_batch(model, conds, full, torch.ones(1), options)
    finally:
        pool.shutdown()
    torch.testing.assert_close(actual, full)
    assert seen == [((0 if retain else 1), 2, 3, 4, 5), (0, 1, 2)]
    assert set(options["transformer_options"]) == {"sample_sigmas"}


@pytest.mark.parametrize("worker", [False, True])
def test_control_regional_chunk_coordinates(worker):
    full = torch.arange(70, dtype=torch.float32).reshape(2, 1, 5, 7)
    expected_areas = {"left": (2, 3, 0, 1), "right": (2, 3, 3, 4), "whole": None}
    calls = []

    class Control:
        def get_instance_for_device(self, device):
            return self

        def prepare_inputs(self, *args):
            return {}

        def get_control(self, x_noisy, timestep, cond, batched_number, transformer_options):
            areas = tuple(None if area is None else tuple(area) for area in transformer_options["cond_areas"])
            assert transformer_options["cond_full_shape"] == (5, 7)
            labels, uuids = transformer_options["cond_or_uncond"], transformer_options["uuids"]
            assert len(areas) == len(labels) == len(uuids) == batched_number
            assert x_noisy.shape[0] // batched_number == 2
            for area, uuid, chunk in zip(areas, uuids, x_noisy.chunk(batched_number)):
                assert area == expected_areas[uuid]
                reference = full if area is None else full[:, :, area[2]:area[2] + area[0], area[3]:area[3] + area[1]]
                torch.testing.assert_close(chunk, reference)
            calls.append(tuple(uuids))
            return None

    class IdentityModel(LocalModel):
        def apply_model(self, x, timestep, **kwargs):
            return x

    control, model = Control(), IdentityModel()
    device = torch.device("cpu")
    pool = CountingPool([device]) if worker else None
    options = {"transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])}}
    if worker:
        options.update(multigpu_clones={device: SimpleNamespace(model=model)}, multigpu_thread_pool=pool)
    try:
        conditions = [[{"uuid": "left", "area": (2, 3, 0, 1), "control": control, "model_conds": {}}],
                      [{"uuid": "right", "area": (9, 8, 3, 4), "control": control, "model_conds": {}}]]
        outputs = calc_cond_batch(model, conditions, full, torch.ones(1), options)
        assert len(calls) == 1 and set(calls[0]) == {"left", "right"}
        for output, uuid in zip(outputs, ("left", "right")):
            h, w, y, x = expected_areas[uuid]
            reference = torch.zeros_like(full)
            reference[:, :, y:y + h, x:x + w] = full[:, :, y:y + h, x:x + w]
            torch.testing.assert_close(output, reference)
        output, = calc_cond_batch(model, [[{"uuid": "whole", "control": control, "model_conds": {}}]],
                                  full, torch.ones(1), options)
        torch.testing.assert_close(output, full)
        assert calls[-1] == ("whole",)
        assert set(options["transformer_options"]) == {"sample_sigmas"}
    finally:
        if pool is not None:
            pool.shutdown()


@pytest.mark.parametrize("missing_link", [False, True])
@pytest.mark.parametrize("spatial", [False, True])
def test_window_worker_requires_complete_device_local_control_chain(missing_link, spatial):
    calls = []

    class Control:
        load_device = torch.device("cpu")
        previous_controlnet = None
        device_instance = None

        def __init__(self):
            self.supports_spatial_context_mapping = True

        def get_instance_for_device(self, device):
            return self.device_instance or self

        def prepare_inputs(self, *args):
            return {}

        def get_control(self, x_noisy, timestep, cond, batched_number, transformer_options):
            if self.previous_controlnet is not None:
                self.previous_controlnet.get_control(x_noisy, timestep, cond, batched_number, transformer_options)
            calls.append(self)
            return None

    class IdentityModel(LocalModel):
        latent_format = SimpleNamespace(temporal_downscale_ratio=1)

        def apply_model(self, x, timestep, **kwargs):
            return x

    handler = IndexListContextHandler(
        ContextSchedule("reference", lambda *args: [[0, 1, 2], [2, 3, 4]]),
        get_matching_fuse_method("flat"), context_length=3, dim=0, causal_window_fix=False,
    )
    if spatial:
        handler = SpatialContextHandler(0, 2, 0, 1)
    device = torch.device("cpu")
    model, head, tail = IdentityModel(), Control(), Control()
    head.previous_controlnet = tail
    tail.load_device = torch.device("meta")  # No device allocation or GPU use.
    if missing_link:
        head.device_instance, tail.device_instance = Control(), Control()
    pool = CountingPool([device])
    options = {"context_handler": handler, "multigpu_thread_pool": pool,
               "multigpu_clones": {device: SimpleNamespace(model=model)},
               "transformer_options": {"sample_sigmas": torch.tensor([1.0, 0.0])}}
    full = torch.arange(30, dtype=torch.float32).reshape(5, 1, 2, 3)
    conditions = [[{"uuid": "chain", "control": head, "model_conds": {}}]]
    try:
        with pytest.raises(ValueError, match="complete device-local control chain"):
            calc_cond_batch(model, conditions, full, torch.ones(1), options)
        assert not calls
        assert head.previous_controlnet is tail and tail.load_device.type == "meta"
        if missing_link:
            head.device_instance.previous_controlnet = tail.device_instance
            expected = [tail.device_instance, head.device_instance] * 2
        else:
            tail.load_device = device
            expected = [tail, head] * 2
        if spatial:
            for unsupported in (head, tail, *expected[:2]):
                unsupported.supports_spatial_context_mapping = False
                with pytest.raises(ValueError, match="spatial adapter on every chain node"):
                    calc_cond_batch(model, conditions, full, torch.ones(1), options)
                assert not calls
                unsupported.supports_spatial_context_mapping = True
        output, = calc_cond_batch(model, conditions, full, torch.ones(1), options)
        torch.testing.assert_close(output, full)
        assert calls == expected
    finally:
        pool.shutdown()


@pytest.mark.parametrize("failure", [None, "evaluate", "later_prepare"])
def test_ordered_jobs_keep_consumed_plan_snapshots_until_round_drain(failure):
    snapshots, drained = [], []

    class Pool:
        devices = (torch.device("cpu", 0), torch.device("cpu", 1))

        def __init__(self):
            self.results = {}

        def submit(self, device, function, *arguments):
            try:
                self.results[device] = (function(*arguments), None)
            except RuntimeError as error:
                self.results[device] = (None, error.with_traceback(None))

        def submit_each(self, calls):
            for device, (function, *arguments) in calls.items():
                self.submit(device, function, *arguments)

        def get_result(self, device):
            assert all(snapshot() is not None for snapshot in snapshots)
            drained.append(device)
            return self.results.pop(device)

    def prepare(device, index):
        if index == 2:
            assert all(snapshot() is None for snapshot in snapshots)
            raise RuntimeError("later preparation failed")
        tensor = torch.empty(1)
        snapshots.append(weakref.ref(tensor))
        plan = {"input": tensor}
        return index, plan, (tensor,)

    def evaluate(device, item):
        index, plan, _ = item
        plan.clear()
        del item, plan, _
        if failure == "evaluate" and index == 0:
            raise RuntimeError("evaluation failed")
        return index * 3

    # The pool drops arguments before collection; the dispatcher owns the snapshot.
    pool = Pool()
    count = 3 if failure == "later_prepare" else 2
    if failure is None:
        assert list(ordered_device_jobs(pool, pool.devices, range(count), evaluate, prepare=prepare)) == [0, 3]
    else:
        with pytest.raises(RuntimeError) as retained:
            list(ordered_device_jobs(pool, pool.devices, range(count), evaluate, prepare=prepare))
        assert retained.value.__traceback__ is not None
    assert drained == list(pool.devices)
    assert all(snapshot() is None for snapshot in snapshots)


def test_ordered_device_jobs_preserves_lazy_payload_order():
    devices = [torch.device("cpu:0"), torch.device("cpu:1")]
    pool = CountingPool(devices)
    second_finished = threading.Event()
    consumed = []

    def jobs():
        for position in (17, 3, 29, 8, 41):
            consumed.append(position)
            yield torch.tensor([float(position)]), position

    def evaluate(device, job):
        tile, position = job
        if position == 17:
            assert second_finished.wait(5)
        elif position == 3:
            second_finished.set()
        return tile.square() + devices.index(device), position

    try:
        with closing(ordered_device_jobs(pool, devices, jobs(), evaluate)) as results:
            assert consumed == []
            tile, position = next(results)
            assert consumed == [17, 3] and position == 17
            assert tile.item() == 289
            remaining = [(value.item(), offset) for value, offset in results]
        assert remaining == [(10, 3), (841, 29), (65, 8), (1681, 41)]
        assert pool.maximum == 2 and pool.pending == 0
    finally:
        pool.shutdown()


@pytest.mark.parametrize("failure", ["close", "worker", "assembly", "source"])
def test_ordered_device_jobs_drains_before_exit_and_reuses_pool(failure):
    devices = [torch.device("cpu:0"), torch.device("cpu:1")]
    held = threading.Event()
    retrieving_held = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    outcomes = []

    class HeldPool(CountingPool):
        def get_result(self, device):
            if device == devices[1]:
                retrieving_held.set()
            return super().get_result(device)

    pool = HeldPool(devices)

    def jobs():
        yield 0
        yield 1
        if failure == "source":
            raise RuntimeError("source failed")
        yield 2

    def evaluate(device, job):
        if job == 1:
            held.set()
            assert release.wait(5)
        if job == 0:
            assert held.wait(5)
            if failure == "worker":
                raise RuntimeError("worker failed")
        return torch.tensor([job * 3]), job

    def consume():
        try:
            with closing(ordered_device_jobs(pool, devices, jobs(), evaluate)) as results:
                next(results)
                if failure == "assembly":
                    raise RuntimeError("assembly failed")
                if failure == "source":
                    list(results)
            outcomes.append("closed")
        except Exception as error:
            outcomes.append(str(error))
        finally:
            finished.set()

    consumer = threading.Thread(target=consume)
    try:
        consumer.start()
        assert retrieving_held.wait(5)
        assert held.is_set() and not finished.is_set()
        release.set()
        consumer.join(5)
        assert finished.is_set()
        assert outcomes == ["closed" if failure == "close" else failure + " failed"]
        assert pool.pending == 0
        with closing(ordered_device_jobs(pool, devices, [7, 11, 13], evaluate)) as results:
            actual = [(tensor.item(), position) for tensor, position in results]
        assert actual == [(21, 7), (33, 11), (39, 13)]
        assert pool.pending == 0 and pool.maximum == 2
    finally:
        release.set()
        consumer.join(5)
        pool.shutdown()


@pytest.mark.parametrize("kind", ["spatial", "temporal_batch", "temporal_video"])
def test_window_workers_never_allocate_from_foreign_noncontiguous_sources(kind):
    # CPU indices stand for two worker owners; all real operations remain on CPU.
    control_view = torch.arange(77.0).reshape(1, 1, 11, 7).transpose(-1, -2) + 100
    full = (control_view - 100 if kind == "spatial" else
            torch.arange(385.0).reshape(5, 1, 11, 7).transpose(-1, -2))
    if kind == "temporal_video":
        full = full.permute(1, 0, 2, 3).unsqueeze(0)
    spatial = full + 10
    assert all(not t.is_contiguous() for t in (full, spatial, control_view))
    sources = {t.untyped_storage().data_ptr() for t in (full, spatial, control_view)}
    allocating = {torch.ops.aten.index.Tensor, torch.ops.aten._to_copy.default,
                  torch.ops.aten.clone.default, torch.ops.aten.cat.default}
    devices = [torch.device("cpu:0"), torch.device("cpu:1")]

    class ForeignSourceGuard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            flat, _ = torch.utils._pytree.tree_flatten((args, kwargs or {}))
            if func in allocating and any(isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() in sources for t in flat):
                raise RuntimeError("worker allocated from another owner's source storage")
            return func(*args, **(kwargs or {}))

    class GuardedPool(CountingPool):
        def _worker_loop(self, device, work_q, result_q):
            if device == devices[1]:
                with ForeignSourceGuard():
                    return super()._worker_loop(device, work_q, result_q)
            return super()._worker_loop(device, work_q, result_q)

    class Model(LocalModel):
        latent_format = SimpleNamespace(temporal_downscale_ratio=1)

        def resize_cond_for_context_window(self, *args, **kwargs):
            return None

        def apply_model(self, x, timestep, c_concat, c_view, transformer_options):
            return x + c_concat + c_view.mean() + transformer_options["control_view"].mean()

    model = Model()
    handler = (SpatialContextHandler(4, 5, 1, 2) if kind == "spatial" else
               IndexListContextHandler(
                   ContextSchedule("reference", lambda *args: [[3, 1, 2], [4, 0, 2], [2, 2, 0]]),
                   get_matching_fuse_method("flat"), context_length=3, context_overlap=1,
                   dim=2 if kind == "temporal_video" else 0, causal_window_fix=False))
    conditions = [[{"uuid": "view", "model_conds": {
        "c_concat": CONDNoiseShape(spatial), "c_view": CONDRegular(control_view),
    }}]]
    pool = GuardedPool(devices)
    options = {"context_handler": handler, "multigpu_thread_pool": pool,
               "multigpu_clones": {device: SimpleNamespace(model=Model()) for device in devices},
               "transformer_options": {"control_view": control_view, "sample_sigmas": torch.tensor([0.5, 0.0])}}
    expected = full + spatial + 2 * control_view.mean()
    original_control = control_view.clone()
    try:
        output, = calc_cond_batch(model, conditions, full, torch.tensor([0.5]), options)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert pool.pending == 0 and pool.maximum == 2
        torch.testing.assert_close(spatial, full + 10, rtol=0, atol=0)
        torch.testing.assert_close(control_view, original_control, rtol=0, atol=0)
    finally:
        pool.shutdown()
