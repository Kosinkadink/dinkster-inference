from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.controlnet import ControlBase, ControlKeyframe, ControlNet, StrengthType, T2IAdapter


class ResidualModel(torch.nn.Module):
    dtype = torch.float32
    unshuffle_amount = 1

    def forward(self, hint, **kwargs):
        # An asymmetric CPU convolution makes residual composition observable.
        kernel = hint.new_tensor([[[[2.0, -1.0], [0.0, 3.0]]]])
        residual = torch.nn.functional.conv2d(hint, kernel)
        return {'input': [residual, None], 'middle': [residual + 1],
                'output': [residual, residual]}


def test_multigpu_control_clones_declare_their_destination_and_keep_chain_local():
    from dinkster_inference import model_patcher, sampler_helpers
    from dinkster_inference.window_dispatch import prepare_window_control

    source_device, destination = torch.device('cuda', 0), torch.device('cuda', 1)
    cpu = torch.device('cpu')
    previous = ControlNet(torch.nn.Linear(2, 3), load_device=source_device)
    source = ControlNet(torch.nn.Linear(3, 4), load_device=source_device)
    source.set_previous_controlnet(previous)
    denoiser = model_patcher.ModelPatcher(torch.nn.Linear(1, 1), source_device, cpu)
    replica = model_patcher.ModelPatcher(torch.nn.Linear(1, 1), destination, cpu)
    denoiser.set_additional_models('multigpu', [replica])

    # CUDA names are placement metadata only; cloning never loads the weights.
    assert not torch.cuda.is_initialized()
    sampler_helpers.preprocess_multigpu_conds({'positive': [{'control': source}]}, denoiser, {})
    selected = prepare_window_control(source, destination)
    assert selected is source.get_instance_for_device(destination)
    assert selected.previous_controlnet is previous.get_instance_for_device(destination)
    assert source.previous_controlnet is previous
    for original, cloned in ((source, selected), (previous, selected.previous_controlnet)):
        assert original.load_device == original.control_model_wrapped.load_device == source_device
        assert cloned.load_device == cloned.control_model_wrapped.load_device == destination
        for weight, copied in zip(original.control_model.parameters(), cloned.control_model.parameters()):
            assert weight.device == copied.device == cpu
            assert weight.data_ptr() != copied.data_ptr()
            torch.testing.assert_close(copied, weight, rtol=0, atol=0)

    # A genuinely incomplete destination chain must still fail the guard.
    selected.set_previous_controlnet(previous)
    with pytest.raises(ValueError, match='complete device-local control chain'):
        prepare_window_control(source, destination)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('adapters', [(True, False), (False, True), (True, True)])
def test_t2i_worker_placement_preserves_copies_and_mixed_chains(adapters):
    from dinkster_inference import model_patcher, sampler_helpers
    from dinkster_inference.window_dispatch import prepare_window_control

    source_device, destination = torch.device('cuda', 2), torch.device('cuda', 1)
    cpu = torch.device('cpu')
    controls = [T2IAdapter(ResidualModel(), 1, 1, 'nearest-exact', device=source_device)
                if adapter else ControlNet(torch.nn.Linear(2, 3), load_device=source_device)
                for adapter in adapters]
    source, previous = controls
    source.set_previous_controlnet(previous)
    denoiser = model_patcher.ModelPatcher(torch.nn.Linear(1, 1), source_device, cpu)
    replica = model_patcher.ModelPatcher(torch.nn.Linear(1, 1), destination, cpu)
    denoiser.set_additional_models('multigpu', [replica])

    # CUDA device names exercise nondefault placement without CUDA allocations.
    for control in controls:
        copied = control.copy()
        assert copied.load_device == source_device
        assert prepare_window_control(copied, source_device) is copied
        with pytest.raises(ValueError, match='complete device-local control chain'):
            prepare_window_control(copied, destination)
        if isinstance(copied, T2IAdapter):
            # Admission reads the same placement that ordinary execution uses.
            copied.device = cpu
            assert copied.load_device == cpu
            assert prepare_window_control(copied, cpu) is copied
            copied.set_cond_hint(torch.tensor([[[[1., 3.], [2., 4.]]]]))
            copied.pre_run(None, lambda percent: 1 - percent)
            output = copied.get_control(torch.zeros(1, 1, 2, 2), torch.tensor([0.5]), {}, 1, {})
            assert output['output'][0].device == cpu
            torch.testing.assert_close(output['output'][0], torch.tensor([[[[11.]]]]), rtol=0, atol=0)
            copied.cleanup()

    sampler_helpers.preprocess_multigpu_conds({'positive': [{'control': source}]}, denoiser, {})
    selected = prepare_window_control(source, destination)
    assert selected is source.get_instance_for_device(destination)
    assert selected.previous_controlnet is previous.get_instance_for_device(destination)
    assert source.previous_controlnet is previous
    for original, cloned in zip(controls, (selected, selected.previous_controlnet)):
        assert original.load_device == source_device
        assert cloned.load_device == destination
        if isinstance(cloned, T2IAdapter):
            assert cloned.device == destination
        else:
            assert cloned.control_model_wrapped.load_device == destination

    selected.set_previous_controlnet(previous)
    with pytest.raises(ValueError, match='complete device-local control chain'):
        prepare_window_control(source, destination)
    selected.set_previous_controlnet(previous.get_instance_for_device(destination))
    adapter = selected if adapters[0] else selected.previous_controlnet
    adapter.device = source_device
    with pytest.raises(ValueError, match='complete device-local control chain'):
        prepare_window_control(source, destination)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('temporal_dim', [0, 2])
def test_effects_follow_original_reordered_frames_windows_and_chunk_areas(temporal_dim):
    full = torch.arange(3).reshape(3, 1, 1, 1) * 100 + torch.arange(3).reshape(1, 1, 3, 1) * 10 + torch.arange(4)
    if temporal_dim == 0:
        shape, evaluated = (3, 1, 3, 4), (6, 1, 1, 2)
        mask = full
        areas = ((1, 2, 1, 0), (1, 2, 0, 1))
    else:
        shape, evaluated = (1, 1, 3, 3, 4), (2, 1, 3, 1, 2)
        mask = full[:, 0].unsqueeze(0).unsqueeze(0)
        areas = ((3, 1, 2, 0, 1, 0), (3, 1, 2, 0, 0, 1))
    axis = lambda name, dim, indices: SimpleNamespace(axis=name, dim=dim, indices=indices, input_frame_roles=())
    control = ControlBase().set_frame_strengths((2, 3, 5)).set_effect_mask(mask.float())
    control.set_keyframes([ControlKeyframe(0.5, 0.5)])
    control.strength = 2
    control.pre_run(None, lambda p: 1 - p)
    x = torch.zeros(evaluated)
    for indices in ((2, 0, 2), (0, 1, 0), (2, 0, 2)):
        mapping = SimpleNamespace(full_shape=shape, axes=(
            axis('temporal', temporal_dim, indices), axis('height', len(shape) - 2, (2, 0)),
            axis('width', len(shape) - 1, (3, 1, 0))))
        options = {'context_window_mapping': (mapping,), 'cond_areas': areas}
        # Expected rows use original coordinates, not the local (2,0,2) order.
        if indices == (2, 0, 2):
            expected = (1015, 1005, 6, 2, 1015, 1005, 1105, 1100, 42, 40, 1105, 1100)
        else:
            expected = (6, 2, 309, 303, 6, 2, 42, 40, 363, 360, 42, 40)
        effect = control.control_effect(x, options, 2)
        previous = {'input': [], 'middle': [], 'output': [torch.full(evaluated, 11.)]}
        actual = control.control_merge({'output': [torch.full(evaluated, 2.)]}, previous, None,
                                       torch.tensor([0.5]), effect=effect)
        torch.testing.assert_close(actual['output'][0], 11 + 2 * torch.tensor(expected, dtype=x.dtype).reshape(evaluated), rtol=0, atol=0)
        assert torch.all(previous['output'][0] == 11)
    control.set_frame_strengths(None)
    for value in (0., 1.):
        control.set_effect_mask(torch.full_like(mask, value, dtype=torch.float32))
        effect = control.control_effect(x, options, 2)
        result = control.control_merge({'output': [torch.full(evaluated, 2.)]}, previous, None,
                                       torch.tensor([0.5]), effect=effect)
        torch.testing.assert_close(result['output'][0], torch.full(evaluated, 11 + 2 * value), rtol=0, atol=0)


@pytest.mark.parametrize('prepared', [False, True])
def test_failed_hint_encode_restores_models_and_retry_never_uses_pixels_as_latents(monkeypatch, prepared):
    from dinkster_inference import model_management

    resident = ['denoiser']

    class VAE:
        fail = True

        def spacial_compression_encode(self):
            return 1

        def encode(self, pixels):
            resident[:] = ['vae']
            if self.fail:
                self.fail = False
                raise RuntimeError('hint encode failed')
            return pixels.movedim(-1, 1) * 2

    monkeypatch.setattr(model_management, 'loaded_models', lambda **kwargs: resident.copy())
    monkeypatch.setattr(model_management, 'load_models_gpu', lambda models: resident.__setitem__(slice(None), models))
    control = ControlNet(compression_ratio=1)
    control.control_model = ResidualModel()
    hint = torch.tensor([[[[1., 3.], [2., 4.]]]]).transpose(-1, -2)
    control.set_cond_hint(hint)
    control.vae = VAE()
    control.pre_run(SimpleNamespace(model_sampling=SimpleNamespace(
        timestep=lambda t: t, calculate_input=lambda t, x: x)), lambda p: 1 - p)
    arguments = (torch.zeros_like(hint), torch.tensor([0.5]), {'c_crossattn': torch.zeros(1, 1, 1)}, 1, {})
    with pytest.raises(RuntimeError, match='hint encode failed'):
        (control.prepare_inputs if prepared else control.get_control)(*arguments)
    assert resident == ['denoiser']
    assert control.cond_hint is None
    for _ in range(2):
        if prepared:
            arguments[-1]['control_inputs'] = control.prepare_inputs(*arguments)
        result = control.get_control(*arguments)
        torch.testing.assert_close(result['output'][0], torch.tensor([[[[24.]]]]), rtol=0, atol=0)
    control.cleanup()
    assert control.cond_hint is None


@pytest.mark.parametrize('adapter', [False, True])
def test_prepared_chain_keeps_each_batch_geometry_without_worker_preprocessing(monkeypatch, adapter):
    from threading import get_ident
    from dinkster_inference import utils
    from dinkster_inference.multigpu import MultiGPUThreadPool

    caller = get_ident()
    original_upscale = utils.common_upscale
    original_effect = ControlBase.control_effect
    forwards = []
    encodes = []

    def upscale(*args, **kwargs):
        assert get_ident() == caller
        return original_upscale(*args, **kwargs)

    def effect(*args, **kwargs):
        assert get_ident() == caller
        return original_effect(*args, **kwargs)

    class VAE:
        def spacial_compression_encode(self):
            return 1

        def encode(self, pixels):
            assert get_ident() == caller
            encodes.append(tuple(pixels.shape))
            return pixels.movedim(-1, 1) * 2

    class Model(ResidualModel):
        def forward(self, hint, **kwargs):
            assert get_ident() != caller
            forwards.append(tuple(hint.shape))
            return {'output': [hint * 3 + 1]}

    monkeypatch.setattr(utils, 'common_upscale', upscale)
    monkeypatch.setattr(ControlBase, 'control_effect', effect)
    controls = []
    vae = VAE()
    for strength in (0.25, 2.):
        if adapter:
            control = T2IAdapter(Model(), 1, 1, 'nearest-exact', device=torch.device('cpu'))
        else:
            control = ControlNet(compression_ratio=1)
            control.control_model = Model()
        control.set_cond_hint(torch.tensor([[[[1., 3.], [2., 4.]]]]).transpose(-1, -2), strength=strength)
        if not adapter:
            control.vae = vae
        control.set_effect_mask(torch.full((1, 1, 1, 1), 0.5))
        controls.append(control)
    tail, head = controls
    head.set_previous_controlnet(tail)
    head.pre_run(SimpleNamespace(model_sampling=SimpleNamespace(
        timestep=lambda t: t, calculate_input=lambda t, x: x)), lambda p: 1 - p)
    t, cond = torch.tensor([0.5]), {'c_crossattn': torch.zeros(1, 1, 1)}
    batches = []
    for size in (2, 4):
        x = torch.zeros(1, 1, size, size)
        options = {'control_inputs': head.prepare_inputs(x, t, cond, 1, {})}
        batches.append((x, options))
    pool = MultiGPUThreadPool([torch.device('cpu')])
    try:
        for x, options in batches:
            pool.submit(torch.device('cpu'), head.get_control, x, t, cond, 1, options)
            result, error = pool.get_result(torch.device('cpu'))
            assert error is None
            repeat = x.shape[-1] // 2
            expected_hint = torch.tensor([[[[1., 2.], [3., 4.]]]]).repeat_interleave(repeat, -1).repeat_interleave(repeat, -2)
            expected = (expected_hint * (3 if adapter else 6) + 1) * 1.125
            torch.testing.assert_close(result['output'][0], expected, rtol=0, atol=0)
        # Repeated steps reuse the latest hint and adapter features.
        latest = batches[-1][0]
        options = {'control_inputs': head.prepare_inputs(latest, t, cond, 1, {})}
        count = len(forwards)
        pool.submit(torch.device('cpu'), head.get_control, latest, t, cond, 1, options)
        result, error = pool.get_result(torch.device('cpu'))
        assert error is None
        torch.testing.assert_close(result['output'][0], expected, rtol=0, atol=0)
        assert len(forwards) == count + (0 if adapter else 2)
        assert len(encodes) == (0 if adapter else 4)
        for missing in (tail, head):
            incomplete = dict(options['control_inputs'])
            del incomplete[missing]
            pool.submit(torch.device('cpu'), head.get_control, latest, t, cond, 1, {'control_inputs': incomplete})
            _, error = pool.get_result(torch.device('cpu'))
            assert isinstance(error, KeyError) and error.args == (missing,)
        pool.submit(torch.device('cpu'), head.get_control, latest, t, cond, 1, {'control_inputs': None})
        _, error = pool.get_result(torch.device('cpu'))
        assert isinstance(error, TypeError)
    finally:
        pool.shutdown()
        head.cleanup()
    assert all(control.cond_hint is None for control in controls)
    if adapter:
        assert all(control.control_input is None for control in controls)


@pytest.mark.parametrize('adapter', [False, True])
@pytest.mark.parametrize('prepared', [False, True])
def test_temporal_hints_follow_original_frames_without_shrinking_cache(adapter, prepared):
    from dinkster_inference.window_dispatch import WindowAxisMapping, WindowMapping

    class Model(ResidualModel):
        calls = 0

        def forward(self, hint, **kwargs):
            self.calls += 1
            return super().forward(hint, **kwargs)

    # The asymmetric convolution yields 4 * frame_base + 11 independently
    # of the selection code: 2*(base+1) - (base+3) + 3*(base+4).
    image = torch.tensor([[[[1., 3.], [2., 4.]]]])
    bases = torch.tensor([2., 7., 13., 19., 31.]).reshape(5, 1, 1, 1)
    for singleton in (False, True):
        learned = Model()
        if adapter:
            control = T2IAdapter(learned, 1, 1, 'nearest-exact', device=torch.device('cpu'))
        else:
            control = ControlNet(compression_ratio=1)
            control.control_model = learned
        control.set_cond_hint(image + bases[:1] if singleton else image + bases)
        control.pre_run(SimpleNamespace(model_sampling=SimpleNamespace(
            timestep=lambda t: t, calculate_input=lambda t, x: x)), lambda p: 1 - p)
        t, cond = torch.tensor([0.5]), {'c_crossattn': torch.zeros(1, 1, 1)}
        for indices, expected_rows in (
            ((3, 1, 2), (87., 39., 63.)),
            ((4, 0), (135., 19.)),
            ((3, 1, 2), (87., 39., 63.)),
            ((2, 3, 1), (63., 87., 39.)),
            ((1, 2, 3), (39., 63., 87.)),
        ):
            mapping = WindowMapping((5, 1, 2, 2), (
                WindowAxisMapping('temporal', 0, indices, 5),))
            options = {'context_window_mapping': (mapping,)}
            x = torch.zeros(2 * len(indices), 1, 2, 2)
            if prepared:
                options['control_inputs'] = control.prepare_inputs(x, t, cond, 2, options)
            out = control.get_control(x, t, cond, 2, options)['output'][0]
            expected = (19.,) * len(indices) if singleton else expected_rows
            torch.testing.assert_close(out.expand(x.shape[0], 1, 1, 1),
                                       torch.tensor(expected * 2).reshape(-1, 1, 1, 1), rtol=0, atol=0)
        # Without a window, preserve ordinary prefix/CFG broadcasting, even
        # after a shorter batch and without rebuilding learned adapter features.
        for rows, expected in ((3, (19., 39., 63.)), (2, (19., 39.)), (3, (19., 39., 63.))):
            x = torch.zeros(rows * 2, 1, 2, 2)
            out = control.get_control(x, t, cond, 2, {})['output'][0]
            expected = (19.,) * rows if singleton else expected
            torch.testing.assert_close(out.expand(rows * 2, 1, 1, 1),
                                       torch.tensor(expected * 2).reshape(-1, 1, 1, 1), rtol=0, atol=0)
        if adapter:
            assert learned.calls == 1
        control.cleanup()


@pytest.mark.parametrize('adapter', [False, True])
def test_scheduled_residual_composition_and_lifecycle(adapter):
    hint = torch.tensor([[[[1., 2.], [3., 4.]]], [[[5., 6.], [7., 8.]]]])
    if adapter:
        control = T2IAdapter(ResidualModel(), 1, 1, 'nearest-exact', device=torch.device('cpu'))
    else:
        control = ControlNet(compression_ratio=1)
        control.control_model = ResidualModel()
        control.control_model_wrapped = None
    control.set_cond_hint(hint, strength=2, timestep_percent_range=(0.1, 0.9))
    weights = {'input': [3, 7], 'output': [0.5, 4]}
    control.set_keyframes([
        ControlKeyframe(0.75, strength=0),
        ControlKeyframe(0.25, strength=0.5, weights=weights),
        ControlKeyframe(0.5, strength=1.5),
        ControlKeyframe(0.9, strength=1, inherit_missing=False),
    ])
    weights['output'][0] = 999  # Callers cannot mutate an installed schedule.
    sampling = SimpleNamespace(timestep=lambda t: t * 7 + 3, calculate_input=lambda t, x: x)
    model = SimpleNamespace(model_sampling=sampling)
    control.pre_run(model, lambda percent: 100 * (1 - percent))
    noisy = torch.zeros_like(hint)
    cond = {'c_crossattn': torch.zeros(1, 1, 1)}

    def run(t):
        return control.get_control(noisy, torch.tensor([t]), cond, 1, {})

    # Exact starts, either side, repeated and backwards evaluations.
    for t, strength, weighted in (
        (90., 2., False), (75.01, 2., False), (75., 1., True),
        (50.01, 1., True), (50., 3., True), (25.01, 3., True),
        (25., 0., True), (10., 2., False), (50., 3., True),
        (50., 3., True), (90., 2., False),
    ):
        out = run(t)
        # The two convolution results are 12 and 28, derived by hand.
        residual = torch.tensor([12., 28.]).reshape(2, 1, 1, 1)
        torch.testing.assert_close(out['input'][0], residual * strength * (3 if weighted else 1), rtol=0, atol=0)
        assert out['input'][1] is None
        torch.testing.assert_close(out['middle'][0], (residual + 1) * strength, rtol=0, atol=0)
        torch.testing.assert_close(out['output'][0], residual * strength * (0.5 if weighted else 1), rtol=0, atol=0)
        torch.testing.assert_close(out['output'][1], residual * strength * (4 if weighted else 1), rtol=0, atol=0)
    assert run(90.01) is None
    assert run(9.99) is None

    previous = T2IAdapter(ResidualModel(), 1, 1, 'nearest-exact', device=torch.device('cpu'))
    previous.set_cond_hint(hint, strength=0.25)
    control.set_previous_controlnet(previous)
    control.pre_run(model, lambda percent: 100 * (1 - percent))
    # Zero scheduled strength leaves the previous control unchanged.
    torch.testing.assert_close(run(25.)['output'][0], torch.tensor([3., 7.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    torch.testing.assert_close(run(50.)['output'][0], torch.tensor([21., 49.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    torch.testing.assert_close(run(95.)['middle'][0], torch.tensor([3.25, 7.25]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    for effect, expected in ((0., [3., 7.]), (1., [21., 49.])):
        control.set_effect_mask(torch.full((2, 1, 2, 2), effect))
        torch.testing.assert_close(run(50.)['output'][0], torch.tensor(expected).reshape(2, 1, 1, 1), rtol=0, atol=0)
    control.set_effect_mask(torch.tensor([[[[0., 0.5], [1., 0.5]]]]))
    torch.testing.assert_close(run(50.)['output'][0], torch.tensor([12., 28.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    control.set_effect_mask(torch.ones(2, 1, 2, 2))
    control.set_frame_strengths((2, 3))
    torch.testing.assert_close(run(50.)['output'][0], torch.tensor([39., 133.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    control.set_frame_strengths(None).set_effect_mask(None)

    copied = control.copy()
    with pytest.raises(RuntimeError, match='pre_run'):
        copied.control_merge({'output': [torch.ones(1), torch.ones(1)], 'input': [None, None]}, None, None, torch.tensor([50.]))
    copied.pre_run(model, lambda percent: 200 * (1 - percent))
    copied_output = copied.get_control(noisy, torch.tensor([100.]), cond, 1, {})
    torch.testing.assert_close(copied_output['output'][0], torch.tensor([18., 42.]).reshape(2, 1, 1, 1), rtol=0, atol=0)
    control.cleanup()
    with pytest.raises(RuntimeError, match='pre_run'):
        control.control_merge({}, None, None, torch.tensor([50.]))
    control.pre_run(model, lambda percent: 200 * (1 - percent))
    torch.testing.assert_close(run(100.)['output'][0], torch.tensor([21., 49.]).reshape(2, 1, 1, 1), rtol=0, atol=0)


@pytest.mark.parametrize('strength_type, expected', [
    (StrengthType.CONSTANT, [4., 4.]), (StrengthType.LINEAR_UP, [8., 8.]),
])
def test_unscheduled_shared_residuals_remain_unchanged(strength_type, expected):
    control = ControlBase()
    control.strength = 2
    control.strength_type = strength_type
    shared = torch.tensor([2.])
    out = control.control_merge({'output': [shared, shared]}, None, torch.float64)
    assert [x.item() for x in out['output']] == expected
    assert all(x.dtype == torch.float64 for x in out['output'])
    for effect, expected_value in ((None, 8.), (torch.ones(1, 1, 1, 1), 8.),
                                    (torch.zeros(1, 1, 1, 1), 0.)):
        shared = torch.full((1, 1, 1, 1), 2.)
        result = control.control_merge({'input': [shared], 'output': [shared]}, None, None, effect=effect)
        assert result['input'][0].item() == result['output'][0].item() == expected_value
    control.set_keyframes([ControlKeyframe(0, strength=0.5, weights={'output': (1, 3)})])
    control.pre_run(None, lambda p: 1 - p)
    shared = torch.tensor([2.])
    previous = {'input': [], 'middle': [], 'output': [torch.tensor([7.]), torch.tensor([11.])]}
    out = control.control_merge({'output': [shared, shared]}, previous, torch.float64, torch.tensor([1.]))
    assert [x.item() for x in out['output']] == ([9., 17.] if strength_type == StrengthType.CONSTANT else [11., 17.])
    assert shared.item() == 2
    assert [x.item() for x in previous['output']] == [7., 11.]


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_keyframe_defaults_duplicates_and_invalid_weights(dtype):
    control = ControlBase().set_keyframes([
        ControlKeyframe(0.5, strength=3), ControlKeyframe(0.5, strength=4),
    ])
    control.pre_run(None, lambda p: 10 * (1 - p))
    for t, expected in ((5.1, 2), (5, 8), (0, 8)):
        out = control.control_merge({'middle': [torch.tensor([2.])]}, None, None, torch.tensor([t], dtype=dtype))
        assert out['middle'][0].item() == expected
    control.set_keyframes([ControlKeyframe(0.9, strength=3)])
    control.pre_run(None, lambda p: 100 * (1 - p))
    boundary = torch.tensor([100 * (1 - 0.9)], dtype=dtype)
    before = torch.nextafter(boundary, torch.full_like(boundary, float('inf')))
    after = torch.nextafter(boundary, torch.full_like(boundary, -float('inf')))
    for timestep, expected in ((before, 2), (boundary, 6), (after, 6), (before, 2), (boundary, 6)):
        out = control.control_merge({'middle': [torch.tensor([2.])]}, None, None, timestep)
        assert out['middle'][0].item() == expected
    control.set_keyframes([ControlKeyframe(0, weights={'middle': (1, 2)})])
    control.pre_run(None, lambda p: 1 - p)
    residual = torch.tensor([2.])
    with pytest.raises(ValueError, match='middle require 1 values, got 2'):
        control.control_merge({'middle': [residual]}, None, None, torch.tensor([1.]))
    assert residual.item() == 2
    for kwargs in ({'start_percent': -0.1}, {'start_percent': float('nan')},
                   {'start_percent': 0, 'weights': {'wrong': (1,)}},
                   {'start_percent': 0, 'weights': {'output': (float('inf'),)}}):
        with pytest.raises(ValueError):
            ControlKeyframe(**kwargs)
