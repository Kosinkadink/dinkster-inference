from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import ops, utils, patcher_extension
from dinkster_inference.controlnet import ControlKeyframe, load_controlnet, load_controlnet_state_dict
from dinkster_inference.controlnet_patches import QwenDiffSynthControl
from dinkster_inference.ldm.qwen_image.diffsynth import QwenImageBlockWiseControlNet
from dinkster_inference.ldm.qwen_image.model import QwenImageTransformer2DModel
from dinkster_inference.conds import CONDCrossAttn
from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.samplers import calc_cond_batch
from dinkster_inference.spatial_windows import SpatialContextHandler, SpatialContextWindow


class ImageVAE:
    def spacial_compression_encode(self):
        return 1

    def encode(self, image):
        return image.mean(dim=-1).unsqueeze(1).unsqueeze(2).repeat(1, 16, 1, 1, 1)


@pytest.mark.parametrize('wrapped', [False, True])
def test_spatial_caller_prepares_qwen_chain_before_worker_forward(models, monkeypatch, wrapped):
    base, patcher = models
    caller = threading.get_ident()
    preparation_threads = []
    wrapper_calls = []
    forward_threads = []
    enforce_caller = False
    failure = None
    preparing_window = None
    upscale = utils.common_upscale

    def resize(*args, **kwargs):
        if enforce_caller:
            assert threading.get_ident() == caller, 'hint resizing ran on window worker'
        return upscale(*args, **kwargs)

    monkeypatch.setattr(utils, 'common_upscale', resize)

    class CallerVAE(ImageVAE):
        def encode(self, image):
            preparation_threads.append(threading.get_ident())
            if enforce_caller:
                assert threading.get_ident() == caller, 'shared VAE ran on window worker'
            if failure == 'vae' and preparing_window[1][0] == 3:
                raise ValueError('shared VAE failed')
            return super().encode(image)

    class SamplingModel:
        current_patcher = SimpleNamespace(
            prepare_state=lambda *a: None, get_free_memory=lambda *a: 10**9,
            apply_hooks=lambda **kw: {},
        )

        def memory_required(self, *a, **kw):
            return 1

        def apply_model(self, x, timestep, c_crossattn, transformer_options, control=None):
            forward_threads.append(threading.get_ident())
            if failure == 'worker':
                raise ValueError('model forward failed')
            return base(x.unsqueeze(2), timestep, c_crossattn,
                        transformer_options=transformer_options, control=control).squeeze(2)

    model = SamplingModel()
    hint = torch.arange(3 * 3 * 4, dtype=torch.float32).reshape(1, 3, 3, 4) / 36
    tail = QwenDiffSynthControl(patcher).set_cond_hint(hint, strength=0.4, vae=CallerVAE())
    head = QwenDiffSynthControl(patcher).set_cond_hint(1 - hint, strength=0.7, vae=CallerVAE())
    head.set_previous_controlnet(tail)
    head.set_effect_mask(torch.linspace(0.1, 1, 35).reshape(1, 1, 5, 7))
    head.pre_run(None, lambda p: 1 - p)
    devices = (torch.device('cpu:0'), torch.device('cpu:1'))
    for device in devices:
        local_tail, local_head = tail.copy(), head.copy()
        local_head.set_previous_controlnet(local_tail)
        tail.multigpu_clones[device] = local_tail
        head.multigpu_clones[device] = local_head
        local_head.multigpu_clones[device] = local_head
        local_tail.multigpu_clones[device] = local_tail
        local_head.pre_run(None, lambda p: 1 - p)
    x = torch.linspace(-0.5, 0.7, 16 * 5 * 7).reshape(1, 16, 5, 7)
    sigma = torch.tensor([0.5])
    context = CONDCrossAttn(torch.linspace(-0.2, 0.5, 24).reshape(1, 3, 8))
    conditions = [[{'uuid': 'whole', 'control': head, 'model_conds': {'c_crossattn': context}}],
                  [{'uuid': 'region', 'control': head, 'area': (3, 4, 1, 2),
                    'model_conds': {'c_crossattn': CONDCrossAttn(-context.cond)}}]]
    expected_regions = {
        ((0, 1, 2), (0, 1, 2, 3)): (2, 2, 1, 2),
        ((0, 1, 2), (3, 4, 5, 6)): (2, 3, 1, 0),
        ((2, 3, 4), (0, 1, 2, 3)): (2, 2, 0, 2),
        ((2, 3, 4), (3, 4, 5, 6)): (2, 3, 0, 0),
    }
    prepare = QwenDiffSynthControl.prepare_inputs

    def prepare_control(control, latent, timestep, conditioning, chunks, transformer_options):
        nonlocal preparing_window
        mapping, = transformer_options['context_window_mapping']
        assert mapping.full_shape == tuple(x.shape)
        h, w = (axis.indices for axis in mapping.axes)
        full_window = x[..., h, :][..., w]
        assert transformer_options['cond_full_shape'] == full_window.shape[2:]
        prompts = []
        for chunk, area, uuid in zip(latent.chunk(chunks), transformer_options['cond_areas'],
                                     transformer_options['uuids']):
            if uuid == 'region':
                assert tuple(area) == expected_regions[(h, w)]
                height, width, y, column = area
                expected = full_window[..., y:y + height, column:column + width]
                prompts.append(-context.cond)
            else:
                assert area is None
                expected = full_window
                prompts.append(context.cond)
            torch.testing.assert_close(chunk, expected, rtol=0, atol=0)
        torch.testing.assert_close(conditioning['c_crossattn'], torch.cat(prompts), rtol=0, atol=0)
        previous = preparing_window
        preparing_window = (h, w)
        try:
            return prepare(control, latent, timestep, conditioning, chunks, transformer_options)
        finally:
            preparing_window = previous

    monkeypatch.setattr(QwenDiffSynthControl, 'prepare_inputs', prepare_control)

    class ShortEdgeHandler(SpatialContextHandler):
        def get_context_windows(self, *args):
            return [*super().get_context_windows(*args), SpatialContextWindow((4,), (6,))]

    handler = ShortEdgeHandler(3, 4, 1, 1)
    options = {'context_handler': handler, 'transformer_options': {}}
    previous_output = 0.0

    def wrapper(executor, model, conds, x, timestep, model_options):
        nonlocal previous_output
        window = model_options['transformer_options']['spatial_context_window']
        wrapper_calls.append((threading.get_ident(), window))
        output = executor(model, conds, x + previous_output, timestep, model_options)
        previous_output = float(output[0].detach().mean()) * 0.1
        return [value + 0.125 for value in output]

    if wrapped:
        patcher_extension.add_wrapper(patcher_extension.WrappersMP.CALC_COND_BATCH, wrapper, options,
                                      is_model_options=True)
    windows = handler.get_context_windows(model, x, options)
    reference = calc_cond_batch(model, conditions, x, sigma, options)
    assert wrapper_calls == ([(caller, window) for window in windows] if wrapped else [])
    wrapper_calls.clear()
    forward_threads.clear()
    preparation_threads.clear()
    previous_output = 0.0
    enforce_caller = True
    pool = MultiGPUThreadPool(devices)
    try:
        worker_options = {**options, 'multigpu_thread_pool': pool,
                          'multigpu_clones': {d: SimpleNamespace(model=model) for d in devices}}
        actual = calc_cond_batch(model, conditions, x, sigma, worker_options)
        if not wrapped:
            for failure, message in (('vae', 'shared VAE failed'), ('worker', 'model forward failed')):
                forward_threads.clear()
                with pytest.raises(ValueError, match=message):
                    calc_cond_batch(model, conditions, x, sigma, worker_options)
                if failure == 'vae':
                    assert forward_threads == []
                failure = None
                retried = calc_cond_batch(model, conditions, x, sigma, worker_options)
                for output, expected in zip(retried, reference):
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        pool.shutdown()
    assert preparation_threads and set(preparation_threads) == {caller}
    assert wrapper_calls == ([(caller, window) for window in windows] if wrapped else [])
    assert forward_threads and all((thread == caller) == wrapped for thread in forward_threads)
    for output, expected in zip(actual, reference):
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert set(options['transformer_options']) == ({'wrappers'} if wrapped else set())


@pytest.fixture
def models(tmp_path):
    generator = torch.Generator().manual_seed(2374)
    base = QwenImageTransformer2DModel(num_layers=2, attention_head_dim=8,
                                     num_attention_heads=1, joint_attention_dim=8,
                                     axes_dims_rope=(2, 2, 4), dtype=torch.float32,
                                     device='cpu', operations=ops.manual_cast)
    control = QwenImageBlockWiseControlNet(additional_in_dim=0, num_layers=2, dim=8,
                                          device='cpu', dtype=torch.float32, operations=ops.manual_cast)
    for model in (base, control):
        for parameter in model.parameters():
            parameter.data.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    path = tmp_path / 'qwen-diffsynth.safetensors'
    save_file(control.state_dict(), path)
    loaded = load_controlnet(str(path))
    assert isinstance(loaded, QwenDiffSynthControl)
    for name, tensor in control.state_dict().items():
        torch.testing.assert_close(loaded.model_patch.model.state_dict()[name], tensor, rtol=0, atol=0)
    return base, loaded.model_patch


def test_disk_loaded_qwen_clone_owns_checkpoint_weights_and_preserves_output(models):
    _, patcher = models
    source = QwenDiffSynthControl(patcher).set_cond_hint(
        torch.linspace(0, 1, 48).reshape(1, 3, 4, 4), strength=0.6, vae=ImageVAE())
    source.set_keyframes([ControlKeyframe(0, 0.5)])
    cloned = source.deepclone_multigpu(torch.device('cpu'), autoregister=True)
    assert cloned.model_patch.model is not patcher.model
    assert cloned.load_device == cloned.model_patch.load_device == torch.device('cpu')
    assert source.get_instance_for_device(torch.device('cpu')) is cloned
    for original, independent in zip(patcher.model.parameters(), cloned.model_patch.model.parameters()):
        assert original.data_ptr() != independent.data_ptr()
        torch.testing.assert_close(original, independent, rtol=0, atol=0)
    outputs = []
    for control in (source, cloned):
        control.pre_run(None, lambda p: 1 - p)
        options = {}
        control.get_control(torch.zeros(1, 16, 1, 4, 4), torch.tensor([0.5]), {}, 1, options)
        outputs.append(options['patches']['double_block'][0]({
            'img': torch.linspace(-0.3, 0.7, 32).reshape(1, 4, 8), 'block_index': 0,
        })['img'])
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    with torch.no_grad():
        next(cloned.model_patch.model.parameters()).add_(1)
    assert not torch.equal(next(patcher.model.parameters()), next(cloned.model_patch.model.parameters()))


def reference_patch(model, hint, strengths):
    # The previous node's block math and timing-free fixed-strength injection.
    encoded = model.process_input_latent_image(ImageVAE().encode(hint.movedim(1, -1)))

    def inject(kwargs):
        image = kwargs['img']
        index = kwargs['block_index']
        image[:, :encoded.shape[1]] += model.control_block(image[:, :encoded.shape[1]], encoded, index) * strengths[index]
        return kwargs

    return inject


@pytest.mark.parametrize('prepared', [False, True])
def test_qwen_fixed_strength_and_stacked_keyframes_match_reference_forward(models, prepared):
    base, patcher = models
    hint = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4) / 47
    x = torch.linspace(-0.3, 0.7, 256).reshape(1, 16, 1, 4, 4)
    context = torch.linspace(-0.4, 0.2, 24).reshape(1, 3, 8)
    control = QwenDiffSynthControl(patcher).set_cond_hint(hint, strength=0.75, vae=ImageVAE())
    control.pre_run(None, lambda p: 1 - p)

    def forward(options, previous=None):
        return base(x, torch.tensor([0.4]), context, transformer_options=options, control=previous)

    options = {}
    if prepared:
        options['control_inputs'] = control.prepare_inputs(x, torch.tensor([0.4]), {}, 1, options)
    previous = control.get_control(x, torch.tensor([0.4]), {}, 1, options)
    actual = forward(options, previous)
    expected = forward({'patches': {'double_block': [reference_patch(patcher.model, hint, (0.75, 0.75))]}})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, forward({}))

    first = control.copy().set_keyframes([ControlKeyframe(0, 0.5), ControlKeyframe(0.5, 0)])
    second_hint = 1 - hint
    second = QwenDiffSynthControl(patcher).set_cond_hint(second_hint, strength=0.5, vae=ImageVAE())
    second.set_keyframes([ControlKeyframe(0, 0.5), ControlKeyframe(0.5, 1, {'input': (2, 0.25)})])
    second.set_previous_controlnet(first)
    second.pre_run(None, lambda p: 1 - p)
    for t, expected_patches in (
        (0.75, [reference_patch(patcher.model, hint, (0.375, 0.375)),
                reference_patch(patcher.model, second_hint, (0.25, 0.25))]),
        (0.5, [reference_patch(patcher.model, second_hint, (1.0, 0.125))]),
        (0.75, [reference_patch(patcher.model, hint, (0.375, 0.375)),
                reference_patch(patcher.model, second_hint, (0.25, 0.25))]),
    ):
        options = {}
        if prepared:
            options['control_inputs'] = second.prepare_inputs(x, torch.tensor([t]), {}, 1, options)
        second.get_control(x, torch.tensor([t]), {}, 1, options)
        torch.testing.assert_close(forward(options), forward({'patches': {'double_block': expected_patches}}), rtol=0, atol=0)
    for effect, patches in ((1., expected_patches), (0., expected_patches[:1])):
        second.set_effect_mask(torch.full((1, 1, 1, 4, 4), effect))
        options = {}
        if prepared:
            options['control_inputs'] = second.prepare_inputs(x, torch.tensor([0.75]), {}, 1, options)
        second.get_control(x, torch.tensor([0.75]), {}, 1, options)
        torch.testing.assert_close(forward(options), forward({'patches': {'double_block': patches}}), rtol=0, atol=0)
    assert second.get_models() == [patcher, patcher]
    torch.testing.assert_close(hint, torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4) / 47)


def test_qwen_branch_evaluations_share_weights_without_sharing_temporary_hints(models):
    base, patcher = models
    source = QwenDiffSynthControl(patcher)
    positive = source.copy().set_cond_hint(torch.ones(1, 3, 4, 4), strength=0.5, vae=ImageVAE())
    negative = source.copy().set_cond_hint(torch.zeros(1, 3, 4, 4), strength=0.25, vae=ImageVAE())
    negative.set_keyframes([ControlKeyframe(0.5, 2)])
    for control in (positive, negative):
        control.pre_run(None, lambda p: 1 - p)
    x = torch.linspace(-0.5, 0.5, 256).reshape(1, 16, 1, 4, 4)
    context = torch.zeros(1, 3, 8)
    barrier = Barrier(2)

    def run(control, label, wait=False):
        options = {'cond_or_uncond': [label]}
        control.get_control(x, torch.tensor([0.25]), {}, 1, options)
        if wait:
            barrier.wait(timeout=10)
        control.cleanup()
        return base(x, torch.tensor([0.25]), context, transformer_options=options)

    solo = [run(positive, 0), run(negative, 1)]
    for control in (positive, negative):
        control.pre_run(None, lambda p: 1 - p)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, control, label, True) for label, control in enumerate((positive, negative))]
        concurrent = [job.result(timeout=30) for job in jobs]
    for actual, expected in zip(concurrent, solo):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(solo[0], solo[1])
    assert patcher.model is positive.model_patch.model is negative.model_patch.model


@pytest.mark.parametrize('pooled', [False, True])
def test_cfg_preparation_and_evaluation_share_original_regional_coordinates(models, monkeypatch, pooled):
    from dinkster_inference import model_management, samplers
    from dinkster_inference.multigpu import MultiGPUThreadPool

    _, patcher = models
    hint = torch.arange(36, dtype=torch.float32).reshape(1, 3, 3, 4) / 35
    mask = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4) / 8
    control = QwenDiffSynthControl(patcher).set_cond_hint(hint, vae=ImageVAE()).set_effect_mask(mask)
    control.pre_run(None, lambda p: 1 - p)
    areas = ((2, 2, 0, 0), (2, 2, 1, 2))
    activations = torch.linspace(-1, 1, 8).reshape(1, 1, 8)

    class Model:
        def __init__(self):
            self.model = self.current_patcher = self

        def prepare_state(self, *arguments):
            pass

        def apply_hooks(self, hooks):
            return {}

        def memory_required(self, input_shape, cond_shapes):
            return 0

        def apply_model(self, x, timestep, transformer_options, **conds):
            assert transformer_options['cond_full_shape'] == (3, 4)
            assert tuple(transformer_options['cond_areas']) == tuple(areas[i] for i in transformer_options['uuids'])
            image = activations.expand(x.shape[0], -1, -1).clone()
            image = transformer_options['patches']['double_block'][0]({'img': image, 'block_index': 0})['img']
            return image.mean(dim=(1, 2)).reshape(-1, 1, 1, 1).expand_as(x)

    model = Model()
    device = torch.device('cpu')
    monkeypatch.setattr(model_management, 'get_free_memory', lambda *a, **k: 1e12)
    pool = MultiGPUThreadPool([device]) if pooled else None
    options = {'multigpu_clones': {device: model}, 'multigpu_thread_pool': pool,
               'transformer_options': {'sample_sigmas': torch.ones(1)}}
    try:
        for order in ((0, 1), (1, 0)):
            conds = [[{'model_conds': {}, 'uuid': i, 'area': areas[i], 'control': control}] for i in order]
            outputs = samplers.calc_cond_batch(model, conds, torch.zeros(1, 16, 3, 4), torch.tensor([0.5]), options)
            # Crop the original source independently, before reference encoding.
            # The two 2x2 mask means are 2.5/8 and 8.5/8, not a resized global mask.
            for output, i in zip(outputs, order):
                y, x = areas[i][2:]
                cropped_hint = hint[..., y:y + 2, x:x + 2]
                strength = (2.5 / 8, 8.5 / 8)[i]
                expected_image = reference_patch(patcher.model, cropped_hint, (strength, strength))(
                    {'img': activations.clone(), 'block_index': 0})['img']
                expected = torch.zeros_like(output)
                expected[..., y:y + 2, x:x + 2] = expected_image.mean()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        if pool is not None:
            pool.shutdown()


def test_qwen_windows_and_equal_sized_regional_crops_keep_global_hint_coordinates(models):
    _, patcher = models
    hint = torch.arange(72, dtype=torch.float32).reshape(2, 3, 3, 4) / 71
    control = QwenDiffSynthControl(patcher).set_cond_hint(hint, vae=ImageVAE())
    control.pre_run(None, lambda p: 1 - p)
    original_patches = {'double_block': []}
    x = torch.zeros(4, 16, 2, 2)
    for case, (mapping, areas, expected_hint) in enumerate((
        (None, ((2, 2, 0, 0), (2, 2, 1, 2)), torch.cat((hint[..., :2, :2], hint[..., 1:, 2:]))),
        (SimpleNamespace(full_shape=(2, 16, 3, 4), axes=(
            SimpleNamespace(axis='height', dim=2, indices=(2, 0)),
            SimpleNamespace(axis='width', dim=3, indices=(3, 1)),
        )), (None, None), hint[..., (2, 0), :][..., (3, 1)].repeat(2, 1, 1, 1)),
        (SimpleNamespace(full_shape=(2, 16, 3, 4), axes=(
            SimpleNamespace(axis='height', dim=2, indices=(2, 2)),
            SimpleNamespace(axis='width', dim=3, indices=(3, 0)),
        )), (None, None), hint[..., (2, 2), :][..., (3, 0)].repeat(2, 1, 1, 1)),
        (None, ((2, 2, 1, 2), (2, 2, 0, 0)), torch.cat((hint[..., 1:, 2:], hint[..., :2, :2]))),
    )):
        options = {'cond_areas': areas, 'cond_full_shape': (3, 4),
                   'cond_or_uncond': [1, 0], 'patches': original_patches}
        if mapping is not None:
            options['context_window_mapping'] = (mapping,)
        options['control_inputs'] = control.prepare_inputs(x, torch.tensor([0.5]), {}, 2, options)
        control.get_control(x, torch.tensor([0.5]), {}, 2, options)
        activations = torch.linspace(-1, 1, 64).reshape(4, 2, 8)
        actual = options['patches']['double_block'][0]({'img': activations.clone(), 'block_index': 0})['img']
        expected = reference_patch(patcher.model, expected_hint, (1, 1))({'img': activations.clone(), 'block_index': 0})['img']
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[:, 1:], activations[:, 1:], rtol=0, atol=0)
        control.set_frame_strengths((0.5, 2)).set_effect_mask(torch.arange(24).reshape(2, 1, 3, 4).float() / 8)
        masked_options = {**options, 'patches': original_patches}
        masked_options['control_inputs'] = control.prepare_inputs(x, torch.tensor([0.5]), {}, 2, masked_options)
        control.get_control(x, torch.tensor([0.5]), {}, 2, masked_options)
        masked = masked_options['patches']['double_block'][0]({'img': activations.clone(), 'block_index': 0})['img']
        # Independent 2x2 patch averages in each original region/window, then
        # original-frame strengths. Equal crop sizes must not reuse coordinates.
        scales = ((0.15625, 3.625, 0.53125, 5.125), (0.375, 4.5, 0.375, 4.5),
                  (0.59375, 5.375, 0.59375, 5.375), (0.53125, 5.125, 0.15625, 3.625))[case]
        scales = torch.tensor(scales).reshape(4, 1, 1)
        expected = reference_patch(patcher.model, expected_hint, (scales, scales))(
            {'img': activations.clone(), 'block_index': 0})['img']
        torch.testing.assert_close(masked, expected, rtol=0, atol=0)
        control.set_frame_strengths(None).set_effect_mask(None)
        assert original_patches == {'double_block': []}
    with pytest.raises(ValueError, match='explicit context_window_mapping'):
        control.get_control(x, torch.tensor([0.5]), {}, 2, {'context_window': object()})
    with pytest.raises(ValueError, match='single-frame'):
        control.get_control(x, torch.tensor([0.5]), {}, 2, {
            'context_window_mapping': (SimpleNamespace(full_shape=(2, 16, 2, 3, 4), axes=()),),
        })
    single = control.copy().set_cond_hint(hint[:1, :, :2, :2], vae=ImageVAE())
    single.pre_run(None, lambda p: 1 - p)
    options = {}
    single.get_control(x, torch.tensor([0.5]), {}, 2, options)
    actual = options['patches']['double_block'][0]({'img': activations.clone(), 'block_index': 0})['img']
    expected = reference_patch(patcher.model, hint[:1, :, :2, :2].repeat(4, 1, 1, 1), (1, 1))(
        {'img': activations.clone(), 'block_index': 0})['img']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('supplied_mask', [False, True])
def test_qwen_checkpoint_source_mask_is_encoded_as_input_channels(supplied_mask):
    model = QwenImageBlockWiseControlNet(additional_in_dim=4, num_layers=1, dim=8,
                                        device='cpu', dtype=torch.float32, operations=ops.manual_cast)
    generator = torch.Generator().manual_seed(2375)
    for parameter in model.parameters():
        parameter.data.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    hint = torch.linspace(0, 1, 48).reshape(1, 3, 4, 4)
    source_mask = torch.tensor([[[0., 1.], [0.25, 0.75]]]) if supplied_mask else None
    control = load_controlnet_state_dict(model.state_dict()).set_source_mask(source_mask)
    control.set_cond_hint(hint, strength=0.6, vae=ImageVAE())
    control.pre_run(None, lambda p: 1 - p)
    options = {}
    options['control_inputs'] = control.prepare_inputs(torch.zeros(1, 16, 1, 4, 4), torch.tensor([0.5]), {}, 1, options)
    control.get_control(torch.zeros(1, 16, 1, 4, 4), torch.tensor([0.5]), {}, 1, options)
    latent = ImageVAE().encode(hint.movedim(1, -1))
    mask = (torch.nn.functional.interpolate(source_mask.unsqueeze(1), size=(4, 4), mode='bilinear', align_corners=False)
            if supplied_mask else torch.ones(1, 1, 4, 4))
    encoded = model.process_input_latent_image(torch.cat((latent, mask.unsqueeze(2)), dim=1))
    image = torch.linspace(-0.5, 0.5, 40).reshape(1, 5, 8)
    expected = image.clone()
    expected[:, :4] += model.control_block(image[:, :4], encoded, 0) * 0.6
    actual = options['patches']['double_block'][0]({'img': image.clone(), 'block_index': 0})['img']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
