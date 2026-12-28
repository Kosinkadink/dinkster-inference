"""Z-Image recurrent controls compose through the ordinary CFG evaluator."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import model_patcher, ops, samplers
from dinkster_inference.conds import CONDRegular
from dinkster_inference.controlnet import ControlKeyframe, load_controlnet, load_controlnet_state_dict
from dinkster_inference.controlnet_patches import ZImageControl
from dinkster_inference.latent_formats import Flux
from dinkster_inference.ldm.lumina.controlnet import ZImage_Control
from dinkster_inference.ldm.lumina.model import NextDiT


class ImageVAE:
    def spacial_compression_encode(self):
        return 1

    def encode(self, image):
        return image.mean(dim=-1).unsqueeze(1).repeat(1, 16, 1, 1)


@pytest.fixture(params=[(False, False), (True, False), (True, True)])
def models(request):
    settings = dict(dim=256, n_heads=32, n_kv_heads=32, multiple_of=8,
                    ffn_dim_multiplier=1, device='cpu', dtype=torch.float32,
                    operations=ops.manual_cast)
    base = NextDiT(in_channels=16, n_layers=2, n_refiner_layers=2,
                   cap_feat_dim=256, axes_dims=(2, 2, 4), axes_lens=(1, 8, 8),
                   z_image_modulation=True, **settings)
    control = ZImage_Control(n_control_layers=3, additional_in_dim=17,
                            refiner_control=request.param[0], broken=request.param[1], **settings)
    generator = torch.Generator().manual_seed(2376)
    for module in (base, control):
        for parameter in module.parameters():
            parameter.data.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
    patcher = model_patcher.CoreModelPatcher(control, load_device=torch.device('cpu'),
                                            offload_device=torch.device('cpu'))
    return base, patcher


@torch.inference_mode()
def test_zimage_disk_loaded_clone_preserves_sources_and_repeated_output(models, tmp_path):
    base, patcher = models
    path = tmp_path / 'zimage-control.safetensors'
    save_file(patcher.model.state_dict(), path)
    source = load_controlnet(str(path), model_options={'dtype': torch.float32, 'custom_operations': ops.manual_cast})
    image = torch.linspace(0, 1, 48).reshape(1, 3, 4, 4)
    inpaint, mask = 1 - image, torch.linspace(0, 1, 16).reshape(1, 4, 4)
    original_sources = tuple(value.clone() for value in (image, inpaint, mask))
    source.set_inpaint_image(inpaint).set_source_mask(mask).set_cond_hint(image, strength=0.6, vae=ImageVAE())
    source.set_keyframes([ControlKeyframe(0.5, 0)])
    tail = source.copy()
    source.set_previous_controlnet(tail)
    cloned = source.deepclone_multigpu(torch.device('cpu:1'), autoregister=True)
    assert source.previous_controlnet is tail and tail.previous_controlnet is None
    # Chain construction belongs to the caller, not device selection or cloning.
    assert cloned.previous_controlnet is None
    assert source.get_instance_for_device(torch.device('cpu:1')) is cloned
    assert cloned.load_device == cloned.model_patch.load_device == torch.device('cpu:1')
    assert cloned.inpaint_image is inpaint and cloned.source_mask is mask
    assert cloned.cond_hint_original is source.cond_hint_original
    for original, independent in zip(source.model_patch.model.parameters(), cloned.model_patch.model.parameters()):
        assert original.data_ptr() != independent.data_ptr()
        torch.testing.assert_close(original, independent, rtol=0, atol=0)
    assert getattr(cloned, 'supports_spatial_context_mapping', False) is False
    # Compare identical caller-wired chains, retaining the original source links.
    cloned.set_previous_controlnet(tail)
    for control in (source, cloned):
        control.pre_run(None, lambda percent: 1 - percent)
    x = torch.linspace(-1, 1, 256).reshape(1, 16, 4, 4)
    context = torch.linspace(-0.3, 0.6, 768).reshape(1, 3, 256)
    repeated = []
    for timestep in (0.51, 0.5, 0.51):
        outputs = []
        for control in (source, cloned):
            options = {}
            control.get_control(x, torch.tensor([timestep]), {}, 1, options)
            outputs.append(base(x, torch.tensor([timestep]), context, num_tokens=3, transformer_options=options))
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
        baseline = base(x, torch.tensor([timestep]), context, num_tokens=3, transformer_options={})
        if timestep == 0.5:
            torch.testing.assert_close(outputs[0], baseline, rtol=0, atol=0)
        else:
            assert not torch.equal(outputs[0], baseline)
            repeated.append(outputs[0])
    torch.testing.assert_close(*repeated, rtol=0, atol=0)
    assert source.previous_controlnet is tail and tail.previous_controlnet is None
    for actual, original in zip((source.cond_hint_original, source.inpaint_image, source.source_mask), original_sources):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    tail_options = {}
    tail.get_control(x, torch.tensor([0.51]), {}, 1, tail_options)
    tail_output = base(x, torch.tensor([0.51]), context, num_tokens=3, transformer_options=tail_options)
    for effect, expected in ((1., repeated[0]), (0., tail_output)):
        cloned.set_effect_mask(torch.full((1, 1, 4, 4), effect))
        options = {}
        cloned.get_control(x, torch.tensor([0.51]), {}, 1, options)
        actual = base(x, torch.tensor([0.51]), context, num_tokens=3, transformer_options=options)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match='context-window'):
        cloned.get_control(x, torch.tensor([0.51]), {}, 1, {'context_window_mapping': ()})


@pytest.mark.parametrize('count,inpaint,broken', [(6, False, False), (3, True, False), (15, True, True)])
def test_zimage_split_checkpoint_and_source_capabilities(count, inpaint, broken):
    model = ZImage_Control(dim=256, n_heads=32, n_kv_heads=32, multiple_of=8,
                           ffn_dim_multiplier=1, n_control_layers=count,
                           additional_in_dim=17 if inpaint else 0, refiner_control=inpaint,
                           device='cpu',
                           dtype=torch.float32, operations=ops.manual_cast)
    generator = torch.Generator().manual_seed(2377)
    state_dict = {}
    for name, value in model.state_dict().items():
        value.copy_(torch.randn(value.shape, generator=generator) * 0.1)
        if broken and name == 'control_noise_refiner.0.after_proj.weight':
            value.zero_()
        if name.endswith('.attention.qkv.weight'):
            for kind, chunk in zip(('q', 'k', 'v'), value.chunk(3)):
                state_dict[name.replace('qkv', f'to_{kind}')] = chunk
        else:
            name = name.replace('.q_norm.', '.norm_q.').replace('.k_norm.', '.norm_k.')
            name = name.replace('.attention.out.', '.attention.to_out.0.')
            state_dict[name] = value
    control = load_controlnet_state_dict(state_dict)
    assert control.model_patch.model.refiner_control == inpaint
    assert control.model_patch.model.broken == broken
    for name, value in model.state_dict().items():
        torch.testing.assert_close(control.model_patch.model.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match='VAE'):
        control.set_cond_hint(torch.zeros(1, 3, 4, 4))
    with pytest.raises(ValueError, match='guide image'):
        control.set_cond_hint(None, vae=ImageVAE())
    if inpaint:
        control.set_inpaint_image(torch.zeros(1, 3, 4, 4)).set_source_mask(torch.zeros(1, 4, 4))
        control.set_cond_hint(None, vae=ImageVAE())
    else:
        with pytest.raises(ValueError, match='inpaint images'):
            control.set_inpaint_image(torch.zeros(1, 3, 4, 4))
        with pytest.raises(ValueError, match='source masks'):
            control.set_source_mask(torch.zeros(1, 4, 4))
    control.set_cond_hint(torch.zeros(1, 3, 4, 4), vae=ImageVAE())


@torch.inference_mode()
@pytest.mark.parametrize('prepared', [False, True])
def test_zimage_fixed_and_scheduled_recurrence_matches_direct_block_math(models, prepared):
    base, patcher = models
    image = torch.linspace(0, 1, 48).reshape(1, 3, 4, 4)
    inpaint = 1 - image
    mask = torch.tensor([[[0., 1., 0., 1.]]]).expand(1, 4, 4)
    control = ZImageControl(patcher, inpaint, mask).set_cond_hint(image, strength=0.6, vae=ImageVAE())
    control.set_keyframes([ControlKeyframe(0.5, 0.25, {'input': (2., 0.5, 1.5)})])
    control.pre_run(None, lambda percent: 1 - percent)
    latent = Flux().process_in(ImageVAE().encode(image.movedim(1, -1)))
    masked = (inpaint.movedim(1, -1) - 0.5) * (1 - mask).unsqueeze(-1) + 0.5
    inpaint_latent = Flux().process_in(ImageVAE().encode(masked))
    encoded = torch.cat((latent, (1 - mask).unsqueeze(1), inpaint_latent), dim=1)
    activations = torch.linspace(-0.5, 0.7, 1280).reshape(1, 5, 256)
    pe = base.rope_embedder(torch.zeros(1, 5, 3)).movedim(1, 2)
    vec = torch.linspace(-0.2, 0.8, 256).unsqueeze(0)
    text = torch.ones(1, 2, 256)
    for timestep, scale, weights in ((0.51, 0.6, (1, 1, 1)), (0.5, 0.15, (2, 0.5, 1.5))):
        options = {}
        if prepared:
            options['control_inputs'] = control.prepare_inputs(torch.zeros(1, 16, 4, 4), torch.tensor([timestep]), {}, 1, options)
        control.get_control(torch.zeros(1, 16, 4, 4), torch.tensor([timestep]), {}, 1, options)
        callback = options['patches']['double_block'][0]
        # Reusing this evaluation for a second forward must restart recurrence.
        for _ in range(2):
            hidden = patcher.model(text, encoded, pe, vec)
            for block in range(2):
                residual, hidden = patcher.model.forward_noise_refiner_block(
                    block, hidden, activations[:, :4], None, pe, vec)
                actual = options['patches']['noise_refiner'][0](dict(
                    img=activations.clone(), img_input=activations, txt=text, pe=pe,
                    vec=vec, block_index=block, block_type='noise_refiner'))['img']
                expected = activations.clone()
                if residual is not None:
                    expected[:, :4] += residual * scale
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for index in range(3):
                residual, hidden = patcher.model.forward_control_block(
                    index, hidden, activations[:, :4], None, pe, vec)
                actual = callback(dict(img=activations.clone(), img_input=activations,
                                       txt=text, pe=pe, vec=vec, block_index=index * 10))['img']
                expected = activations.clone()
                expected[:, :4] += residual * (scale * weights[index])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                unchanged = callback(dict(img=activations.clone(), img_input=activations,
                                          txt=text, pe=pe, vec=vec, block_index=index * 10 + 1))['img']
                torch.testing.assert_close(unchanged, activations, rtol=0, atol=0)


@torch.inference_mode()
def test_zimage_shared_cfg_evaluation_does_not_leak_control_callbacks_or_state(models):
    base, patcher = models
    source = ZImageControl(patcher)
    controls = [source.copy().set_cond_hint(torch.full((1, 3, 4, 4), value),
                                           strength=0.8, vae=ImageVAE()) for value in (0.2, 0.9)]
    for control in controls:
        control.pre_run(None, lambda percent: 1 - percent)
    context = torch.linspace(-0.3, 0.6, 768).reshape(1, 3, 256).repeat(2, 1, 1)
    x = torch.linspace(-1, 1, 288).reshape(2, 16, 3, 3)
    timestep = torch.full((2,), 0.5)
    current_patcher = model_patcher.CoreModelPatcher(base, load_device=torch.device('cpu'),
                                                   offload_device=torch.device('cpu'))
    model = SimpleNamespace(current_patcher=current_patcher,
                            memory_required=lambda *a, **kw: 0,
                            apply_model=lambda x, t, c_crossattn, transformer_options, **kw:
                            base(x, t, c_crossattn, num_tokens=3, transformer_options=transformer_options))

    def conditioning(control, label):
        return [{'model_conds': {'c_crossattn': CONDRegular(context)}, 'uuid': label, 'control': control}]

    shared_options = {'transformer_options': {'patches': {'double_block': []}}}
    expected = []
    for control, chunks in zip(controls, (2, 1)):
        options = {}
        batch = x.repeat(chunks, 1, 1, 1)
        control.get_control(batch, timestep.repeat(chunks), {}, chunks, options)
        expected.append(base(batch, timestep.repeat(chunks), context.repeat(chunks, 1, 1),
                             num_tokens=3, transformer_options=options).chunk(chunks)[0])
    assert not torch.equal(*expected)
    for _ in range(2):
        actual = samplers.calc_cond_batch(model, [conditioning(c, str(i)) for i, c in enumerate([*controls, controls[0]])],
                                         x, timestep, shared_options)
        for got, want in zip(actual, [*expected, expected[0]]):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        for control in controls:
            control.cleanup()
            control.pre_run(None, lambda percent: 1 - percent)
    baseline = base(x, timestep, context, num_tokens=3, transformer_options={})
    actual = samplers.calc_cond_batch(model, [conditioning(None, 'plain')], x, timestep, shared_options)
    torch.testing.assert_close(actual[0], baseline, rtol=0, atol=0)
    assert shared_options == {'transformer_options': {'patches': {'double_block': []}}}


@torch.inference_mode()
def test_zimage_inpaint_only_and_unsupported_layouts(models):
    _, patcher = models
    control = ZImageControl(patcher, torch.zeros(1, 3, 4, 4)).set_cond_hint(None, vae=ImageVAE())
    control.pre_run(None, lambda percent: 1 - percent)
    options = {}
    control.get_control(torch.zeros(1, 16, 4, 4), torch.tensor([0.5]), {}, 1, options)
    assert 'double_block' in options['patches']
    for options, match in (({'context_window_mapping': ()}, 'context-window'),
                           ({'cond_areas': ((2, 2, 1, 1),)}, 'regional')):
        with pytest.raises(ValueError, match=match):
            control.get_control(torch.zeros(1, 16, 4, 4), torch.tensor([0.5]), {}, 1, options)
