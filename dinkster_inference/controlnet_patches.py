"""Conditioning-chain controls whose residuals depend on current block activations."""

from abc import ABC, abstractmethod

import torch

from dinkster_inference import model_management, model_patcher, ops, storage, utils
from dinkster_inference.controlnet import ControlBase, StrengthType, broadcast_image_to
from dinkster_inference.ldm.qwen_image.diffsynth import QwenImageBlockWiseControlNet
from dinkster_inference.ldm.lumina.controlnet import ZImage_Control
from dinkster_inference.ldm.common_dit import pad_to_patch_size
from dinkster_inference.latent_formats import Flux


def convert_zimage_control(state_dict):
    """Convert the distributed split-attention layout without changing native keys."""
    replacements = {
        '.attention.to_out.0.bias': '.attention.out.bias',
        '.attention.norm_k.weight': '.attention.k_norm.weight',
        '.attention.norm_q.weight': '.attention.q_norm.weight',
        '.attention.to_out.0.weight': '.attention.out.weight',
    }
    converted = {}
    for key, value in state_dict.items():
        if key.endswith(('.attention.to_k.weight', '.attention.to_v.weight')):
            continue
        if key.endswith('.attention.to_q.weight'):
            prefix = key.removesuffix('to_q.weight')
            try:
                value = torch.cat((value, state_dict[prefix + 'to_k.weight'], state_dict[prefix + 'to_v.weight']), dim=0)
            except KeyError as error:
                raise ValueError('Z-Image control checkpoint has incomplete split attention weights') from error
            key = prefix + 'qkv.weight'
        for source, target in replacements.items():
            key = key.replace(source, target)
        converted[key] = value
    return converted


def load_zimage_control(state_dict, model_options, disable_dynamic=False):
    state_dict = convert_zimage_control(state_dict)
    required = ('control_all_x_embedder.2-1.weight', 'control_layers.0.attention.q_norm.weight',
                'control_layers.0.feed_forward.w1.weight')
    if any(key not in state_dict for key in required):
        raise ValueError('Z-Image control checkpoint is missing its input projection or first control block')
    count = 0
    while f'control_layers.{count}.adaLN_modulation.0.weight' in state_dict:
        count += 1
    if count not in (3, 6, 15):
        raise ValueError('Z-Image control checkpoints require 3, 6 or 15 control blocks')
    projection = state_dict[required[0]]
    if projection.ndim != 2:
        raise ValueError('Z-Image control input projection must be a matrix')
    dim = projection.shape[0]
    additional = projection.shape[1] // 4 - 16
    if projection.shape[1] % 4 or additional not in (0, 17):
        raise ValueError('Z-Image control checkpoints require 16 guide channels or 33 inpaint channels')
    head_dim = state_dict[required[1]].shape[0]
    hidden = state_dict[required[2]].shape[0]
    if head_dim == 0 or dim % head_dim:
        raise ValueError('Z-Image control attention heads must divide the model width')
    refiner = 'control_noise_refiner.0.after_proj.weight' in state_dict
    ref_weight = state_dict.get('control_noise_refiner.0.after_proj.weight')
    broken = count == 15 and ref_weight is not None and torch.count_nonzero(ref_weight).item() == 0
    offload = model_management.unet_offload_device()
    model = ZImage_Control(dim=dim, n_heads=dim // head_dim, n_kv_heads=dim // head_dim,
                           multiple_of=hidden, ffn_dim_multiplier=hidden / dim,
                           n_control_layers=count, additional_in_dim=additional,
                           refiner_control=refiner, broken=broken, device=offload,
                           dtype=model_options.get('dtype', utils.weight_dtype(state_dict)),
                           operations=model_options.get('custom_operations', ops.manual_cast))
    patcher_class = model_patcher.ModelPatcher if disable_dynamic else model_patcher.CoreModelPatcher
    patcher = patcher_class(model, load_device=model_management.get_torch_device(),
                            offload_device=offload, fast_disk=storage.state_dict_fast_disk(state_dict))
    model.load_state_dict(state_dict, assign=patcher.is_dynamic())
    return ZImageControl(patcher)


def load_control_patcher(ckpt_path, model_options, loader, disable_dynamic=False):
    """Reload checkpoint weights for the core patcher's independent-device clone."""
    return loader(
        utils.load_torch_file(ckpt_path, safe_load=True), model_options,
        disable_dynamic=disable_dynamic,
    ).model_patch


def load_qwen_diffsynth_control(state_dict, model_options, disable_dynamic=False):
    """Load a blockwise checkpoint through the ordinary ControlNet loader."""
    required = ('img_in.weight', 'controlnet_blocks.0.y_rms.weight')
    if any(key not in state_dict for key in required):
        raise ValueError("Qwen DiffSynth checkpoint is missing its input projection or first control block")
    count = 0
    while f'controlnet_blocks.{count}.y_rms.weight' in state_dict:
        count += 1
    additional = state_dict['img_in.weight'].shape[1] - 64
    if additional < 0 or additional % 4:
        raise ValueError("Qwen DiffSynth input projection requires 64 latent features and whole mask channels")
    dtype = model_options.get('dtype', utils.weight_dtype(state_dict))
    offload = model_management.unet_offload_device()
    model = QwenImageBlockWiseControlNet(
        additional_in_dim=additional, num_layers=count,
        dim=state_dict['img_in.weight'].shape[0], device=offload, dtype=dtype,
        operations=model_options.get('custom_operations', ops.manual_cast),
    )
    patcher_class = model_patcher.ModelPatcher if disable_dynamic else model_patcher.CoreModelPatcher
    patcher = patcher_class(
        model, load_device=model_management.get_torch_device(), offload_device=offload,
        fast_disk=storage.state_dict_fast_disk(state_dict),
    )
    model.load_state_dict(state_dict, assign=patcher.is_dynamic())
    return QwenDiffSynthControl(patcher)


class ModelPatchControl(ControlBase, ABC):
    """Clone a block-control patcher while retaining its adapter's source settings."""

    model_patch: model_patcher.ModelPatcher
    load_device: torch.device

    @abstractmethod
    def copy(self) -> 'ModelPatchControl':
        raise NotImplementedError

    def deepclone_multigpu(self, load_device, autoregister=False):
        copied = self.copy()
        copied.model_patch = self.model_patch.deepclone_multigpu(new_load_device=load_device)
        copied.load_device = copied.model_patch.load_device
        if autoregister:
            self.multigpu_clones[load_device] = copied
        return copied

    def get_models(self):
        return super().get_models() + [self.model_patch]

    def control_token_effect(self, x, transformer_options, batched_number):
        effect = self.control_effect(x, transformer_options, batched_number)
        if effect is None:
            return None
        if effect.ndim == 5:
            if effect.shape[2] != 1:
                raise ValueError('Image block controls require single-frame effect masks')
            effect = effect.squeeze(2)
        effect = torch.nn.functional.avg_pool2d(pad_to_patch_size(effect), 2)
        return effect.flatten(2).transpose(1, 2)


class QwenDiffSynthControl(ModelPatchControl):
    """Share control timing and chaining without installing patches on a model.

    Encoded hints and callbacks belong only to one get_control evaluation. The
    source mask supplies checkpoint input channels; it is not an effect mask.
    """
    def __init__(self, model_patch, source_mask=None):
        super().__init__()
        if not isinstance(model_patch.model, QwenImageBlockWiseControlNet):
            raise ValueError("Qwen DiffSynth control requires a Qwen blockwise control checkpoint")
        self.model_patch = model_patch
        self.load_device = model_patch.load_device
        self.source_mask = source_mask
        self.supports_spatial_context_mapping = True

    def set_source_mask(self, source_mask):
        self.source_mask = source_mask
        return self

    def set_cond_hint(self, cond_hint, strength=1.0, timestep_percent_range=(0.0, 1.0), vae=None, extra_concat=[]):
        if vae is None:
            raise ValueError("Qwen DiffSynth control requires a VAE")
        super().set_cond_hint(cond_hint, strength, timestep_percent_range, vae, extra_concat)
        self.vae = vae
        return self

    def copy(self):
        copied = QwenDiffSynthControl(self.model_patch, self.source_mask)
        self.copy_to(copied)
        return copied

    def _prepare_inputs(self, x_noisy, t, cond, batched_number, transformer_options):
        scheduled_strength, weights = self.control_keyframe_values(t)
        model = self.model_patch.model
        count = len(model.controlnet_blocks)
        for key, values in weights.items():
            expected = count if key == 'input' else 0
            if len(values) != expected:
                raise ValueError(f"Qwen DiffSynth {key} weights require {expected} values, got {len(values)}")
        strengths = tuple((self.strength ** (count - i) if self.strength_type == StrengthType.LINEAR_UP else self.strength)
                          * scheduled_strength * (weights['input'][i] if 'input' in weights else 1.0) for i in range(count))
        if not any(strengths):
            return None
        if self.vae is None or self.cond_hint_original is None:
            raise ValueError("Qwen DiffSynth control requires an image hint and VAE")
        if batched_number < 1 or x_noisy.shape[0] % batched_number:
            raise ValueError("Control batch must contain equal conditioning chunks")
        if x_noisy.ndim not in (4, 5) or (x_noisy.ndim == 5 and x_noisy.shape[2] != 1):
            raise ValueError("Qwen DiffSynth control supports single-frame image latents")

        mappings = transformer_options.get('context_window_mapping', ())
        if len(mappings) > 1:
            raise ValueError("Qwen DiffSynth control does not support packed multimodal windows")
        mapping = mappings[0] if mappings else None
        if mapping is None and any(key in transformer_options for key in ('context_window', 'spatial_context_window')):
            raise ValueError("Qwen DiffSynth windows require explicit context_window_mapping")
        full_shape = mapping.full_shape if mapping is not None else (
            *x_noisy.shape[:2], *transformer_options.get('cond_full_shape', x_noisy.shape[2:]))
        if len(full_shape) == 5 and full_shape[2] != 1:
            raise ValueError("Qwen DiffSynth control supports single-frame image latents")
        compression = self.vae.spacial_compression_encode()
        hint = self.cond_hint_original
        if hint.shape[-2:] != (full_shape[-2] * compression, full_shape[-1] * compression):
            hint = utils.common_upscale(hint, full_shape[-1] * compression, full_shape[-2] * compression, 'area', 'center')
        loaded = model_management.loaded_models(only_currently_used=True)
        try:
            latent = self.vae.encode(hint.movedim(1, -1))
        finally:
            model_management.load_models_gpu(loaded)
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)
        if latent.ndim != 5 or latent.shape[2] != 1:
            raise ValueError("Qwen DiffSynth VAE must produce single-frame image latents")
        if model.additional_in_dim > 0:
            channels = model.additional_in_dim // 4
            mask = latent.new_ones((latent.shape[0], channels, 1, *latent.shape[-2:]))
            if self.source_mask is not None:
                source = self.source_mask.to(device=latent.device, dtype=latent.dtype)
                source = source.reshape(source.shape[0], -1, *source.shape[-2:]).mean(dim=1, keepdim=True)
                mask = utils.common_upscale(source, latent.shape[-1], latent.shape[-2], 'bilinear', 'none')
                mask = broadcast_image_to(mask, latent.shape[0], 1).unsqueeze(2).expand(-1, channels, -1, -1, -1)
            latent = torch.cat((latent, mask), dim=1)
        if mapping is not None:
            for axis in mapping.axes:
                if axis.axis == 'temporal':
                    if 'guide' in axis.input_frame_roles:
                        raise ValueError("Qwen DiffSynth does not treat guide suffixes as image frames")
                    if axis.dim == 0:
                        latent = broadcast_image_to(latent, mapping.full_shape[0], 1)
                        latent = latent.index_select(0, torch.tensor(axis.indices, device=latent.device))
                    elif tuple(axis.indices) != (0,):
                        raise ValueError("Qwen DiffSynth supports only single-frame temporal windows")
                elif axis.axis in ('height', 'width'):
                    dim = -2 if axis.axis == 'height' else -1
                    latent = latent.index_select(dim, torch.tensor(axis.indices, device=latent.device))
                else:
                    raise ValueError(f"Unsupported Qwen DiffSynth window axis: {axis.axis}")
        rows = x_noisy.shape[0] // batched_number
        latent = utils.repeat_to_batch_size(latent, rows)
        areas = transformer_options.get('cond_areas', (None,) * batched_number)
        if len(areas) != batched_number:
            raise ValueError("cond_areas must match conditioning chunk order")
        chunks = []
        for area in areas:
            chunk = latent
            if area is not None:
                dims = len(area) // 2
                sizes, offsets = area[:dims], area[dims:]
                if dims not in (2, 3) or (dims == 3 and (sizes[0] != 1 or offsets[0] != 0)):
                    raise ValueError("Qwen DiffSynth regional area must describe image spatial axes")
                chunk = chunk[..., offsets[-2]:offsets[-2] + sizes[-2], offsets[-1]:offsets[-1] + sizes[-1]]
            if chunk.shape[-2:] != x_noisy.shape[-2:]:
                raise ValueError("Qwen DiffSynth hint geometry requires matching window and regional metadata")
            chunks.append(chunk)
        return {'hint': torch.cat(chunks).to(device=x_noisy.device), 'strengths': strengths,
                'effect': self.control_token_effect(x_noisy, transformer_options, batched_number)}

    def get_control(self, x_noisy, t, cond, batched_number, transformer_options):
        previous = None
        if self.previous_controlnet is not None:
            previous = self.previous_controlnet.get_control(x_noisy, t, cond, batched_number, transformer_options)
        if not self.control_is_active(t):
            return previous
        inputs = (transformer_options['control_inputs'][self] if 'control_inputs' in transformer_options
                  else self._prepare_inputs(x_noisy, t, cond, batched_number, transformer_options))
        if inputs is None:
            return previous
        model = self.model_patch.model
        count = len(model.controlnet_blocks)
        strengths, effect = inputs['strengths'], inputs['effect']
        # The projection is learned and belongs to the destination worker.
        # Its normalization writes in place, so preserve the prepared source.
        encoded = model.process_input_latent_image(inputs['hint'].clone())

        def inject(kwargs):
            index = kwargs['block_index']
            if index >= count or strengths[index] == 0:
                return kwargs
            image = kwargs['img']
            hint = encoded.to(dtype=image.dtype)
            tokens = hint.shape[1]
            residual = model.control_block(image[:, :tokens], hint, index)
            if effect is not None:
                residual = residual * effect.to(dtype=residual.dtype)
            kwargs['img'] = torch.cat((image[:, :tokens] + residual * strengths[index], image[:, tokens:]), dim=1)
            return kwargs

        patches = dict(transformer_options.get('patches', {}))
        patches['double_block'] = [*patches.get('double_block', ()), inject]
        transformer_options['patches'] = patches
        return previous


class ZImageControl(ModelPatchControl):
    """Z-Image's recurrent block control with evaluation-local encoded inputs.

    The source mask follows the existing Fun node: white pixels are removed
    from the inpaint image, and the checkpoint receives the inverted mask.
    It is not a mask on the injected residual.
    """
    def __init__(self, model_patch, inpaint_image=None, source_mask=None):
        super().__init__()
        if not isinstance(model_patch.model, ZImage_Control):
            raise ValueError("Z-Image control requires a Z-Image control checkpoint")
        self.model_patch = model_patch
        self.load_device = model_patch.load_device
        self.set_inpaint_image(inpaint_image)
        self.set_source_mask(source_mask)

    def set_source_mask(self, source_mask):
        if source_mask is not None and self.model_patch.model.additional_in_dim == 0:
            raise ValueError('This Z-Image checkpoint does not accept source masks')
        self.source_mask = source_mask
        return self

    def set_inpaint_image(self, inpaint_image):
        if inpaint_image is not None and self.model_patch.model.additional_in_dim == 0:
            raise ValueError('This Z-Image checkpoint does not accept inpaint images')
        self.inpaint_image = inpaint_image
        return self

    def set_cond_hint(self, cond_hint, strength=1.0, timestep_percent_range=(0.0, 1.0), vae=None, extra_concat=[]):
        if vae is None:
            raise ValueError("Z-Image control requires a VAE")
        if cond_hint is None and (self.inpaint_image is None or self.model_patch.model.additional_in_dim == 0):
            raise ValueError('Z-Image control requires a guide image or a supported inpaint image')
        super().set_cond_hint(cond_hint, strength, timestep_percent_range, vae, extra_concat)
        self.vae = vae
        return self

    def copy(self):
        copied = ZImageControl(self.model_patch, self.inpaint_image, self.source_mask)
        self.copy_to(copied)
        return copied

    def _prepare_inputs(self, x_noisy, t, cond, batched_number, transformer_options):
        scheduled, weights = self.control_keyframe_values(t)
        model = self.model_patch.model
        count = model.n_control_layers
        for key, values in weights.items():
            expected = count if key == 'input' else 0
            if len(values) != expected:
                raise ValueError(f"Z-Image {key} weights require {expected} values, got {len(values)}")
        strengths = tuple((self.strength ** (count - i) if self.strength_type == StrengthType.LINEAR_UP else self.strength)
                          * scheduled * (weights['input'][i] if 'input' in weights else 1.0) for i in range(count))
        refiner_strength = self.strength * scheduled
        if not any(strengths) and (not model.refiner_control or refiner_strength == 0):
            return None
        if x_noisy.ndim != 4:
            raise ValueError("Z-Image control supports image latents only")
        if any(key in transformer_options for key in ('context_window_mapping', 'context_window', 'spatial_context_window')):
            raise ValueError("Z-Image control does not yet support context-window mappings")
        if any(area is not None for area in transformer_options.get('cond_areas', ())):
            raise ValueError("Z-Image control does not yet support regional conditioning")
        if batched_number < 1 or x_noisy.shape[0] % batched_number:
            raise ValueError("Control batch must contain equal conditioning chunks")
        if self.vae is None or (self.cond_hint_original is None and self.inpaint_image is None):
            raise ValueError("Z-Image control requires a source image or inpaint image and VAE")
        if self.cond_hint_original is None and model.additional_in_dim == 0:
            raise ValueError("This Z-Image checkpoint requires a control image")
        compression = self.vae.spacial_compression_encode()
        height, width = (size * compression for size in x_noisy.shape[-2:])
        image = self.cond_hint_original
        inpaint = self.inpaint_image
        if image is not None:
            image = utils.common_upscale(image, width, height, 'area', 'center').movedim(1, -1)
        if inpaint is not None:
            inpaint = utils.common_upscale(inpaint, width, height, 'area', 'center').movedim(1, -1)
        loaded = model_management.loaded_models(only_currently_used=True)
        try:
            latent = None if image is None else Flux().process_in(self.vae.encode(image))
            if model.additional_in_dim > 0:
                if inpaint is None:
                    inpaint = torch.full_like(image, 0.5)
                mask = None
                if self.source_mask is not None:
                    source = 1.0 - self.source_mask.to(device=inpaint.device, dtype=inpaint.dtype)
                    source = source.reshape(source.shape[0], -1, *source.shape[-2:]).mean(dim=1, keepdim=True)
                    mask = utils.common_upscale(source, width, height, 'bilinear', 'center')
                    batch = max(inpaint.shape[0], mask.shape[0])
                    inpaint = inpaint[[min(i, inpaint.shape[0] - 1) for i in range(batch)]]
                    mask = mask[[min(i, mask.shape[0] - 1) for i in range(batch)]]
                    inpaint = (inpaint - 0.5) * mask.movedim(1, -1).round() + 0.5
                inpaint_latent = Flux().process_in(self.vae.encode(inpaint))
                if mask is None:
                    mask = torch.zeros_like(inpaint_latent)[:, :1]
                else:
                    mask = utils.common_upscale(source.to(device=inpaint_latent.device),
                                                inpaint_latent.shape[-1], inpaint_latent.shape[-2], 'nearest', 'center')
                if latent is None:
                    latent = Flux().process_in(self.vae.encode(torch.full_like(inpaint, 0.5)))
                batch = max(latent.shape[0], mask.shape[0], inpaint_latent.shape[0])
                latent = torch.cat(tuple(value[[min(i, value.shape[0] - 1) for i in range(batch)]]
                                         for value in (latent, mask, inpaint_latent)), dim=1)
        finally:
            model_management.load_models_gpu(loaded)
        rows = x_noisy.shape[0] // batched_number
        encoded = pad_to_patch_size(utils.repeat_to_batch_size(latent, rows).repeat(batched_number, 1, 1, 1).to(device=x_noisy.device))
        return {'hint': encoded, 'strengths': strengths, 'refiner_strength': refiner_strength,
                'effect': self.control_token_effect(x_noisy, transformer_options, batched_number)}

    def get_control(self, x_noisy, t, cond, batched_number, transformer_options):
        previous = None
        if self.previous_controlnet is not None:
            previous = self.previous_controlnet.get_control(x_noisy, t, cond, batched_number, transformer_options)
        if not self.control_is_active(t):
            return previous
        inputs = (transformer_options['control_inputs'][self] if 'control_inputs' in transformer_options
                  else self._prepare_inputs(x_noisy, t, cond, batched_number, transformer_options))
        if inputs is None:
            return previous
        model = self.model_patch.model
        count = model.n_control_layers
        encoded, effect = inputs['hint'], inputs['effect']
        strengths, refiner_strength = inputs['strengths'], inputs['refiner_strength']
        last, residual, hidden = -1, None, None

        def inject(kwargs):
            nonlocal last, residual, hidden
            block = kwargs['block_index']
            noise = kwargs.get('block_type') == 'noise_refiner'
            image = kwargs['img']
            text, pe, vec = kwargs['txt'], kwargs['pe'], kwargs['vec']
            if (noise and block == 0) or hidden is None or (not noise and block == 0 and last >= 0):
                hidden = model(text, encoded.to(dtype=image.dtype), pe, vec)
                last, residual = -1, None
            img_input = kwargs['img_input'][:, :hidden.shape[1]]
            if noise:
                residual, hidden = model.forward_noise_refiner_block(block, hidden, img_input, None, pe, vec)
                strength = refiner_strength
            else:
                divisor = round(30 / count)
                index, fractional = block // divisor, block / divisor
                if fractional > count - 1:
                    return kwargs
                while last < index and last + 1 < count:
                    last += 1
                    residual, hidden = model.forward_control_block(last, hidden, img_input, None, pe, vec)
                if fractional != last:
                    return kwargs
                strength = strengths[last]
            if residual is not None:
                tokens = residual.shape[1]
                injected = residual if effect is None else residual * effect.to(dtype=residual.dtype)
                kwargs['img'] = torch.cat((image[:, :tokens] + injected * strength, image[:, tokens:]), dim=1)
            return kwargs

        patches = dict(transformer_options.get('patches', {}))
        for kind in ('noise_refiner', 'double_block'):
            patches[kind] = [*patches.get(kind, ()), inject]
        transformer_options['patches'] = patches
        return previous
