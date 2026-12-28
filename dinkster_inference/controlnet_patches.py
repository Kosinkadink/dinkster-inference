"""Conditioning-chain controls whose residuals depend on current block activations."""

import torch

from dinkster_inference import model_management, model_patcher, ops, storage, utils
from dinkster_inference.controlnet import ControlBase, StrengthType, broadcast_image_to
from dinkster_inference.ldm.qwen_image.diffsynth import QwenImageBlockWiseControlNet


def load_qwen_diffsynth_control(state_dict, model_options):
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
    patcher = model_patcher.CoreModelPatcher(
        model, load_device=model_management.get_torch_device(), offload_device=offload,
        fast_disk=storage.state_dict_fast_disk(state_dict),
    )
    model.load_state_dict(state_dict, assign=patcher.is_dynamic())
    return QwenDiffSynthControl(patcher)


class QwenDiffSynthControl(ControlBase):
    """Share control timing and chaining without installing patches on a model.

    Encoded hints and callbacks belong only to one get_control evaluation. The
    source mask supplies checkpoint input channels; it is not an effect mask.
    """
    def __init__(self, model_patch, source_mask=None):
        super().__init__()
        if not isinstance(model_patch.model, QwenImageBlockWiseControlNet):
            raise ValueError("Qwen DiffSynth control requires a Qwen blockwise control checkpoint")
        self.model_patch = model_patch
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

    def deepclone_multigpu(self, load_device, autoregister=False):
        copied = self.copy()
        copied.model_patch = self.model_patch.deepclone_multigpu(new_load_device=load_device)
        if autoregister:
            self.multigpu_clones[load_device] = copied
        return copied

    def get_models(self):
        return super().get_models() + [self.model_patch]

    def get_control(self, x_noisy, t, cond, batched_number, transformer_options):
        previous = None
        if self.previous_controlnet is not None:
            previous = self.previous_controlnet.get_control(x_noisy, t, cond, batched_number, transformer_options)
        if not self.control_is_active(t):
            return previous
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
            return previous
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
        latent = broadcast_image_to(latent, rows, 1)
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
        encoded = model.process_input_latent_image(torch.cat(chunks).to(device=x_noisy.device))

        def inject(kwargs):
            index = kwargs['block_index']
            if index >= count or strengths[index] == 0:
                return kwargs
            image = kwargs['img']
            hint = encoded.to(dtype=image.dtype)
            tokens = hint.shape[1]
            residual = model.control_block(image[:, :tokens], hint, index)
            kwargs['img'] = torch.cat((image[:, :tokens] + residual * strengths[index], image[:, tokens:]), dim=1)
            return kwargs

        patches = dict(transformer_options.get('patches', {}))
        patches['double_block'] = [*patches.get('double_block', ()), inject]
        transformer_options['patches'] = patches
        return previous
