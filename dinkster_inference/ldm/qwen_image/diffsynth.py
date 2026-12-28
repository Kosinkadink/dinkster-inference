"""Qwen DiffSynth block math, with the checkpoint's original module layout."""

import torch

from dinkster_inference import latent_formats
from dinkster_inference.ldm.common_dit import pad_to_patch_size


class BlockWiseControlBlock(torch.nn.Module):
    def __init__(self, dim, *, device, dtype, operations):
        super().__init__()
        self.x_rms = operations.RMSNorm(dim, eps=1e-6)
        self.y_rms = operations.RMSNorm(dim, eps=1e-6)
        self.input_proj = operations.Linear(dim, dim, device=device, dtype=dtype)
        self.act = torch.nn.GELU()
        self.output_proj = operations.Linear(dim, dim, device=device, dtype=dtype)

    def forward(self, x, y):
        return self.output_proj(self.act(self.input_proj(self.x_rms(x) + self.y_rms(y))))


class QwenImageBlockWiseControlNet(torch.nn.Module):
    def __init__(self, *, additional_in_dim, device, dtype, operations, num_layers=60, in_dim=64, dim=3072):
        super().__init__()
        self.additional_in_dim = additional_in_dim
        self.img_in = operations.Linear(in_dim + additional_in_dim, dim, device=device, dtype=dtype)
        self.controlnet_blocks = torch.nn.ModuleList(
            BlockWiseControlBlock(dim, device=device, dtype=dtype, operations=operations) for _ in range(num_layers)
        )

    def process_input_latent_image(self, latent_image):
        latent_image[:, :16] = latent_formats.Wan21().process_in(latent_image[:, :16])
        hidden_states = pad_to_patch_size(latent_image, (1, 2, 2))
        shape = hidden_states.shape
        hidden_states = hidden_states.view(shape[0], shape[1], shape[-2] // 2, 2, shape[-1] // 2, 2)
        hidden_states = hidden_states.permute(0, 2, 4, 1, 3, 5)
        return self.img_in(hidden_states.reshape(shape[0], (shape[-2] // 2) * (shape[-1] // 2), shape[1] * 4))

    def control_block(self, image, conditioning, block_id):
        return self.controlnet_blocks[block_id](image, conditioning)
