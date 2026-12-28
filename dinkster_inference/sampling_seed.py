"""Request-local noise streams with ComfyUI's seed offsets and draw order."""

import secrets

import torch

from dinkster_inference.internal_logging import detail


def resolve_seed(seed):
    if seed is None:
        seed = secrets.randbits(64)
        detail("Generated sampling seed: %s", seed)
    return seed


def offset_seed(seed, offset):
    # The node accepts the full unsigned 64-bit range, including its last value.
    return (resolve_seed(seed) + offset) % (1 << 64)


def generator(seed, device="cpu", *, offset=0):
    return torch.Generator(device=device).manual_seed(offset_seed(seed, offset))
