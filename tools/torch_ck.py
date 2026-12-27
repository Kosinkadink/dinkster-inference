"""Local, inference-only CK calls. Inputs are real BF16 rows in [B,S,H,128]."""

import ctypes as ct
import functools
import os

import torch
from comfy_kitchen import int8_attention


def ck_int8(q, k, v):
    """Return a [B,S,H,D] view of Comfy Kitchen's whole attention."""
    with torch.cuda.device(q.device):
        return int8_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


@functools.cache
def _partial():
    launch = ct.CDLL(os.environ["DK_CK_PARTIAL_LIB"]).dk_ck_int8_partial_attn_bf16
    launch.argtypes = (
        [ct.c_void_p, ct.c_int64, ct.c_int64] * 4 + [ct.c_void_p] * 2 + [ct.c_int] * 7 + [ct.c_void_p]
    )
    launch.restype = ct.c_int
    return launch


def _scratch(b, nq, nk, h, hk):
    # sage_attn_partial.cu aligns each packed tensor, scale array and anchor table.
    tile = 128 if nk > 1024 else 64
    tiles = (nk + tile - 1) // tile
    sizes = (
        b * h * nq * 128,
        b * hk * nk * 128,
        b * hk * tiles * tile * 128,
        b * h * ((nq + 127) // 128) * 32 * 4,
        b * hk * tiles * 4 * 4,
        b * hk * 128 * 4,
        b * hk * 4,
    )
    return sum((size + 255) & ~255 for size in sizes) + b * h * nq * 4


def ck_int8_partial(q, k, v):
    """Return normalized output and contiguous natural-log mass [B,H,S] on the caller's stream."""
    b, nq, h, d = q.shape
    bk, nk, hk, dk = k.shape
    if (
        b != bk
        or d != 128
        or dk != d
        or k.shape != v.shape
        or min(b, nq, nk, h, hk) <= 0
        or h % hk
        or max(b, h) > 65535
        or max(q.numel(), k.numel()) >= 2**31
    ):
        raise ValueError("Expected nonempty [B,S,H,128] with matching KV and whole query groups")
    # The partial launcher has no head stride. For a head-major single sample,
    # use independent MHA heads as batches rather than copying Q, K and V.
    head_batches = b == 1 and h == hk and any(t.stride(2) != d for t in (q, k, v))
    if head_batches:
        q, k, v = (t.transpose(1, 2).view(h, t.size(1), 1, d) for t in (q, k, v))
        b, h, hk = h, 1, 1
    for t in (q, k, v):
        if not t.is_cuda or t.device != q.device or t.dtype != torch.bfloat16 or t.requires_grad:
            raise ValueError("CK partial requires CUDA BF16 inference inputs on one device")
        if (
            t.stride(-1) != 1
            or (t.size(2) > 1 and t.stride(2) != d)
            or t.data_ptr() % 16
            or t.stride(0) % 8
            or t.stride(1) % 8
        ):
            raise ValueError("CK partial requires packed heads and 16-byte aligned rows")
    with torch.cuda.device(q.device):
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        lse = torch.empty((b, h, nq), dtype=torch.float32, device=q.device)
        scratch = torch.empty(_scratch(b, nq, nk, h, hk), dtype=torch.uint8, device=q.device)
        status = _partial()(
            q.data_ptr(),
            q.stride(0),
            q.stride(1),
            k.data_ptr(),
            k.stride(0),
            k.stride(1),
            v.data_ptr(),
            v.stride(0),
            v.stride(1),
            out.data_ptr(),
            out.stride(0),
            out.stride(1),
            lse.data_ptr(),
            scratch.data_ptr(),
            b,
            nq,
            nq,
            nk,
            h,
            hk,
            d,
            torch.cuda.current_stream().cuda_stream,
        )
        if status != 1:
            raise RuntimeError(f"CK partial launch failed ({status}) for {q.shape}, {k.shape}")
        if head_batches:
            return out.view(1, b, nq, d).transpose(1, 2), lse.view(1, b, nq)
        return out, lse
