"""dinkster-runtime's kernel that joins the parts of a Ring, called on Torch tensors.

DK_RING_UPDATE_LIB names the library `tools/build_ring_kernels.py` builds from the
runtime's source.
"""

import ctypes as ct
import functools
import os

import torch


@functools.cache
def _update():
    launch = ct.CDLL(os.environ["DK_RING_UPDATE_LIB"]).dk_lse_ring_update_bf16
    launch.argtypes = (
        [ct.c_void_p] * 3 + [ct.c_int64] * 2 + [ct.c_void_p] * 2 + [ct.c_int64] * 2 + [ct.c_int] * 5 + [ct.c_void_p]
    )
    launch.restype = None
    return launch


def _packed(rows, dtype):
    b, s, h, d = rows.shape
    return rows.dtype == dtype and rows.stride(3) == 1 and (h == 1 or rows.stride(2) == d)


def ring_update(acc, acc_lse, part, lse, step, out=None):
    """Joins one part into what a rank has accumulated, on the caller's stream.

    acc [B, S, H, D] and acc_lse [B, H, S] are contiguous FP32 and are updated in place;
    step 0 sets them. part is the BF16 output over the part's keys as rows of packed
    heads [B, S, H, D], and lse the natural log of each row's summed weights over those
    keys, contiguous FP32 [B, H, S]. With `out`, BF16 rows of packed heads, the joined
    result is also written there, rounded to BF16: pass it with the last part.
    """
    b, s, h, d = part.shape
    tensors = [acc, acc_lse, part, lse] + ([] if out is None else [out])
    if any(not t.is_cuda or t.device != part.device or t.requires_grad for t in tensors):
        raise ValueError("the Ring update takes inference tensors on one CUDA device")
    if not (acc.shape == part.shape and acc.dtype == torch.float32 and acc.is_contiguous()):
        raise ValueError(f"the accumulated output is contiguous FP32 {tuple(part.shape)}, got {tuple(acc.shape)} {acc.dtype}")
    for name, weights in (("accumulated", acc_lse), ("part's", lse)):
        if not (weights.shape == (b, h, s) and weights.dtype == torch.float32 and weights.is_contiguous()):
            raise ValueError(f"the {name} row weights are contiguous FP32 {(b, h, s)}, got {tuple(weights.shape)} {weights.dtype}")
    if not _packed(part, torch.bfloat16) or (out is not None and not (out.shape == part.shape and _packed(out, torch.bfloat16))):
        raise ValueError("the Ring update reads and writes BF16 rows of packed heads [B, S, H, D]")
    with torch.cuda.device(part.device):
        _update()(
            acc.data_ptr(),
            acc_lse.data_ptr(),
            part.data_ptr(),
            part.stride(0),
            part.stride(1),
            lse.data_ptr(),
            None if out is None else out.data_ptr(),
            0 if out is None else out.stride(0),
            0 if out is None else out.stride(1),
            b,
            s,
            h,
            d,
            step,
            torch.cuda.current_stream().cuda_stream,
        )
