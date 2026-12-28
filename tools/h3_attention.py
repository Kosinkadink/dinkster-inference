r"""BF16 and CK INT8 callbacks for the paired H3 workflow, in [B,H,S,D] order.

Build against the same checkout and CUTLASS headers as the Rust control
(tested ABI: dinkster-runtime 4ea21ddbb31f8bae3c96b9d3332abe0101428b51).
In a fresh directory, with RUNTIME, CUTLASS_INCLUDE_DIR and SM set:

    export SRC=$RUNTIME/crates/dinkster-kernels/cuda/fa2
    export CUTLASS_INCLUDE_DIR SM
    printf '%s\n' "$SRC"/fa2_*.cu | xargs -P3 -n1 bash -c '
        nvcc -O3 -DNDEBUG -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math \
            -arch=sm_$SM -Xcompiler=-fPIC -DCOMFY_HAVE_CUTLASS -I"$CUTLASS_INCLUDE_DIR" -I"$SRC" \
            -c "$0" -o "$(basename "$0" .cu).o"'
    nvcc -shared --cudart=shared -Xlinker=-z,defs fa2_*.o -o fa2.so
    export DK_FA2_LIB=$PWD/fa2.so

See probe_torch_ck.py for DK_CK_PARTIAL_LIB. No FP32 reference fallback.
"""

import ctypes as ct
import functools
import os

import torch

from torch_ck import ck_int8_partial


def _check(q, k, v, scale):
    b, h, n, d = q.shape
    if (
        d != 128
        or k.shape != v.shape
        or k.ndim != 4
        or k.shape[:2] != (b, h)
        or k.size(3) != d
        or min(b, h, n, k.size(2)) <= 0
        or h > 65535
        or max(q.numel(), k.numel()) >= 2**31
    ):
        raise ValueError("H3 requires real [B,H,S,128] rows with matching batch and heads")
    if scale is not None and ct.c_float(scale).value != ct.c_float(d**-0.5).value:
        raise ValueError("H3 requires the standard inverse square root attention scale")
    for t in (q, k, v):
        if not t.is_cuda or t.device != q.device or t.dtype != torch.bfloat16 or t.requires_grad:
            raise ValueError("H3 requires CUDA BF16 inference tensors on one device")
        if (
            t.stride(-1) != 1
            or t.data_ptr() % 16
            or any(s % 8 for s, size in zip(t.stride()[:3], t.shape[:3]) if size > 1)
        ):
            raise ValueError("H3 requires contiguous head elements and 16-byte aligned rows")


def partial_ck(q, k, v, scale=None):
    _check(q, k, v, scale)
    out, lse = ck_int8_partial(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2), lse


@functools.cache
def _fa2():
    launch = ct.CDLL(os.environ["DK_FA2_LIB"]).dk_fa2_fwd_lse
    launch.argtypes = ([ct.c_void_p] + [ct.c_int64] * 3) * 4 + [ct.c_void_p] + [ct.c_int] * 8 + [ct.c_void_p]
    launch.restype = ct.c_bool
    return launch


def _flash(q, k, v, scale, partial):
    _check(q, k, v, scale)
    b, h, n, d = q.shape
    with torch.cuda.device(q.device):
        out = torch.empty((b, n, h, d), dtype=q.dtype, device=q.device).transpose(1, 2)
        lse = torch.empty((b, h, n), dtype=torch.float32, device=q.device) if partial else None
        args = [x for t in (q, k, v, out) for x in (t.data_ptr(), t.stride(0), t.stride(2), t.stride(1))]
        if not _fa2()(
            *args,
            lse.data_ptr() if partial else None,
            b,
            n,
            k.size(2),
            h,
            h,
            d,
            1,
            0,
            torch.cuda.current_stream().cuda_stream,
        ):
            raise RuntimeError("Runtime FA2 declined H3 BF16 attention")
        return (out, lse) if partial else out


def attend_bf16(q, k, v, scale=None):
    return _flash(q, k, v, scale, False)


def partial_bf16(q, k, v, scale=None):
    return _flash(q, k, v, scale, True)
