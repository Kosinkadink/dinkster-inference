"""Isolated CUDA comparison, not a model or exchange benchmark.

Use Torch 2.14.1, comfy-kitchen 0.2.45, packaging and CUDA 13.2. From a fresh
build directory, with RUNTIME pointing to dinkster-runtime 4ea21ddbb31f8bae3c96b9d3332abe0101428b51:

    src=$RUNTIME/crates/dinkster-kernels/cuda/ck
    for name in quant_qk_int8 quant_v_int8 sage_attn_partial sage_attn_launcher; do
        nvcc -O3 -DNDEBUG -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math \
            -arch=sm_120 -Xcompiler=-fPIC -I"$src" -c "$src/sage_attention/$name.cu" -o "$name.o"
    done
    nvcc -shared --cudart=shared quant_qk_int8.o quant_v_int8.o sage_attn_partial.o -o partial.so
    nvcc -shared --cudart=shared quant_qk_int8.o quant_v_int8.o sage_attn_partial.o sage_attn_launcher.o -o control.so
    export DK_CK_PARTIAL_LIB=$PWD/partial.so DK_CK_CONTROL_LIB=$PWD/control.so

Use the target device architecture instead of sm_120 where applicable. Only
partial.so is needed for Ring; whole attention uses the stock wheel alone.
"""

import ctypes as ct
import logging
import os
import resource
import statistics
from importlib.metadata import version

import torch

from torch_ck import ck_int8, ck_int8_partial, _scratch


def report(*fields):
    logging.info(" ".join(map(str, fields)))


def control(q, k, v, partial):
    # Mirror runtime cuda_ck_int8_sdpa_strided for a single packed MHA batch.
    # Capture calls for replay so Python argument construction isn't timed as CUDA.
    lib = ct.CDLL(os.environ["DK_CK_CONTROL_LIB"])
    ptr, stride = ct.c_void_p, ct.c_int64
    b, n, h, d = q.shape
    assert b == 1 and q.shape == k.shape == v.shape and d == 128
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    stream = ptr(torch.cuda.current_stream().cuda_stream)
    if partial:
        scratch = torch.empty(_scratch(b, n, n, h, h), device=q.device, dtype=torch.uint8)
        lse = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
        args = [x for t in (q, k, v, out) for x in (ptr(t.data_ptr()), stride(t.stride(0)), stride(t.stride(1)))]
        status = lib.dk_ck_int8_partial_attn_bf16(
            *args, ptr(lse.data_ptr()), ptr(scratch.data_ptr()), b, n, n, n, h, h, d, stream
        )
        assert status == 1
        return out, lse
    tile = 128 if n > 1024 else 64
    padded = (n + tile - 1) // tile * tile
    sizes = [
        h * n * d,
        h * n * d,
        h * padded * d,
        h * ((n + 127) // 128) * 128,
        h * (padded // tile) * 16,
        h * d * 4,
        h * 4,
    ]
    scratch = torch.empty(sum((x + 255) & ~255 for x in sizes), device=q.device, dtype=torch.uint8)
    offsets = []
    at = scratch.data_ptr()
    for size in sizes:
        offsets.append(ptr(at))
        at += (size + 255) & ~255
    qi, ki, vi, qs, ks, vs, anchor = offsets

    def layout(t):
        return [stride(t.stride(i)) for i in (0, 2, 1)]

    lib.launch_quant_qk_per_thread_int8(
        ptr(q.data_ptr()),
        qi,
        qs,
        ptr(k.data_ptr()),
        ki,
        ks,
        b,
        h,
        n,
        h,
        n,
        d,
        128,
        32,
        tile,
        tile,
        *layout(q),
        *layout(k),
        2,
        anchor,
        stream,
    )
    lib.launch_quant_v_int8_kernel(ptr(v.data_ptr()), vi, vs, b, h, n, d, padded, *layout(v), 2, stream)
    packed = [stride(h * n * d), d, stride(n * d)]
    lib.launch_sage_attn_kernel(
        qi,
        ki,
        vi,
        ptr(out.data_ptr()),
        qs,
        ks,
        vs,
        None,
        *[stride(0)] * 4,
        0,
        tile,
        b,
        n,
        n,
        h,
        h,
        d,
        *packed,
        *packed,
        stride(h * padded * d),
        stride(padded * d),
        padded,
        *[stride(out.stride(0)), out.stride(1), stride(d)],
        ct.c_float(d**-0.5),
        2,
        stream,
        None,
    )
    return out


def correctness():
    q = torch.randn(2, 139, 4, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 513, 2, 2, 128, device="cuda", dtype=torch.bfloat16).unbind(2)
    k[:, :256] += 4
    k[:, 256:] -= 4
    scores = q.double().transpose(1, 2) @ k.double().repeat_interleave(2, 2).transpose(1, 2).mT / 128**0.5
    exact = (scores.softmax(-1) @ v.double().repeat_interleave(2, 2).transpose(1, 2)).transpose(1, 2)
    parts = [ck_int8_partial(q, x, y) for x, y in zip(k.split([256, 257], 1), v.split([256, 257], 1))]
    mass = torch.stack([s for _, s in parts]).double()
    ref = torch.stack([x.logsumexp(-1) for x in (scores[..., :256], scores[..., 256:])])
    merged = (mass.softmax(0).transpose(2, 3).unsqueeze(-1) * torch.stack([o for o, _ in parts])).sum(0)
    error = (merged - exact).norm() / exact.norm()
    report(
        "256/257 anchored GQA max LSE error", (mass - ref).abs().max().item(), "merged relative L2", error.item()
    )
    assert (mass - ref).abs().max() < 0.1 and error < 0.06
    for bad in (q.float(), q.transpose(1, 2), q[:, :0]):
        try:
            ck_int8_partial(bad, k, v)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


def compare(n, h, partial, head_major=False):
    q, k, v = torch.randn(1, n, 3, h, 128, device="cuda", dtype=torch.bfloat16).unbind(2)
    call = ck_int8_partial if partial else ck_int8
    inputs = (q, k, v)
    if head_major:
        inputs = tuple(t.transpose(1, 2).contiguous().transpose(1, 2) for t in inputs)
        report("head-major Torch inputs vs packed control")

    def run():
        return call(*inputs)

    def native():
        return control(q, k, v, partial)

    for f in (run, native):
        f()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as p:
        run()
        torch.cuda.synchronize()
    kernels = [e.name for e in p.events() if "CUDA" in str(e.device_type)]
    report(n, h, partial, [x.replace("(anonymous namespace)::", "").split("(")[0][:65] for x in kernels])
    assert any("qk_int_sv_i8_attn_kernel" in x for x in kernels)
    assert any("natural_log_statistic_kernel" in x for x in kernels) == partial
    peaks = []
    graphs = []
    outputs = []
    for f in (native, run):
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        f()
        peaks.append(torch.cuda.max_memory_allocated() - start)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = f()
        graph.replay()
        graphs.append(graph)
        outputs.append(out if partial else (out,))
    report("peak bytes native/torch", peaks)
    for a, b in zip(*outputs):
        report(
            "max diff",
            (a - b).abs().max().item(),
            "relative L2",
            ((a.float() - b.float()).norm() / a.float().norm()).item(),
        )
        assert torch.isfinite(b).all() and torch.equal(a, b)
    funcs = (graphs[0].replay, graphs[1].replay, run)
    times = [[] for _ in funcs]
    for i in range(8):
        for j in range(3) if i % 2 == 0 else reversed(range(3)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                funcs[j]()
            end.record()
            end.synchronize()
            if i >= 2:
                times[j].append(round(start.elapsed_time(end) / 10, 5))
    report("ms native graph, Torch graph, Torch eager", [(min(x), statistics.median(x), max(x)) for x in times])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report(torch.cuda.get_device_name(), torch.__version__, version("comfy-kitchen"))
    torch.manual_seed(2374)
    with torch.cuda.stream(torch.cuda.Stream()):
        correctness()
        for n, h in [(511, 56), (2048, 56), (4096, 28)]:
            for partial in (False, True):
                compare(n, h, partial)
        compare(2048, 56, True, head_major=True)
    report("process peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
