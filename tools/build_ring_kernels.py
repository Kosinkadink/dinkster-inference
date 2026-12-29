"""Builds dinkster-runtime's Ring kernels as libraries Torch code can load.

    python tools/build_ring_kernels.py --runtime <dinkster-runtime checkout> --arch sm_89 --out <directory>

writes `partial.so`, the INT8 attention over part of a row's keys that
`tools/torch_ck.py` loads through DK_CK_PARTIAL_LIB, and `ring_update.so`, the kernel
that joins a Ring's parts, which `tools/torch_ring.py` loads through
DK_RING_UPDATE_LIB. Both are compiled from the checkout's source with the flags the
runtime compiles them with. The update kernel is one of many in `kernels.cu`; it and its
launcher are copied out unchanged into a file of their own.
"""

import argparse
import pathlib
import shutil
import subprocess

FLAGS = ["-O3", "-DNDEBUG", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math", "-Xcompiler=-fPIC"]
INCLUDES = "#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <float.h>\n#include <math.h>\n#include <stdint.h>\n\n"


def ring_update_source(kernels):
    lines = kernels.read_text().split("\n")

    def find(text, start=0):
        return next(at for at in range(start, len(lines)) if text in lines[at])

    kernel = find("// Exact online FP32 LSE Ring Attention combiner")
    kernel_end = find("__device__ __forceinline__ float warp_max_abs_f32", kernel)
    launcher = find("void dk_lse_ring_update_bf16(")
    launcher_end = next(at for at in range(launcher, len(lines)) if lines[at] == "}")
    body = "\n".join(lines[kernel:kernel_end]).rstrip()
    launch = "\n".join(lines[launcher:launcher_end + 1])
    if body.count("__global__") != 1 or "lse_ring_update_bf16_kernel<<<" not in launch:
        raise SystemExit(f"{kernels} does not hold the Ring update kernel where this tool looks for it")
    return INCLUDES + "namespace {\n\n" + body + "\n\n} // namespace\n\nextern \"C\" {\n\n" + launch + "\n\n} // extern \"C\"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", type=pathlib.Path, required=True)
    parser.add_argument("--arch", required=True, help="the devices' architecture, such as sm_89 or sm_120")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--nvcc", default=shutil.which("nvcc") or "nvcc")
    options = parser.parse_args()
    cuda = options.runtime / "crates" / "dinkster-kernels" / "cuda"
    ck = cuda / "ck"
    options.out.mkdir(parents=True, exist_ok=True)
    (options.out / "ring_update.cu").write_text(ring_update_source(cuda / "kernels.cu"))
    sources = [ck / "sage_attention" / f"{name}.cu" for name in ("quant_qk_int8", "quant_v_int8", "sage_attn_partial")]
    sources.append(options.out / "ring_update.cu")
    compile_flags = FLAGS + [f"-arch={options.arch}", f"-I{ck}", f"-I{ck / 'ops'}", f"-I{ck / 'sage_attention'}"]
    objects = []
    for source in sources:
        objects.append(options.out / f"{source.stem}.o")
        subprocess.run([options.nvcc, *compile_flags, "-c", str(source), "-o", str(objects[-1])], check=True)
    link = [options.nvcc, "-shared", "--cudart=shared"]
    subprocess.run([*link, *map(str, objects[:3]), "-o", str(options.out / "partial.so")], check=True)
    subprocess.run([*link, str(objects[3]), "-o", str(options.out / "ring_update.so")], check=True)


if __name__ == "__main__":
    main()
