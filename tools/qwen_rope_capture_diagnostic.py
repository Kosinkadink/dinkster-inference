"""Isolate one-token Qwen RoPE capture on an exclusively claimed CUDA device.

No model, checkpoint, trim, dispatch override outside this process, or timing
claim. The broadcast control changes only Tensor.__matmul__ in its local scope.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch


BASE = "af1cf7e5a480e4e690e700bee5f88d5a5416272f"
NATIVE = "2d6e23a1063734efdd1635963c9a29cffad724fd"
UUID = "GPU-c809aa00-974a-a2ab-8c91-8c53decff0c3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allocator", choices=["native", "cudaMallocAsync"], required=True
    )
    parser.add_argument("--aimdo", action="store_true")
    parser.add_argument("--native-binary-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.aimdo and (
        args.allocator != "cudaMallocAsync" or not args.native_binary_sha256
    ):
        parser.error("AIMDO diagnosis requires async and an exact binary hash")
    root = Path(__file__).resolve().parents[1]
    report = {
        "base": BASE,
        "pid": os.getpid(),
        "python": sys.version,
        "executable": sys.executable,
        "aimdo": args.aimdo,
        "requested_allocator": args.allocator,
        "events": [],
        "stage": "preflight",
    }
    first_path = args.output.with_name(args.output.stem + "-first-exception.json")

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        os.replace(temporary, args.output)

    def event(stage, **values):
        report["stage"] = stage
        report["events"].append({"stage": stage, **values})
        save()

    def first_exception(error):
        if "first_exception" not in report:
            report["first_exception"] = {
                "stage": report["stage"],
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
            first_path.write_text(
                json.dumps(report["first_exception"], indent=2) + "\n"
            )
            save()

    def command(*arguments):
        return subprocess.check_output(arguments, cwd=root, text=True).strip()

    try:
        assert sys.version_info >= (3, 12)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID
        assert command("git", "status", "--porcelain") == ""
        report["head"] = command("git", "rev-parse", "HEAD")
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE, report["head"]],
            cwd=root,
            check=True,
        )
        for name in (
            "dinkster_inference/text_encoders/llama.py",
            "dinkster_inference/memory_reservations.py",
        ):
            recorded = subprocess.check_output(
                ["git", "show", f"{BASE}:{name}"], cwd=root
            )
            actual = (root / name).read_bytes()
            assert actual == recorded
            report[name] = hashlib.sha256(actual).hexdigest()
        apps = command(
            "nvidia-smi",
            "--id=" + UUID,
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        )
        assert not apps, apps
        report["driver_before"] = command(
            "nvidia-smi",
            "--id=" + UUID,
            "--query-gpu=uuid,name,memory.free,memory.used",
            "--format=csv",
        )
        from dinkster_aimdo import control

        assert control.lib is None
        if args.aimdo:
            assert (
                command("git", "-C", "../dinkster-aimdo", "rev-parse", "HEAD") == NATIVE
            )
            native_path = Path(control.__file__).with_name("aimdo.so").resolve()
            digest = hashlib.sha256(native_path.read_bytes()).hexdigest()
            assert digest == args.native_binary_sha256
            assert control.init("cuda")
            assert Path(control.lib._name).resolve() == native_path
            report["native"] = {
                "pin": NATIVE,
                "path": str(native_path),
                "sha256": digest,
            }
        import torch

        assert torch.cuda.device_count() == 1
        report["torch_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
        assert report["torch_uuid"].removeprefix("GPU-") == UUID.removeprefix("GPU-")
        assert torch.cuda.get_allocator_backend() == args.allocator
        if args.aimdo:
            assert control.init_devices([0])
        from dinkster_inference import memory_reservations, memory_management
        from dinkster_inference.text_encoders.llama import precompute_freqs_cis

        memory_management.aimdo_enabled = args.aimdo
        assert (control.lib is not None) == args.aimdo
        assert not any(
            name == "comfy_aimdo" or name.startswith("comfy_aimdo.")
            for name in sys.modules
        )
        report.update(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            actual_allocator=torch.cuda.get_allocator_backend(),
            native_initialized=bool(control.devctxs),
            device=str(torch.cuda.get_device_properties(0)),
        )
        # Tensor data is below 64 KiB; allow 16 MiB for these operations and graphs.
        report["driver_free"] = torch.cuda.mem_get_info(0)[0]
        assert report["driver_free"] > 16 * 2**20
        positions = torch.tensor([4], device="cuda:0", dtype=torch.int32).view(1, 1)
        matmul = torch.Tensor.__matmul__
        phase = "eager-reference"
        broadcast = False

        def metadata(tensor):
            return {
                "shape": list(tensor.shape),
                "stride": list(tensor.stride()),
                "dtype": str(tensor.dtype),
                "device": str(tensor.device),
                "offset": tensor.storage_offset(),
                "pointer": tensor.data_ptr(),
            }

        def observed_matmul(left, right):
            assert left.device == right.device == positions.device
            assert left.dtype == right.dtype == torch.float32
            assert tuple(left.shape) == (1, 64, 1) and tuple(right.shape) == (1, 1, 1)
            assert left.stride() == (64, 1, 1) and right.stride() == (1, 1, 1)
            event(
                phase + ":operator",
                left=metadata(left),
                right=metadata(right),
                positions=metadata(positions),
                capturing=torch.cuda.is_current_stream_capturing(),
                stream=torch.cuda.current_stream().cuda_stream,
                broadcast=broadcast,
            )
            return left * right if broadcast else matmul(left, right)

        def operation():
            return precompute_freqs_cis(
                128, positions, 1000000.0, device=positions.device
            )

        def compare(found, expected):
            assert len(found) == len(expected) == 3
            for actual, reference in zip(found, expected):
                torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)

        with (
            torch.inference_mode(),
            patch.object(torch.Tensor, "__matmul__", observed_matmul),
        ):
            reference = tuple(value.cpu() for value in operation())
            event("eager-reference:complete")
            # Broadcast multiplication is a diagnostic control, never a product fallback.
            for label in ("broadcast", "matmul"):
                broadcast = label == "broadcast"
                stream = torch.cuda.Stream(device=positions.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for index in range(2):
                        phase = f"{label}:warmup-{index}"
                        warmed = operation()
                stream.synchronize()
                compare(warmed, reference)
                del warmed
                graph = torch.cuda.CUDAGraph()
                phase = label + ":capture"
                event(phase + ":enter", stream=stream.cuda_stream)
                try:
                    with memory_reservations.cuda_graph_capture(positions.device):
                        with torch.cuda.graph(graph, stream=stream):
                            try:
                                captured = operation()
                            except BaseException as error:
                                # Save before capture_end/reset or tensor destruction can fail.
                                first_exception(error)
                                raise
                    event(
                        label + ":capture-exit",
                        capturing=torch.cuda.is_current_stream_capturing(),
                    )
                    stream.synchronize()
                    graph.replay()
                    torch.cuda.synchronize(positions.device)
                    compare(captured, reference)
                    event(label + ":replay-exact")
                finally:
                    event(label + ":graph-reset-begin")
                    graph.reset()
                    event(label + ":graph-reset-end")
                del captured, graph, stream
            positions = None
        gc.collect()
        torch.cuda.empty_cache()
        report["allocated_after_cleanup"] = torch.cuda.memory_allocated(0)
        report["reserved_after_cleanup"] = torch.cuda.memory_reserved(0)
        assert report["allocated_after_cleanup"] == 0
        report["status"] = "PASS"
        save()
        return 0
    except BaseException as error:
        first_exception(error)
        report["outer_exception"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        report["status"] = "FAIL"
        save()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
