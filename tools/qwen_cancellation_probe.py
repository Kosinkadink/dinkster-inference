"""Frozen Qwen cancellation payload; hardware launch belongs to the shared launcher.

The CLI only validates local files with CUDA hidden. run_case is the payload
entry point for a separately cleared, claimed, bounded fresh CUDA process.
"""

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import weakref
from unittest.mock import patch

PRODUCT_PIN = "468c83568fa6cbcd0b0c5fd3f0d190df75511745"
CHECKPOINT_HASHES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
CASES = ("replayed-control", "cooperative-setup-cancel", "replay-exception")


class ProbeReplayError(RuntimeError):
    """An entered replay method failed; the product must retain uncertain owners."""


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            result.update(block)
    return result.hexdigest()


def validate_files(checkpoint):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            PRODUCT_PIN,
            "--",
            "dinkster_inference",
            "comfy",
            "node_helpers.py",
            "tools/qwen_checkpoint_probe.py",
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    hashes = {name: sha256(Path(checkpoint) / name) for name in CHECKPOINT_HASHES}
    if hashes != CHECKPOINT_HASHES:
        raise ValueError("requires the pinned existing official Qwen3-0.6B fixture")
    return {
        "product_pin": PRODUCT_PIN,
        "checkpoint_sha256": hashes,
        "payload_sha256": sha256(__file__),
    }


def tensor_row(tensor):
    return dict(
        device=str(tensor.device),
        dtype=str(tensor.dtype),
        shape=list(tensor.shape),
        pointer=tensor.data_ptr(),
        storage=tensor.untyped_storage().data_ptr(),
        bytes=tensor.untyped_storage().nbytes(),
    )


def tensors(value, path="value"):
    import torch
    from dinkster_inference.text_encoders.llama import FixedKV

    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, FixedKV):
        for field in ("key", "value", "position", "seqlen"):
            yield f"{path}.{field}", getattr(value, field)
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from tensors(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            yield from tensors(child, f"{path}[{index}]")


def traceback_inventory(error):
    """Return metadata only; never retain exceptions, frames or their tensors."""
    rows = []
    traceback = None if error is None else error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        values = dict(frame.f_locals)
        restore = values.get("restore")
        if inspect.isfunction(restore):
            values["restore.cells"] = {
                name: cell.cell_contents
                for name, cell in zip(
                    restore.__code__.co_freevars, restore.__closure__ or ()
                )
            }
        rows.append(
            dict(
                file=frame.f_code.co_filename,
                function=frame.f_code.co_name,
                line=traceback.tb_lineno,
                tensors={
                    name: tensor_row(tensor)
                    for name, tensor in tensors(values, "locals")
                },
            )
        )
        traceback = traceback.tb_next
    return rows


def cache_snapshot(caches, prefix=None):
    import torch

    def digest(tensor):
        return hashlib.sha256(
            tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
        ).hexdigest()

    return [
        dict(
            index=cache.index,
            position=int(cache.position.item()),
            seqlen=int(cache.seqlen.item()),
            prefix=[
                digest(cache.key[:, : cache.index if prefix is None else prefix]),
                digest(cache.value[:, : cache.index if prefix is None else prefix]),
            ],
        )
        for cache in caches
    ]


def mapped_runtime():
    # Passive provenance only: do not dlopen another runtime or initialize AIMDO.
    paths = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/" in line
            and any(
                name in line for name in ("libcudart", "libcuda.so", "libtorch_cuda")
            )
        }
    )
    return {path: sha256(path) for path in paths}


def run_case(*, checkpoint, device, case, output):
    """One fresh-process case, called only by the approved shared launcher.

    output is an exclusively created JSONL receipt, flushed before native
    reset/disposal. The launcher owns claims, timeout, memory watch, runtime
    pin/provenance review, no-retry receipts and post-process recovery checks.
    No CLI flag in this module authorizes or starts a hardware process.
    """
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from dinkster_inference import memory_reservations, model_management
    from dinkster_inference import qwen_placement as qp
    from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint

    root = Path(__file__).resolve().parents[1]
    if Path(qp.__file__).resolve() != root / "dinkster_inference/qwen_placement.py":
        raise ValueError("payload imported a different product checkout")
    if case not in CASES:
        raise ValueError("unknown cancellation case")
    device = torch.device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("requires an explicit claimed CUDA owner")
    if torch.cuda.memory.get_allocator_backend() != "cudaMallocAsync":
        raise ValueError("requires the reviewed cudaMallocAsync allocator")
    provenance = validate_files(checkpoint)
    capture_tensors, owners = [], []
    counts = dict(captures=0, enqueue_attempts=0, native_replays=0, resets=0)
    baseline = after = None
    active_owner = None
    assert not model_management.processing_interrupted(), (
        "pending unrelated cancellation"
    )
    with Path(output).open("x", buffering=1) as receipt:

        def emit(event, **fields):
            receipt.write(
                json.dumps(dict(event=event, counts=counts.copy(), **fields)) + "\n"
            )
            receipt.flush()
            os.fsync(receipt.fileno())

        def surviving():
            rows = []
            for name, ref, row in capture_tensors:
                tensor = ref()
                if tensor is not None:
                    rows.append(dict(name=name, **row))
            return rows

        class CaptureInventory(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                for name, tensor in tensors(result, str(func)):
                    capture_tensors.append(
                        (name, weakref.ref(tensor), tensor_row(tensor))
                    )
                return result

        native_graph = torch.cuda.graph
        native_replay = torch.cuda.CUDAGraph.replay
        native_reset = torch.cuda.CUDAGraph.reset
        native_cancel_check = model_management.throw_exception_if_processing_interrupted
        product_run, product_close = qp._RangeReplay.run, qp._RangeReplay.close

        def cooperative_check():
            if (
                case == "cooperative-setup-cancel"
                and model_management.processing_interrupted()
            ):
                owner = active_owner()
                assert owner.graph is None and counts["enqueue_attempts"] == 0
                frame = inspect.currentframe().f_back
                location = dict(
                    file=frame.f_code.co_filename,
                    function=frame.f_code.co_name,
                    line=frame.f_lineno,
                )
                del frame
                emit(
                    "actual-cooperative-poll",
                    location=location,
                    graph_created=False,
                    traceback_tensors=traceback_inventory(sys.exception()),
                )
                del owner
            return native_cancel_check()

        @contextlib.contextmanager
        def capture(*args, **kwargs):
            with native_graph(*args, **kwargs) as graph, CaptureInventory():
                yield graph
            counts["captures"] += 1
            emit("capture-ended", observed_tensor_outputs=len(capture_tensors))

        def replay(graph):
            counts["enqueue_attempts"] += 1
            frame = inspect.currentframe().f_back
            owner = frame.f_locals["self"]
            local_tensors = list(tensors(frame.f_locals, "run.locals"))
            rows = {name: tensor_row(tensor) for name, tensor in local_tensors}
            del local_tensors, frame
            assert owner.output is owner.input
            assert owner.output.data_ptr() == owner.input.data_ptr()
            assert counts["captures"] == 1 and counts["enqueue_attempts"] == 1
            assert cache_snapshot(owner.caches) == baseline
            emit(
                "before-first-enqueue",
                alias=True,
                frame_tensors=rows,
                owner_tensors={
                    name: tensor_row(tensor)
                    for name, tensor in tensors(
                        {
                            name: getattr(owner, name)
                            for name in ("input", "output", "caches")
                        }
                    )
                },
                surviving_capture_outputs=surviving(),
                caches=cache_snapshot(owner.caches),
            )
            del owner
            if case == "replay-exception":
                # Even this before-native-call injection is inside the replay
                # method contract. Do not reinterpret it as clean cancellation.
                del graph
                raise ProbeReplayError("injected replay method exception")
            native_replay(graph)
            counts["native_replays"] += 1

        def reset(graph):
            assert case == "replayed-control", (
                "cancelled or uncertain graph must not be force-reset"
            )
            emit(
                "before-owner-reset",
                current=torch.cuda.current_device(),
                owner=device.index,
                surviving_capture_outputs=surviving(),
                traceback_tensors=traceback_inventory(sys.exception()),
            )
            with torch.cuda.device(device):
                native_reset(graph)
            counts["resets"] += 1
            emit("after-owner-reset")

        def run(owner, embeds, caches, mask, positions):
            nonlocal baseline, after, active_owner
            eligible = embeds.shape[:2] == (1, 1) and caches and caches[0].index > 0
            if eligible:
                assert baseline is None, "more than one decode attempted"
                owners.append(weakref.ref(owner))
                active_owner = weakref.ref(owner)
                baseline = cache_snapshot(caches)
                emit("before-setup", caches=baseline)
                if case == "cooperative-setup-cancel":
                    model_management.interrupt_current_processing(True)
            try:
                return product_run(owner, embeds, caches, mask, positions)
            finally:
                if eligible:
                    if owner.completion_error is not None:
                        after = dict(
                            indices=[cache.index for cache in caches],
                            device_reads_skipped=True,
                        )
                        assert after["indices"] == [row["index"] for row in baseline]
                        emit(
                            "uncertain-range-return",
                            state=after,
                            traceback_tensors=traceback_inventory(
                                owner.completion_error
                            ),
                        )
                    else:
                        torch.cuda.synchronize(device)
                        after = cache_snapshot(caches)
                        emit("range-return-or-cancel", caches=after)
                        if case == "cooperative-setup-cancel":
                            assert after == baseline, (
                                "cancel advanced KV or changed consumed prefix"
                            )
                        else:
                            assert case == "replayed-control"
                            assert [row["index"] for row in after] == [
                                row["index"] + 1 for row in baseline
                            ]
                            assert all(row["seqlen"] == row["index"] for row in after)
                            assert all(
                                row["position"] == baseline[0]["seqlen"]
                                for row in after
                            )
                            consumed = cache_snapshot(
                                caches, prefix=baseline[0]["index"]
                            )
                            assert [row["prefix"] for row in consumed] == [
                                row["prefix"] for row in baseline
                            ]

        def close(owner):
            retained = owner.completion_error is not None
            fields = (
                "graph",
                "input",
                "output",
                "caches",
                "signature",
                "stream",
                "source",
                "saved_counters",
            )
            identities = [id(getattr(owner, name)) for name in fields]
            emit(
                "before-product-close",
                graph_live=owner.graph is not None,
                surviving_capture_outputs=surviving(),
                traceback_tensors=traceback_inventory(sys.exception()),
            )
            product_close(owner)
            if retained:
                assert [id(getattr(owner, name)) for name in fields] == identities
                assert counts["resets"] == 0
            else:
                assert all(getattr(owner, name) is None for name in fields)
            emit(
                "after-product-close",
                retained=retained,
                cleared=all(
                    getattr(owner, name) is None
                    for name in ("graph", "input", "output", "caches", "signature")
                ),
                surviving_capture_outputs=surviving(),
                traceback_tensors=traceback_inventory(sys.exception()),
            )

        emit(
            "start",
            case=case,
            device=str(device),
            uuid=str(torch.cuda.get_device_properties(device).uuid),
            name=torch.cuda.get_device_name(device),
            provenance=provenance,
            torch=torch.__version__,
            cuda=torch.version.cuda,
        )
        inventory = checkpoint_inventory(checkpoint, capacity=6)
        assert inventory["dtype"] == "BF16" and inventory["weight_bytes"] < 2**31
        with torch.inference_mode(), torch.cuda.device(device):
            model = load_checkpoint(inventory)
            emit("runtime-provenance", libraries=mapped_runtime())
            with qp.place_qwen_ranges(
                model, [device], 6, fixed_kv=True, replay=True
            ) as (placed, placement):
                embeds = placed.get_input_embeddings()(
                    torch.tensor([[3, 12, 5, 23]], device=device)
                )
                emit(
                    "resident",
                    memory_allocated=torch.cuda.memory_allocated(device),
                    libraries=mapped_runtime(),
                    weights={
                        name: tensor_row(tensor)
                        for name, tensor in placed.named_parameters()
                    },
                )
                with (
                    patch("torch.cuda.graph", capture),
                    patch.object(torch.cuda.CUDAGraph, "replay", replay),
                    patch.object(torch.cuda.CUDAGraph, "reset", reset),
                    patch.object(qp._RangeReplay, "run", run),
                    patch.object(qp._RangeReplay, "close", close),
                    patch.object(
                        model_management,
                        "throw_exception_if_processing_interrupted",
                        cooperative_check,
                    ),
                ):
                    try:
                        tokens = placed.generate(
                            embeds=embeds,
                            max_length=2,
                            do_sample=False,
                            stop_tokens=[],
                            execution_dtype=torch.bfloat16,
                        )
                    except model_management.InterruptProcessingException:
                        assert case == "cooperative-setup-cancel"
                        assert counts["captures"] == counts["enqueue_attempts"] == 0
                        assert memory_reservations.quarantined(device) is None
                        emit(
                            "cooperative-cancel-caught", no_capture=True, no_replay=True
                        )
                    except ProbeReplayError as error:
                        assert case == "replay-exception"
                        assert memory_reservations.quarantined(device) is error
                        assert owners[0]().completion_error is error
                        emit(
                            "replay-error-retained",
                            traceback_tensors=traceback_inventory(error),
                        )
                    else:
                        assert case == "replayed-control" and len(tokens) == 2
                        emit("generated", tokens=tokens)
                    finally:
                        model_management.interrupt_current_processing(False)
                retained = case == "replay-exception"
                setup_cancel = case == "cooperative-setup-cancel"
                assert placement.replay_stats["live_graphs"] == int(retained)
                assert placement.replay_stats["captures"] == int(not setup_cancel)
                assert placement.replay_stats["setup_forwards"] == (
                    0 if setup_cancel else 2
                )
                assert placement.replay_stats["capture_failures"] == 0
                assert placement.replay_stats["replays"] == int(
                    case == "replayed-control"
                )
                emit("request-complete", product_stats=placement.replay_stats)
                del embeds, placed
            del placement, model
            if not retained:
                gc.collect()
                torch.cuda.synchronize(device)
            emit(
                "disposed",
                retained=retained,
                surviving_capture_outputs=surviving(),
                owner_alive=[ref() is not None for ref in owners],
                memory_allocated=torch.cuda.memory_allocated(device),
                memory_reserved=torch.cuda.memory_reserved(device),
            )
        assert counts == dict(
            captures=int(not setup_cancel),
            enqueue_attempts=int(not setup_cancel),
            native_replays=int(case == "replayed-control"),
            resets=int(case == "replayed-control"),
        )
        assert baseline is not None and after is not None
        if retained:
            owner = owners[0]()
            assert owner is not None and owner.graph is not None
            assert owner.input is owner.output and owner.caches is not None
            assert owner.saved_counters is not None and owner.retained_weights
            assert memory_reservations.quarantined(device) is owner.completion_error
            emit(
                "retained-until-process-exit",
                owner_tensors={
                    name: tensor_row(tensor)
                    for name, tensor in tensors(
                        {
                            name: getattr(owner, name)
                            for name in (
                                "input",
                                "output",
                                "caches",
                                "source",
                                "saved_counters",
                                "retained_weights",
                            )
                        }
                    )
                },
            )
        else:
            assert not surviving() and not any(ref() is not None for ref in owners)
        emit(
            "PASS",
            no_trim=True,
            limits="one owner; setup cancellation precedes capture; no post-capture cooperative poll exists; replay exceptions retain until process exit",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    if torch.cuda.device_count() != 0 or torch.cuda.is_available():
        raise RuntimeError("CPU preflight requires CUDA hidden in this interpreter")
    from dinkster_inference.cli_args import args as inference_args

    inference_args.cpu = True
    from tools.qwen_checkpoint_probe import checkpoint_inventory

    report = validate_files(args.checkpoint)
    report["inventory"] = checkpoint_inventory(args.checkpoint, capacity=6)
    report["status"] = "CPU files and headers only; no CUDA launch"
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
