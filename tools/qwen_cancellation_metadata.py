"""Metadata-only frozen payload for the separately approved shared launcher.

Importing this module does not import Torch or initialize a device. There is no
hardware CLI. run(case, emit) requires the shared child's claimed fresh process.
"""

import contextlib
import inspect
from pathlib import Path
import subprocess
import sys
import weakref
from unittest.mock import patch

CHECKPOINT = Path(
    "/home/kosin/comfy-vibe-station/lanes/work-2374-split-replay-20261228/Qwen3-0.6B"
)
CASES = ("replayed-control", "cooperative-setup-cancel", "replay-exception")
PRODUCT_PIN = "468c83568fa6cbcd0b0c5fd3f0d190df75511745"


class ProbeReplayError(RuntimeError):
    """Entered replay is uncertain even when injection precedes its native call."""


@contextlib.contextmanager
def observe(case, emit, device):
    """Observe product ownership without tensor operations or extra waits."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from dinkster_inference import model_management, qwen_placement as qp
    from tools.qwen_cancellation_probe import tensor_row, tensors, traceback_inventory

    if case not in CASES:
        raise ValueError("unknown cancellation case")
    state = dict(captures=0, enqueue_attempts=0, native_replays=0, resets=0)
    state.update(owner=None, before=None, after=None, reset_device=None, poll=None)
    outputs = []
    product_run, product_close = qp._RangeReplay.run, qp._RangeReplay.close
    native_graph, native_replay = torch.cuda.graph, torch.cuda.CUDAGraph.replay
    native_reset = torch.cuda.CUDAGraph.reset
    native_poll = model_management.throw_exception_if_processing_interrupted

    def live_outputs():
        return [
            dict(name=name, **row) for name, ref, row in outputs if ref() is not None
        ]

    def owner_row(owner):
        fields = (
            "input",
            "output",
            "caches",
            "source",
            "saved_counters",
            "retained_weights",
        )
        return dict(
            identity=id(owner),
            graph=None if owner.graph is None else id(owner.graph),
            stream=None if owner.stream is None else id(owner.stream),
            exception=None
            if owner.completion_error is None
            else id(owner.completion_error),
            host_indices=[cache.index for cache in owner.caches or ()],
            tensors={
                name: tensor_row(tensor)
                for name, tensor in tensors(
                    {name: getattr(owner, name) for name in fields}
                )
            },
            alias=owner.input is not None and owner.input is owner.output,
        )

    def breadcrumb(kind, **fields):
        owner = None if state["owner"] is None else state["owner"]()
        emit(
            kind,
            case=case,
            counts={
                key: state[key]
                for key in ("captures", "enqueue_attempts", "native_replays", "resets")
            },
            owner=None if owner is None else owner_row(owner),
            surviving_capture_outputs=live_outputs(),
            device_content_verified=False,
            **fields,
        )

    class CaptureInventory(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            for name, tensor in tensors(result, str(func)):
                outputs.append((name, weakref.ref(tensor), tensor_row(tensor)))
            return result

    @contextlib.contextmanager
    def capture(*args, **kwargs):
        breadcrumb("before-capture")
        with native_graph(*args, **kwargs) as graph, CaptureInventory():
            yield graph
        state["captures"] += 1
        breadcrumb("after-capture")

    def replay(graph):
        state["enqueue_attempts"] += 1
        owner = state["owner"]()
        assert owner.graph is graph and owner.input is owner.output
        assert [cache.index for cache in owner.caches] == state["before"]
        breadcrumb("before-first-enqueue")
        del owner
        if case == "replay-exception":
            del graph
            raise ProbeReplayError("injected replay method exception")
        native_replay(graph)
        state["native_replays"] += 1
        breadcrumb("after-native-replay")

    def reset(graph):
        assert case == "replayed-control", "no reset on cancellation or uncertainty"
        current = torch.cuda.current_device()
        breadcrumb(
            "before-owner-reset", current_device=current, owning_device=device.index
        )
        assert current == device.index, (
            "product reset must already own its device context"
        )
        native_reset(graph)
        state["resets"] += 1
        state["reset_device"] = current
        breadcrumb("after-owner-reset")

    def poll():
        if (
            case == "cooperative-setup-cancel"
            and model_management.processing_interrupted()
        ):
            frame = inspect.currentframe().f_back
            state["poll"] = dict(
                file=frame.f_code.co_filename,
                function=frame.f_code.co_name,
                line=frame.f_lineno,
            )
            del frame
            assert state["captures"] == state["enqueue_attempts"] == 0
            assert state["owner"]().graph is None
            breadcrumb("actual-cooperative-poll", location=state["poll"])
        return native_poll()

    def range_run(owner, embeds, caches, mask, positions):
        eligible = embeds.shape[:2] == (1, 1) and caches and caches[0].index > 0
        if not eligible:
            return product_run(owner, embeds, caches, mask, positions)
        assert state["owner"] is None, "only one eligible decode is permitted"
        state["owner"] = weakref.ref(owner)
        state["before"] = [cache.index for cache in caches]
        breadcrumb("before-setup")
        if case == "cooperative-setup-cancel":
            model_management.interrupt_current_processing(True)
        try:
            return product_run(owner, embeds, caches, mask, positions)
        finally:
            state["after"] = [cache.index for cache in caches]
            breadcrumb("range-return-or-exception")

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
            "retained_weights",
            "completion_error",
        )
        identities = [id(getattr(owner, name)) for name in fields]
        breadcrumb(
            "before-product-close",
            traceback_tensors=traceback_inventory(sys.exception()),
        )
        product_close(owner)
        if retained:
            assert identities == [id(getattr(owner, name)) for name in fields]
            assert state["resets"] == 0
        breadcrumb("after-product-close", retained=retained)

    with (
        patch("torch.cuda.graph", capture),
        patch.object(torch.cuda.CUDAGraph, "replay", replay),
        patch.object(torch.cuda.CUDAGraph, "reset", reset),
        patch.object(qp._RangeReplay, "run", range_run),
        patch.object(qp._RangeReplay, "close", close),
        patch.object(
            model_management, "throw_exception_if_processing_interrupted", poll
        ),
    ):
        yield state


def run(case, emit):
    """Run one case; uncertain owners remain in product quarantine until exit."""
    if case not in CASES:
        raise ValueError("unknown cancellation case")
    import torch
    from dinkster_inference import (
        memory_reservations,
        model_management,
        qwen_placement as qp,
    )
    from tools.qwen_cancellation_probe import (
        sha256,
        tensor_row,
        tensors,
        traceback_inventory,
        validate_files,
    )
    from tools.qwen_checkpoint_probe import checkpoint_inventory, load_checkpoint

    root = Path(__file__).resolve().parents[1]
    for helper in (validate_files, load_checkpoint):
        if Path(inspect.getfile(helper)).resolve().parents[1] != root:
            raise ValueError("payload imported a different local helper")
    product_root = Path(qp.__file__).resolve().parents[1]
    if product_root != root:
        pin = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=product_root, text=True
        ).strip()
        if pin != PRODUCT_PIN:
            raise ValueError(
                "separate product checkout must match the frozen composition"
            )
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
            ],
            cwd=product_root,
            check=True,
            capture_output=True,
        )
    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_allocator_backend() != "cudaMallocAsync"
    ):
        raise ValueError("requires one claimed visible owner and cudaMallocAsync")
    assert not model_management.processing_interrupted()
    provenance = validate_files(CHECKPOINT)
    provenance["observer_sha256"] = sha256(__file__)
    device = torch.device("cuda:0")
    emit("payload-start", case=case, provenance=provenance, product_pin=PRODUCT_PIN)
    inventory = checkpoint_inventory(CHECKPOINT, capacity=6)
    with torch.inference_mode(), torch.cuda.device(device):
        model = load_checkpoint(inventory)
        with qp.place_qwen_ranges(model, [device], 6, fixed_kv=True, replay=True) as (
            placed,
            placement,
        ):
            embeds = placed.get_input_embeddings()(
                torch.tensor([[3, 12, 5, 23]], device=device)
            )
            with observe(case, emit, device) as state:
                try:
                    tokens = placed.generate(
                        embeds=embeds,
                        max_length=2,
                        do_sample=False,
                        seed=42,
                        stop_tokens=[],
                        execution_dtype=torch.bfloat16,
                    )
                except model_management.InterruptProcessingException:
                    assert case == "cooperative-setup-cancel"
                    assert state["poll"] is not None
                except ProbeReplayError as error:
                    assert case == "replay-exception"
                    owner = state["owner"]()
                    assert memory_reservations.quarantined(device) is error
                    assert (
                        owner.completion_error is error
                        and error.__traceback__ is not None
                    )
                    assert (
                        owner.graph is not None
                        and owner.saved_counters
                        and owner.retained_weights
                    )
                    emit(
                        "uncertain-exception-retained",
                        exception_identity=id(error),
                        traceback_identity=id(error.__traceback__),
                    )
                else:
                    assert case == "replayed-control" and len(tokens) == 2
                    emit("generated", tokens=tokens)
                finally:
                    model_management.interrupt_current_processing(False)
            stats = placement.replay_stats.copy()
        # Placement's normal exit may detach Parameters. Quarantine must still
        # own the original storage and original exception, not only the wrapper.
        retained = case == "replay-exception"
        expected_capture = int(case != "cooperative-setup-cancel")
        expected_replay = int(case == "replayed-control")
        assert state["captures"] == expected_capture
        assert state["enqueue_attempts"] == expected_capture
        assert state["native_replays"] == state["resets"] == expected_replay
        assert (
            stats["captures"] == expected_capture
            and stats["setup_forwards"] == expected_capture * 2
        )
        assert stats["replays"] == expected_replay and stats["live_graphs"] == int(
            retained
        )
        assert state["before"] is not None and state["after"] is not None
        advance = [
            after - before for before, after in zip(state["before"], state["after"])
        ]
        assert advance == [expected_replay] * len(advance)
        if retained:
            owner = state["owner"]()
            assert owner is not None and owner.input is owner.output
            assert (
                owner.graph is not None
                and owner.retained_weights
                and owner.saved_counters
            )
            assert memory_reservations.quarantined(device) is owner.completion_error
            assert owner.completion_error.__traceback__ is not None
            emit(
                "retained-until-child-exit",
                graph_identity=id(owner.graph),
                exception_identity=id(owner.completion_error),
                traceback_identity=id(owner.completion_error.__traceback__),
                tensors={
                    name: tensor_row(tensor)
                    for name, tensor in tensors(
                        {
                            field: getattr(owner, field)
                            for field in (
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
                traceback_tensors=traceback_inventory(owner.completion_error),
                device_content_verified=False,
            )
        else:
            assert memory_reservations.quarantined(device) is None
        emit(
            "result",
            case=case,
            captures=state["captures"],
            setup_forwards=stats["setup_forwards"],
            enqueue_attempts=state["enqueue_attempts"],
            native_replays=state["native_replays"],
            resets=state["resets"],
            host_kv_advance=advance,
            device_content_verified=False,
            owning_device=device.index,
            reset_device=state["reset_device"],
            retained_until_exit=retained,
            product_stats=stats,
        )
