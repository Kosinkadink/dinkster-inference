"""Actual Qwen forwards must preserve outputs and KV across resident ranges."""

import asyncio
import contextlib
import contextvars
import copy
import gc
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.block_placement import PlacementRefused
from dinkster_inference.qwen_placement import QwenRanges, place_qwen_ranges
from tools.qwen_checkpoint_probe import (
    checkpoint_inventory,
    cpu_forward_check,
    load_checkpoint,
    smoke_checkpoint,
)
from tools.qwen_range_probe import check_ranges

A, B = torch.device("cpu", 0), torch.device("cpu", 1)


@pytest.fixture
def model():
    torch.set_num_threads(1)
    with smoke_checkpoint() as directory:
        yield load_checkpoint(checkpoint_inventory(directory, capacity=16))


def test_range_evidence_matches_independent_full_forward(model):
    expected = cpu_forward_check(model, [3, 12, 5, 23])["tokens"]
    result = check_ranges(model, [3, 12, 5, 23], [A, B], counts=[2, 1])
    assert result["split"]["tokens"] == expected
    assert result["split"]["cache_positions"] == [[4, 4, 4], [5, 5, 5], [6, 6, 6]]
    assert result["teacher_forced_max_abs"] < 1e-6
    assert not result["performance_measured"]


@pytest.mark.parametrize("tied", [False, True])
def test_checkpoint_generation_has_one_weight_owner_and_detaches(tied):
    torch.set_num_threads(1)
    with smoke_checkpoint(tied=tied) as directory:
        inventory = checkpoint_inventory(directory, capacity=16)
        model = load_checkpoint(inventory)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    prompt = [3, 11, 5, 23]
    reference = cpu_forward_check(model, prompt)
    # Independent fixture arithmetic: one embedding, one final norm, and an
    # additional vocab projection only for untied checkpoints.
    embedding, norm = 67 * 32 * 4, 32 * 4
    layer = (2 * 32 + 2 * 128 + 32 * (256 + 128 + 128) + 256 * 32 + 3 * 32 * 48) * 4
    kv = 2 * 16 * 128 * 4
    assert (
        inventory["outside_layer_weight_bytes"] == embedding * (1 if tied else 2) + norm
    )
    for devices, counts, owner in (
        ([A], [3], A),
        ([A, B], [1, 2], A),
        ([A, B], [0, 3], A),
        ([A, B], [2, 1], B),
    ):
        head_owner = owner if tied else devices[-1]
        outside = [
            (embedding if rank == owner else 0)
            + ((norm + (0 if tied else embedding)) if rank == head_owner else 0)
            for rank in devices
        ]
        room = [extra + count * (layer + kv) for extra, count in zip(outside, counts)]
        with place_qwen_ranges(
            model, devices, 16, counts=counts, embedding_device=owner, room=room
        ) as (placed, placement):
            assert placement.head_device == head_owner
            assert placement.outside_bytes == outside
            assert (
                sum(
                    value.numel() * value.element_size()
                    for group in placement.groups
                    for value in group.parameters()
                )
                == inventory["weight_bytes"]
            )
            assert placed.get_input_embeddings() is model.get_input_embeddings()
            assert hasattr(placement, "lm_head") == (not tied)
            assert cpu_forward_check(placed, prompt)["tokens"] == reference["tokens"]
            with torch.inference_mode():
                for ids in (prompt, [3], [3, 12, 5, 23, 9]):
                    tokens = torch.tensor([ids])
                    torch.testing.assert_close(
                        placed.logits(placed(tokens)[0]), model.logits(model(tokens)[0])
                    )
        assert not placement.active
        with pytest.raises(PlacementRefused, match="execution scope"):
            placed(torch.tensor([[3]]))
    with pytest.raises(RuntimeError, match="interrupted generation"):
        with place_qwen_ranges(model, [A, B], 16, counts=[1, 2]) as (_, placement):
            raise RuntimeError("interrupted generation")
    assert not placement.active
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert model.state_dict().keys() == original.keys()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, original[name], rtol=0, atol=0)
    assert cpu_forward_check(model, prompt)["tokens"] == reference["tokens"]
    if tied:
        with pytest.raises(PlacementRefused, match="share one device owner"):
            QwenRanges(model, [A, B], 16, embedding_device=A, head_device=B)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("policy", ["counts", "shares", "automatic"])
def test_asymmetric_ranges_keep_outputs_kv_and_real_boundary_copies(model, policy):
    reference = cpu_forward_check(model, [3, 11, 5, 23])
    # Independently count the fixture's two norm vectors, Q/K norms, attention,
    # MLP and layer-local KV. The first owner gets exactly one layer, not half.
    layer = (2 * 32 + 2 * 128 + 32 * (256 + 128 + 128) + 256 * 32 + 3 * 32 * 48) * 4
    kv = 2 * 1 * 16 * 1 * 128 * 4
    embedding, head_and_norm = 67 * 32 * 4, (67 * 32 + 32) * 4
    options = {
        "room": [head_and_norm + layer + kv, embedding + 2 * (layer + kv)],
        "embedding_device": B,
        "head_device": A,
    }
    if policy == "counts":
        options["counts"] = [1, 2]
    elif policy == "shares":
        options["shares"] = [1, 2]
    with place_qwen_ranges(model, [A, B], 16, **options) as (placed, placement):
        assert [(span.first, span.last) for span in placement.spans] == [(0, 1), (1, 3)]
        actual = cpu_forward_check(placed, [3, 11, 5, 23])
        assert actual["tokens"] == reference["tokens"]
        assert actual["cache_positions"] == [6, 6, 6]
        for prompt in ([3], [3, 12, 5, 23]):
            assert (
                cpu_forward_check(placed, prompt)["tokens"]
                == cpu_forward_check(model, prompt)["tokens"]
            )
        with torch.inference_mode():
            ids = torch.tensor([[3, 11, 5, 23]])
            caches = placed.init_kv_cache(1, 16, torch.device("cpu"), torch.float32)
            pointers = [(key.data_ptr(), value.data_ptr()) for key, value, _ in caches]
            expected_owners = [A, B, B]
            for token in (None, 9, 24, 5):
                if token is not None:
                    ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
                expected = model.logits(model(ids)[0])
                input_ids = ids if token is None else torch.tensor([[token]])
                seen = []
                hooks = [
                    model.model.embed_tokens.register_forward_hook(
                        lambda _m, _a, out: seen.append(out.data_ptr())
                    ),
                    model.model.layers[0].register_forward_pre_hook(
                        lambda _m, _a, kw: seen.append(kw["x"].data_ptr()),
                        with_kwargs=True,
                    ),
                ]
                hooks.append(
                    model.model.layers[1].register_forward_pre_hook(
                        lambda _m, _a, kw: seen.append(kw["x"].data_ptr()),
                        with_kwargs=True,
                    )
                )
                try:
                    hidden, _, caches = placed(input_ids, past_key_values=caches)
                finally:
                    for hook in hooks:
                        hook.remove()
                torch.testing.assert_close(placed.logits(hidden), expected)
                assert seen[0] != seen[1] and seen[1] != seen[2]
                assert [
                    (key.data_ptr(), value.data_ptr()) for key, value, _ in caches
                ] == pointers
                assert [index for _, _, index in caches] == [ids.shape[1]] * 3
                assert all(
                    key.device.type == owner.type and value.device.type == owner.type
                    for (key, value, _), owner in zip(caches, expected_owners)
                )
        transfers = placement.describe()["transfers"]
        assert {
            row["source"] + "->" + row["target"]
            for row in transfers
            if row["kind"] == "hidden"
        } == {"cpu:0->cpu:1", "cpu:1->cpu:0"}
        assert sum(row["bytes"] for row in transfers if row["kind"] == "hidden") > 0
    assert cpu_forward_check(model, [3, 11, 5, 23])["tokens"] == reference["tokens"]
    with pytest.raises(PlacementRefused, match="execution scope"):
        placed(torch.tensor([[3]]))


def test_single_device_is_unchanged_and_can_hold_only_embedding_or_head_on_an_empty_rank(
    model,
):
    expected = cpu_forward_check(model, [3, 12, 5, 23])["tokens"]
    with place_qwen_ranges(model, [torch.device("cpu")], 16) as (placed, placement):
        assert cpu_forward_check(placed, [3, 12, 5, 23])["tokens"] == expected
        assert placement.describe()["transfers"] == []
    # Zero layers on the embedding/head owner still requires two real boundaries.
    with place_qwen_ranges(
        model, [A, B], 16, counts=[0, 3], embedding_device=A, head_device=A
    ) as (placed, _):
        assert cpu_forward_check(placed, [3, 12, 5, 23])["tokens"] == expected


def test_streamed_plan_and_invalid_kv_are_refused_before_execution(model, monkeypatch):
    from dinkster_inference import memory_reservations

    assert not torch.cuda.is_initialized()
    # CPU stand-in room: explicit caps cannot bypass a real capacity query.
    with monkeypatch.context() as controls:
        controls.setattr(memory_reservations, "unreserved", lambda *a, **k: 10**10)
        with pytest.raises(PlacementRefused, match="shared Qwen weight staging"):
            QwenRanges(model, ["cuda:0", "cuda:1"], 16, room=[90000, 90000])
    assert not torch.cuda.is_initialized()
    with place_qwen_ranges(model, [A, B], 16, counts=[1, 2]) as (placed, _):
        caches = placed.init_kv_cache(1, 16, torch.device("cpu"), torch.float32)
        caches[1] = (*caches[1][:2], 1)
        with (
            torch.inference_mode(),
            pytest.raises(PlacementRefused, match="positions must agree"),
        ):
            placed(torch.tensor([[3]]), past_key_values=caches)
        assert caches[0][2] == 0
        with pytest.raises(PlacementRefused, match="planned batch, KV capacity"):
            placed.init_kv_cache(1, 17, torch.device("cpu"), torch.float32)


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("devices", [["cpu"], [A, B]])
def test_opt_in_fixed_kv_preserves_public_generation_and_cpu_fallback(
    model, monkeypatch, sample, devices
):
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    # Exercise actual FixedKV eager math on CPU with a reference for the CUDA-only
    # flash operation. This is a cache/generation contract check, not graph proof.
    def flash_reference(query, key, value, seqlen):
        length = int(seqlen[0])
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2),
            key[:, :length].transpose(1, 2),
            value[:, :length].transpose(1, 2),
            enable_gqa=True,
        ).transpose(1, 2)

    monkeypatch.setattr(
        llama.comfy_kitchen, "flash_attention_decode_is_available", lambda device: True
    )
    monkeypatch.setattr(llama.comfy_kitchen, "flash_attention_decode", flash_reference)
    prompts = ([3, 11, 5, 23], [3], [3, 12, 5, 23], [3, 11, 5, 23])
    results = []
    for options in ({}, {"fixed_kv": True}, {"fixed_kv": True, "replay": True}):
        runs = []
        with place_qwen_ranges(model, devices, 16, **options) as (placed, placement):
            with torch.inference_mode():
                for prompt in prompts:
                    callbacks = []

                    def report(tokens):
                        callbacks.append(list(tokens))
                        # Leave and re-enter the opt-in path during a request.
                        placement.replay_enabled = len(tokens) != 1

                    with stream_generated_tokens(report):
                        generated = placed.generate(
                            embeds=placed.get_input_embeddings()(
                                torch.tensor([prompt])
                            ),
                            do_sample=sample,
                            seed=2374,
                            max_length=4,
                            stop_tokens=[],
                            execution_dtype=model.dtype,
                        )
                    assert callbacks == [generated[: step + 1] for step in range(4)]
                    runs.append(generated)
                if options.get("fixed_kv"):
                    assert cpu_forward_check(placed, list(prompts[0]))[
                        "cache_positions"
                    ] == [6, 6, 6]
            evidence = placement.describe()["replay"]
            assert (
                evidence["captures"]
                == evidence["replays"]
                == evidence["live_graphs"]
                == 0
            )
            if options.get("replay"):
                assert evidence["fallbacks"]["requires one resident CUDA owner"] > 0
        results.append(runs)
        with (
            torch.inference_mode(),
            pytest.raises(PlacementRefused, match="loaded|scope"),
        ):
            placed.generate(
                embeds=model.get_input_embeddings()(torch.tensor([[3]])),
                do_sample=False,
                max_length=1,
                execution_dtype=model.dtype,
            )
    assert results[0] == results[1] == results[2]
    assert not model.model.fixed_kv
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("outer", [False, True])
def test_admission_owns_shared_source_through_generation_failure_and_reuse(
    monkeypatch, tied, outer
):
    from dinkster_inference import memory_reservations as reservations, model_management
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    torch.set_num_threads(1)
    with smoke_checkpoint(tied=tied) as directory:
        model = load_checkpoint(checkpoint_inventory(directory, capacity=16))
    monkeypatch.setattr(model_management, "minimum_inference_memory", lambda: 17)
    monkeypatch.setattr(model_management, "extra_reserved_memory", lambda: 0)
    prompt = torch.tensor([[3, 11, 5, 23]])

    def generate(placed):
        with torch.inference_mode():
            return placed.generate(
                embeds=placed.get_input_embeddings()(prompt),
                do_sample=False,
                max_length=4,
                stop_tokens=[],
                execution_dtype=model.dtype,
            )

    expected = generate(model)
    cpu = torch.device("cpu")
    # Independent fixture arithmetic: each rank owns KV and counters, only
    # the embedding owner owns a tied vocabulary matrix.
    layer = (2 * 32 + 2 * 128 + 32 * (256 + 128 + 128) + 256 * 32 + 3 * 32 * 48) * 4
    embedding, norm, kv = 67 * 32 * 4, 32 * 4, 2 * 16 * 128 * 4
    expected_weights = [
        layer + embedding + (norm if tied else 0),
        2 * layer + (0 if tied else embedding + norm),
    ]
    expected_working = [kv + 12 + 31, 2 * kv + 12 + 73]
    # A shallow source with a different core still shares the actual layers.
    alias = copy.copy(model)
    alias._modules = dict(model._modules)
    alias.model = copy.copy(model.model)
    alias.model._modules = dict(model.model._modules)

    def competing_placement(source):
        with place_qwen_ranges(source, [A, B], 16, counts=[2, 1]):
            pytest.fail("overlapping placements of shared layers must be refused")

    with reservations.job() if outer else contextlib.nullcontext() as owner:
        for failed_scope in (True, False):
            try:
                with place_qwen_ranges(
                    model,
                    [A, B],
                    16,
                    counts=[1, 2],
                    fixed_kv=True,
                    replay=True,
                    workspace=[31, 73],
                ) as (placed, placement):
                    job = reservations.current()
                    assert job is not None and (not outer or job is owner)
                    memory = placement.describe()["memory"]
                    assert [row["weight_bytes"] for row in memory] == expected_weights
                    assert [row["working_bytes"] for row in memory] == expected_working
                    assert job.working[cpu] == sum(expected_working)
                    assert sum(job.weights[cpu].values()) == sum(expected_weights)
                    assert contextvars.Context().run(reservations.reserved, cpu) == sum(
                        expected_working
                    )
                    for source in (model, alias):
                        with pytest.raises(reservations.AdmissionRefused) as refused:
                            contextvars.Context().run(competing_placement, source)
                        assert refused.value.reason == reservations.MODEL_IN_USE
                    with pytest.raises(reservations.AdmissionRefused):
                        competing_placement(model)

                    def callback(_tokens):
                        assert reservations.current() is job
                        assert all(
                            patcher.model in job.running
                            for patcher in placement.patchers
                        )
                        raise RuntimeError("callback failed")

                    with (
                        stream_generated_tokens(callback),
                        pytest.raises(RuntimeError, match="callback failed"),
                    ):
                        generate(placed)
                    assert placement._request.get() is None
                    assert generate(placed) == expected
                    if failed_scope:
                        # The error must also unwind the placement and its job.
                        with stream_generated_tokens(callback):
                            generate(placed)
            except RuntimeError as error:
                assert failed_scope and str(error) == "callback failed"
            assert not placement.active and placement._request.get() is None
            assert placement.describe()["replay"]["live_graphs"] == 0
            assert not any(job.still_runs(model) for model in job.running)
            assert not job.alone
            assert all(
                patcher not in model_management.loaded_models()
                for patcher in placement.patchers
            )
            assert all(
                parameter.device.type == "cpu" for parameter in model.parameters()
            )
            assert reservations.current() is owner
            if outer:
                # A job's admitted high-water mark lasts until its outer scope ends.
                assert owner.working[cpu] == sum(expected_working)
        assert generate(model) == expected
    assert reservations.current() is None
    assert contextvars.Context().run(reservations.reserved, cpu) == 0
    assert not torch.cuda.is_initialized()


def test_asymmetric_device_admission_is_atomic_and_room_only_caps(model, monkeypatch):
    from dinkster_inference import memory_reservations as reservations, model_management

    # Fake device capacities only. Tensors stay on CPU and loading is stopped
    # before it can touch CUDA; the real admission API still checks both shares.
    devices = [torch.device("cuda", 0), torch.device("cuda", 1)]
    capacity = 10**7
    monkeypatch.setattr(model_management, "minimum_inference_memory", lambda: 17)
    monkeypatch.setattr(model_management, "extra_reserved_memory", lambda: 0)
    monkeypatch.setattr(model_management, "get_free_memory", lambda device: capacity)
    monkeypatch.setattr(model_management, "get_total_memory", lambda device: capacity)
    monkeypatch.setattr(model_management, "current_loaded_models", [])
    layer = (2 * 32 + 2 * 128 + 32 * (256 + 128 + 128) + 256 * 32 + 3 * 32 * 48) * 4
    embedding, norm, kv = 67 * 32 * 4, 32 * 4, 2 * 16 * 128 * 4
    weights = [layer + embedding, 2 * layer + embedding + norm]
    working = [kv + 12 + 31, 2 * kv + 12 + 73]
    required = [weight + work for weight, work in zip(weights, working)]
    options = dict(
        counts=[1, 2], fixed_kv=True, replay=True, workspace=[31, 73], room=[10**12] * 2
    )

    def load(patchers, **kwargs):
        for device, expected in zip(devices, required):
            assert contextvars.Context().run(reservations.reserved, device) == expected
        assert [patcher.model_size() for patcher in patchers] == weights
        raise RuntimeError("stopped before CUDA load")

    monkeypatch.setattr(model_management, "load_models_gpu", load)
    with pytest.raises(RuntimeError, match="stopped before CUDA load"):
        with place_qwen_ranges(model, devices, 16, **options):
            pytest.fail("the CPU control must stop before device execution")
    assert all(reservations.reserved(device) == 0 for device in devices)

    competitor = contextvars.Context()
    held = contextlib.ExitStack()
    try:
        other = competitor.run(held.enter_context, reservations.job())
        # An explicit huge room cannot spend this claim during planning.
        competitor.run(other.place, working={devices[1]: capacity - required[1] + 1})
        with pytest.raises(PlacementRefused):
            with place_qwen_ranges(model, devices, 16, **options):
                pytest.fail("room must not override another job's reservation")
    finally:
        competitor.run(held.close)

    # Admit a competitor after planning, just before the actual atomic place.
    original_place = reservations.MemoryJob.place
    held = contextlib.ExitStack()
    try:
        other = competitor.run(held.enter_context, reservations.job())

        def race(job, **kwargs):
            if kwargs.get("weights"):
                competitor.run(
                    original_place,
                    other,
                    working={devices[1]: capacity - required[1] + 1},
                )
            return original_place(job, **kwargs)

        monkeypatch.setattr(reservations.MemoryJob, "place", race)
        with reservations.job() as owner:
            owner.place(working={devices[0]: 7})
            with pytest.raises(reservations.AdmissionRefused) as refused:
                with place_qwen_ranges(model, devices, 16, **options):
                    pytest.fail("a failed second share must refuse the whole placement")
            assert refused.value.reason == reservations.PLACEMENT
            assert refused.value.device == devices[1] and refused.value.temporary
            assert owner.working == {devices[0]: 7}
            assert all(not weights for weights in owner.weights.values())
            assert not any(owner.still_runs(model) for model in owner.running)
            assert not owner.alone
    finally:
        competitor.run(held.close)
    assert all(reservations.reserved(device) == 0 for device in devices)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "order", ["capture-first", "trim-first", "capture-error", "capture-cancel"]
)
def test_qwen_capture_excludes_device_trim_and_releases_for_retry(monkeypatch, order):
    from dinkster_inference import graph_memory
    from dinkster_inference import memory_reservations as reservations
    from dinkster_inference import qwen_placement
    from dinkster_inference.text_encoders.llama import FixedKV

    device, other = torch.device("cuda", 0), torch.device("cuda", 1)
    entered, release = threading.Event(), threading.Event()
    errors, results, graphs = [], [], []
    active = False
    attempt = 0
    failure = (
        asyncio.CancelledError("cancelled capture")
        if order == "capture-cancel"
        else RuntimeError("failed capture")
    )
    stats = dict(
        captures=0,
        replays=0,
        live_graphs=0,
        capture_failures=0,
        setup_forwards=0,
        warmup_seconds=0.0,
        capture_seconds=0.0,
        captures_by_device={},
        replays_by_device={},
        fallbacks={},
    )
    placement = SimpleNamespace(replay_enabled=True, replay_stats=stats)
    cache = FixedKV(
        torch.zeros(1, 4, 2), torch.zeros(1, 4, 2), 1, torch.tensor(0), torch.tensor(1)
    )
    embeds = torch.ones(1, 1, 2, dtype=torch.bfloat16)

    class Stream:
        def synchronize(self):
            pass

        def wait_stream(self, stream):
            pass

    class Graph:
        def __init__(self):
            self.resets = self.replays = 0
            graphs.append(self)

        def reset(self):
            self.resets += 1

        def replay(self):
            self.replays += 1
            cache.prepare(1)

    @contextlib.contextmanager
    def capture(graph, **kwargs):
        nonlocal active
        # The fence must cover capture_begin and capture_end, not only forward.
        assert not reservations.idle_for_pool_trim(device)
        active = True
        try:
            if attempt == 0:
                entered.set()
                assert release.wait(5)
            yield
        finally:
            assert not reservations.idle_for_pool_trim(device)
            active = False

    def view(*args, **kwargs):
        cache.prepare(1)
        if active and attempt == 0 and order in ("capture-error", "capture-cancel"):
            raise failure
        return (kwargs["embeds"] + 2,)

    module = torch.nn.Module()
    module.forward = view
    view = module
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(
        reservations.MemoryJob, "queues_on", lambda self, *streams: None
    )
    monkeypatch.setattr(args, "disable_cuda_graphs", False)
    span = SimpleNamespace(first=0, device=device)

    def run():
        try:
            with reservations.job(), torch.inference_mode():
                request = qwen_placement._StepReplay(placement)
                try:
                    results.append(
                        request.run_range(span, view, embeds, [cache], None, None)
                    )
                finally:
                    request.close()
        except BaseException as error:
            errors.append(error)

    def other_device_progresses():
        with reservations.LOCK:
            with reservations.pool_trim(other) as admitted:
                assert admitted
        with reservations.cuda_graph_capture(other):
            pass

    worker = threading.Thread(target=run)
    try:
        if order == "trim-first":
            with reservations.LOCK:
                scope = reservations.pool_trim(device)
                assert scope.__enter__()
            try:
                worker.start()
                worker.join(5)
                assert not worker.is_alive(), "capture waited for a native trim"
                assert not entered.is_set()
                assert len(errors) == 1 and not results
                refusal = errors[0]
                assert isinstance(refusal, reservations.AdmissionRefused)
                assert refusal.reason == reservations.DEVICE_IN_USE
                assert refusal.device == device and refusal.temporary
                assert stats["capture_failures"] == 0
                other_device_progresses()
            finally:
                with reservations.LOCK:
                    scope.__exit__(None, None, None)
        else:
            worker.start()
            assert entered.wait(5), errors
            with reservations.LOCK:
                with reservations.pool_trim(device) as admitted:
                    assert not admitted
            other_device_progresses()
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    expected_errors = (
        [refusal] if order == "trim-first" else [failure] if order in ("capture-error", "capture-cancel") else []
    )
    assert errors == expected_errors
    assert stats["live_graphs"] == 0
    if order in ("capture-error", "capture-cancel"):
        assert reservations.quarantined(device) is failure
        assert reservations.quarantined(other) is None
        assert graphs[0].resets == graphs[0].replays == 0
        assert cache.index == 1
        other_device_progresses()
        assert not torch.cuda.is_initialized()
        return
    assert all(graph.resets == 1 for graph in graphs)
    assert cache.index == (2 if order == "capture-first" else 1)
    assert cache.seqlen.item() == cache.index
    with reservations.LOCK:
        with reservations.pool_trim(device) as admitted:
            assert admitted
    # A new request can capture and replay on the same device after every exit.
    attempt = 1
    run()
    assert errors == expected_errors
    torch.testing.assert_close(results[-1][0], embeds + 2)
    assert stats["captures"] == (2 if order == "capture-first" else 1)
    assert stats["replays"] == stats["captures"]
    assert stats["live_graphs"] == 0
    assert all(graph.resets == 1 for graph in graphs)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("enqueue,winner", [
    (0, "replay"), (1, "replay"), (0, "trim"), (1, "trim"),
    (0, "capture-exit"), (0, "capture-cancel"),
    (0, "enqueue-error"), (1, "enqueue-error"),
    (0, "enqueue-cancel"), (1, "enqueue-cancel"),
])
def test_range_first_and_later_replay_exclude_trim(monkeypatch, enqueue, winner):
    from dinkster_inference import graph_memory
    from dinkster_inference import memory_reservations as reservations
    from dinkster_inference import memory_management
    from dinkster_inference import qwen_placement
    from dinkster_inference.text_encoders.llama import FixedKV

    device, other = torch.device("cuda", 0), torch.device("cuda", 1)
    entered, release = threading.Event(), threading.Event()
    errors, results, graphs = [], [], []
    contexts = []
    failure = (asyncio.CancelledError("cancelled enqueue") if "cancel" in winner
               else RuntimeError("failed enqueue"))
    stats = dict(captures=0, replays=0, live_graphs=0, capture_failures=0,
                 setup_forwards=0, warmup_seconds=0.0, capture_seconds=0.0,
                 captures_by_device={}, replays_by_device={}, fallbacks={})
    placement = SimpleNamespace(replay_enabled=True, replay_stats=stats)
    cache = FixedKV(torch.zeros(1, 5, 2), torch.zeros(1, 5, 2),
                    1, torch.tensor(0), torch.tensor(1))
    embeds = torch.ones(1, 1, 2, dtype=torch.bfloat16)

    class Stream:
        def synchronize(self):
            pass

        def wait_stream(self, stream):
            pass

    class Graph:
        def __init__(self):
            self.resets = self.replays = 0
            graphs.append(self)

        def reset(self):
            self.resets += 1

        def replay(self):
            # A replay submission, including the first after capture, must
            # exclude target trim until the enqueue has returned.
            assert not reservations.idle_for_pool_trim(device)
            if self.replays == enqueue and winner in (
                "replay", "enqueue-error", "enqueue-cancel"
            ):
                entered.set()
                assert release.wait(5)
                if winner != "replay":
                    raise failure
            self.replays += 1
            cache.prepare(1)

    @contextlib.contextmanager
    def capture(*args, **kwargs):
        assert not reservations.idle_for_pool_trim(device)
        yield
        assert not reservations.idle_for_pool_trim(device)

    capture_submission = reservations.cuda_graph_capture
    submission = reservations.cuda_graph_replay
    attempts = 0

    @contextlib.contextmanager
    def capture_scope(target):
        with capture_submission(target):
            yield
        # Pause after the real shared capture exclusion has ended, before
        # the owner can enqueue its first replay. A new trim must still lose.
        if winner in ("capture-exit", "capture-cancel"):
            entered.set()
            assert release.wait(5)
            if winner == "capture-cancel":
                raise failure

    @contextlib.contextmanager
    def replay_scope(target):
        nonlocal attempts
        attempt = attempts
        attempts += 1
        if attempt == enqueue and winner == "trim":
            entered.set()
            assert release.wait(5)
        with submission(target):
            yield

    def view(*args, **kwargs):
        cache.prepare(1)
        return (kwargs["embeds"] + 2,)

    module = torch.nn.Module()
    module.forward = view
    view = module
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(reservations, "cuda_graph_capture", capture_scope)
    monkeypatch.setattr(reservations, "cuda_graph_replay", replay_scope)
    monkeypatch.setattr(reservations.MemoryJob, "queues_on", lambda self, *streams: None)
    monkeypatch.setattr(memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)

    def run():
        try:
            with reservations.job(), torch.inference_mode():
                reservations.use_devices([device])
                contexts.append(contextvars.copy_context())
                request = qwen_placement._StepReplay(placement)
                try:
                    for _ in range(enqueue + 1):
                        results.append(request.run_range(
                            SimpleNamespace(first=0, device=device), view,
                            embeds, [cache], None, None))
                finally:
                    request.close()
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=run)
    try:
        worker.start()
        assert entered.wait(5), errors
        with reservations.LOCK:
            # Foreign jobs already lose to device ownership. Pressure work
            # inheriting this job needs the submission fence as well.
            assert not reservations.idle_for_pool_trim(device)
            target_trim = reservations.pool_trim(device)
            admitted = contexts[0].run(target_trim.__enter__)
        try:
            assert admitted == (winner == "trim")
            with reservations.LOCK:
                with reservations.pool_trim(other) as other_admitted:
                    assert other_admitted
            if winner == "trim":
                release.set()
                worker.join(5)
                assert not worker.is_alive(), "replay waited for trim"
        finally:
            with reservations.LOCK:
                target_trim.__exit__(None, None, None)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    completed = enqueue + (winner in ("replay", "capture-exit"))
    assert len(results) == completed
    expected_captures = 0 if winner == "capture-cancel" or (winner == "trim" and enqueue == 0) else 1
    assert stats["replays"] == completed and stats["captures"] == expected_captures
    assert cache.index == 1 + completed
    if winner != "capture-cancel":
        assert cache.seqlen.item() == cache.index
    for result in results:
        torch.testing.assert_close(result[0], embeds + 2)
    if winner == "trim":
        assert len(errors) == 1
        assert isinstance(errors[0], reservations.AdmissionRefused)
        assert errors[0].reason == reservations.DEVICE_IN_USE
        if enqueue == 0:
            assert not graphs and stats["setup_forwards"] == 0
    elif winner in ("capture-cancel", "enqueue-error", "enqueue-cancel"):
        assert errors == [failure]
    else:
        assert not errors
    retained = winner in ("capture-cancel", "enqueue-error", "enqueue-cancel")
    assert stats["live_graphs"] == (expected_captures if retained else 0)
    assert all(graph.resets == (0 if retained else 1) for graph in graphs)
    assert sum(graph.replays for graph in graphs) == completed
    assert reservations.quarantined(device) is (failure if retained else None)
    assert reservations.quarantined(other) is None
    with reservations.LOCK:
        with reservations.pool_trim(device) as admitted:
            assert admitted is not retained
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("failure_at", [
    "warmup-sync", "capture-sync", "close-setup", "close-current",
    "copy", "enqueue", "reset",
])
def test_unproven_replay_retains_storage_and_only_quarantines_its_device(monkeypatch, failure_at):
    from dinkster_inference import graph_memory, memory_reservations as reservations, qwen_placement
    from dinkster_inference.text_encoders.llama import FixedKV

    device, neighbor = torch.device("cuda:0"), torch.device("cuda:1")
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    failure = RuntimeError("completion is unknown")
    stats = dict(captures=0, replays=0, live_graphs=0, capture_failures=0,
                 setup_forwards=0, warmup_seconds=0.0, capture_seconds=0.0,
                 captures_by_device={}, replays_by_device={}, fallbacks={})
    placement = SimpleNamespace(replay_enabled=True, replay_stats=stats)
    cache = FixedKV(torch.zeros(1, 5, 2), torch.zeros(1, 5, 2),
                    1, torch.tensor(0), torch.tensor(1))
    embeds = torch.ones(1, 1, 2, dtype=torch.bfloat16)
    graphs, inputs, waits = [], [], []
    closing = False
    faulted = False

    def fail():
        nonlocal faulted
        faulted = True
        raise failure

    class Stream:
        def __init__(self, setup):
            self.setup, self.waits = setup, 0

        def synchronize(self):
            self.waits += 1
            waits.append((self.setup, self.waits))
            if ((self.setup and self.waits == 1 and failure_at == "warmup-sync")
                    or (self.setup and self.waits == 2 and failure_at == "capture-sync")
                    or (closing and failure_at == ("close-setup" if self.setup else "close-current"))):
                fail()

        def wait_stream(self, stream):
            pass

    setup_stream, current_stream = Stream(True), Stream(False)

    class Graph:
        def __init__(self):
            self.resets = self.launches = 0
            graphs.append(self)

        def reset(self):
            self.resets += 1
            if failure_at == "reset":
                fail()

        def replay(self):
            self.launches += 1
            cache.prepare(1)
            if failure_at == "enqueue":
                fail()

    view = torch.nn.Module()
    view.register_parameter("weight", torch.nn.Parameter(torch.tensor([7.0])))
    weight_pointer = view.weight.data_ptr()

    def forward(*args, **kwargs):
        inputs.append(kwargs["embeds"])
        cache.prepare(1)
        return (kwargs["embeds"],)

    view.forward = forward
    copy_ = torch.Tensor.copy_

    def copy_tensor(target, source, *args, **kwargs):
        assert not faulted, "cleanup submitted a counter restore after unknown completion"
        if failure_at == "copy" and stats["captures"] and target is inputs[0]:
            fail()
        return copy_(target, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_tensor)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: setup_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: current_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(reservations.MemoryJob, "queues_on", lambda self, *streams: None)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)

    request = qwen_placement._StepReplay(placement)
    with reservations.job(), torch.inference_mode(), pytest.raises(RuntimeError) as raised:
        try:
            request.run_range(SimpleNamespace(first=0, device=device), view,
                              embeds, [cache], None, None)
        finally:
            closing = True
            request.close()
    assert raised.value is failure
    assert reservations.quarantined(device) is failure
    assert reservations.quarantined(neighbor) is None
    assert len(graph_memory._QUARANTINED) == 1
    state, devices, error, (_, owned) = graph_memory._QUARANTINED[0]
    assert devices == {device} and error is failure
    owner = owned[0]
    assert owner.source is embeds and owner.caches == (cache,)
    assert owner.stream is setup_stream and owner.saved_counters is not None
    assert owner.input is inputs[0]
    assert owner.graph is (graphs[0] if graphs else None)
    assert sum(graph.resets for graph in graphs) == (failure_at == "reset")
    assert sum(graph.launches for graph in graphs) == (failure_at in ("close-setup", "close-current", "enqueue", "reset"))
    assert stats["replays"] == (failure_at in ("close-setup", "close-current", "reset"))
    assert cache.index == 1 + stats["replays"]
    assert not stats["fallbacks"]
    before = list(waits)
    owner.close()
    assert waits == before
    view.weight.data = torch.tensor([13.0])
    assert owner.retained_weights[0].data_ptr() == weight_pointer
    assert owner.retained_weights[0].item() == 7.0
    # Retention must survive the request and error traceback, not depend on them.
    reference = weakref.ref(owner)
    failure.__traceback__ = None
    del owner, request, owned, state, raised
    gc.collect()
    assert reference() is not None and reference().input is inputs[0]
    with pytest.raises(reservations.AdmissionRefused) as refused:
        with reservations.cuda_graph_replay(device):
            pytest.fail("a quarantined device must not admit another replay")
    assert refused.value.reason == reservations.DEVICE_UNPROVEN
    with reservations.cuda_graph_replay(neighbor):
        pass
    assert not torch.cuda.is_initialized()


def test_retained_qwen_owner_survives_global_unload_after_placement_and_job_exit(model, monkeypatch):
    from dinkster_inference import graph_memory, memory_reservations as reservations, model_management as mm, model_patcher, qwen_placement
    from dinkster_inference.text_encoders.llama import FixedKV

    cpu, target, neighbor = torch.device("cpu"), torch.device("cuda:0"), torch.device("cuda:1")
    monkeypatch.setattr(mm, "current_loaded_models", [])
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 0)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: 0)
    monkeypatch.setattr(mm, "soft_empty_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(reservations, "_QUARANTINED", {})
    monkeypatch.setattr(graph_memory, "_QUARANTINED", [])
    monkeypatch.setattr(args, "disable_cuda_graphs", False)
    failure = RuntimeError("Qwen capture completion unknown")
    graphs = []

    class Stream:
        waits = 0

        def wait_stream(self, stream):
            pass

        def synchronize(self):
            self.waits += 1
            if self.waits == 2:
                raise failure

    class Graph:
        resets = launches = 0

        def __init__(self):
            graphs.append(self)

        def reset(self):
            self.resets += 1

        def replay(self):
            self.launches += 1

    setup = Stream()
    monkeypatch.setattr(torch.cuda, "device", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: setup)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(reservations.MemoryJob, "queues_on", lambda *args: None)
    healthy = model_patcher.ModelPatcher(torch.nn.Linear(3, 5), cpu, cpu)
    mm.load_model_gpu(healthy)
    healthy_loaded = next(loaded for loaded in mm.current_loaded_models if loaded.model is healthy)

    with pytest.raises(RuntimeError) as caught:
        with place_qwen_ranges(model, [cpu], 8, fixed_kv=True, replay=True, workspace=[0]) as (_, placement):
            job = reservations.current()
            patcher = placement.patchers[0]
            loaded = next(loaded for loaded in mm.current_loaded_models if loaded.model is patcher)
            # Device/stream doubles exercise CUDA ownership without moving any
            # tensor off CPU. The actual placement, patchers and unload stay real.
            patcher.load_device = loaded.device = target
            healthy.load_device = healthy_loaded.device = neighbor
            span, view = placement.ranges[0]
            cache = FixedKV(torch.zeros(1, 8, 2), torch.zeros(1, 8, 2), 1, torch.tensor(0), torch.tensor(1))

            def forward(*args, **kwargs):
                cache.prepare(1)
                return (kwargs["embeds"],)

            monkeypatch.setattr(view, "forward", forward)
            request = qwen_placement._StepReplay(placement)
            with torch.inference_mode():
                request.run_range(SimpleNamespace(first=span.first, device=target), view,
                                  torch.ones(1, 1, 32, dtype=torch.bfloat16), [cache], None, None)
    assert caught.value is failure and not placement.active
    assert reservations.current() is None and not job.active()
    assert not job.weights and not job.working and not job.alone
    assert not reservations.held(patcher.model) and not reservations.held(healthy.model)
    assert patcher in mm.loaded_models() and healthy in mm.loaded_models()
    owner = graph_memory._QUARANTINED[0][3][1][0]
    assert owner.view is view and owner.completion_error is failure
    owner_reference = weakref.ref(owner)
    weight = next(view.parameters())
    pointer, expected = weight.data_ptr(), weight.detach().clone()
    retained = {name: weakref.ref(getattr(owner, name)) for name in ("input", "output", "graph", "stream")}
    failure.__traceback__ = None
    del caught, owner, request, placement, job
    gc.collect()

    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [target, neighbor])
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(mm, "get_free_memory", lambda device, **kwargs: 0)
    for _ in range(2):
        mm.unload_all_models()
        gc.collect()
        assert owner_reference() is not None and all(reference() is not None for reference in retained.values())
        assert next(owner_reference().view.parameters()).data_ptr() == pointer
        torch.testing.assert_close(next(owner_reference().view.parameters()), expected, rtol=0, atol=0)
        assert owner_reference().retained_weights[0].data_ptr() == pointer
        assert patcher in mm.loaded_models() and patcher.loaded_size() > 0
        assert healthy not in mm.loaded_models() and healthy.loaded_size() == 0
        assert graphs[0].resets == graphs[0].launches == 0
    assert reservations.quarantined(target) is failure and reservations.quarantined(neighbor) is None
    assert not torch.cuda.is_initialized()
