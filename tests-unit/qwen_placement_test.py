"""Actual Qwen forwards must preserve outputs and KV across resident ranges."""

import asyncio
import contextlib
import contextvars
import copy
import threading
import traceback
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
            assert not job.running and not job.alone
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
            assert not owner.running and not owner.alone
    finally:
        competitor.run(held.close)
    assert all(reservations.reserved(device) == 0 for device in devices)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "order", ["capture-first", "trim-first", "capture-error", "capture-cancel"]
)
def test_qwen_capture_excludes_device_trim_and_releases_for_retry(monkeypatch, order):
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
        [refusal] if order == "trim-first" else [failure] if order == "capture-cancel" else []
    )
    assert errors == expected_errors
    assert stats["live_graphs"] == 0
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


@pytest.mark.parametrize(
    "failure",
    [
        "RuntimeError",
        "ValueError",
        "CancelledError",
        "InterruptProcessingException",
        "AdmissionRefused",
    ],
)
@pytest.mark.parametrize("reused", [False, True])
def test_failed_capture_frees_its_forward_before_the_capture_ends(
    monkeypatch, failure, reused
):
    # A tensor allocated during a CUDA graph capture and freed after it, before
    # any replay, is a free the driver refuses, and PyTorch aborts on that. The
    # failed forward's frames hold such tensors for as long as the traceback lives.
    from dinkster_inference import memory_reservations as reservations
    from dinkster_inference import model_management, qwen_placement
    from dinkster_inference.text_encoders.llama import FixedKV

    raised = {
        "RuntimeError": lambda: RuntimeError("failed capture"),
        "ValueError": lambda: ValueError("pointer refused"),
        "CancelledError": lambda: asyncio.CancelledError("cancelled capture"),
        "InterruptProcessingException": model_management.InterruptProcessingException,
        "AdmissionRefused": lambda: reservations.AdmissionRefused(
            "device is busy",
            reservations.DEVICE_IN_USE,
            torch.device("cuda", 0),
            0,
            0,
            True,
        ),
    }[failure]
    made, alive_at_capture_end, alive_at_reset, graphs = [], [], [], []
    capturing = False
    fail_capture = True
    previous_error = previous_frame = None

    def old_failure():
        kept = torch.ones(1)  # noqa: F841 - this frame predates the capture
        raise raised()

    if reused:
        try:
            old_failure()
        except BaseException as previous:
            previous_error = previous
            previous_frame = previous.__traceback__.tb_next.tb_frame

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
            alive_at_reset.append([tensor() is not None for tensor in made])

        def replay(self):
            self.replays += 1
            cache.prepare(1)

    @contextlib.contextmanager
    def capture(graph, **kwargs):
        nonlocal capturing
        capturing = True
        try:
            yield
        finally:
            capturing = False
            alive_at_capture_end.append([tensor() is not None for tensor in made])

    def launch(operand):
        made.append(weakref.ref(operand))
        raise KeyError("no such pointer")

    def rope(positions):
        frequencies = positions.float() + 1
        made.append(weakref.ref(frequencies))
        try:
            launch(frequencies * 2)
        except KeyError as refused:
            first = refused
        try:
            launch(frequencies * 3)
        except KeyError:
            # Raised from the first refusal while the second is handled.
            raise (previous_error if reused else raised()) from first

    def view(*args, **kwargs):
        cache.prepare(1)
        if capturing and fail_capture:
            # The failing call also traverses a generator frame.
            any(rope(positions) for positions in [kwargs["position_ids"]])
        return (kwargs["embeds"] + 2,)

    def earlier():
        kept = torch.ones(1)  # noqa: F841 - a finished frame the capture did not call
        raise LookupError("before the request")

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
    span = SimpleNamespace(first=0, device=torch.device("cuda", 0))
    error = result = None
    try:
        earlier()
    except LookupError as before:
        # The failure below is raised while this one is handled, so its chain
        # of errors leads here and to the frame of earlier().
        with reservations.job(), torch.inference_mode():
            request = qwen_placement._StepReplay(placement)
            try:
                try:
                    result = request.run_range(
                        span,
                        view,
                        torch.ones(1, 1, 2, dtype=torch.bfloat16),
                        [cache],
                        None,
                        None,
                    )
                finally:
                    request.close()
            except BaseException as current:
                error = current
        unrelated = before.__traceback__.tb_next.tb_frame
        assert unrelated.f_code.co_name == "earlier" and "kept" in unrelated.f_locals
    if reused:
        assert "kept" in previous_frame.f_locals

    # All three tensors were gone in time: the one a frame of the error's own
    # traceback held, and the two only its cause and its context held.
    assert len(made) == 3
    assert alive_at_capture_end == [[False, False, False]]
    assert alive_at_reset == [[False, False, False]]
    # Only a RuntimeError is a failed capture that the eager forward makes up for.
    if failure == "RuntimeError":
        assert error is None and result is None
        assert (
            stats["capture_failures"] == 1
            and stats["capture_error"] == "failed capture"
        )
    else:
        assert type(error).__name__ == failure and stats["capture_failures"] == 0
        if reused:
            assert error is previous_error
        # Where it failed still reads from the error.
        names = [entry.name for entry in traceback.extract_tb(error.__traceback__)]
        end = names.index("rope") + 1
        assert names[end - 4 : end] == ["run", "view", "<genexpr>", "rope"]
        assert traceback.extract_tb(error.__cause__.__traceback__)[-1].name == "launch"
        if failure == "AdmissionRefused":
            assert error.reason == reservations.DEVICE_IN_USE
            assert error.device == span.device and error.temporary
    assert (cache.index, cache.seqlen.item(), cache.position.item()) == (1, 1, 0)
    assert [graph.resets for graph in graphs] == [1]
    assert stats["live_graphs"] == stats["captures"] == stats["replays"] == 0
    # Dropping a failed request permits a fresh request on this placement,
    # even while the caller still retains the original exception traceback.
    fail_capture = False
    with reservations.job(), torch.inference_mode():
        request = qwen_placement._StepReplay(placement)
        try:
            result = request.run_range(
                span,
                view,
                torch.ones(1, 1, 2, dtype=torch.bfloat16),
                [cache],
                None,
                None,
            )
        finally:
            request.close()
    torch.testing.assert_close(
        result[0], torch.full((1, 1, 2), 3.0, dtype=torch.bfloat16)
    )
    assert (cache.index, cache.seqlen.item(), cache.position.item()) == (2, 2, 1)
    assert [graph.resets for graph in graphs] == [1, 1]
    assert [graph.replays for graph in graphs] == [0, 1]
    assert stats["captures"] == stats["replays"] == 1 and stats["live_graphs"] == 0
    assert not torch.cuda.is_initialized()
