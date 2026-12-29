"""Actual Qwen forwards must preserve outputs and KV across resident ranges."""

import asyncio
import contextlib
import contextvars
import copy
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


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("loaded", ["fresh", "constructor", "existing", "clone", "pressure"])
def test_ordinary_decode_uses_only_compatible_load_time_units(monkeypatch, tmp_path, loaded, native):
    from dinkster_inference import model_management, model_patcher, model_prefetch, ops, sd, sd1_clip
    from dinkster_inference.model_state import ModelState, SAVED_STATES
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    # Real dynamic loading and Qwen math; only native VBAR allocation and CUDA
    # graph submission are simulated. Larger projections expose size-sort order.
    torch.set_num_threads(1)
    model = llama.Qwen3_06B(dict(
        vocab_size=67, hidden_size=128,
        intermediate_size=192, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64, rms_norm_eps=1e-6, rope_theta=1000000.0,
        lm_head=True, **({"fixed_kv": True} if native else {}),
    ), torch.bfloat16, "cpu", ops.disable_weight_init).eval()
    generator = torch.Generator().manual_seed(37)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.02)
            if "norm" in name:
                parameter.add_(1)

    class Bar:
        offset = 0
        base_addr = 0
        max_size = 32 << 20

        def set_watermark(self, size):
            pass

        def get_watermark(self):
            return 1

        def get_residency(self):
            return [0 if loaded == "pressure" else 1]

        def alloc(self, size):
            self.offset = (self.offset + 511) & ~511
            address = self.offset
            self.offset += size
            return self, address, size

        def close(self):
            pass

        def prioritize(self):
            pass

        def loaded_size(self):
            return 0

    class DynamicCPU(model_patcher.ModelPatcherDynamic):
        def __new__(cls, *args, **kwargs):
            return object.__new__(cls)

        def _vbar_get(self, create=False):
            if create and not self.model.dynamic_vbars:
                self.model.dynamic_vbars[self.load_device] = Bar()
            return self.model.dynamic_vbars.get(self.load_device)

        def partially_unload(self, *args, **kwargs):
            return self.restore_loaded_backups()

    monkeypatch.setattr(model_patcher, "ModelPatcherDynamic", DynamicCPU)
    monkeypatch.setattr(model_patcher, "CoreModelPatcher", DynamicCPU)
    monkeypatch.setattr("dinkster_aimdo.host_buffer.HostBuffer", lambda *args: SimpleNamespace(size=0))
    target = SimpleNamespace(
        clip=sd1_clip.SD1ClipModel,
        tokenizer=lambda **kwargs: SimpleNamespace(state_dict=lambda: {}),
        params=dict(clip_model=sd1_clip.SDClipModel, model_class=lambda *args: model,
                    textmodel_json_config={}, special_tokens={"pad": -1}, freeze=False),
    )
    model_options = {"dtype": torch.bfloat16}
    if loaded != "constructor":
        # CUDA AIMDO starts on its distinct offload device. CPU's equal
        # load/offload devices exercise constructor preloading separately.
        model_options["initial_device"] = torch.device("meta")
    clip = sd.CLIP(target, model_options=model_options)
    if loaded == "constructor":
        assert clip.patcher in model_management.loaded_models()
        assert any(hasattr(module, "_v") for module in model.model.modules())
        assert not llama.dense_decode_layout(model.model)
    prompt = [3, 11, 5, 23]
    tokens = lambda ids: {"l": [[(token, 1.0) for token in ids]]}
    options = dict(do_sample=False, max_length=6, seed=37)

    native_calls = []

    def flash_reference(query, key, value, seqlen):
        length = int(seqlen[0])
        native_calls.append(length)
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key[:, :length].transpose(1, 2),
            value[:, :length].transpose(1, 2), enable_gqa=True,
        ).transpose(1, 2)

    monkeypatch.setattr(llama, "generate_dtype", lambda device: torch.bfloat16)
    monkeypatch.setattr(llama.comfy_kitchen, "flash_attention_decode_is_available", lambda device: True)
    monkeypatch.setattr(llama.comfy_kitchen, "flash_attention_decode", flash_reference)
    monkeypatch.setattr(model_prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(model_prefetch, "malloc_graph_begin", lambda device: None)
    monkeypatch.setattr(model_prefetch, "malloc_graph_end", lambda: None)
    monkeypatch.setattr(model_management, "NUM_STREAMS", 1)
    original_init = llama.DenseGenerate.init_kv_cache
    storage = []

    def cpu_cache(self, *args):
        with pytest.MonkeyPatch.context() as hardware:
            hardware.setattr(model_management, "is_device_cuda", lambda device: True)
            caches = original_init(self, *args)
        for cache in caches:
            if isinstance(cache, llama.FixedKV):
                storage.extend(weakref.ref(value) for value in (cache, cache.key, cache.value, cache.position, cache.seqlen))
        return caches

    monkeypatch.setattr(llama.DenseGenerate, "init_kv_cache", cpu_cache)
    original_pop = model_prefetch.prefetch_queue_pop
    calls, owners = [], []
    original_queue = model_prefetch.make_prefetch_queue
    groups = []

    def observe_queue(modules, *args, **kwargs):
        groups.append(modules)
        return original_queue(modules, *args, **kwargs)

    monkeypatch.setattr(model_prefetch, "make_prefetch_queue", observe_queue)

    def observe(*args, **kwargs):
        if kwargs.get("graph_key") is not None:
            # One group covers every real layer. The request owner keeps all
            # captured KV alive, even if failed completion quarantines it.
            assert groups[-1] == [list(model.model.layers)]
            assert len(kwargs["graph_key"]) == len(model.model.layers)
            assert len(args[2]._decode_inputs[0]) == len(model.model.layers)
            calls.append(kwargs["graph_key"])
            owners.append(weakref.ref(args[2]))
            storage.extend(weakref.ref(value) for value in args[2]._decode_inputs[1])
        return original_pop(*args, **kwargs)

    monkeypatch.setattr(model_prefetch, "prefetch_queue_pop", observe)
    try:
        with torch.inference_mode():
            expected = model.generate(
                embeds=model.get_input_embeddings()(torch.tensor([prompt])),
                stop_tokens=[], execution_dtype=torch.bfloat16, **options,
            )
            if loaded in ("existing", "clone"):
                clip.load_model(tokens(prompt))
                assert not llama.dense_decode_layout(model.model)
                if loaded == "clone":
                    clip = clip.clone()
            state, output = ModelState(), []
            for count in (2, 1, 3):
                supplied = tokens(prompt if not output else [])
                original = copy.deepcopy(supplied)
                before = len(calls)
                before_native = len(native_calls)
                output += clip.generate(supplied, state=state, **{**options, "max_length": count})
                assert supplied == original
                if count > 1:
                    assert (len(native_calls) > before_native) is native
                if loaded == "fresh" and native and count > 1:
                    assert len(calls) > before
                assert all(reference() is None for reference in owners + storage)
                assert state.metadata["length"] == len(prompt) + len(output) - 1
                assert state.metadata["pending"] == output[-1:]
                assert all(tensor.device.type == "cpu" for tensor in state.tensors.values())
                path = tmp_path / "decode.safetensors"
                asyncio.run(state.save_async(path))
                SAVED_STATES.pop(str(path))
                state = ModelState.open(path, create="never")
                assert model.model.get_dynamic_vram__units() == ([], [])
                assert model.model.fixed_kv is native and not model.model.graph_dynamic_vbar_blocks
                if loaded == "fresh" and len(output) == 2:
                    spans = [layer._v_block for layer in model.model.layers]
                    allocated = spans[0][0].offset
                    before = len(calls)
                    # The first request has ended and its context selector is gone.
                    # The second request reuses placement without retaining the
                    # first request's KV, buffers or graph owners.
                    assert clip.generate(tokens(prompt), **options) == expected
                    assert (len(calls) > before) is native
                    assert [layer._v_block for layer in model.model.layers] == spans
                    assert spans[0][0].offset == allocated
                    assert model.model.get_dynamic_vram__units() == ([], [])
                    assert all(reference() is None for reference in owners + storage)
            assert output == expected
            assert llama.dense_decode_layout(model.model) is (loaded in ("fresh", "pressure"))
            assert bool(calls) is (loaded == "fresh" and native)
            assert all(reference() is None for reference in owners)
            if loaded == "fresh" and native:
                for layer in model.model.layers:
                    bar, address, size = layer._v_block
                    output_projection = layer.self_attn.o_proj._v
                    assert output_projection[0] is bar
                    assert address <= output_projection[1] < output_projection[1] + output_projection[2] <= address + size
                # Same token buffers must produce the same key across decode
                # steps, despite changing positions, values and cache lengths.
                assert calls[-2] == calls[-1]
            # Replay eligibility must not choose an attention backend. The
            # explicit native backend stays native even without any replay.
            before, before_native = len(calls), len(native_calls)
            eager_state = ModelState()
            with monkeypatch.context() as eager:
                eager.setattr(model_management.args, "disable_cuda_graphs", True)
                assert clip.generate(tokens(prompt), state=eager_state, **options) == expected
            assert len(calls) == before
            assert (len(native_calls) > before_native) is native
            for name in state.tensors:
                torch.testing.assert_close(eager_state.tensors[name], state.tensors[name], rtol=0, atol=0)
            if native:
                # An unavailable native kernel keeps the existing portable
                # fallback, independently of dynamic placement compatibility.
                before, before_native = len(calls), len(native_calls)
                with monkeypatch.context() as unavailable:
                    unavailable.setattr(llama.comfy_kitchen, "flash_attention_decode_is_available", lambda device: False)
                    selected = model.generate(
                        embeds=model.get_input_embeddings()(torch.tensor([prompt])),
                        stop_tokens=[], execution_dtype=torch.bfloat16, **options,
                    )
                    assert clip.generate(tokens(prompt), **options) == selected
                assert len(calls) == before and len(native_calls) == before_native
            preserved = state.copy()
            followup = [41, 7]
            reference = model.generate(
                embeds=model.get_input_embeddings()(torch.tensor([prompt + output + followup])),
                stop_tokens=[], execution_dtype=torch.bfloat16, **options,
            )
            assert clip.generate(tokens(followup), state=state.copy(), **options) == reference

            def fail(_tokens):
                if len(_tokens) == 3:
                    raise RuntimeError("decode cancelled")

            with stream_generated_tokens(fail), pytest.raises(RuntimeError, match="decode cancelled"):
                clip.generate(tokens([]), state=state, **options)
            assert state.metadata == preserved.metadata
            for name in state.tensors:
                torch.testing.assert_close(state.tensors[name], preserved.tensors[name], rtol=0, atol=0)
            assert clip.generate(tokens(prompt), **options) == expected
            assert all(reference() is None for reference in owners + storage)
            if loaded == "fresh" and native:
                # A change in the last layer must invalidate the whole group,
                # even while the first layer and all input addresses stay put.
                changed = False
                before = len(calls)
                norm = model.model.layers[-1].input_layernorm
                original_eps = norm.eps

                def change_norm(ids):
                    nonlocal changed
                    if len(ids) == 2:
                        norm.eps = 0.05
                        changed = True

                try:
                    with stream_generated_tokens(change_norm):
                        clip.generate(tokens(prompt), **options)
                    assert changed and calls[before] != calls[before + 1]
                finally:
                    norm.eps = original_eps
                calls.clear()
                with norm.register_forward_hook(lambda *args: None):
                    assert clip.generate(tokens(prompt), **options) == expected
                assert not calls
                # A partially described o_proj must invalidate eligibility,
                # including when the source already owns otherwise valid units.
                layer = model.model.layers[0]
                bar, address, size = layer._v_block
                layer._v_block = (bar, address + 512, size - 512)
                calls.clear()
                assert clip.generate(tokens(prompt), **options) == expected
                assert not calls
    finally:
        model_management.unload_model_and_clones(clip.patcher, all_devices=True)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("sample", [False, True])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_range_snapshots_continue_save_reopen_and_survive_failed_generation(
    tmp_path, monkeypatch, sample, tied, fixed
):
    from dinkster_inference import memory_reservations as reservations
    from dinkster_inference.model_state import ModelState, SAVED_STATES
    from dinkster_inference.text_encoders import llama
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    # The fixed-KV kernel is CUDA-only; use exact eager CPU attention math to
    # exercise its real cache layout and counters without CUDA or replay.
    if fixed:

        def flash_reference(query, key, value, seqlen):
            length = int(seqlen[0])
            return torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1, 2),
                key[:, :length].transpose(1, 2),
                value[:, :length].transpose(1, 2),
                enable_gqa=True,
            ).transpose(1, 2)

        monkeypatch.setattr(
            llama.comfy_kitchen,
            "flash_attention_decode_is_available",
            lambda device: True,
        )
        monkeypatch.setattr(
            llama.comfy_kitchen, "flash_attention_decode", flash_reference
        )
    torch.set_num_threads(1)
    with smoke_checkpoint(tied=tied) as directory:
        model = load_checkpoint(checkpoint_inventory(directory, capacity=24))
    prompt = [3, 11, 5, 23]
    options = dict(
        do_sample=sample,
        seed=2374,
        stop_tokens=[],
        execution_dtype=model.dtype,
        initial_tokens=prompt,
        repetition_penalty=1.2,
        presence_penalty=0.15,
    )

    def run(placed, state, ids, count):
        embeds = placed.get_input_embeddings()(torch.tensor([ids]))
        original = embeds.clone()
        try:
            return placed.generate(
                embeds=embeds,
                model_state=state,
                max_length=count,
                **options,
            )
        finally:
            torch.testing.assert_close(embeds, original, rtol=0, atol=0)

    with torch.inference_mode():
        expected = model.generate(
            embeds=model.get_input_embeddings()(torch.tensor([prompt])),
            max_length=9,
            **options,
        )
        state = ModelState()
        outputs = []
        for counts, count in (([1, 2], 3), ([2, 1], 2), ([0, 3], 4)):
            before = state.copy()
            original_metadata = copy.deepcopy(before.metadata)
            original_tensors = {
                name: tensor.clone() for name, tensor in before.tensors.items()
            }
            with place_qwen_ranges(
                model, [A, B], 24, counts=counts, fixed_kv=fixed and counts != [2, 1]
            ) as (placed, placement):
                ids = prompt if not outputs else state.metadata["pending"]
                outputs += run(placed, state, ids, count)
                assert state.metadata["length"] == len(prompt) + len(outputs) - 1
                assert state.metadata["pending"] == outputs[-1:]
                assert state.metadata["position"] == state.metadata["length"]
                assert state.metadata["penalty_tokens"] == sorted(set(prompt + outputs))
                # CPU snapshot readback is admitted in addition to resident KV.
                assert reservations.current().working[torch.device("cpu")] >= (
                    sum(placement.working_bytes) + 3 * 2 * 24 * 128 * 4
                )
            assert before.metadata == original_metadata
            for name, tensor in original_tensors.items():
                torch.testing.assert_close(before.tensors[name], tensor, rtol=0, atol=0)
            assert state.patcher is None
            assert all(
                t.device.type == "cpu" for t in state._comfy_cache_tensors().values()
            )
            # Independent full forward proves the snapshot contains real KV,
            # not just generation metadata or a replayed prompt.
            consumed = torch.tensor([prompt + outputs[:-1]])
            cache = model.init_kv_cache(1, 24, torch.device("cpu"), model.dtype)
            _, _, cache = model(consumed, past_key_values=cache)
            for index, (key, value, length) in enumerate(cache):
                assert length == consumed.shape[1]
                for name, tensor in (("key", key), ("value", value)):
                    saved = state.tensors[f"layers.{index}.{name}"]
                    assert saved.shape[2] == length
                    torch.testing.assert_close(saved, tensor[:, :, :length])
            path = tmp_path / "snapshot.safetensors"
            asyncio.run(state.save_async(path))
            SAVED_STATES.pop(str(path))
            state = ModelState.open(path, create="never")
        assert outputs == expected
        assert reservations.current() is None
        assert (
            contextvars.Context().run(reservations.reserved, torch.device("cpu")) == 0
        )

        # Branch from the saved snapshot with new caller text. The pending
        # sampled token is consumed before that text, as in the caller API.
        original = state.copy()
        original_metadata = copy.deepcopy(state.metadata)
        original_tensors = {
            name: tensor.clone() for name, tensor in state.tensors.items()
        }
        asyncio.run(state.save_async(path))
        new_text = [41, 7]
        options["do_sample"] = False
        options["initial_tokens"] = sorted(set(prompt + outputs))
        reference = model.generate(
            embeds=model.get_input_embeddings()(
                torch.tensor([prompt + outputs + new_text])
            ),
            max_length=2,
            **options,
        )
        with place_qwen_ranges(model, [A, B], 24, counts=[2, 1], fixed_kv=fixed) as (
            placed,
            placement,
        ):

            def fail(_tokens):
                raise RuntimeError("callback interrupted generation")

            with (
                stream_generated_tokens(fail),
                pytest.raises(RuntimeError, match="callback interrupted"),
            ):
                run(placed, state, state.metadata["pending"] + new_text, 2)
            assert state.metadata == original_metadata
            for name, tensor in original_tensors.items():
                torch.testing.assert_close(state.tensors[name], tensor, rtol=0, atol=0)
            assert (
                run(placed, state, state.metadata["pending"] + new_text, 2) == reference
            )
            assert placement._request.get() is None
        # Advancing the same object must not overwrite the saved file's values.
        reopened = ModelState.open(path, create="never")
        assert reopened.metadata == original.metadata == original_metadata
        for name, tensor in original_tensors.items():
            torch.testing.assert_close(reopened.tensors[name], tensor, rtol=0, atol=0)
        assert not torch.cuda.is_initialized()


def test_dynamic_split_reuses_backing_without_borrowing_clone_slots(model, monkeypatch):
    from dinkster_inference import memory_reservations, model_management, model_patcher
    from dinkster_inference.qwen_placement import validate_qwen_source

    # Exercise dynamic loading and casts on CPU with simulated VBARs and pins.
    bars = []
    fail = False

    class Bar:
        closed = False
        offset = 0

        def alloc(self, size):
            if fail and len(bars) == 3:
                raise MemoryError("second range allocation failed")
            self.offset += size
            return self, self.offset - size, size

        def close(self):
            self.closed = True

        def prioritize(self):
            pass

        def loaded_size(self):
            return 0

    class DynamicCPU(model_patcher.ModelPatcherDynamic):
        def __new__(cls, *args, **kwargs):
            return object.__new__(cls)

        def _vbar_get(self, create=False):
            if create and not self.model.dynamic_vbars:
                bars.append(Bar())
                self.model.dynamic_vbars[self.load_device] = bars[-1]
            return self.model.dynamic_vbars.get(self.load_device)

        def partially_unload(self, *args, **kwargs):
            return self.restore_loaded_backups()

    monkeypatch.setattr(model_patcher, "ModelPatcherDynamic", DynamicCPU)
    monkeypatch.setattr(
        "dinkster_aimdo.host_buffer.HostBuffer", lambda *args: SimpleNamespace(size=0)
    )
    cpu = torch.device("cpu")
    source = DynamicCPU(model, cpu, cpu)
    clone = source.clone()
    prompt = torch.tensor([[3, 11, 5, 23]])

    def generate(wrapper):
        return wrapper.generate(
            embeds=wrapper.get_input_embeddings()(prompt),
            do_sample=False,
            max_length=4,
            stop_tokens=[],
            execution_dtype=model.dtype,
        )

    with torch.inference_mode(), memory_reservations.job() as job:
        expected = generate(model)
        model_management.load_models_gpu([source])
        before = [
            (m, m._v, m.weight, m._pin_state)
            for m in model.modules()
            if hasattr(m, "_v")
        ]
        assert before
        validate_qwen_source(model, clone)
        with model.model.norm.register_forward_hook(lambda *_: None):
            with pytest.raises(PlacementRefused, match="without hooks"):
                validate_qwen_source(model, clone)
            with pytest.raises(PlacementRefused, match="without hooks"):
                with place_qwen_ranges(model, [A], 16, source_patcher=clone):
                    pytest.fail("hook cannot be discarded")
        assert source in model_management.loaded_models()
        fail = True
        with pytest.raises(MemoryError, match="second range"):
            with place_qwen_ranges(
                model, [A, B], 16, counts=[1, 2], source_patcher=clone
            ):
                pytest.fail("a partial load cannot run")
        assert all(bar.closed for bar in bars[1:]) and not bars[0].closed
        assert not any(
            isinstance(p, DynamicCPU) for p in model_management.loaded_models()
        )
        assert not any(job.weights[cpu].values())
        del bars[1:]
        fail = False
        for owner, counts in ((clone, [1, 2]), (source, [2, 1])):
            with place_qwen_ranges(
                model, [A, B], 16, counts=counts, source_patcher=owner
            ) as (placed, placement):
                with pytest.raises(memory_reservations.AdmissionRefused):
                    contextvars.Context().run(model_management.load_models_gpu, [clone])
                assert len(bars) == 3
                for patcher in placement.patchers:
                    slots = [m for m in patcher.model.modules() if hasattr(m, "_v")]
                    assert slots and all(
                        m._v[0] is patcher.model.dynamic_vbars[cpu] for m in slots
                    )
                    assert all(
                        any(m.weight is weight for _, _, weight, _ in before)
                        for m in slots
                    )
                assert generate(placed) == expected
            assert all(bar.closed for bar in bars[1:]) and not bars[0].closed
            assert not any(
                p in model_management.loaded_models() for p in placement.patchers
            )
            assert all(
                m._v is slot and m.weight is weight and m._pin_state is pins
                for m, slot, weight, pins in before
            )
            del bars[1:]
        model_management.load_models_gpu([clone])
        try:
            assert generate(clone.model) == expected
            assert all(m._v is slot for m, slot, _, _ in before)
        finally:
            model_management.unload_model_and_clones(clone, all_devices=True)


@pytest.mark.parametrize("sample", [False, True])
def test_default_clip_dense_qwen_continuation_is_portable_and_call_local(
    model, tmp_path, sample
):
    from dinkster_inference import (
        memory_reservations as reservations,
        model_management,
        sd,
        sd1_clip,
    )
    from dinkster_inference.model_state import ModelState, SAVED_STATES
    from dinkster_inference.text_encoders.token_stream import stream_generated_tokens

    target = SimpleNamespace(
        clip=sd1_clip.SD1ClipModel,
        tokenizer=lambda **kwargs: SimpleNamespace(state_dict=lambda: {}),
        params={
            "clip_model": sd1_clip.SDClipModel,
            "model_class": lambda *args: model,
            "textmodel_json_config": {},
            "special_tokens": {"pad": -1},
            "freeze": False,
        },
    )
    clip = sd.CLIP(target, model_options={"dtype": torch.float32}, disable_dynamic=True)
    prompt = [3, 11, 5, 23]
    options = dict(
        do_sample=sample,
        seed=2374,
        top_p=0.9,
        repetition_penalty=1.2,
        presence_penalty=0.15,
    )

    def tokens(ids):
        return {"l": [[(token, 1.0) for token in ids]]}

    try:
        with torch.inference_mode():
            expected = model.generate(
                embeds=model.get_input_embeddings()(torch.tensor([prompt])),
                max_length=9,
                stop_tokens=[],
                execution_dtype=model.dtype,
                **options,
            )
            state, outputs = ModelState(), []
            fallback = clip.with_execution_preferences(strategy="pp")
            for selected, count in ((clip, 3), (fallback, 2), (clip, 4)):
                supplied = tokens(prompt if not outputs else [])
                original = copy.deepcopy(supplied)
                previous = state.copy()
                # Encoding admission must leave the loaded source and saved
                # conversation intact, so ordinary generation can resume it.
                clip.load_model(tokens(prompt))
                preferred = clip.with_execution_preferences(
                    strategy="require:layer_ranges",
                    devices=["cpu:0", "cpu:1"],
                    counts=[1, 2],
                )
                competitor = contextvars.Context()
                held = contextlib.ExitStack()
                try:
                    competitor.run(
                        held.enter_context,
                        reservations.executing(
                            [preferred.patcher], places=list(model.model.modules())
                        ),
                    )
                    with pytest.raises(reservations.AdmissionRefused):
                        preferred.encode_from_tokens(tokens(prompt))
                    with pytest.raises(reservations.AdmissionRefused):
                        selected.generate(
                            supplied, state=state, max_length=count, **options
                        )
                    assert clip.patcher in model_management.loaded_models()
                    assert state.metadata == previous.metadata
                    for name, tensor in previous.tensors.items():
                        torch.testing.assert_close(
                            state.tensors[name], tensor, rtol=0, atol=0
                        )
                finally:
                    competitor.run(held.close)
                with reservations.executing([clip.patcher]):
                    outputs += selected.generate(
                        supplied, state=state, max_length=count, **options
                    )
                assert supplied == original
                assert (
                    state.metadata["length"]
                    == state.metadata["position"]
                    == len(prompt) + len(outputs) - 1
                )
                assert state.metadata["pending"] == outputs[-1:]
                assert state.patcher is None and state.owner is selected.patcher
                for name, tensor in previous.tensors.items():
                    torch.testing.assert_close(
                        tensor, state.tensors[name][:, :, : previous.metadata["length"]]
                    )
                # Compare actual saved KV to an independent, unbroken prefill.
                consumed = torch.tensor([prompt + outputs[:-1]])
                cache = model.init_kv_cache(1, 24, torch.device("cpu"), model.dtype)
                _, _, cache = model(consumed, past_key_values=cache)
                for index, (key, value, length) in enumerate(cache):
                    for name, tensor in (("key", key), ("value", value)):
                        torch.testing.assert_close(
                            state.tensors[f"layers.{index}.{name}"],
                            tensor[:, :, :length],
                        )
                path = tmp_path / "ordinary.safetensors"
                asyncio.run(state.save_async(path))
                SAVED_STATES.pop(str(path))
                state = ModelState.open(path, create="never")
            assert outputs == expected

            # A failed ordinary call must not advance the supplied state, and
            # fresh calls must not inherit the last state from clip options.
            preserved = state.copy()

            def fail(_tokens):
                raise RuntimeError("ordinary generation interrupted")

            with (
                stream_generated_tokens(fail),
                pytest.raises(RuntimeError, match="ordinary generation interrupted"),
            ):
                clip.generate(tokens([]), state=state, max_length=2, **options)
            assert state.metadata == preserved.metadata
            for name, tensor in preserved.tensors.items():
                torch.testing.assert_close(state.tensors[name], tensor, rtol=0, atol=0)
            assert clip.generate(tokens(prompt), max_length=9, **options) == expected
            fresh = ModelState()
            assert (
                clip.generate(tokens(prompt), state=fresh, max_length=9, **options)
                == expected
            )
            assert fresh.metadata == state.metadata

            transient = ModelState()
            reference_to_state = weakref.ref(transient)
            clip.generate(tokens(prompt), state=transient, max_length=2, **options)
            del transient
            assert reference_to_state() is None

            # Both directions consume the same snapshot, without a second KV
            # store or applying the pending token twice in the caller seam.
            new_text = [41, 7]
            greedy = {**options, "do_sample": False}
            reference = model.generate(
                embeds=model.get_input_embeddings()(
                    torch.tensor([prompt + outputs + new_text])
                ),
                max_length=4,
                stop_tokens=[],
                execution_dtype=model.dtype,
                **greedy,
                initial_tokens=outputs,
            )
            with place_qwen_ranges(
                model, [A, B], 24, counts=[1, 2], source_patcher=clip.patcher
            ) as (placed, placement):
                encoder = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
                first = encoder.generate(
                    tokens(new_text),
                    max_length=2,
                    temperature=1.0,
                    top_k=50,
                    min_p=0.0,
                    generation_model=placed,
                    execution_device=placement.embedding_device,
                    model_state=state,
                    **greedy,
                )
            second = clip.generate(tokens([]), state=state, max_length=2, **greedy)
            assert first + second == reference
            assert (
                state.metadata["position"]
                == state.metadata["length"]
                == len(prompt) + len(outputs) + len(new_text) + 3
            )
            assert not torch.cuda.is_initialized()
    finally:
        model_management.unload_model_and_clones(clip.patcher)
        model_management.cleanup_ephemeral_models()
    assert reservations.current() is None
    assert contextvars.Context().run(reservations.reserved, torch.device("cpu")) == 0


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


@pytest.mark.parametrize("enqueue", [0, 1])
@pytest.mark.parametrize("winner", ["replay", "trim"])
def test_range_first_and_later_replay_exclude_trim(monkeypatch, enqueue, winner):
    from dinkster_inference import memory_reservations as reservations
    from dinkster_inference import qwen_placement
    from dinkster_inference.text_encoders.llama import FixedKV

    device, other = torch.device("cuda", 0), torch.device("cuda", 1)
    entered, release = threading.Event(), threading.Event()
    errors, results, graphs = [], [], []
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
            if self.replays == enqueue and winner == "replay":
                entered.set()
                assert release.wait(5)
            self.replays += 1
            cache.prepare(1)

    @contextlib.contextmanager
    def capture(*args, **kwargs):
        assert not reservations.idle_for_pool_trim(device)
        yield
        assert not reservations.idle_for_pool_trim(device)

    submission = reservations.cuda_graph_replay
    attempts = 0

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

    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: Stream())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(reservations, "cuda_graph_replay", replay_scope)
    monkeypatch.setattr(reservations.MemoryJob, "queues_on", lambda self, *streams: None)
    monkeypatch.setattr(args, "disable_cuda_graphs", False)

    def run():
        try:
            with reservations.job(), torch.inference_mode():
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
            target_trim = reservations.pool_trim(device)
            admitted = target_trim.__enter__()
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
    completed = enqueue + (winner == "replay")
    assert len(results) == completed
    assert stats["replays"] == completed and stats["captures"] == 1
    assert cache.index == cache.seqlen.item() == 1 + completed
    for result in results:
        torch.testing.assert_close(result[0], embeds + 2)
    if winner == "trim":
        assert len(errors) == 1
        assert isinstance(errors[0], reservations.AdmissionRefused)
        assert errors[0].reason == reservations.DEVICE_IN_USE
    else:
        assert not errors
    assert stats["live_graphs"] == 0 and graphs[0].resets == 1
    with reservations.LOCK:
        with reservations.pool_trim(device) as admitted:
            assert admitted
    assert not torch.cuda.is_initialized()
