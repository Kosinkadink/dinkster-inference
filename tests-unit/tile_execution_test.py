"""Replica scheduling preserves the shared tiler's numeric and lifetime contract."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from contextvars import Context
import threading
import weakref

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True
args.use_pytorch_cross_attention = True
args.disable_xformers = True

from dinkster_inference import utils, sd, model_patcher, memory_reservations
from dinkster_inference.conds import CONDList
from dinkster_inference.context_windows import ContextResults
from dinkster_inference.ldm.minimax.vae import ViT3DDecoder, MiniMaxH3VideoVAE
from dinkster_inference.multigpu import MultiGPUThreadPool
from dinkster_inference.window_dispatch import ordered_device_jobs


@pytest.fixture
def pool():
    workers = MultiGPUThreadPool([torch.device("cpu", 0), torch.device("cpu", 1)])
    try:
        yield workers
    finally:
        workers.shutdown()


def test_ordered_jobs_wait_for_stream_handoffs_and_refuse_partial_round(pool, monkeypatch):
    streams, records, prepared = {}, [], []
    caller = threading.get_ident()

    class Stream:
        device = torch.device("cpu")

        def __init__(self):
            self.work = []

        def wait_event(self, event):
            event.complete()

        def synchronize(self):
            pytest.fail("handoff synchronized a stream on the host")

    class Event:
        def record(self, stream):
            self.work = list(stream.work)

        def complete(self):
            for work in self.work:
                work()

    def current(device):
        key = device, threading.get_ident()
        return streams.setdefault(key, Stream())

    monkeypatch.setattr(memory_reservations, "thread_streams", lambda devices: {
        (device, threading.get_ident()): current(device) for device in devices
    })
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: records.append((tensor, stream)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: pytest.fail("device-wide synchronization"))

    def prepare(device, value):
        tensor = torch.zeros(1)
        prepared.append((device, tensor))
        current(device).work.append(lambda: tensor.fill_(value))
        return {"input": CONDList([tensor])}

    def evaluate(device, item):
        tensor, = item["input"].cond
        output = torch.zeros(1)
        conditioning = torch.zeros(1)
        # Reading now needs the preparation wait; returning needs the output wait.
        value = tensor.item() * 3
        current(device).work.append(lambda: output.fill_(value))
        current(device).work.append(lambda: conditioning.fill_(value + 1))
        return ContextResults(0, [output], {"input": CONDList([conditioning])}, None)

    output = list(ordered_device_jobs(pool, pool.devices, [2, 5, 7], evaluate, prepare=prepare))
    assert [item.sub_conds_out[0].item() for item in output] == [6, 15, 21]
    assert [item.sub_conds["input"].cond[0].item() for item in output] == [7, 16, 22]
    assert all(any(tensor is item.sub_conds["input"].cond[0] and stream is current(device) for tensor, stream in records)
               for item, device in zip(output, [*pool.devices, pool.devices[0]]))
    assert all(any(recorded is tensor and stream is worker
                   for recorded, stream in records
                   for (stream_device, thread), worker in streams.items()
                   if stream_device == device and thread != caller)
               for device, tensor in prepared)

    entered, release, draining = (threading.Event() for _ in range(3))
    get_result = pool.get_result
    admit = pool._admit

    def held(device, item):
        entered.set()
        assert release.wait(30)
        return evaluate(device, item)

    def fail_second(device, *args):
        if device == pool.devices[1]:
            raise RuntimeError("second device submission failed")
        return admit(device, *args)

    def result(device):
        draining.set()
        return get_result(device)

    with monkeypatch.context() as patch:
        patch.setattr(pool, "get_result", result)
        patch.setattr(pool, "_admit", fail_second)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(lambda: list(ordered_device_jobs(
                pool, pool.devices, [11, 13], held, prepare=prepare)))
            try:
                with pytest.raises(RuntimeError, match="second device submission failed"):
                    pending.result(timeout=30)
                assert not entered.is_set()
                assert not draining.is_set()
            finally:
                release.set()
    reused = list(ordered_device_jobs(pool, pool.devices, [17, 19], evaluate, prepare=prepare))
    assert [item.sub_conds_out[0].item() for item in reused] == [51, 57]


def test_ordered_jobs_prepare_and_collect_bounded_rounds_before_caller_work(pool, monkeypatch):
    prepared, pending, consumed = [], set(), []
    submit_each, get_result = pool.submit_each, pool.get_result

    def prepare(device, value):
        assert not pending, "caller preparation overlapped an outstanding worker"
        prepared.append(value)
        assert len(prepared) - len(consumed) <= len(pool.devices)
        return value

    def enqueue(calls):
        assert len(prepared) == min(len(consumed) + len(pool.devices), 5)
        pending.update(calls)
        return submit_each(calls)

    def collect(device):
        result = get_result(device)
        pending.remove(device)
        return result

    monkeypatch.setattr(pool, "submit_each", enqueue)
    monkeypatch.setattr(pool, "get_result", collect)
    for result in ordered_device_jobs(pool, pool.devices, range(5), lambda device, value: value * 3, prepare=prepare):
        assert not pending, "caller assembly overlapped an outstanding worker"
        consumed.append(result)
    assert consumed == [0, 3, 6, 9, 12]

    prepared.clear()
    consumed.clear()
    payloads = []

    def fail_prepare(device, value):
        prepare(device, value)
        if value == 1:
            raise RuntimeError("preparation failed before any submission")
        payload = torch.empty(1)
        payloads.append(weakref.ref(payload))
        return payload

    with pytest.raises(RuntimeError, match="before any submission") as failure:
        list(ordered_device_jobs(pool, pool.devices, range(5), lambda device, value: value, prepare=fail_prepare))
    assert not pending
    assert failure.value.__traceback__ is not None
    assert payloads and all(payload() is None for payload in payloads)

    prepared.clear()
    payloads.clear()

    def payload(device, value):
        tensor = torch.empty(1)
        payloads.append(weakref.ref(tensor))
        return tensor

    def reject_submission(calls):
        # The dispatcher must release its own round payloads, independently of
        # references that a submit implementation may keep in its traceback.
        calls.clear()
        raise RuntimeError("submission refused")

    monkeypatch.setattr(pool, "submit_each", reject_submission)
    with pytest.raises(RuntimeError, match="submission refused") as failure:
        list(ordered_device_jobs(pool, pool.devices, range(5), lambda device, value: value, prepare=payload))
    assert failure.value.__traceback__ is not None
    assert payloads and all(payload() is None for payload in payloads)


@pytest.mark.parametrize("failure", [None, "evaluate", "later_prepare"])
def test_ordered_jobs_keep_consumed_plan_snapshots_until_round_drain(failure):
    snapshots, drained = [], []

    class Pool:
        devices = (torch.device("cpu", 0), torch.device("cpu", 1))

        def __init__(self):
            self.results = {}

        def submit(self, device, function, *arguments):
            try:
                self.results[device] = (function(*arguments), None)
            except RuntimeError as error:
                self.results[device] = (None, error.with_traceback(None))

        def submit_each(self, calls):
            for device, (function, *arguments) in calls.items():
                self.submit(device, function, *arguments)

        def get_result(self, device):
            assert all(snapshot() is not None for snapshot in snapshots)
            drained.append(device)
            return self.results.pop(device)

    def prepare(device, index):
        if index == 2:
            assert all(snapshot() is None for snapshot in snapshots)
            raise RuntimeError("later preparation failed")
        tensor = torch.empty(1)
        snapshots.append(weakref.ref(tensor))
        plan = {"input": tensor}
        return index, plan, (tensor,)

    def evaluate(device, item):
        index, plan, _ = item
        plan.clear()
        del item, plan, _
        if failure == "evaluate" and index == 0:
            raise RuntimeError("evaluation failed")
        return index * 3

    # This immediate pool drops its argument references before get_result, so
    # only the dispatcher can keep a consumed plan's snapshot through the drain.
    pool = Pool()
    count = 3 if failure == "later_prepare" else 2
    if failure is None:
        assert list(ordered_device_jobs(pool, pool.devices, range(count), evaluate, prepare=prepare)) == [0, 3]
    else:
        with pytest.raises(RuntimeError) as retained:
            list(ordered_device_jobs(pool, pool.devices, range(count), evaluate, prepare=prepare))
        assert retained.value.__traceback__ is not None
    assert drained == list(pool.devices)
    assert all(snapshot() is None for snapshot in snapshots)


@pytest.mark.parametrize("shape", [(1, 4, 1, 2, 3), (2, 4, 8, 5, 7)])
def test_real_cpu_decoder_replicas_preserve_serial_tiles_and_frame_order(shape, pool):
    decoder = ViT3DDecoder(
        patch_size=2,
        patch_size_t=4,
        in_channels=4,
        out_channels=3,
        num_layers=2,
        heads=2,
        dim_head=16,
    )
    rng = torch.Generator().manual_seed(2374)
    with torch.no_grad():
        for name, parameter in decoder.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=rng) * 0.07)
            if "norm" in name and name.endswith("weight"):
                parameter.add_(1)
    replica = deepcopy(decoder)
    samples = torch.randn(shape, generator=rng)
    settings = dict(
        tile=(5, 3, 4), overlap=(2, 1, 2), upscale_amount=(4, 2, 2), out_channels=3
    )
    calls = [0, 0]

    def callback(model, index):
        @torch.inference_mode()
        def decode(tile):
            calls[index] += 1
            return model(tile)

        return decode

    workers = dict(zip(pool.devices, (callback(decoder, 0), callback(replica, 1))))
    with torch.inference_mode():
        expected = utils.tiled_scale_multidim(samples, decoder, **settings)
        actual = utils.tiled_scale_multidim(
            samples, decoder, tile_workers=workers, tile_pool=pool, **settings
        )
        full = decoder(samples)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == full.shape
    assert torch.isfinite(actual).all()
    if shape[2] == 1:
        torch.testing.assert_close(actual, full, rtol=0, atol=0)
        assert calls == [1, 0]
    else:
        assert all(calls)
        # Attention sees different context in tiles. Equality to full decode is
        # not the contract; replica execution must preserve the serial result.
        assert (actual - full).abs().max() > 1e-4


def test_shared_2d_tiles_equal_full_pointwise_decoder_at_seams_and_boundaries(pool):
    decoder = torch.nn.Conv2d(2, 3, 1)
    with torch.no_grad():
        decoder.weight.copy_(
            torch.tensor([[0.2, -0.7], [1.3, 0.4], [-0.6, 0.9]]).reshape(3, 2, 1, 1)
        )
        decoder.bias.copy_(torch.tensor([0.1, -0.3, 0.7]))
    samples = (
        torch.arange(2 * 2 * 9 * 13, dtype=torch.float32).reshape(2, 2, 9, 13) / 100
    )
    workers = dict(zip(pool.devices, [
        torch.inference_mode()(replica) for replica in (decoder, deepcopy(decoder))
    ]))

    class CancelAssembly:
        def update(self, count):
            raise RuntimeError("assembly cancelled")

    with torch.inference_mode():
        full = decoder(samples)
        with pytest.raises(RuntimeError, match="assembly cancelled"):
            utils.tiled_scale(
                samples + 10, decoder, tile_x=6, tile_y=5, overlap=2,
                upscale_amount=1, out_channels=3, tile_workers=workers,
                tile_pool=pool, pbar=CancelAssembly(),
            )
        # Reuse must not consume results left by the cancelled assembly.
        tiled = utils.tiled_scale(
            samples,
            decoder,
            tile_x=6,
            tile_y=5,
            overlap=2,
            upscale_amount=1,
            out_channels=3,
            tile_workers=workers,
            tile_pool=pool,
        )
    torch.testing.assert_close(tiled, full, rtol=1e-6, atol=1e-6)


def wrapped_vae(model, pool, *, owned=False):
    vae = sd.VAE(no_init=True)
    vae.first_stage_model = model
    vae.device, vae.output_device = pool.devices[0], torch.device("cpu")
    vae.vae_dtype = torch.float32
    vae.disable_offload = False
    vae.handles_tiling = owned
    vae.extra_1d_channel = None
    vae.latent_dim = 3 if owned else 2
    vae.output_channels = 3
    vae.upscale_ratio = (4, 2, 2) if owned else 1
    vae.upscale_index_formula = vae.upscale_ratio if owned else None
    vae.process_output = lambda output: output
    vae.memory_used_decode = lambda shape, dtype: 64 * 1024
    vae.memory_used_encode = vae.memory_used_decode
    vae.downscale_ratio = vae.upscale_ratio
    vae.latent_channels = 24 if owned else model.in_channels
    vae.pad_channel_value = None
    vae.process_input = lambda pixels: pixels
    vae.working_dtypes = [torch.float32]
    vae.not_video = False
    vae.size = None
    vae.downscale_index_formula = vae.upscale_index_formula
    vae.crop_input = False
    vae.format_encoded = None
    vae.audio_sample_rate = 44100
    model.requires_grad_(False)
    patchers = [model_patcher.ModelPatcher(replica, device, torch.device("cpu"))
                for device, replica in zip(pool.devices, (model, deepcopy(model)))]
    vae.patcher = patchers[0]
    vae.patcher.set_additional_models("multigpu", patchers[1:])
    return vae


def test_vae_caller_replicas_preserve_full_decode_and_release_after_failure(pool, monkeypatch):
    model = torch.nn.Conv2d(2, 3, 1)
    model.decode = model.forward
    vae = wrapped_vae(model, pool)
    samples = (torch.arange(2 * 2 * 9 * 26).reshape(2, 2, 9, 26).float() / 100)[..., ::2]
    settings = dict(tile_x=6, tile_y=6, overlap=2)
    caller_thread, transfers = threading.get_ident(), []
    to = torch.Tensor.to

    def recorded_to(tensor, *args, **kwargs):
        destination = kwargs.get("device", args[0] if args else None)
        result = to(tensor, *args, **kwargs)
        if tensor.ndim == 4 and tensor.shape[1] == 2 and isinstance(destination, torch.device):
            transfers.append((threading.get_ident(), tensor.is_contiguous(), result is tensor))
        return result

    monkeypatch.setattr(torch.Tensor, "to", recorded_to)
    with torch.inference_mode():
        full = model(samples).movedim(1, -1)
        serial = vae.decode_tiled(samples, **settings)
        with memory_reservations.job() as caller:
            dispatched = vae.decode_tiled(samples, tile_pool=pool, **settings)
            assert memory_reservations.current() is caller
        torch.testing.assert_close(dispatched, serial, rtol=0, atol=0)
        torch.testing.assert_close(dispatched, full, rtol=1e-6, atol=1e-6)
        assert transfers and {thread for thread, _, _ in transfers} == {caller_thread}
        assert any(not contiguous for _, contiguous, _ in transfers)
        assert dispatched.device == torch.device("cpu")

        local_pool = MultiGPUThreadPool([torch.device("cpu")])
        try:
            local = utils.tiled_scale(
                samples, model, tile_x=6, tile_y=6, overlap=2,
                upscale_amount=1, out_channels=3,
                tile_workers={torch.device("cpu"): model}, tile_pool=local_pool,
            )
            torch.testing.assert_close(local.movedim(1, -1), full, rtol=1e-6, atol=1e-6)
            assert any(not contiguous and identity for _, contiguous, identity in transfers)
        finally:
            local_pool.shutdown()

        for channels, destination in ((2, pool.devices[1]), (3, torch.device("cpu"))):
            failed = []

            def fail_transfer(tensor, *args, **kwargs):
                target = kwargs.get("device", args[0] if args else None)
                if tensor.ndim == 4 and tensor.shape[1] == channels and target == destination and not failed:
                    failed.append(True)
                    raise RuntimeError("ordinary tile copy failed")
                return recorded_to(tensor, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "to", fail_transfer)
                with pytest.raises(RuntimeError, match="ordinary tile copy failed"):
                    vae.decode_tiled(samples, tile_pool=pool, **settings)
            assert failed
            torch.testing.assert_close(vae.decode_tiled(samples, tile_pool=pool, **settings), serial, rtol=0, atol=0)

        def cancelled(tile):
            raise RuntimeError("decode cancelled")

        replica = vae.patcher.get_additional_models_with_key("multigpu")[0]
        with monkeypatch.context() as patch:
            patch.setattr(replica.model, "decode", cancelled)
            with pytest.raises(RuntimeError, match="decode cancelled"):
                vae.decode_tiled(samples + 10, tile_pool=pool, **settings)
        assert memory_reservations.current() is None
        assert all(memory_reservations.reserved(device) == 0 for device in pool.devices)
        reused = vae.decode_tiled(samples, tile_pool=pool, **settings)
        torch.testing.assert_close(reused, serial, rtol=0, atol=0)

        with monkeypatch.context() as patch:
            patch.setattr(sd.model_management, "get_free_memory", lambda *a, **k: 128 * 1024)
            with memory_reservations.job() as occupying:
                occupying.place(working={pool.devices[1]: 100 * 1024})
                with pytest.raises(memory_reservations.AdmissionRefused):
                    Context().run(vae.decode_tiled, samples, tile_pool=pool, **settings)
                assert memory_reservations.reserved(pool.devices[0]) == 0
                assert Context().run(memory_reservations.reserved, pool.devices[1]) == 100 * 1024


def test_selected_vae_replicas_are_exclusive_until_failed_workers_drain(pool, monkeypatch):
    model = torch.nn.Conv2d(2, 3, 1)
    model.decode = model.forward
    vae = wrapped_vae(model, pool)
    secondary, = vae.patcher.get_additional_models_with_key("multigpu")
    unused = model_patcher.ModelPatcher(deepcopy(model), torch.device("cpu", 2), torch.device("cpu"))
    vae.patcher.set_additional_models("multigpu", [secondary, unused])
    samples = torch.arange(2 * 2 * 9 * 13).reshape(2, 2, 9, 13).float() / 100
    settings = dict(tile_x=6, tile_y=6, overlap=2, tile_pool=pool)
    with torch.inference_mode():
        expected = vae.decode_tiled(samples, **{key: value for key, value in settings.items() if key != "tile_pool"})

    # Taking the set is atomic: a busy secondary must refuse before placement or loading.
    with memory_reservations.job(), memory_reservations.executing([secondary]):
        with monkeypatch.context() as guard:
            def forbidden(*args, **kwargs):
                pytest.fail("replica admission changed state before execution refusal")

            guard.setattr(memory_reservations.MemoryJob, "place", forbidden)
            guard.setattr(sd.model_management, "load_models_gpu", forbidden)
            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                Context().run(vae.decode_tiled, samples, **settings)
            assert refused.value.reason == memory_reservations.MODEL_IN_USE
            assert refused.value.temporary

    entered, release, draining = threading.Event(), threading.Event(), threading.Event()
    secondary_decode = secondary.model.decode
    get_result = pool.get_result

    def fail(tile):
        assert entered.wait(30)
        raise RuntimeError("primary decode failed")

    def held(tile):
        entered.set()
        assert release.wait(30)
        return secondary_decode(tile)

    def result(device):
        if device == secondary.load_device:
            draining.set()
        return get_result(device)

    def decode():
        with torch.inference_mode():
            return vae.decode_tiled(samples, **settings)

    with monkeypatch.context() as patch:
        patch.setattr(model, "decode", fail)
        patch.setattr(secondary.model, "decode", held)
        patch.setattr(pool, "get_result", result)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(decode)
            try:
                assert draining.wait(30)
                # The primary failed, but the secondary still runs while the caller drains.
                other = copy(vae)
                other.patcher, other.first_stage_model, other.device = secondary, secondary.model, secondary.load_device
                with monkeypatch.context() as guard:
                    guard.setattr(sd.model_management, "load_models_gpu", forbidden)
                    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                        other.decode(samples)
                assert refused.value.reason == memory_reservations.MODEL_IN_USE
                assert not pending.done()
                # Prepared replicas not selected by the pool stay usable by a different job.
                other.patcher, other.first_stage_model, other.device = unused, unused.model, unused.load_device
                with torch.inference_mode():
                    output = other.decode(samples)
                torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)
            finally:
                release.set()
            with pytest.raises(RuntimeError, match="primary decode failed"):
                pending.result(timeout=30)
    assert memory_reservations.current() is None
    assert all(memory_reservations.reserved(device) == 0 for device in pool.devices)
    with torch.inference_mode():
        torch.testing.assert_close(decode(), expected, rtol=0, atol=0)


def test_loader_backed_replica_preserves_source_and_requires_a_reload_factory(pool, tmp_path, monkeypatch):
    from dinkster_inference.multigpu import create_multigpu_deepclones
    from dinkster_inference.taesd.taesd import TAESD

    checkpoint = tmp_path / "decoder.pt"
    original = TAESD()
    rng = torch.Generator().manual_seed(2374)
    weights = {key: torch.randn(value.shape, generator=rng) * 0.01
               for key, value in original.state_dict().items()}
    weights["vae_scale"].fill_(1)
    torch.save(weights, checkpoint)
    vae = sd.VAE(sd=weights, device=pool.devices[0], dtype=torch.float32)
    source = vae.patcher
    source.cached_patcher_init = (sd.load_vae_patcher, (str(checkpoint), None, pool.devices[0]))
    source_model = source.model
    before = {key: value.clone() for key, value in source.model.state_dict().items()}
    monkeypatch.setattr(sd.model_management, "get_all_torch_devices", lambda **kwargs: pool.devices)
    with memory_reservations.job() as holder:
        holder.place(weights={source: source.model_size()})
        with pytest.raises(memory_reservations.AdmissionRefused) as refused:
            Context().run(create_multigpu_deepclones, source, len(pool.devices))
        assert refused.value.reason == memory_reservations.MODEL_IN_USE
        assert refused.value.temporary
        assert source.model is source_model
        assert source.get_additional_models_with_key("multigpu") == []
    prepared = create_multigpu_deepclones(source, len(pool.devices))
    replica, = prepared.get_additional_models_with_key("multigpu")
    assert source is not prepared and replica is not prepared
    assert replica.model is not source_model
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(source.model.parameters(), replica.model.parameters()))
    assert source.get_additional_models_with_key("multigpu") == []
    vae.patcher = prepared
    samples = torch.arange(4 * 3 * 5).reshape(1, 4, 3, 5).float() / 100
    expected = vae.decode_tiled(samples, tile_x=4, tile_y=4, overlap=1)
    actual = vae.decode_tiled(samples, tile_x=4, tile_y=4, overlap=1, tile_pool=pool)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (1, 24, 40, 3)
    assert torch.isfinite(actual).all()
    assert source.model is source_model
    for key, value in source.model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    unsupported = model_patcher.ModelPatcher(original, pool.devices[0], torch.device("cpu"))
    with pytest.raises(RuntimeError, match="loader.*does not support multigpu"):
        create_multigpu_deepclones(unsupported, len(pool.devices))


@pytest.mark.parametrize("frames,free", [(1, 1), (2, 1), (7, 4096), (8, 1)])
def test_minimax_vae_caller_preserves_rolling_row_batches_and_output_order(frames, free, pool, monkeypatch):
    model = MiniMaxH3VideoVAE(
        encoder=False, decoder=False, space_down=(2,), time_down=(4,),
        tile_size=8, tile_overlap_min=2, clip_length=17, token_drop=3,
    )
    model.post_quant_conv = torch.nn.Conv3d(24, 4, 1)
    model.decoder = ViT3DDecoder(
        patch_size=2, patch_size_t=4, in_channels=4, out_channels=3,
        num_layers=2, heads=2, dim_head=16,
    )
    generator = torch.Generator().manual_seed(2374)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.07)
            if "norm" in name and name.endswith("weight"):
                parameter.add_(1)
    vae = wrapped_vae(model, pool, owned=True)
    samples = torch.randn((2, 24, frames, 7, 19), generator=generator)
    # Exercise both one-tile and four-tile serial row batches, including a short final group.
    def free_memory(dev=None, torch_free_too=False):
        amount = free * 1024 * 1024
        return (amount, amount) if torch_free_too else amount
    monkeypatch.setattr(sd.model_management, "get_free_memory", free_memory)
    monkeypatch.setattr(sd.model_management, "load_models_gpu", lambda *a, **k: None)
    caller = threading.get_ident()
    cat, to = torch.cat, torch.Tensor.to
    input_threads, output_threads, narrowed = [], [], []

    def recorded_cat(tensors, *args, **kwargs):
        if tensors[0].ndim == 5 and tensors[0].shape[1] == 24:
            input_threads.append(threading.get_ident())
            narrowed.append(any(not tensor.is_contiguous() for tensor in tensors))
        return cat(tensors, *args, **kwargs)

    def recorded_to(tensor, *args, **kwargs):
        destination = kwargs.get("device", args[0] if args else None)
        if tensor.ndim == 5 and isinstance(destination, torch.device):
            if tensor.shape[1] == 24:
                input_threads.append(threading.get_ident())
            elif tensor.shape[1] == 3:
                output_threads.append(threading.get_ident())
        return to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", recorded_cat)
    monkeypatch.setattr(torch.Tensor, "to", recorded_to)
    with torch.inference_mode():
        serial = vae.decode(samples)
        dispatched = vae.decode(samples, tile_pool=pool)
        tiled_entry = vae.decode_tiled(samples, tile_pool=pool)
    assert input_threads and set(input_threads) == {caller}, "latent groups allocated on a worker"
    assert output_threads and set(output_threads) == {caller}, "decoded batches copied on a worker"
    assert any(narrowed)
    assert dispatched.shape == serial.shape
    assert dispatched.dtype == serial.dtype and dispatched.device == serial.device
    assert torch.isfinite(dispatched).all()
    torch.testing.assert_close(dispatched, serial, rtol=0, atol=0)
    torch.testing.assert_close(tiled_entry, serial, rtol=0, atol=0)
    if frames == 7:
        monkeypatch.setattr(sd.model_management, "get_all_torch_devices", lambda **kwargs: pool.devices)
        branch = vae.with_execution_preferences(max_gpus=2, strategy="exact:2:require:spatial")
        seen = []
        evaluate = MiniMaxH3VideoVAE.decode_tile_batch

        def record(model, tile):
            seen.append((id(model), threading.get_ident()))
            return evaluate(model, tile)

        with monkeypatch.context() as patch, torch.inference_mode():
            patch.setattr(MiniMaxH3VideoVAE, "decode_tile_batch", record)
            torch.testing.assert_close(branch.decode(samples), serial, rtol=0, atol=0)
        assert len({model for model, _ in seen}) == 2
        assert all(thread != caller for _, thread in seen)
        assert getattr(vae, "_execution_preferences", None) is None
        assert all(memory_reservations.reserved(device) == 0 for device in pool.devices)
    if frames == 8:
        replica = vae.patcher.get_additional_models_with_key("multigpu")[0]
        def cancelled(tile):
            raise RuntimeError("row cancelled")
        with monkeypatch.context() as patch:
            patch.setattr(replica.model, "decode_tile_batch", cancelled)
            with torch.inference_mode(), pytest.raises(RuntimeError, match="row cancelled"):
                vae.decode(samples + 1, tile_pool=pool)
        with torch.inference_mode():
            reused = vae.decode(samples, tile_pool=pool)
        torch.testing.assert_close(reused, serial, rtol=0, atol=0)

        unused = deepcopy(model)
        for channels in (24, 3):
            release, copied = (threading.Event() for _ in range(2))

            def fail_copy(tensor, *args, **kwargs):
                destination = kwargs.get("device", args[0] if args else None)
                if (tensor.ndim == 5 and tensor.shape[1] == channels
                        and isinstance(destination, torch.device) and not copied.is_set()
                        and (channels == 3 or destination == replica.load_device)):
                    assert memory_reservations.current() is not None
                    copied.set()
                    assert release.wait(30)
                    raise RuntimeError("batch copy failed")
                return to(tensor, *args, **kwargs)

            def decode():
                with torch.inference_mode():
                    return vae.decode(samples, tile_pool=pool)

            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, "to", fail_copy)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(decode)
                    try:
                        assert copied.wait(30)
                        for patcher in (vae.patcher, replica):
                            other = copy(vae)
                            other.patcher, other.first_stage_model, other.device = patcher, patcher.model, patcher.load_device
                            with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                                other.decode(samples)
                            assert refused.value.reason == memory_reservations.MODEL_IN_USE
                        assert not pending.done()
                        other = copy(vae)
                        other.first_stage_model, other.device = unused, torch.device("cpu", 2)
                        other.patcher = model_patcher.ModelPatcher(unused, other.device, torch.device("cpu"))
                        with torch.inference_mode():
                            torch.testing.assert_close(other.decode(samples), serial, rtol=0, atol=0)
                    finally:
                        release.set()
                    with pytest.raises(RuntimeError, match="batch copy failed"):
                        pending.result(timeout=30)
            assert copied.is_set()
            assert all(memory_reservations.reserved(device) == 0 for device in pool.devices)
            with torch.inference_mode():
                torch.testing.assert_close(decode(), serial, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["encode", "decode"])
def test_vae_preferences_reach_ordinary_calls_without_changing_other_branches(method, pool, tmp_path, monkeypatch, caplog):
    from dinkster_inference.taesd.taesd import TAESD

    original = TAESD()
    rng = torch.Generator().manual_seed(2374)
    weights = {key: torch.randn(value.shape, generator=rng) * 0.01
               for key, value in original.state_dict().items()}
    weights["vae_scale"].fill_(1)
    checkpoint = tmp_path / "vae.pt"
    torch.save(weights, checkpoint)
    vae = sd.VAE(sd=weights, device=pool.devices[0], dtype=torch.float32)
    vae.patcher.cached_patcher_init = (sd.load_vae_patcher, (str(checkpoint), None, pool.devices[0]))
    monkeypatch.setattr(sd.model_management, "get_all_torch_devices", lambda **kwargs: pool.devices)
    # The execution host owns Torch thread-local state, outside the library.
    monkeypatch.setattr(sd.model_management, "capture_worker_call", lambda fn: torch.inference_mode()(fn))
    samples = (torch.arange(3 * 24 * 32 * 3).reshape(3, 24, 32, 3).float() / 10000
               if method == "encode" else torch.arange(3 * 4 * 3 * 4).reshape(3, 4, 3, 4).float() / 100)
    parameter = "pixel_samples" if method == "encode" else "samples_in"
    with torch.inference_mode():
        expected = torch.cat([getattr(vae, method)(item.unsqueeze(0)) for item in samples])
        ordinary = getattr(vae, method)(samples)
        branch = vae.with_execution_preferences(max_gpus=2, strategy="exact:2:require:batch")
        reset = branch.with_execution_preferences(strategy="auto")
        seen = []
        evaluate = getattr(TAESD, method)
        caller = threading.get_ident()

        def recorded(model, values):
            seen.append((id(model), threading.get_ident(), values.shape[0]))
            return evaluate(model, values)

        with monkeypatch.context() as patch:
            patch.setattr(TAESD, method, recorded)
            actual = getattr(branch, method)(**{parameter: samples})
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert len({model for model, _, _ in seen}) == 2
        assert all(thread != caller and batch == 1 for _, thread, batch in seen)
        torch.testing.assert_close(getattr(vae, method)(samples), ordinary, rtol=0, atol=0)
        torch.testing.assert_close(getattr(reset, method)(samples), ordinary, rtol=0, atol=0)
        assert vae.patcher.get_additional_models_with_key("multigpu") == []
        with pytest.raises(ValueError, match="not enough devices"):
            getattr(branch, method)(samples[:1])
        preferred_limit = vae.with_execution_preferences(max_gpus=3, strategy="batch")
        torch.testing.assert_close(getattr(preferred_limit, method)(samples), expected, rtol=1e-5, atol=1e-6)
        assert "using 2 devices below preferred limit 3" in caplog.text
        required_count = vae.with_execution_preferences(max_gpus=3, strategy="exact:3:require:batch")
        with pytest.raises(ValueError, match="not enough devices"):
            getattr(required_count, method)(samples)
        required_chunks = vae.with_execution_preferences(strategy="require:chunks")
        with pytest.raises(ValueError, match="temporal chunk.*spatial tiles"):
            getattr(required_chunks, method)(samples)
        prefer_chunks = vae.with_execution_preferences(strategy="chunks")
        torch.testing.assert_close(getattr(prefer_chunks, method)(samples), ordinary, rtol=0, atol=0)
        assert "Keeping ordinary VAE execution" in caplog.text

        def oom(model, values):
            raise sd.model_management.OOM_EXCEPTION("required batch failure")

        with monkeypatch.context() as patch:
            patch.setattr(TAESD, method, oom)
            with pytest.raises(RuntimeError, match="Required VAE execution.*recovery is disabled"):
                getattr(branch, method)(samples)
        assert all(memory_reservations.reserved(device) == 0 for device in pool.devices)
        torch.testing.assert_close(getattr(branch, method)(samples), expected, rtol=1e-5, atol=1e-6)


def test_spatial_preferences_keep_explicit_tiling_separate_from_ordinary_decode_and_encode(pool, tmp_path, monkeypatch, caplog):
    from dinkster_inference.taesd.taesd import TAESD

    original = TAESD()
    rng = torch.Generator().manual_seed(2374)
    weights = {key: torch.randn(value.shape, generator=rng) * 0.01
               for key, value in original.state_dict().items()}
    weights["vae_scale"].fill_(1)
    checkpoint = tmp_path / "spatial.pt"
    torch.save(weights, checkpoint)
    vae = sd.VAE(sd=weights, device=pool.devices[0], dtype=torch.float32)
    vae.patcher.cached_patcher_init = (sd.load_vae_patcher, (str(checkpoint), None, pool.devices[0]))
    monkeypatch.setattr(sd.model_management, "get_all_torch_devices", lambda **kwargs: pool.devices)
    monkeypatch.setattr(sd.model_management, "capture_worker_call", lambda fn: torch.inference_mode()(fn))
    samples = torch.arange(4 * 9 * 13).reshape(1, 4, 9, 13).float() / 100
    required = vae.with_execution_preferences(max_gpus=2, strategy="exact:2:require:spatial")
    preferred = vae.with_execution_preferences(max_gpus=2, strategy="spatial")
    settings = dict(tile_x=6, tile_y=6, overlap=2)
    existing_threads = {thread.ident for thread in threading.enumerate()}
    with torch.inference_mode():
        serial = vae.decode_tiled(samples, **settings)
        actual = required.decode_tiled(samples, **settings)
        torch.testing.assert_close(actual, serial, rtol=0, atol=0)
        with pytest.raises(ValueError, match="ordinary decode has no spatial tile adapter"):
            required.decode(samples)
        with pytest.raises(ValueError, match="decode, not encode"):
            required.encode(torch.zeros(1, 24, 32, 3))
        video = samples.unsqueeze(2).expand(-1, -1, 5, -1, -1)
        with pytest.raises(ValueError, match="cannot substitute for temporal tile splitting"):
            required.decode_tiled(video, tile_t=4, **settings)
        with pytest.raises(ValueError, match="cannot substitute for temporal tile splitting"):
            required.decode_tiled(video, 6, 6, 2, 4)
        torch.testing.assert_close(preferred.decode(samples), vae.decode(samples), rtol=0, atol=0)
        assert "Keeping ordinary VAE execution" in caplog.text
        with memory_reservations.executing([vae.patcher]):
            with pytest.raises(memory_reservations.AdmissionRefused):
                Context().run(required.decode_tiled, samples, **settings)
        def fail(model, tile):
            raise RuntimeError("spatial worker failed")

        with monkeypatch.context() as patch:
            patch.setattr(TAESD, "decode", fail)
            with pytest.raises(RuntimeError, match="spatial worker failed"):
                required.decode_tiled(samples, **settings)
        torch.testing.assert_close(required.decode_tiled(samples, **settings), serial, rtol=0, atol=0)
        assert vae.patcher.get_additional_models_with_key("multigpu") == []
        assert all(memory_reservations.reserved(device) == 0 for device in pool.devices)
        assert not any(thread.ident not in existing_threads and thread.name.endswith("(_worker_loop)") for thread in threading.enumerate())
