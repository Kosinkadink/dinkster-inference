import copy
import contextvars
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.sd import VAE
from dinkster_inference import memory_reservations, model_management
from dinkster_inference.multigpu import MultiGPUThreadPool


def test_encode_reports_automatic_tiles_without_changing_recovered_pixels(monkeypatch, caplog):
    vae = VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"), dtype=torch.float32)
    pixels = torch.linspace(0, 1, 2 * 24 * 32 * 3).reshape(2, 24, 32, 3)
    notices = []
    with torch.inference_mode():
        expected = vae.encode_tiled(pixels, tile_x=512, tile_y=512, overlap=64)
        vae.encode(pixels, on_tiled_fallback=notices.append)
        assert notices == []
        forward = vae.first_stage_model.encode

        def allocation_failure(*args, **kwargs):
            monkeypatch.setattr(vae.first_stage_model, "encode", forward)
            raise torch.OutOfMemoryError("injected allocation failure")

        caplog.clear()
        monkeypatch.setattr(vae.first_stage_model, "encode", allocation_failure)
        actual = vae.encode(pixels, on_tiled_fallback=notices.append)
        assert caplog.messages == []
        monkeypatch.setattr(vae.first_stage_model, "encode", allocation_failure)
        legacy = vae.encode(pixels)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(legacy, expected, rtol=0, atol=0)
    assert notices == [{"tile_x": 512, "tile_y": 512, "overlap": 64}]
    assert caplog.messages == ["Warning: Ran out of memory when regular VAE encoding, retrying with tiled VAE encoding."]


@pytest.mark.parametrize("operation", ["encode", "encode_tiled", "decode", "decode_tiled"])
def test_vae_jobs_refuse_shared_models_through_cleanup_and_retry(operation, monkeypatch):
    vae = VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"), dtype=torch.float32)
    independent = VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"), dtype=torch.float32)
    clone = copy.copy(vae)
    clone.patcher = vae.patcher.clone()
    pixels = torch.linspace(0, 1, 2 * 5 * 7 * 3).reshape(2, 5, 7, 3)
    samples = pixels.movedim(-1, 1) * 2 - 1
    inputs = pixels if operation.startswith("encode") else samples
    options = {"tile_x": 8, "tile_y": 8, "overlap": 2} if operation.endswith("tiled") else {}

    def invoke(target):
        with torch.inference_mode():
            return getattr(target, operation)(inputs, **options)

    expected = invoke(independent)
    entered, release = threading.Event(), threading.Event()
    crop = vae.seamless_crop

    def fail_after_forward(*args):
        entered.set()
        assert release.wait(30)
        raise RuntimeError("injected cleanup failure")

    monkeypatch.setattr(vae, "seamless_crop", fail_after_forward)
    with ThreadPoolExecutor(max_workers=1) as executor:
        held = executor.submit(invoke, vae)
        try:
            assert entered.wait(30)
            # Refuse before even preparing input or asking the loader to mutate a patcher.
            with monkeypatch.context() as guard:
                def forbidden(*args, **kwargs):
                    pytest.fail("competing VAE changed state before refusal")

                guard.setattr(clone, "seamless_pad", forbidden)
                guard.setattr(model_management, "load_models_gpu", forbidden)
                for method in ("encode", "encode_tiled", "decode", "decode_tiled"):
                    with pytest.raises(memory_reservations.AdmissionRefused) as refused:
                        getattr(clone, method)(pixels if method.startswith("encode") else samples)
                    assert refused.value.reason == memory_reservations.MODEL_IN_USE
                    assert refused.value.temporary
            torch.testing.assert_close(invoke(independent), expected)
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="injected cleanup failure"):
            held.result(timeout=30)
    monkeypatch.setattr(vae, "seamless_crop", crop)
    torch.testing.assert_close(invoke(clone), expected)
    assert memory_reservations.current() is None


def test_vae_joins_caller_job_on_device_workers_and_nested_calls(monkeypatch):
    vaes = [VAE(sd={"pixel_space_vae": torch.tensor(1.0)}, device=torch.device("cpu"), dtype=torch.float32)
            for _ in range(2)]
    samples = torch.linspace(-1, 1, 2 * 3 * 5 * 7).reshape(2, 3, 5, 7)
    with memory_reservations.job() as caller:
        original_load = model_management.load_models_gpu

        def load(*args, **kwargs):
            assert memory_reservations.current() is caller
            return original_load(*args, **kwargs)

        monkeypatch.setattr(model_management, "load_models_gpu", load)
        devices = [torch.device("cpu", index) for index in range(2)]
        pool = MultiGPUThreadPool(devices)
        try:
            sibling = contextvars.copy_context()
            with memory_reservations.executing([vae.patcher for vae in vaes]):
                # A sibling context has the job but did not inherit this run.
                pool.submit(devices[0], sibling.run, vaes[0].decode, samples)
                output, error = pool.get_result(devices[0])
                assert output is None
                assert isinstance(error, memory_reservations.AdmissionRefused)
                assert error.reason == memory_reservations.MODEL_IN_USE and error.temporary
                for device, vae in zip(devices, vaes):
                    pool.submit(device, contextvars.copy_context().run, vae.decode, samples)
                for device in devices:
                    output, error = pool.get_result(device)
                    assert error is None, error
                    torch.testing.assert_close(output, ((samples + 1) / 2).movedim(1, -1))
            # Nested fallback helpers must not end the caller's execution scope.
            for vae in vaes:
                with torch.inference_mode(), memory_reservations.executing([vae.patcher]):
                    pixels = vae.decode_tiled(samples, tile_x=8, tile_y=8, overlap=2)
                    torch.testing.assert_close(vae.encode(pixels), samples, atol=1e-6, rtol=0)
                    assert memory_reservations.current() is caller
        finally:
            pool.shutdown()
