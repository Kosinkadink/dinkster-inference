"""A shared packed model keeps each sampler's audio boundary execution-local."""

from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference import context_windows, latent_formats, model_base, samplers


@pytest.mark.parametrize("other_shapes,windowed", [
    (None, False),
    (((1, 1, 3, 2, 2), (1, 1, 2, 9)), False),
    (((1, 1, 3, 2, 2), (1, 1, 2, 9)), True),
])
@pytest.mark.parametrize("fail", [False, True])
def test_interleaved_shared_model_keeps_packed_audio_boundary(monkeypatch, other_shapes, fail, windowed):
    model = model_base.MiniMaxH3.__new__(model_base.MiniMaxH3)
    torch.nn.Module.__init__(model)
    model.latent_format = latent_formats.LatentFormat()
    model.diffusion_model = SimpleNamespace(patch_size=(1, 2, 2))
    model.concat_keys = ()
    model.model_sampling = SimpleNamespace(
        audio_scale=4.0,
        shift=1.0,
        audio_shift=1.0,
        noise_scaling=lambda sigma, noise, latent: latent,
        inverse_noise_scaling=lambda sigma, latent: latent,
    )
    patcher = SimpleNamespace(
        get_additional_models_with_key=lambda key: [],
        model=SimpleNamespace(get_writable_model=lambda *a: None),
        load_device=torch.device("cpu"),
    )
    def process_conds(model, noise, c, *a, latent_shapes=None, **kw):
        return {"positive": [{"model_conds": model.extra_conds(noise=noise, latent_shapes=latent_shapes)}]}

    monkeypatch.setattr(samplers, "process_conds", process_conds)
    original = torch.arange(1.0, 31.0).reshape(1, 1, 30)
    outer_shapes = ((1, 1, 2, 2, 2), (1, 1, 2, 11))

    def guider():
        return SimpleNamespace(inner_model=model, model_patcher=patcher, model_options={}, conds={})

    def sample(g, shapes, run):
        return samplers.CFGGuider.inner_sample(
            g, torch.zeros_like(original), original.clone(),
            torch.device("cpu"), SimpleNamespace(sample=run), torch.tensor([1.0, 0.0]),
            None, None, True, 0, latent_shapes=shapes,
        )

    def inner(g, sigmas, extra, callback, noise, latent, mask, disable):
        expected = original.clone()
        if other_shapes is not None:
            expected[..., 12:] *= 4
        torch.testing.assert_close(latent, expected)
        assert g.conds["positive"][0]["model_conds"]["minimax_payload"].cond["audio_scale"] == (4.0 if other_shapes else 1.0)
        if windowed and other_shapes is not None:
            handler = context_windows.IndexListContextHandler(
                context_windows.ContextSchedule("test", lambda *a: [[0, 1], [1, 2]]),
                None, context_length=2, context_overlap=1, dim=2, sequential_steps=1,
            )

            def warmup(g, sigmas, extra, callback, noise, latent, mask, disable):
                shapes = extra["model_options"]["latent_shapes"]
                boundary = 8
                # Each video window has two 2x2 frames. Scaling must stop there,
                # regardless of the full video's twelve-value boundary.
                expected = latent.clone()
                expected[..., boundary:] /= 4
                torch.testing.assert_close(model.process_latent_out(latent, latent_shapes=shapes), expected)

                def predict(x, sigma, **kwargs):
                    injected = latent.clone()
                    injected[..., :boundary] *= 0.999
                    injected[..., boundary:] /= 4
                    torch.testing.assert_close(x, injected)
                    return x

                predict.inner_model = model
                inpaint = samplers.KSamplerX0Inpaint(predict, sigmas)
                inpaint.noise, inpaint.latent_image = noise, latent
                inpaint(torch.zeros_like(latent), sigmas[:1], torch.zeros_like(latent), model_options=extra["model_options"])
                if fail:
                    raise RuntimeError("interrupted sampling")
                return latent

            result = handler.sample_sequential(warmup, g, sigmas, extra, callback, noise, latent, mask, disable)
            torch.testing.assert_close(result, expected)
        if fail:
            raise RuntimeError("interrupted sampling")
        return latent

    def outer(g, sigmas, extra, callback, noise, latent, mask, disable):
        expected = original.clone()
        expected[..., 8:] *= 4
        torch.testing.assert_close(latent, expected)
        if fail:
            with pytest.raises(RuntimeError, match="interrupted sampling"):
                sample(guider(), other_shapes, inner)
        else:
            torch.testing.assert_close(sample(guider(), other_shapes, inner), original)
        return latent

    result = sample(guider(), outer_shapes, outer)
    torch.testing.assert_close(result, original)
    # A later ordinary execution must not inherit a packed audio schedule.
    torch.testing.assert_close(model.process_latent_out(original), original)
