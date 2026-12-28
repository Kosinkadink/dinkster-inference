import hashlib
import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from dinkster_inference.ldm.magi2.conditioning import Sequence
from dinkster_inference.ldm.magi2.sampling import append_video_tail, denoise, latent_lengths, sample_noise


@pytest.mark.parametrize("fps,audio_len", [(25.0, 3), (12.5, 41)])
def test_asymmetric_sequence_roundtrip(fps, audio_len):
    text = torch.arange(3 * 5120).reshape(3, 5120).to(torch.bfloat16)
    seq = Sequence(grid=(3, 2, 5), fps=fps, audio_len=audio_len, text=text)
    video = torch.arange(48 * 3 * 2 * 5, dtype=torch.float32).reshape(48, 3, 2, 5)
    audio = torch.arange(audio_len * 64, dtype=torch.float32).reshape(audio_len, 64) + 9000
    frame_times = torch.tensor([0.0, 0.3, 0.8])
    span = max(9 / fps, audio_len / 43.066)

    def model(x, supplied_text, coords, modality, time_features):
        assert x.shape == (30 + audio_len + 3, 64)
        assert x.dtype == coords.dtype == time_features.dtype == torch.float32
        assert modality.dtype == torch.int64
        torch.testing.assert_close(supplied_text, text, rtol=0, atol=0)
        for t in range(3):
            for h in range(2):
                for w in range(5):
                    row = t * 10 + h * 5 + w
                    torch.testing.assert_close(x[row, :48], video[:, t, h, w], rtol=0, atol=0)
                    assert torch.count_nonzero(x[row, 48:]) == 0
                    pos = 0 if t == 0 else (1 / fps + (t - 0.5) * (span - 1 / fps) / 2) * 5
                    torch.testing.assert_close(coords[row], torch.tensor([0, pos, h, w, 3, 2, 5, 3, 2, 5], dtype=torch.float32))
                    phase = float(frame_times[t]) * 1000 * math.exp(-math.log(10000) * 7 / 32)
                    assert float(time_features[row, 7]) == pytest.approx(math.cos(phase), abs=2e-5)
                    assert float(time_features[row, 39]) == pytest.approx(math.sin(phase), abs=2e-5)
        torch.testing.assert_close(x[30:30 + audio_len], audio, rtol=0, atol=0)
        for a in range(audio_len):
            torch.testing.assert_close(coords[30 + a], torch.tensor([1, (a + 0.5) * span * 5 / audio_len, 0, 0, audio_len, 1, 1, audio_len, 1, 1]))
        assert modality.tolist() == [0] * 30 + [1] * audio_len + [2] * 3
        assert torch.count_nonzero(x[-3:]) == 0
        for i in range(3):
            torch.testing.assert_close(coords[30 + audio_len + i], torch.tensor([2 + i, 0, 0, 0, 3, 1, 1, 1, 1, 1], dtype=torch.float32))
        torch.testing.assert_close(time_features[-3:, :32], torch.ones(3, 32))
        assert torch.count_nonzero(time_features[-3:, 32:]) == 0
        assert float(time_features[30, 0]) == pytest.approx(math.cos(600), abs=1e-6)
        return x * 2 + 3

    vv, av = seq.forward(model, video, frame_times, audio, 0.6)
    torch.testing.assert_close(vv, video * 2 + 3)
    torch.testing.assert_close(av, audio * 2 + 3)


@pytest.mark.parametrize("audio_len", [1, 7])
def test_sequence_calls_real_transformer_forward_with_per_call_source(monkeypatch, audio_len):
    from dinkster_inference.ldm.magi2 import model as magi2

    class Projection(torch.nn.Module):
        def __init__(self, inputs, outputs, **kwargs):
            super().__init__()
            self.out_features = outputs

        def forward(self, x):
            if self.out_features == 24576:
                return x[:, :1].expand(-1, 24576)
            return x[:, :self.out_features]

    class BoundaryBlock(torch.nn.Module):
        def __init__(self, index, **kwargs):
            super().__init__()
            self.index = index

        def forward(self, streams, sizes, rope, source, options):
            assert sizes == [4, audio_len, 3]
            # Only one block changes the fixture, so changing the per-call
            # source has an independently calculable effect on both streams.
            return streams + source.offset if self.index == 2 else streams

    # Execute the production top-level forward without release-sized matrices.
    # Block math and real-weight parity are deliberately outside this fixture.
    monkeypatch.setattr(magi2, "Magi2Block", BoundaryBlock)
    model = magi2.Magi2Transformer(
        device="cpu", dtype=torch.float32, operations=SimpleNamespace(Linear=Projection),
    )
    sequence = Sequence(grid=(2, 1, 2), fps=25, audio_len=audio_len,
                        text=torch.zeros(3, 5120, dtype=torch.bfloat16))
    video = torch.full((48, 2, 1, 2), 2.0)
    audio = torch.full((audio_len, 64), -3.0)
    times = torch.tensor([0.0, 0.4])
    original_coords = sequence.coords.clone()
    for offset in (1.0, 4.0):
        source = SimpleNamespace(offset=offset)
        vv, av = sequence.forward(partial(model, source=source), video, times, audio, 0.7)
        expected = []
        for time, base, channels in ((0.0, 2.0, 48), (0.4, 2.0, 48), (0.7, -3.0, 64)):
            phases = [time * 1000 * math.exp(-math.log(10000) * i / 32) for i in range(32)]
            features = [math.cos(p) + offset for p in phases] + [math.sin(p) + offset for p in phases]
            rms = math.sqrt((sum(f * f for f in features) + (24576 - 64) * (base + offset) ** 2) / 24576 + 1e-6)
            expected.append(torch.tensor(features[:channels]) / rms)
        assert vv.shape == video.shape and av.shape == audio.shape
        assert vv.dtype == av.dtype == torch.float32
        torch.testing.assert_close(vv[:, 0], expected[0][:, None, None].expand(48, 1, 2))
        torch.testing.assert_close(vv[:, 1], expected[1][:, None, None].expand(48, 1, 2))
        # FP32 frequency/phase rounding differs from the scalar FP64 reference.
        torch.testing.assert_close(av, expected[2].expand(audio_len, 64), atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(sequence.coords, original_coords, rtol=0, atol=0)


@pytest.mark.parametrize("steps,locked", [(2, False), (2, True), (16, True)])
def test_joint_euler_uses_independent_deltas_and_holds_first_frame(steps, locked):
    seq = Sequence(grid=(2, 1, 3), fps=25, audio_len=7, text=torch.zeros(1, 5120, dtype=torch.bfloat16))
    video = torch.full((48, 2, 1, 3), 17.0)
    audio = torch.full((7, 64), -5.0)
    first = torch.arange(144, dtype=torch.float32).reshape(48, 1, 1, 3) if locked else None
    vc = [7 * (steps - i) / (steps + 6 * (steps - i)) for i in range(steps + 1)]
    ac = [3 * (steps - i) / (steps + 2 * (steps - i)) for i in range(steps + 1)]
    expected_video, expected_audio, calls = 17.0, -5.0, 0

    def model(x, text, coords, modality, time_features):
        nonlocal expected_video, expected_audio, calls
        if locked:
            torch.testing.assert_close(x[:3, :48], first[:, 0, 0].T, rtol=0, atol=0)
            torch.testing.assert_close(time_features[:3, :32], torch.ones(3, 32))
            assert torch.count_nonzero(time_features[:3, 32:]) == 0
        else:
            torch.testing.assert_close(x[:3, :48], torch.full((3, 48), expected_video))
        torch.testing.assert_close(x[3:6, :48], torch.full((3, 48), expected_video))
        torch.testing.assert_close(x[6:13], torch.full((7, 64), expected_audio))
        assert float(time_features[3, 0]) == pytest.approx(math.cos(vc[calls] * 1000), abs=1e-4)
        assert float(time_features[6, 0]) == pytest.approx(math.cos(ac[calls] * 1000), abs=1e-4)
        velocity = torch.zeros_like(x)
        velocity[:6] = calls + 2
        velocity[6:13] = 2 * calls + 3
        expected_video -= (calls + 2) * (vc[calls] - vc[calls + 1])
        expected_audio -= (2 * calls + 3) * (ac[calls] - ac[calls + 1])
        calls += 1
        return velocity

    output_video, output_audio = denoise(model, seq, video=video, audio=audio, first_frame=first, steps=steps)
    assert calls == steps
    torch.testing.assert_close(output_video[:, 1:], torch.full_like(output_video[:, 1:], expected_video))
    torch.testing.assert_close(output_audio, torch.full_like(audio, expected_audio))
    if locked:
        torch.testing.assert_close(output_video[:, :1], first, rtol=0, atol=0)
    else:
        torch.testing.assert_close(output_video[:, :1], torch.full_like(output_video[:, :1], expected_video))
    assert torch.all(video == 17) and torch.all(audio == -5)


@pytest.mark.parametrize("fps,video_len,saved", [(25.0, 63, 250), (12.5, 32, 125)])
def test_lengths_cover_actual_clip_and_tail(fps, video_len, saved):
    assert latent_lengths(10, fps) == (video_len, 431)
    frames = torch.arange(saved - int(fps == 25))[:, None]
    result = append_video_tail(frames, fps)
    assert len(result) == saved
    torch.testing.assert_close(result[:len(frames)], frames)
    assert result[-1] == frames[-1]
    # Cross the rounding tolerance and the stride boundary on both sides.
    assert latent_lengths(10 + 1e-8, fps) == (video_len, 431)
    next_video, next_audio = latent_lengths(10 + 1e-5, fps)
    assert next_video == video_len + 1
    assert next_audio == math.ceil((saved + 4) / fps * 44100 / 1024)
    assert latent_lengths(0.001, fps)[0] == 1


def test_host_noise_streams_ignore_global_rng_and_default_dtype():
    state = torch.random.get_rng_state()
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        outputs = []
        for stream in ("base_video", "base_audio"):
            digest = hashlib.sha256(f"73:{stream}".encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2 ** 63))
            expected = torch.randn((1, 2, 3), generator=generator, dtype=torch.float32)
            actual = sample_noise((1, 2, 3), seed=73, stream=stream)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            outputs.append(actual)
        assert not torch.equal(*outputs)
        assert torch.equal(state, torch.random.get_rng_state())
    finally:
        torch.set_default_dtype(dtype)
