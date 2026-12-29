"""Joint MAGI-2 Euler clocks, host noise and decoded-frame tail geometry.

This independently authored boundary starts with encoded features and latents;
it does not load models, encode media, decode latents or mux output.
"""

import hashlib
import math

import torch


def tail_frames(fps: float) -> int:
    if fps not in (12.5, 25.0):
        raise ValueError("fps must be 12.5 or 25")
    return int(fps == 25.0)


def latent_lengths(seconds: float, fps: float) -> tuple[int, int]:
    """Smallest stride-4 video covering duration with tail, and covering audio."""
    tail = tail_frames(fps)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    frames = seconds * fps
    if math.isclose(frames, round(frames), rel_tol=0, abs_tol=1e-6):
        frames = round(frames)
    video = max(1, 1 + math.ceil((frames - 1 - tail) / 4))
    saved_frames = 1 + 4 * (video - 1) + tail
    return video, max(1, math.ceil(saved_frames / fps * 44100 / 1024))


def append_video_tail(frames: torch.Tensor, fps: float) -> torch.Tensor:
    """Append the 25 fps final-frame copy to decoded [frames,...] output."""
    tail = tail_frames(fps)
    if frames.ndim == 0 or frames.shape[0] == 0:
        raise ValueError("decoded frames must have a nonempty frame axis")
    return torch.cat((frames, frames[-1:]), dim=0) if tail else frames


def sample_noise(shape, *, seed: int, stream: str, device="cpu") -> torch.Tensor:
    """Draw independent CPU FP32 noise, then transfer to the caller's device."""
    if stream not in ("base_video", "base_audio"):
        raise ValueError("stream must be base_video or base_audio")
    digest = hashlib.sha256(f"{seed}:{stream}".encode("utf-8")).digest()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32).to(device)


def denoise_base_model(model, seq, *, video: torch.Tensor, audio: torch.Tensor,
                       first_frame: torch.Tensor | None = None, steps: int = 16,
                       transformer_options=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Run encoded joint sampling through BaseModel.apply_model and its hooks.

    The wrapper owns expert-source selection. The two clocks stay in packed
    time_features; the generic single-sigma input is unused by this wrapper.
    """
    options = {} if transformer_options is None else transformer_options

    def forward(x, text, coords, modality, time_features):
        return model.apply_model(x, None, c_crossattn=text, transformer_options=options,
                                 coords=coords, modality=modality, time_features=time_features)

    return denoise(forward, seq, video=video, audio=audio, first_frame=first_frame, steps=steps)


def denoise(model, seq, *, video: torch.Tensor, audio: torch.Tensor,
            first_frame: torch.Tensor | None = None, steps: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Run joint Euler without CFG; restore the clean I2V frame at every step.

    Inputs remain unchanged. The caller owns autograd mode and cancellation.
    Video and audio use shifts 7 and 3 and their own positive Euler deltas.
    """
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if first_frame is not None:
        if first_frame.shape != (48, 1, *seq.grid[1:]) or first_frame.dtype != torch.float32 or first_frame.device != video.device:
            raise ValueError("first_frame must be FP32 [48,1,H,W] on the video device")
        first_frame = first_frame.clone()
    base = torch.linspace(1, 0, steps + 1, device=video.device, dtype=torch.float32)
    video_clock = 7 * base / (1 + 6 * base)
    audio_clock = 3 * base / (1 + 2 * base)
    video = video.clone()
    audio = audio.clone()
    for step in range(steps):
        if first_frame is not None:
            video[:, :1] = first_frame
        times = video_clock[step].repeat(seq.grid[0])
        if first_frame is not None:
            times[0] = 0
        vv, av = seq.forward(model, video, times, audio, float(audio_clock[step]))
        video = video - vv * (video_clock[step] - video_clock[step + 1])
        audio = audio - av * (audio_clock[step] - audio_clock[step + 1])
        if first_frame is not None:
            video[:, :1] = first_frame
    return video, audio
