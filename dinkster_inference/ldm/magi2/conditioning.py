"""Independently authored packing of encoded MAGI-2 T2V and first-frame I2V inputs.

One request is one valid, unpadded sequence. Encoders and device placement belong
to the caller; this module does not tokenize prompts or normalize VAE latents.
"""

import math

import torch


def time_embedding(times: torch.Tensor) -> torch.Tensor:
    """Encode FP32 diffusion times as 32 cosines followed by 32 sines."""
    frequencies = torch.exp(torch.arange(32, dtype=torch.float32, device=times.device) * (-math.log(10000) / 32))
    phase = times[:, None] * 1000 * frequencies
    return torch.cat((phase.cos(), phase.sin()), dim=1)


class Sequence:
    """Pack video [48,T,H,W], audio [A,64] and BF16 text [L,5120].

    The callable receives (x, text, coords, modality, time_features) and returns
    FP32 [N,64] velocities. Text features follow modality-2 row order. Coordinates
    are order/t/h/w/T/H/W/refT/refH/refW; rows follow video (t,h,w), audio, text.
    The configured 43.066 audio position clock is distinct from the 44100/1024
    codec length clock. Both generated streams share their longer span.
    """

    def __init__(self, *, grid: tuple[int, int, int], fps: float, audio_len: int, text: torch.Tensor):
        if len(grid) != 3 or any(type(n) is not int or n <= 0 for n in grid):
            raise ValueError("grid must contain three positive integers")
        if fps not in (12.5, 25.0):
            raise ValueError("fps must be 12.5 or 25")
        if type(audio_len) is not int or audio_len <= 0:
            raise ValueError("audio_len must be a positive integer")
        if text.ndim != 2 or text.shape[1] != 5120 or text.dtype != torch.bfloat16:
            raise ValueError("text must be BF16 [L,5120] encoded features")
        self.grid, self.audio_len, self.text = grid, audio_len, text
        self.video_rows = math.prod(grid)
        self.valid = self.video_rows + audio_len + text.shape[0]
        device = text.device
        frames, height, width = grid
        seconds = max((1 + 4 * (frames - 1)) / fps, audio_len / 43.066)
        video_times = torch.zeros(frames, dtype=torch.float32, device=device)
        if frames > 1:
            video_times[1:] = (1 / fps + (torch.arange(frames - 1, device=device, dtype=torch.float32) + 0.5)
                               * (seconds - 1 / fps) / (frames - 1)) * 5
        axes = torch.meshgrid(video_times, torch.arange(height, device=device, dtype=torch.float32),
                              torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
        self.coords = torch.zeros((self.valid, 10), dtype=torch.float32, device=device)
        self.coords[:self.video_rows, 1:4] = torch.stack(axes, dim=-1).reshape(-1, 3)
        self.coords[:self.video_rows, 4:] = torch.tensor((*grid, *grid), device=device, dtype=torch.float32)
        audio_end = self.video_rows + audio_len
        self.coords[self.video_rows:audio_end, 0] = 1
        self.coords[self.video_rows:audio_end, 1] = (torch.arange(audio_len, device=device, dtype=torch.float32) + 0.5) * seconds * 5 / audio_len
        self.coords[self.video_rows:audio_end, 4:] = torch.tensor((audio_len, 1, 1, audio_len, 1, 1), device=device, dtype=torch.float32)
        self.coords[audio_end:, 0] = torch.arange(2, 2 + text.shape[0], device=device, dtype=torch.float32)
        self.coords[audio_end:, 4:] = torch.tensor((text.shape[0], 1, 1, 1, 1, 1), device=device, dtype=torch.float32)
        self.modality = torch.empty(self.valid, dtype=torch.int64, device=device)
        self.modality[:self.video_rows] = 0
        self.modality[self.video_rows:audio_end] = 1
        self.modality[audio_end:] = 2

    def forward(self, model, video: torch.Tensor, video_t: torch.Tensor, audio: torch.Tensor, audio_t: float):
        """Return video [48,T,H,W] and audio [A,64] FP32 velocities."""
        device = self.text.device
        if video.shape != (48, *self.grid) or audio.shape != (self.audio_len, 64):
            raise ValueError("video or audio shape does not match the sequence")
        if video_t.shape != (self.grid[0],):
            raise ValueError("video_t must contain one time per latent frame")
        if any(t.device != device or t.dtype != torch.float32 for t in (video, audio, video_t)):
            raise ValueError("video, audio and video_t must be FP32 on the text device")
        x = torch.zeros((self.valid, 64), device=device, dtype=torch.float32)
        x[:self.video_rows, :48] = video.permute(1, 2, 3, 0).reshape(-1, 48)
        audio_end = self.video_rows + self.audio_len
        x[self.video_rows:audio_end] = audio
        times = torch.zeros(self.valid, device=device, dtype=torch.float32)
        times[:self.video_rows] = video_t.repeat_interleave(self.grid[1] * self.grid[2])
        times[self.video_rows:audio_end] = audio_t
        velocity = model(x, self.text, self.coords, self.modality, time_embedding(times))
        if velocity.shape != x.shape or velocity.dtype != torch.float32 or velocity.device != device:
            raise ValueError("model must return FP32 [N,64] velocities on the sequence device")
        video_velocity = velocity[:self.video_rows, :48].reshape(*self.grid, 48).permute(3, 0, 1, 2)
        return video_velocity, velocity[self.video_rows:audio_end]
