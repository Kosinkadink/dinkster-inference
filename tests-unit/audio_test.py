import os
import subprocess
import sys


def test_filtering_loads_scipy_only_when_needed_and_preserves_equalizer_gradient():
    subprocess.run([sys.executable, "-c", """
import math
import sys

import numpy as np
import torch

assert torch.cuda.device_count() == 0 and not torch.cuda.is_available()
from dinkster_inference import audio

waveform = torch.tensor([[0.5, 0, -0.2, 0.1, 0, 0, 0.3, 0],
                         [0, -0.25, 0, 0, 0.4, 0.1, 0, 0]], dtype=torch.float64,
                        requires_grad=True)
resampled = audio.resample(waveform, 16000, 8000)
assert resampled.shape == (2, 4)
assert "scipy.signal" not in sys.modules

filtered = audio.equalizer_biquad(waveform, 16000, 1300, 7.5)
assert "scipy.signal" in sys.modules
from scipy.signal import lfilter

w0 = 2 * math.pi * 1300 / 16000
amplitude = 10 ** (7.5 / 40)
alpha = math.sin(w0) / (2 * 0.707)
a0 = 1 + alpha / amplitude
a = [1, -2 * math.cos(w0) / a0, (1 - alpha / amplitude) / a0]
b = [(1 + alpha * amplitude) / a0, -2 * math.cos(w0) / a0,
     (1 - alpha * amplitude) / a0]
expected = lfilter(b, a, waveform.detach().numpy())
assert np.max(np.abs(expected)) < 1
np.testing.assert_allclose(filtered.detach().numpy(), expected, rtol=0, atol=1e-14)

filtered.square().sum().backward()
response = lfilter(b, a, np.eye(waveform.shape[-1]))
expected_gradient = (2 * expected) @ response.T
np.testing.assert_allclose(waveform.grad.numpy(), expected_gradient, rtol=0, atol=1e-14)
"""], check=True, timeout=60, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "DINKSTER_ACCELERATOR": "cpu"})
