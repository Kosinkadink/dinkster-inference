"""Compares saved latent streams: differing values, largest difference and cosine."""
import sys

import torch

a, b = (torch.load(p) for p in sys.argv[1:3])
for i, (x, y) in enumerate(zip(a, b)):
    x, y = x.double().flatten(), y.double().flatten()
    cos = torch.dot(x, y) / (x.norm() * y.norm())
    print(f"stream {i}: {int((x != y).sum())} of {x.numel()} values differ, max abs {float((x - y).abs().max()):.4g}, "
          f"relative {float((x - y).norm() / x.norm()):.4g}, cosine {float(cos):.9f}")
