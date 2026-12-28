"""No-churn outputs of the four Karras samplers that can add churn, for comparing two checkouts value by value."""
import hashlib
import sys

import torch

import dinkster_inference.cli_args as cli_args

cli_args.args.cpu = True

from dinkster_inference.k_diffusion import sampling  # noqa: E402

device = torch.device(sys.argv[1])
sigmas = torch.tensor([14.6, 7.0, 3.0, 1.2, 0.4, 0.0], device=device)


class Model:
    noise = None

    def __call__(self, x, sigma, **extra_args):
        return x * 0.5 + torch.sin(x) * 0.1


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


x = (torch.linspace(-1.0, 1.0, 2 * 4 * 8 * 8).reshape(2, 4, 8, 8) * 14.6).to(device)
for name in ("euler", "heun", "dpm_2", "heunpp2"):
    fn = getattr(sampling, f"sample_{name}")
    for label, extra in (("no seed", {}), ("seed 739", {"seed": 739})):
        torch.manual_seed(1)
        before = torch.get_rng_state()
        out = fn(Model(), x.clone(), sigmas, extra_args=dict(extra), disable=True)
        untouched = torch.equal(torch.get_rng_state(), before)
        print(f"{name} s_churn=0 {label}: {digest(out)} global stream untouched {untouched}")
