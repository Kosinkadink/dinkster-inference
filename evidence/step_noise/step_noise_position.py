"""Where torch's global CPU stream stands after main's `prepare_noise`, for ordinary and indexed noise.

On main `prepare_noise` seeds the global stream and draws the initial noise from it, so the next
global CPU draw continues after those draws. This prints, per case, which private replay of the
seed's stream reproduces that next draw: one draw of the whole latent, or one draw per index up to
the largest index. Runs against the dinkster-inference checkout first on PYTHONPATH.
"""
import torch

import dinkster_inference.cli_args as cli_args

cli_args.args.cpu = True

import dinkster_inference.sample as sample_module  # noqa: E402

SEED = 739


def next_draws_after_replay(shape, replay):
    generator = torch.Generator().manual_seed(SEED)
    replay(generator)
    return torch.randn(shape, generator=generator)


for label, noise_inds, batch in (("ordinary", None, 2), ("indexed [0, 1]", [0, 1], 2), ("indexed [3, 5]", [3, 5], 2), ("indexed [5]", [5], 1)):
    for elements, sample_shape in (("256 elements per sample", (4, 8, 8)), ("84 elements per sample", (4, 3, 7))):
        latent = torch.zeros((batch, *sample_shape))
        noise = sample_module.prepare_noise(latent, SEED, noise_inds)
        following = torch.randn_like(latent)  # what a sampler's unseeded CPU draw receives on main
        whole = next_draws_after_replay(latent.shape, lambda g: torch.randn(latent.shape, generator=g))
        count = 0 if noise_inds is None else max(noise_inds) + 1
        per_index = next_draws_after_replay(latent.shape, lambda g: [torch.randn((1, *sample_shape), generator=g) for _ in range(count)])
        first_whole = torch.randn(latent.shape, generator=torch.Generator().manual_seed(SEED))
        print(f"{label}, {elements}: initial noise is the first whole draw: {torch.equal(noise, first_whole)};"
              f" next draw continues after one whole draw: {torch.equal(following, whole)};"
              f" after {count} single-sample draws: {torch.equal(following, per_index) if count else 'not applicable'}")
