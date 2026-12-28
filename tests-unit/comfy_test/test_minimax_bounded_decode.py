"""Real CPU decoder checks for bounded projection inside the existing rolling decode."""

from types import MethodType

import pytest
import torch

from dinkster_inference.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from dinkster_inference.ldm.minimax.vae import MiniMaxH3VideoVAE, ViT3DDecoder, unpatchify


def _full_decode(self, x):
    """The full-token projection reference, including the original suffix rows."""
    b, _, t, h, w = x.shape
    hidden = self.x_embedder(x.flatten(2).transpose(1, 2))
    hidden = torch.cat([hidden, self.register_tokens.expand(b, -1, -1), torch.zeros_like(hidden[:, :1])], dim=1)
    ids = self._token_ids(t, h, w, x.device, x.dtype).expand(b, -1, -1)
    suffix = torch.zeros(b, self.num_register_tokens + 1, self.pos_embed.n_dim, dtype=x.dtype, device=x.device)
    rope = self.pos_embed(torch.cat([ids, suffix], dim=1))
    for block in self.transformer_blocks:
        hidden = block(hidden, rope)
    projected = self.proj_out(self.norm_out(hidden))[:, :t * h * w]
    return unpatchify(projected, b, t, h, w, self.out_channels, self.patch_size_t, self.patch_size)


@pytest.mark.parametrize("batch,t,h,w,tiling,still_frame", [
    (2, 1, 4, 3, False, None),  # still: repeated clip, first retained frame, distinct batch items
    (2, 1, 5, 7, True, 2),      # single-latent decoder and spatial seams
    (1, 2, 3, 5, False, None),  # shorter than one temporal window, repeated tail padding
    (2, 5, 4, 4, True, None),   # exact spatial tile edge
    (2, 7, 5, 7, True, None),   # one rolling-window boundary and crossing spatial seams
    (1, 8, 7, 9, True, None),   # partial temporal tail and several spatial tiles
    (1, 12, 4, 5, True, None),  # two rolling boundaries, exact temporal padding boundary
])
def test_bounded_decode_matches_full_projection_across_rolling_tiles(monkeypatch, batch, t, h, w, tiling, still_frame):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(2374)
        vae = MiniMaxH3VideoVAE(encoder=False, decoder=False, space_down=(2,), time_down=(4,),
                              tile_size=8, tile_overlap_min=4, tiling=tiling, still_frame=still_frame)
        vae.post_quant_conv = torch.nn.Conv3d(24, 4, 1)
        vae.decoder = ViT3DDecoder(patch_size=2, in_channels=4, num_layers=2, heads=2, dim_head=16)
        for name, parameter in vae.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.fill_(1.0)
            else:
                parameter.uniform_(-0.2, 0.2)
        z = torch.randn(batch, 24, t, h, w)
        projected_rows = []
        hook = vae.decoder.proj_out.register_forward_pre_hook(lambda module, inputs: projected_rows.append(inputs[0].shape[1]))
        try:
            actual = vae.decode(z)
        finally:
            hook.remove()
        max_rows = min(h, 4) * min(w, 4) if tiling else h * w
        assert projected_rows and max(projected_rows) <= max_rows

        with monkeypatch.context() as reference:
            reference.setattr(vae.decoder, "forward", MethodType(_full_decode, vae.decoder))
            expected = vae.decode(z)
        assert expected.std() > 0.01  # nonconstant output catches swapped frames, tiles and batches
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
        # Compare every pixel, including overlap intersections, the first/last frame and padded tails.
        assert actual.shape == vae.decode_output_shape(z.shape)
        supplied = torch.full_like(expected, float("nan"))
        assert vae.decode(z, output_buffer=supplied) is supplied
        torch.testing.assert_close(supplied, expected, rtol=1e-5, atol=2e-6)
