from contextlib import contextmanager
import math

import torch

from dinkster_inference.cli_args import args

args.cpu = True

from dinkster_inference.ldm.magi2.model import Dimensions, Magi2Block, Magi2Transformer
from dinkster_inference.model_detection import detect_unet_config


def test_release_detection_requires_head_major_banks_but_model_does_not_own_them():
    prefix = 'model.diffusion_model.'
    dense = Magi2Transformer(device='meta').state_dict(prefix=prefix)
    # Payload bytes in the release index minus 36 pairs of 16 and 8 GiB.
    assert sum(t.numel() * t.element_size() for t in dense.values()) == 37373183488
    root = prefix + 'block.layers.2.mlp.moe_mlp.'
    dense[root + 'W_gate_up'] = torch.empty(4096, 4096, 512, device='meta')
    dense[root + 'W_down'] = torch.empty(4096, 512, 2048, device='meta')
    assert detect_unet_config(dense, prefix) == {'image_model': 'magi2'}
    dense[root + 'W_down'] = dense[root + 'W_down'].transpose(1, 2)
    assert detect_unet_config(dense, prefix) is None


SMALL = Dimensions(width=8, queries=4, kv=2, head_dim=2, dense=2,
                   routed=4, heads=2, experts=17, top_k=2, intermediate=2)


@torch.inference_mode()
def test_attention_groups_share_values_but_not_sink_mass():
    attn = Magi2Block(2, SMALL, dtype=torch.float32).attention
    for param in attn.parameters():
        param.zero_()
    attn.pre_norm.weight.fill_(1)
    attn.linear_proj.weight.copy_(torch.eye(8))
    attn.linear_qkv.weight[-4:, :4] = torch.eye(4)
    attn.sinks.copy_(torch.tensor([1., 2., 4., 8.]).log())
    x = torch.tensor([[1., 1., 1., -1., 1., 1., 1., 1.],
                      [1., -1., 1., -1., 1., 1., 1., 1.]])
    rope = torch.zeros(2, 1, 1), torch.ones(2, 1, 1)
    # Two zero dot products per head, an extra sink, and a half-open output gate.
    expected = torch.tensor([1 / 3, 0., 1 / 4, 0., 1 / 6, -1 / 6, 1 / 10, -1 / 10]) / math.sqrt(1.000001)
    torch.testing.assert_close(attn(x, (1, 0, 1), rope, {}), expected.expand(2, -1))

    # Rotate just the second token by a quarter turn. The cross-logits are
    # zero, but each token now favors its own value over the other token.
    attn.q_norm.weight.fill_(1)
    attn.k_norm.weight.fill_(1)
    attn.linear_qkv.weight[:12:2, 0] = 1
    rope = torch.tensor([0., 1.]).view(2, 1, 1), torch.tensor([1., 0.]).view(2, 1, 1)
    result = attn(x, (1, 0, 1), rope, {})
    norm = 1 / math.sqrt(1.000001)
    mass = math.exp(norm ** 2 / (0.5 * norm ** 2 + 1e-6) / math.sqrt(2))
    contrast = 0.5 * norm * (mass - 1) / (mass + 2)
    torch.testing.assert_close(result[:, 1], torch.tensor([contrast, -contrast]))


@torch.inference_mode()
def test_dense_block_transports_streams_and_splits_gate_up_within_each_modality():
    block = Magi2Block(0, SMALL)
    for param in block.parameters():
        param.zero_()
    # Rotate destinations by one stream, then leave them in place for the MLP.
    block.mhc_attn.bias[8:] = (100 * torch.eye(4).roll(-1, 0)).flatten()
    block.mhc_mlp.bias[8:] = (100 * torch.eye(4)).flatten()
    block.mlp.pre_norm.weight.fill_(1)
    block.mlp.gate_up_proj.weight[8:, 0] = torch.tensor([1., 2., 3., 4.])
    block.mlp.down_proj.weight[16, 0] = 1
    block.mlp.down_proj.weight[17, 1] = 1
    streams = torch.arange(1, 5, dtype=torch.bfloat16)[None, :, None].expand(2, 4, 8).contiguous()
    rope = torch.zeros(2, 1, 1), torch.ones(2, 1, 1)
    expected = streams.roll(-1, 1)
    expected[1, :, 0] += torch.tensor(4 / (1 + math.exp(-1.702)), dtype=torch.bfloat16)
    expected[1, :, 1] += torch.tensor(10 / (1 + math.exp(-3.404)), dtype=torch.bfloat16)
    torch.testing.assert_close(block(streams, (1, 0, 1), rope, None, {}), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_bounded_head_major_routing_uses_bias_for_selection_only():
    moe = Magi2Block(2, SMALL).mlp.moe_mlp
    moe.router.weight.zero_()
    moe.router.expert_bias.fill_(-10)
    # First head skips the tile prefix and interior; second spans two tiles.
    moe.router.expert_bias[[3, 11, 17, 33]] = torch.tensor([1., 2., 3., 4.])
    moe.router.weight[[11, 33], 0] = math.log(3)

    class Source:
        live = False

        @contextmanager
        def acquire(self, layer, start, stop, *, device, dtype):
            assert not self.live and layer == 2
            assert (start, stop) in ((0, 16), (17, 33), (33, 34))
            self.live = True
            pair = torch.zeros(stop - start, 4, 2, device=device, dtype=dtype)
            active = [3, 11] if start == 0 else [0]
            pair[active, 0, 0] = 1
            pair[active, 2, 1] = 1
            down = torch.zeros(stop - start, 2, 2, device=device, dtype=dtype)
            down[:, 0, 0] = torch.arange(start + 1, stop + 1, device=device)

            def project(weight):
                def linear(values, local_id):
                    assert self.live and 0 <= local_id < stop - start
                    return torch.nn.functional.linear(values, weight[local_id])
                return linear

            try:
                yield project(pair), project(down)
            finally:
                self.live = False

    source = Source()
    actual = moe(torch.tensor([[1., 2., 1., -2.]], dtype=torch.bfloat16), source)
    assert not source.live
    # Scores 0.5 and 0.75 normalize to 0.4 and 0.6, irrespective of the biases.
    expected = []
    for first, second, up in ((4, 12, 2), (18, 34, -2)):
        hidden = torch.tensor((1 + up) / (1 + math.exp(-1.702)), dtype=torch.bfloat16)
        expected.extend([5.16 * (0.4 * float(hidden * first) + 0.6 * float(hidden * second)), 0.])
    torch.testing.assert_close(actual, torch.tensor([expected], dtype=torch.bfloat16))
