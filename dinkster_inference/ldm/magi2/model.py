"""Single-sequence MAGI-2 transformer. Routed weights belong to the caller."""

from dataclasses import dataclass
from typing import Callable, ContextManager, Protocol

import torch
from torch import nn
from torch.nn import functional as F

from dinkster_inference import model_management, model_prefetch, ops
from dinkster_inference.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, attention_pytorch


ExpertProjection = Callable[[torch.Tensor, int], torch.Tensor]


class ExpertSource(Protocol):
    def acquire(self, layer: int, start: int, stop: int, *, device: torch.device,
                dtype: torch.dtype) -> ContextManager[tuple[ExpertProjection, ExpertProjection]]:
        """Lease one aligned 16-expert tile [start, stop) in layer 2..37.

        Yield gate_up (512 -> 4096, gate first) and down (2048 -> 512).
        Both take (values, tile_local_id) without compacting inactive rows.
        The provider owns tile roots outside the blocks and fences stream reuse.
        """
        ...


@dataclass(frozen=True)
class Dimensions:
    width: int = 6144
    queries: int = 64
    kv: int = 8
    head_dim: int = 128
    dense: int = 16384
    routed: int = 8192
    heads: int = 16
    experts: int = 256
    top_k: int = 8
    intermediate: int = 2048


def _project(linear, x, sizes):
    """Apply output-row stacks to matching contiguous video, audio and text rows."""
    if len(sizes) == 1:
        return linear(x)
    with ops.CastBiasWeightContext(linear, x, offloadable=True) as (weight, _):
        return torch.cat([F.linear(rows, matrix) for rows, matrix in
                          zip(x.split(sizes), weight.chunk(len(sizes)))])


def _norm(norm, x, sizes, rope=None):
    result = torch.empty_like(x)
    offset = 0
    with ops.CastBiasWeightContext(norm, x, dtype=torch.float32, offloadable=True) as (weight, _):
        for inputs, scale in zip(x.split(sizes), weight.chunk(len(sizes))):
            for rows in inputs.split(4096):
                span = slice(offset, offset + len(rows))
                normalized = F.rms_norm(rows.float(), (x.size(-1),), scale, eps=1e-6)
                if rope is not None:
                    # Rotate the first 96 channels in FP32 before rounding Q/K.
                    sin, cos = (part[span] for part in rope)
                    n = sin.size(-1)
                    a, b = normalized[..., :n], normalized[..., n:2 * n]
                    normalized = torch.cat((a * cos - b * sin, b * cos + a * sin, normalized[..., 2 * n:]), dim=-1)
                result[span] = normalized
                offset = span.stop
    return result


def _activate(pair):
    gate, up = pair.float().chunk(2, dim=-1)
    gate = gate.clamp_max(7)
    return (gate * (gate * 1.702).sigmoid() * (1 + up.clamp(-7, 7))).to(pair.dtype)


def _feed_forward(first, second, x, sizes):
    # Slice the modality before splitting gate/up; adjacent output rows are not pairs.
    out = torch.empty_like(x)
    for start in range(0, len(x), 4096):
        end = min(start + 4096, len(x))
        offset = 0
        counts = []
        for size in sizes:
            counts.append(max(0, min(end, offset + size) - max(start, offset)))
            offset += size
        hidden = _activate(_project(first, x[start:end], counts))
        out[start:end] = _project(second, hidden, counts)
    return out


class RoutedExperts(nn.Module):
    def __init__(self, layer, dims, *, device, operations):
        super().__init__()
        self.layer = layer
        self.dims = dims
        count = dims.heads * dims.experts
        self.router = operations.Linear(dims.routed // dims.heads, count, bias=False, device=device, dtype=torch.float32)
        self.router.register_buffer('expert_bias', torch.empty(count, device=device, dtype=torch.float32))

    def forward(self, x, source: ExpertSource):
        d = self.dims
        heads = x.view(len(x), d.heads, d.routed // d.heads)
        output = torch.empty_like(heads)
        bias = model_management.cast_to(self.router.expert_bias, device=x.device, dtype=torch.float32)
        # Keep the small FP32 router independent of reusable offload buffers.
        with ops.CastBiasWeightContext(self.router, x, dtype=torch.float32, offloadable=True) as (weight, _):
            routers = weight.view(d.heads, d.experts, -1).clone()
        for h in range(d.heads):
            base = h * d.experts
            inputs = heads[:, h]
            scores = F.linear(inputs.float(), routers[h]).sigmoid()
            selected = (scores + bias[base:base + d.experts]).topk(d.top_k, dim=1).indices
            mixture = F.normalize(scores.gather(1, selected), p=1, dim=1) * 5.16
            del scores
            # Sort only this head's assignments. One pass through its weights even
            # when an expert has more tokens than fit in the projection scratch.
            ids = selected.flatten()
            order = ids.argsort(stable=True)
            tokens = order // d.top_k
            factors = mixture.flatten()[order, None]
            counts = ids.bincount(minlength=d.experts).tolist()
            acc = torch.zeros_like(inputs, dtype=torch.float32)
            cursor = 0
            for first in range(0, d.experts, 16):
                last = min(first + 16, d.experts)
                active = [i for i in range(first, last) if counts[i]]
                if not active:
                    continue
                ops.run_every_op()
                with source.acquire(self.layer, base + first, base + last,
                                    device=x.device, dtype=x.dtype) as (gate_up, down):
                    for i in active:
                        local_id = i - first
                        end = cursor + counts[i]
                        while cursor < end:
                            batch = slice(cursor, min(end, cursor + 4096))
                            rows = tokens[batch]
                            hidden = _activate(gate_up(inputs[rows], local_id))
                            value = down(hidden, local_id)
                            acc.index_add_(0, rows, value.float() * factors[batch])
                            cursor = batch.stop
                del gate_up, down
            output[:, h] = acc
        return output.flatten(1)


class FeedForward(nn.Module):
    def __init__(self, layer, d, *, device, dtype, operations):
        super().__init__()
        self.pre_norm = operations.RMSNorm(3 * d.width, device=device, dtype=torch.float32)

        def linear(inputs, outputs):
            return operations.Linear(inputs, outputs, bias=False, device=device, dtype=dtype)

        if 2 <= layer <= 37:
            self.split_linear = linear(d.width, d.routed)
            self.merge_linear = linear(d.routed, d.width)
            self.moe_mlp = RoutedExperts(layer, d, device=device, operations=operations)
            self.shared_gate_up_proj = linear(d.width, 2 * d.intermediate)
            self.shared_down_proj = linear(d.intermediate, d.width)
            self.modality_gate_up_proj = linear(d.width, 6 * d.intermediate)
            self.modality_down_proj = linear(d.intermediate, 3 * d.width)
        else:
            self.gate_up_proj = linear(d.width, 6 * d.dense)
            self.down_proj = linear(d.dense, 3 * d.width)

    def forward(self, x, sizes, source):
        x = _norm(self.pre_norm, x, sizes)
        if not hasattr(self, 'moe_mlp'):
            return _feed_forward(self.gate_up_proj, self.down_proj, x, sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x), source))
        shared = _feed_forward(self.shared_gate_up_proj, self.shared_down_proj, x, (len(x),))
        specific = _feed_forward(self.modality_gate_up_proj, self.modality_down_proj, x, sizes)
        return routed + (shared + specific)


class Attention(nn.Module):
    def __init__(self, d, groups, *, device, dtype, operations):
        super().__init__()
        self.dims = d
        self.groups = groups
        self.comfy_attention = ComfyAttention()
        self.sinks = nn.Parameter(torch.empty(d.queries, device=device, dtype=torch.float32))
        self.pre_norm = operations.RMSNorm(groups * d.width, device=device, dtype=torch.float32)
        self.q_norm = operations.RMSNorm(groups * d.head_dim, device=device, dtype=torch.float32)
        self.k_norm = operations.RMSNorm(groups * d.head_dim, device=device, dtype=torch.float32)
        self.linear_g = operations.Linear(d.width, groups * d.queries, bias=False, device=device, dtype=torch.float32)
        self.linear_qkv = operations.Linear(d.width, groups * (d.queries + 2 * d.kv) * d.head_dim,
                                            bias=False, device=device, dtype=dtype)
        self.linear_proj = operations.Linear(d.queries * d.head_dim, groups * d.width, bias=False, device=device, dtype=dtype)

    def forward(self, x, sizes, rope, transformer_options):
        d = self.dims
        if self.groups == 1:
            sizes = (len(x),)
        x = _norm(self.pre_norm, x, sizes)
        gate = _project(self.linear_g, x.float(), sizes).sigmoid()
        qkv = _project(self.linear_qkv, x, sizes).view(len(x), -1, d.head_dim)
        q, k, v = qkv.split((d.queries, d.kv, d.kv), dim=1)
        q = _norm(self.q_norm, q, sizes, rope)
        k = _norm(self.k_norm, k, sizes, rope)
        sinks = model_management.cast_to(self.sinks, device=x.device, dtype=torch.float32)
        # An extra zero K/V row contributes only the per-query-head sink logit.
        # Bound the score workspace even on SDPA backends without fused GQA.
        result = torch.empty_like(q)
        group = d.queries // d.kv
        tile = max(1, (16 << 20) // ((len(x) + 1) * group))
        for i in range(d.kv):
            span = slice(i * group, (i + 1) * group)
            mask = sinks.new_zeros((1, group, 1, len(x) + 1))
            mask[0, :, 0, -1] = sinks[span]
            key = F.pad(k[:, i], (0, 0, 0, 1)).expand(1, group, -1, -1)
            value = F.pad(v[:, i], (0, 0, 0, 1)).expand(1, group, -1, -1)
            for start in range(0, len(x), tile):
                ops.run_every_op()
                rows = slice(start, start + tile)
                query = q[rows, span].transpose(0, 1).unsqueeze(0)
                y = attention_pytorch(AttentionTensorContainer(query), AttentionTensorContainer(key),
                                      AttentionTensorContainer(value), group, mask=mask,
                                      skip_reshape=True, preferred_attention=self.comfy_attention,
                                      transformer_options=transformer_options)
                result[rows, span] = y.view(-1, group, d.head_dim).float() * gate[rows, span, None]
        return _project(self.linear_proj, result.flatten(1), sizes)


class HyperConnection(nn.Module):
    def __init__(self, width, groups, *, device, operations):
        super().__init__()
        self.groups = groups
        self.proj = operations.Linear(4 * width, 24 * groups, bias=False, device=device, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(24, device=device, dtype=torch.float32))

    def forward(self, streams, sizes):
        if self.groups == 1:
            sizes = (len(streams),)
        flat = streams.flatten(1)
        logits = torch.empty((len(flat), 24), device=flat.device, dtype=torch.float32)
        with ops.CastBiasWeightContext(self.proj, logits, offloadable=True) as (weight, _):
            for inputs, outputs, matrix in zip(flat.split(sizes), logits.split(sizes), weight.chunk(self.groups)):
                for rows, dest in zip(inputs.split(4096), outputs.split(4096)):
                    dest.copy_(F.linear(F.rms_norm(rows.float(), (flat.size(1),), eps=1e-6), matrix))
        before, after, links = (logits + ops.cast_to_input(self.bias, logits)).split((4, 4, 16), dim=1)
        transport = links.view(-1, 4, 4).softmax(-1) + 1e-12
        for _ in range(20):
            for axis in (1, 2):
                transport = transport / (transport.sum(axis, keepdim=True) + 1e-12)
        factors = before.sigmoid().to(streams.dtype)
        mixed = torch.empty_like(streams[:, 0])
        for rows, weights, dest in zip(streams.split(4096), factors.split(4096), mixed.split(4096)):
            dest.copy_(torch.bmm(weights[:, None].float(), rows.float()).squeeze(1))
        return mixed, transport.to(streams.dtype), (2 * after.sigmoid()).to(streams.dtype)


class Magi2Block(nn.Module):
    """Valid rows grouped by modality. Coordinates and residuals share the same permutation."""

    def __init__(self, layer, dims=Dimensions(), *, device=None, dtype=torch.bfloat16, operations=ops.disable_weight_init):
        super().__init__()
        groups = 1 if 2 <= layer <= 37 else 3
        self.mhc_attn = HyperConnection(dims.width, groups, device=device, operations=operations)
        self.mhc_mlp = HyperConnection(dims.width, groups, device=device, operations=operations)
        self.attention = Attention(dims, groups, device=device, dtype=dtype, operations=operations)
        self.mlp = FeedForward(layer, dims, device=device, dtype=dtype, operations=operations)

    def forward(self, streams, sizes, rope, source, transformer_options):
        for connection, branch, args in ((self.mhc_attn, self.attention, (rope, transformer_options)),
                                         (self.mhc_mlp, self.mlp, (source,))):
            x, transport, gain = connection(streams, sizes)
            update = branch(x, sizes, *args)
            result = torch.empty_like(streams)
            for start in range(0, len(streams), 4096):
                rows = slice(start, start + 4096)
                residual = torch.bmm(transport[rows].float(), streams[rows].float())
                result[rows] = residual + gain[rows, :, None].float() * update[rows, None].float()
            streams = result
        return streams


class Magi2Transformer(nn.Module):
    """The dense state dict excludes W_gate_up and W_down, supplied per forward."""

    def __init__(self, *, device=None, dtype=torch.bfloat16, operations=ops.disable_weight_init):
        super().__init__()
        self.dtype = dtype
        self.pre_adapter = nn.Module()
        self.post_adapter = nn.Module()
        self.block = nn.Module()
        for name, channels in (('video', 48), ('audio', 64), ('text', 5120)):
            embed = operations.Linear(channels, 24576, device=device, dtype=torch.float32)
            self.pre_adapter.add_module(name + '_embedder', embed)
            if name != 'text':
                head = operations.Linear(24576, channels, bias=False, device=device, dtype=torch.float32)
                self.post_adapter.add_module('final_linear_' + name, head)
        self.block.layers = nn.ModuleList(Magi2Block(i, device=device, dtype=dtype, operations=operations)
                                          for i in range(40))

    def get_dynamic_vram__units(self):
        return list(self.block.layers), [self.post_adapter]

    def forward(self, x, text, coords, modality, time_features, *, source: ExpertSource, transformer_options=None):
        """One unpadded sequence. Modality IDs 0/1/2 denote video/audio/text.

        x and time_features are [N,64], text [text rows,5120], coords [N,10]
        (order, t/h/w, grid, reference grid). Return [N,64] in original order.
        """
        options = {} if transformer_options is None else transformer_options
        sizes = modality.bincount(minlength=3).tolist()
        if len(sizes) != 3 or sizes[2] != len(text) or sum(sizes) != len(x) or not len(x):
            raise ValueError('MAGI-2 expects one nonempty sequence with matching modality and text rows')
        order = modality.argsort(stable=True)
        video, audio, _ = order.split(sizes)
        streams = torch.empty((len(x), 24576), dtype=self.dtype, device=x.device)
        for dest, embed, inputs in zip(streams.split(sizes),
                                       (self.pre_adapter.video_embedder, self.pre_adapter.audio_embedder,
                                        self.pre_adapter.text_embedder), (x[video, :48], x[audio], text)):
            for rows, target in zip(inputs.split(4096), dest.split(4096)):
                target.copy_(embed(rows.float()))
        del dest, target
        streams[:, :64] = time_features[order]
        streams = streams.view(len(x), 4, 6144)

        position, grid, reference = coords[order].split((4, 3, 3), dim=-1)
        position[:, 2:] -= (grid[:, 1:] - 1) * 0.5
        scale = torch.where(grid == 1, 1.0, (reference - 1) / (grid - 1))
        position[:, 1:] *= scale
        bands = 10000.0 ** (-torch.arange(12, device=x.device, dtype=torch.float32) / 12)
        angles = (position[..., None] * bands).reshape(len(x), 1, 48)
        rope = angles.sin(), angles.cos()
        queue = model_prefetch.make_prefetch_queue(list(self.block.layers), x.device, options)
        for block in self.block.layers:
            model_prefetch.prefetch_queue_pop(queue, x.device, block, malloc_scope='block')
            streams = block(streams, sizes, rope, source, options)
        model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope='block')

        velocity = torch.zeros((len(x), 64), device=x.device, dtype=torch.float32)
        for inputs, indices, head in zip(streams.flatten(1).split(sizes), (video, audio),
                                         (self.post_adapter.final_linear_video, self.post_adapter.final_linear_audio)):
            for rows, target in zip(inputs.split(4096), indices.split(4096)):
                velocity[target, :head.out_features] = head(F.rms_norm(rows.float(), (24576,), eps=1e-6))
        return velocity
