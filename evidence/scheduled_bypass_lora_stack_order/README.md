# Why the order of two bypass LoRAs reaches the result (`run29` to `run31`)

Two bypass LoRAs stacked A then B give another latent than B then A because each layer
adds the two LoRA paths to its output one after the other, and in bfloat16 the two
orders round differently: on the same input about one element in a hundred of a layer
output moves, by at most two last places. The model compounds that over 350 layer runs
per model call and six steps into a relative difference of 0.03 to 0.36 in the final
latent. When a layer adds the two paths to each other first and the sum to its output
once, both orders give the same latent bit for bit. That holds for the two additive
LoRAs tested, not for arbitrary stacks or for adapters that transform or read the base
output.

This settles the property recorded as "stack order reaches the result" in
`../scheduled_bypass_lora_exact/APPLY_LORA_MAPPING.md`, which was read from the code
and not yet isolated by a run.

## Passes

`hooks_exact_gpu.py reference --plan order` on library
165990acda9c74d2cfc79ecc271c2e014531134d (no hook code is involved: the LoRAs are the
library's static bypass forward hooks, put on the layers for each model call), MiniMax
H3 int8 checkpoint with bfloat16 compute, `euler`, six steps, the synthetic LoRAs A and
B of the earlier passes at strength 1 on 250 linear layers, RTX 3090
(GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7) under the exclusive claim.

| Pass | CFG | Size |
| --- | --- | --- |
| `run29-order` | 1 | 480x832, 56 frames |
| `run30-order-small` | 1 | 320x512, 22 frames |
| `run31-order-guidance-small` | 2 | 320x512, 22 frames |

Each pass makes four runs with both LoRAs on every model call:

- **one after the other**, A then B and B then A: a layer computes
  `(base + first) + second`, as stacked bypass forward hooks do;
- **one sum**, A then B and B then A: a layer computes `base + (first + second)`, with
  everything else about the order unchanged (which hook wraps which, which matrices are
  copied to the device first).

## Results

Relative difference of the final latent, video then audio (`order_facts.txt`):

| Compared | run29 | run30 | run31 |
| --- | --- | --- | --- |
| one after the other: B then A against A then B | 0.027, 0.068 | 0.142, 0.032 | 0.359, 0.182 |
| one sum: B then A against A then B | 0, 0 | 0, 0 | 0, 0 |
| one sum against one after the other, A then B | 0.030, 0.133 | 0.121, 0.030 | 0.367, 0.084 |
| output of the first model call, the two orders one after the other | 0.039 | 0.065 | 0.065 |

The one-sum runs are bit-identical in the final latent, in the input and output of
every model call, and in the output of every traced layer. They differ from each other
in everything the order touches except how the additions are grouped, so nothing else
about the order reaches the result.

Where the two orders part, on the first model call, which starts from the same latent
in every run (`summary_*.txt`, sections on the LoRA layers):

- The first LoRA layer to run, `blocks.0.adaln_proj.linear` (float32), gets the same
  input in both orders and gives outputs with relative difference 7.5e-9: 15798 of
  193536 elements differ.
- The last LoRA layer to run on that call, `blocks.49.mlp.fc2`, is 0.038 apart at the
  full size and 0.20 at the small size, with 96 percent of its elements different.

How large the effect of the order is on one input. In the one-sum run a layer has its
base output and both paths at hand, so the harness also computes the two orders there,
on 21 of the 350 layer runs of the first model call (the first eight and every 25th):

| Layer outputs on one input | bfloat16 layers (18) | float32 layers (3) |
| --- | --- | --- |
| B then A against A then B: elements that differ | 0.4 to 2.0 percent | 5 to 8 percent |
| relative difference | 2.8e-5 to 1.4e-4 | 7.3e-9 to 7.5e-9 |
| largest difference, in last places of the largest term | 2 | 2 |
| one sum against A then B: elements that differ | 10 to 22 percent | 25 to 26 percent |
| relative difference | 4.5e-4 to 1.6e-3 | 4.1e-8 to 4.4e-8 |
| largest difference, in last places of the largest term | 2 | 2 |

The ranges cover all three passes. These computed sums are the sums the runs
make: the computed one sum equals the layer output of the one-sum run on all eight
digested layer runs, and the computed A then B and B then A equal the layer outputs of
the two stacked runs on the three of those layer runs that had the same input there
(`blocks.0.adaln_proj.linear`, `blocks.0.attn.qkv_proj` in bfloat16,
`blocks.1.adaln_proj.linear`).

A LoRA path does not read the base output (`weight_adapter/lora.py`, `h`), so in exact
arithmetic all three groupings are one number. They differ only in rounding, and a
bfloat16 last place is 1/256 to 1/128 of the value.

## What follows for a stack

- For these two additive LoRAs, order is a rounding effect, not a property of the
  LoRAs: neither order is the more correct one, and each is as far from the other as
  from the one-sum result.
- Adding these two paths to each other before adding them to the layer output is
  independent of their order bit for bit. That is all the runs show. It is not a
  property of stacks in general:
  - with three or more paths the sum of the paths is itself grouped in list order, and
    floating-point addition is not associative, so sum-first would still depend on
    order (not run);
  - an adapter that transforms or reads the base output, such as a DoRA or any path
    computed from the layer's output, sees another input after another adapter has
    acted, so its order is part of the result and not a rounding effect (not run).
- The sum-first result is a different result from today's stacked hooks, by about as
  much as reordering them. The hook candidate adds one after the other
  (`hook_bypass.py`, `out = out + adapter.h(x, out)`), matching the static hooks.
- Decided since: static and scheduled bypass keep sequential declared order. Nothing
  here is a reason to reorder or regroup a stack.
- In this harness the one-sum run takes the time of the stacked run (58.9 s against
  59.0 s at the full size) and 618 MiB more torch peak memory (3501 against 2883 MiB),
  because both paths are held before they are added. An implementation that
  accumulates into one buffer would not need that; this was not built.
- A merged LoRA (weights patched once) or another backend adds in yet another
  grouping and precision, so it will not match either order bit for bit.

## Limits

- Two LoRAs, strength 1, synthetic matrices, linear layers only, one model and
  checkpoint, one GPU, Windows, `euler`. Three or more LoRAs and other adapter kinds
  were not run.
- The layer comparison on one input samples 21 of 350 layer runs of the first model
  call. The stacked runs are checked against the computed sums only where they had the
  same input as the one-sum run, which is three layer runs.
- `one-sum-A-B` carries the layer comparison, so its time (124.7 s) and memory are not
  those of a one-sum stack; `one-sum-B-A` runs without it.
- The layer trace reports differences in last places of the result, where a sum of
  terms that cancel can be many last places apart (512 on a few float32 elements); the
  comparison on one input reports last places of the largest term.
- `hooks_exact_gpu.py` and `hooks_exact_summary.py` here are the harness as these
  passes ran it; the copies in `../scheduled_bypass_lora_exact` are older.
