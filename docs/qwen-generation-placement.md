## Experimental Qwen generation placement

`CLIP.generate(..., weight_split={"devices": ["cuda:0", "cuda:1"],
"counts": [12, 24]})` admits dense Qwen3 layer ranges through
`place_qwen_ranges` before whole-model loading. Counts must cover every layer;
CUDA device indices refer to the calling process. Shared admission accounts
for weights, prompt/output KV and the existing workspace floor. Callers do
not supply a separate memory budget. The scope owns loading, generation,
token callbacks and cleanup, including callback failure.

This explicit path requires an unpatched, non-dynamic dense text Qwen3 CLIP.
It returns generated token IDs and, when supplied, atomically replaces a
single-sequence ModelState with a real CPU-backed KV snapshot on success.
The ordinary helper copies incoming state before generation. Range state can
continue through new text, save_async and ModelState.open; failures leave the
input snapshot intact. Pending tokens are embedded once and placement
capacity includes retained KV, pending/new token rows and requested output.
It does not enable replay, streaming or reclaim, or fall back to one device
when admission fails. Omitting `weight_split` consumes the clone-local
`with_execution_preferences` request. Only `layer_ranges` selects sequential
placement, with explicit devices/counts; `pp` and `tp` are not remapped.
Require and Exactly refuse unsupported requests before whole-model loading;
Prefer explains unsupported-method or patcher fallback. Automatic preserves
ordinary loading. Existing shared node controls do not declare `layer_ranges`
or supply explicit device/range lists.

The ordinary AIMDO-enabled CUDA loader selects a dynamic patcher. This
prototype still refuses it: range placement has no supported transfer of its
VBAR-backed weight slots and clone lifetimes to static shard patchers. CPU
correctness does not qualify that default CUDA path. Default dense
SDClipModel generation does not forward managed state; range continuation
uses its call-local model_state path without changing default or multimodal
forwards.
