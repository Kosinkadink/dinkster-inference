"""Lists the layers a LoRA reaches in a MiniMax H3 model: count_lora_layers.py <model file> <lora file>. CPU only."""
import collections
import re
import sys

from dinkster_inference.cli_args import args as lib_args

lib_args.cpu = True

import dinkster_inference.hooks  # noqa: E402
import dinkster_inference.lora
import dinkster_inference.sd
import dinkster_inference.utils
from dinkster_inference.weight_adapter.bypass import BypassInjectionManager

ckpt, lora_path = sys.argv[1:3]
model = dinkster_inference.sd.load_diffusion_model(ckpt)
lora = dinkster_inference.utils.load_torch_file(lora_path, safe_load=True)
print("lora tensors", len(lora))
key_map = dinkster_inference.lora.model_lora_keys_unet(model.model, {})
loaded = dinkster_inference.lora.load_lora(lora, key_map, log_missing=True)
model_keys = set(model.model.state_dict().keys())
keys = [k if isinstance(k, str) else k[0] for k in loaded]
print("loaded patches", len(loaded), "in model", sum(k in model_keys for k in keys))
kinds = collections.Counter(type(v).__name__ for v in loaded.values())
print("kinds", dict(kinds))
groups = collections.Counter(re.sub(r"\.\d+\.", ".N.", k) for k in keys)
for g, n in sorted(groups.items()):
    print("  ", n, g)
bypass_model, _ = dinkster_inference.sd.load_bypass_lora_for_models(model, None, lora, 1.0, 0.0)
inj = bypass_model.injections
print("bypass injections", {k: len(v) for k, v in inj.items()})
hook = dinkster_inference.hooks.create_hook_lora(lora, 1.0, 0.0)
cond = dinkster_inference.hooks.set_hooks_for_conditioning([[None, {}]], hook)
try:
    # Present on the scheduled-bypass-lora-2374 branch only.
    import dinkster_inference.hook_bypass as hook_bypass
except ImportError:
    print("run as adapters: this library has no hook_bypass")
else:
    print("run as adapters", hook_bypass.cond_hooks_run_as_adapters(model, cond))
