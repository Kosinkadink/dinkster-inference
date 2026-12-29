# Runs apply_lora_curve_support.py on CPU for two Apply LoRA nodes against two libraries, one process each:
#   node:    candidate (checkout nodes-apply-lora) and its base 91c8c98f (checkout nodes-apply-lora-91c8)
#   library: the installed wheel with dinkster_inference.strength_curve, and the source of 7c55e36b,
#            which has model_hooks support and no strength_curve module
# The environment is the candidate checkout's. The base node is put first on PYTHONPATH; the library
# source replaces the installed library whole (APPLY_LORA_LIBRARY_ROOT, see the script).
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\apply-lora-curve\support"
$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
$nodes = @{ candidate = ''; base = "$lane\nodes-apply-lora-91c8\packages\dinkster-nodes-models\src" }
$libraries = @{ with_curve = ''; without_curve = "$lane\inference-int7c-base" }
git -C "$lane\nodes-apply-lora" rev-parse HEAD | Out-File "$out\candidate.head" -Encoding ascii
git -C "$lane\nodes-apply-lora-91c8" rev-parse HEAD | Out-File "$out\base.head" -Encoding ascii
git -C "$lane\inference-int7c-base" rev-parse HEAD | Out-File "$out\without_curve.head" -Encoding ascii
foreach ($node in $nodes.Keys) {
    foreach ($library in $libraries.Keys) {
        if ($nodes[$node]) { $env:PYTHONPATH = $nodes[$node] } else { Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue }
        if ($libraries[$library]) { $env:APPLY_LORA_LIBRARY_ROOT = $libraries[$library] } else { Remove-Item Env:\APPLY_LORA_LIBRARY_ROOT -ErrorAction SilentlyContinue }
        $name = "${node}_$library"
        cmd /c "`"$python`" `"$PSScriptRoot\apply_lora_curve_support.py`" `"$out\$name.json`" > `"$out\$name.log`" 2>&1"
        "$name exit $LASTEXITCODE"
    }
}
