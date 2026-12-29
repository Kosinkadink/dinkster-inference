# Runs hook_loader_cpu.py on CPU for the control and the corrected Create Hook LoRA node, one process at a time,
# against one dinkster-inference checkout, and compares their outputs. The environment is the one
# `uv sync --locked --all-packages` makes of a dinkster-nodes checkout, with dinkster-aimdo 0.6.2.post2 and
# comfy-kitchen 0.2.45 as the library pins them. The library checkout and each node checkout's models pack and
# pack helpers come first on PYTHONPATH.
param([string]$Library = 'inference-a22c', [string]$Control = 'nodes-hook-control', [string]$Corrected = 'nodes-hook-corrected', [string]$Out = 'hook-loader-cpu')
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\$Out"
$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
Push-Location $lane
foreach ($pair in @(@($Control, 'control'), @($Corrected, 'corrected'))) {
    $packages = "$lane\$($pair[0])\packages"
    $env:PYTHONPATH = "$lane\$Library;$packages\dinkster-nodes-models\src;$packages\dinkster-pack-helpers\src"
    & $python "$PSScriptRoot\hook_loader_cpu.py" "$out\$($pair[1])" *> "$out\$($pair[1]).log"
    "$((Get-Date).ToString('o')) $($pair[1]) exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
}
Remove-Item Env:\PYTHONPATH
& $python "$PSScriptRoot\hook_loader_cpu.py" --compare "$out\control" "$out\corrected" *> "$out\compare.log"
"$((Get-Date).ToString('o')) compare exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
Pop-Location
