# Runs hooks_same_patcher_cpu.py on CPU against each dinkster-inference checkout named, one process at a time,
# with one dinkster-nodes checkout's models pack and pack helpers on PYTHONPATH. The environment is the one
# `uv sync --locked --all-packages` makes of a dinkster-nodes checkout, with dinkster-aimdo 0.6.2.post2 and
# comfy-kitchen 0.2.45 added. hook_loader_cpu.py must sit beside the harness.
param([string[]]$Libraries = @('inference-e9103b27', 'inference-int7c-base', 'inference-f7d57e75'), [string]$Nodes = 'nodes-hook-successor',
      [string]$Out = 'same-patcher-cpu')
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\$Out"
$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
$packages = "$lane\$Nodes\packages"
Push-Location $lane
foreach ($library in $Libraries) {
    $env:PYTHONPATH = "$lane\$library;$packages\dinkster-nodes-models\src;$packages\dinkster-pack-helpers\src;$PSScriptRoot"
    & $python "$PSScriptRoot\hooks_same_patcher_cpu.py" "$out\$library" *> "$out\$library.log"
    "$((Get-Date).ToString('o')) $library exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
}
Remove-Item Env:\PYTHONPATH
Pop-Location
