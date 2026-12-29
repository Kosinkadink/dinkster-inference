# Endpoint holds of a strength curve on CPU, against one dinkster-inference checkout given as -Library.
#   library: curve_endpoint_holds_cpu.py, model rows through the model_hooks carrier and regions through
#            curve_keyframes, with mutations;
#   nodes:   apply_lora_curve_nodes.py --endpoint-holds, the real Apply LoRA node at three heads through
#            real samplers: the candidate checkout nodes-apply-lora, its base 91c8c98f, and c2a2d4a6,
#            whose keyframe loop is the cursor reading.
# The node runs use the environment of the candidate checkout; the library source replaces the installed
# library whole (APPLY_LORA_LIBRARY_ROOT), and another node's models pack is put first on PYTHONPATH.
param([Parameter(Mandatory)] [string] $Library, [Parameter(Mandatory)] [string] $Out)
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force $Out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
git -C $Library rev-parse HEAD | Out-File "$Out\library.head" -Encoding ascii

Remove-Item Env:\APPLY_LORA_LIBRARY_ROOT -ErrorAction SilentlyContinue
$env:PYTHONPATH = "$Library;$PSScriptRoot"
cmd /c "`"$lane\venv-e910\Scripts\python.exe`" `"$PSScriptRoot\curve_endpoint_holds_cpu.py`" `"$Out\library`" --mutations > `"$Out\library.log`" 2>&1"
"library exit $LASTEXITCODE"

$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
$env:APPLY_LORA_LIBRARY_ROOT = $Library
$nodes = @(
    @('node_candidate', '', 'curve'),
    @('node_91c8c98f', "$lane\nodes-apply-lora-91c8\packages\dinkster-nodes-models\src", 'curve'),
    @('node_c2a2d4a6', "$lane\nodes-apply-lora-base\packages\dinkster-nodes-models\src", 'cursor'))
foreach ($node in $nodes) {
    if ($node[1]) { $env:PYTHONPATH = $node[1] } else { Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue }
    cmd /c "`"$python`" `"$PSScriptRoot\apply_lora_curve_nodes.py`" `"$Out\$($node[0])`" --expect $($node[2]) --endpoint-holds > `"$Out\$($node[0]).log`" 2>&1"
    "$($node[0]) exit $LASTEXITCODE"
}
Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue
cmd /c "`"$python`" `"$PSScriptRoot\apply_lora_curve_nodes.py`" --compare `"$Out\node_c2a2d4a6`" `"$Out\node_candidate`" > `"$Out\compare_cursor_candidate.log`" 2>&1"
"compare cursor with candidate exit $LASTEXITCODE"
Remove-Item Env:\APPLY_LORA_LIBRARY_ROOT
