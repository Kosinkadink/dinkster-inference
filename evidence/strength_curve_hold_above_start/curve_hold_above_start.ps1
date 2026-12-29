# A strength curve that keeps its first multiplier above the sigma of position 0, on CPU.
# -Library is the dinkster-inference checkout with the change, -Baseline the checkout before it.
#   library: strength_curve_cpu.py --hold-above-start --mutations and curve_endpoint_holds_cpu.py --mutations
#            on -Library;
#   nodes:   apply_lora_curve_nodes.py with the real Apply LoRA node of the checkout nodes-apply-lora, both
#            case lists, on -Library (expecting the hold) and on -Baseline (expecting 1 above position 0),
#            and the outputs of the two compared case by case; then the node of c2a2d4a6, whose keyframe
#            loop is the cursor reading, on -Library, compared with the candidate.
# The node runs use the environment of the candidate checkout; a library source replaces the installed
# library whole (APPLY_LORA_LIBRARY_ROOT), and another node's models pack is put first on PYTHONPATH.
param([Parameter(Mandatory)] [string] $Library, [Parameter(Mandatory)] [string] $Baseline, [Parameter(Mandatory)] [string] $Out)
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force $Out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
git -C $Library rev-parse HEAD | Out-File "$Out\library.head" -Encoding ascii
git -C $Baseline rev-parse HEAD | Out-File "$Out\baseline.head" -Encoding ascii
git -C "$lane\nodes-apply-lora" rev-parse HEAD | Out-File "$Out\nodes.head" -Encoding ascii

function Run($name, $python, $arguments) {
    cmd /c "`"$python`" $arguments > `"$Out\$name.log`" 2>&1"
    "$name exit $LASTEXITCODE"
}

Remove-Item Env:\APPLY_LORA_LIBRARY_ROOT -ErrorAction SilentlyContinue
$env:PYTHONPATH = "$Library;$PSScriptRoot"
$library_python = "$lane\venv-e910\Scripts\python.exe"
Run 'strength_curve' $library_python "`"$PSScriptRoot\strength_curve_cpu.py`" `"$Out\strength_curve`" --mutations --hold-above-start"
Run 'endpoint_holds' $library_python "`"$PSScriptRoot\curve_endpoint_holds_cpu.py`" `"$Out\endpoint_holds`" --mutations"

$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
$script = "`"$PSScriptRoot\apply_lora_curve_nodes.py`""
Remove-Item Env:\PYTHONPATH
$env:APPLY_LORA_LIBRARY_ROOT = $Library
Run 'node_cases' $python "$script `"$Out\node_cases`" --expect curve --hold-above-start"
Run 'node_endpoint' $python "$script `"$Out\node_endpoint`" --expect curve --hold-above-start --endpoint-holds"
$env:PYTHONPATH = "$lane\nodes-apply-lora-base\packages\dinkster-nodes-models\src"
Run 'node_cases_cursor' $python "$script `"$Out\node_cases_cursor`" --expect cursor --hold-above-start"
Run 'node_endpoint_cursor' $python "$script `"$Out\node_endpoint_cursor`" --expect cursor --hold-above-start --endpoint-holds"
Remove-Item Env:\PYTHONPATH
$env:APPLY_LORA_LIBRARY_ROOT = $Baseline
Run 'node_cases_baseline' $python "$script `"$Out\node_cases_baseline`" --expect curve"
Run 'node_endpoint_baseline' $python "$script `"$Out\node_endpoint_baseline`" --expect curve --endpoint-holds"
Remove-Item Env:\APPLY_LORA_LIBRARY_ROOT
Run 'compare_cases_baseline' $python "$script --compare-outputs `"$Out\node_cases_baseline`" `"$Out\node_cases`""
Run 'compare_endpoint_baseline' $python "$script --compare-outputs `"$Out\node_endpoint_baseline`" `"$Out\node_endpoint`""
Run 'compare_cases_cursor' $python "$script --compare `"$Out\node_cases_cursor`" `"$Out\node_cases`""
Run 'compare_endpoint_cursor' $python "$script --compare `"$Out\node_endpoint_cursor`" `"$Out\node_endpoint`""
