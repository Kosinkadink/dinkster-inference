# Runs step_noise_nodes.py on the CPU for main and for the candidate, one process at a time, and compares them.
# Both runs use the candidate checkout's environment; the library and the sampling pack come from PYTHONPATH.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\step-noise-nodes"
$python = "$lane\nodes-lcm\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
foreach ($run in @(@('main', 'inference-main', 'nodes-main'), @('candidate', 'inference-churn', 'nodes-lcm'))) {
    $nodes = "$lane\$($run[2])\packages"
    $env:PYTHONPATH = "$lane\$($run[1]);$nodes\dinkster-nodes-sampling\src;$nodes\dinkster-pack-helpers\src"
    & $python "$PSScriptRoot\step_noise_nodes.py" --out $out --tag $run[0] *> "$out\nodes_$($run[0]).log"
    "$((Get-Date).ToString('o')) nodes $($run[0]) exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
}
& $python "$PSScriptRoot\step_noise_nodes.py" --compare $out main candidate *> "$out\nodes_summary.txt"
"$((Get-Date).ToString('o')) compare exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
