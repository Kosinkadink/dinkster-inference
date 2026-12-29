# Runs step_noise_nodes.py on the CPU for main and for the candidate, one process at a time, and compares them.
# Main: the dinkster-inference and dinkster-nodes main checkouts, first on PYTHONPATH.
# Candidate: the dinkster-inference wheel installed in the candidate checkout's environment and that
# checkout's sampling pack, with no PYTHONPATH at all.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\step-noise-nodes-wheel"
$python = "$lane\nodes-lcm\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
$nodes = "$lane\nodes-main\packages"
$env:PYTHONPATH = "$lane\inference-main;$nodes\dinkster-nodes-sampling\src;$nodes\dinkster-nodes-void\src;$nodes\dinkster-pack-helpers\src"
& $python "$PSScriptRoot\step_noise_nodes.py" --out $out --tag main *> "$out\nodes_main.log"
"$((Get-Date).ToString('o')) nodes main exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
Remove-Item Env:\PYTHONPATH
& $python "$PSScriptRoot\step_noise_nodes.py" --out $out --tag candidate *> "$out\nodes_candidate.log"
"$((Get-Date).ToString('o')) nodes candidate exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
& $python "$PSScriptRoot\step_noise_nodes.py" --compare $out main candidate *> "$out\nodes_summary.txt"
"$((Get-Date).ToString('o')) compare exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
