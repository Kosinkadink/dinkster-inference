# Runs apply_lora_curve_nodes.py on CPU for the Apply LoRA candidate and for its base, one process at a time,
# and compares their outputs. Both run in the candidate checkout's environment, which holds the
# dinkster-inference wheel; the candidate's models pack wheel is installed into it here.
# Candidate: the installed wheels, no PYTHONPATH at all. Base: the base checkout's models pack first on PYTHONPATH.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\apply-lora-curve"
$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
$wheel = "$lane\wheels-curve\dinkster_inference-0.1.2-py3-none-any.whl"
$pack = "$lane\wheels-curve\dinkster_models-0.0.43-py3-none-any.whl"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue
Push-Location $lane
uv pip install --python $python --no-deps --force-reinstall $pack *> "$out\install.log"
& $python "$PSScriptRoot\apply_lora_curve_nodes.py" "$out\candidate" --expect curve --wheel $wheel --pack-wheel $pack *> "$out\candidate.log"
"$((Get-Date).ToString('o')) candidate exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
$env:PYTHONPATH = "$lane\nodes-apply-lora-base\packages\dinkster-nodes-models\src"
& $python "$PSScriptRoot\apply_lora_curve_nodes.py" "$out\base" --expect cursor --wheel $wheel *> "$out\base.log"
"$((Get-Date).ToString('o')) base exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
Remove-Item Env:\PYTHONPATH
& $python "$PSScriptRoot\apply_lora_curve_nodes.py" --compare "$out\base" "$out\candidate" *> "$out\compare.log"
"$((Get-Date).ToString('o')) compare exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
Pop-Location
