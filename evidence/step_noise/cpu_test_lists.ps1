# Runs the pytest list of each checkout's CI workflow with no CUDA device, with the checkout on PYTHONPATH.
# An empty CUDA_VISIBLE_DEVICES does not hide the device from torch on this Windows host; -1 does.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\cpu-test-lists"
[System.IO.Directory]::CreateDirectory($out) | Out-Null
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = "$lane\venv-inf\Scripts\python.exe"
& $python -c "import torch; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available())" *> "$out\device.txt"
foreach ($pair in @(@('inference-churn', 'churn_fixed'), @('inference-ctx', 'churn_base'), @('inference-hooks', 'hooks_candidate'), @('inference-main', 'main'))) {
    $checkout = "$lane\$($pair[0])"
    $line = (Select-String -Path "$checkout\.github\workflows\ci.yml" -Pattern 'run: python -m pytest -q (.*)$').Matches[0].Groups[1].Value
    $env:PYTHONPATH = $checkout
    Push-Location $checkout
    git rev-parse HEAD | Out-File "$out\$($pair[1]).head" -Encoding ascii
    "$((Get-Date).ToString('o')) START $($pair[1])" | Out-File "$out\chain.log" -Encoding ascii -Append
    & $python -m pytest -q -p no:cacheprovider @($line -split ' ') *> "$out\$($pair[1]).log"
    "exit $LASTEXITCODE" | Out-File "$out\$($pair[1]).exit" -Encoding ascii
    "$((Get-Date).ToString('o')) END $($pair[1]) exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
    Pop-Location
}
