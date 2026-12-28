# Runs the pytest list of each checkout's CI workflow on CPU, with the checkout on PYTHONPATH.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONDONTWRITEBYTECODE = '1'
foreach ($pair in @(@('inference-hooks', 'candidate'), @('inference-main', 'main'))) {
    $checkout = "$lane\$($pair[0])"
    $line = (Select-String -Path "$checkout\.github\workflows\ci.yml" -Pattern 'run: python -m pytest -q (.*)$').Matches[0].Groups[1].Value
    $env:PYTHONPATH = $checkout
    Push-Location $checkout
    & "$lane\venv-inf\Scripts\python.exe" -m pytest -q -p no:cacheprovider @($line -split ' ') *> "$lane\gpu-run-hooks-exact\unit_tests_$($pair[1]).log"
    "exit $LASTEXITCODE" | Out-File "$lane\gpu-run-hooks-exact\unit_tests_$($pair[1]).exit" -Encoding ascii
    Pop-Location
}
