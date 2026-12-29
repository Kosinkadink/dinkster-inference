# Runs the pytest list of each checkout's CI workflow with no CUDA device, with the checkout on PYTHONPATH,
# in the lane environment that holds the dinkster-aimdo the composed rolling line requires. One test module of that
# head imports the Unix-only resource module, so collection errors do not stop the run on this Windows host.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\cpu-test-lists"
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
$python = "$lane\venv-e910\Scripts\python.exe"
foreach ($pair in @(@('inference-curve-int', 'curve_int_candidate'), @('inference-int7c-base', 'curve_int_base'))) {
    $checkout = "$lane\$($pair[0])"
    $line = (Select-String -Path "$checkout\.github\workflows\ci.yml" -Pattern 'run: python -m pytest -q (tests-unit/comfy_test .*)$').Matches[0].Groups[1].Value
    $env:PYTHONPATH = $checkout
    Push-Location $checkout
    git rev-parse HEAD | Out-File "$out\$($pair[1]).head" -Encoding ascii
    Remove-Item "$out\$($pair[1]).exit" -ErrorAction SilentlyContinue
    cmd /c "`"$python`" -m pytest -q -p no:cacheprovider --continue-on-collection-errors $line > `"$out\$($pair[1]).log`" 2>&1"
    "exit $LASTEXITCODE" | Out-File "$out\$($pair[1]).exit" -Encoding ascii
    Pop-Location
}
