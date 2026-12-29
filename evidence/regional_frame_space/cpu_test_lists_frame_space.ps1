# The CI pytest list of the two regional candidates with no CUDA device: the branch on the shared-evaluator
# head in the environment of that head, and the one on the integration head in the environment with its dinkster-aimdo.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\cpu-test-lists"
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
foreach ($run in @(@('inference-regional', 'frame_space_regional', 'venv-inf'), @('inference-regional-int', 'frame_space_integration', 'venv-e910'))) {
    $checkout = "$lane\$($run[0])"
    $line = (Select-String -Path "$checkout\.github\workflows\ci.yml" -Pattern 'run: python -m pytest -q (tests-unit/comfy_test .*)$').Matches[0].Groups[1].Value
    $env:PYTHONPATH = $checkout
    Push-Location $checkout
    git rev-parse HEAD | Out-File "$out\$($run[1]).head" -Encoding ascii
    Remove-Item "$out\$($run[1]).exit" -ErrorAction SilentlyContinue
    cmd /c "`"$lane\$($run[2])\Scripts\python.exe`" -m pytest -q -p no:cacheprovider --continue-on-collection-errors $line > `"$out\$($run[1]).log`" 2>&1"
    "exit $LASTEXITCODE" | Out-File "$out\$($run[1]).exit" -Encoding ascii
    Pop-Location
}
