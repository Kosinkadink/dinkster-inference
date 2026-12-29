# CPU checks of the library that hands the noise stream on as a sampling argument, one process at a time:
# the library-level step noise matrix and per-step digests (step_noise_carried.ps1), the library's CI pytest
# list, and the sampling tests of the nodes checkout with that library first on PYTHONPATH.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\step-noise-arg"
New-Item -ItemType Directory -Force $out | Out-Null
& "$PSScriptRoot\step_noise_carried.ps1" -Device cpu -Out 'step-noise-arg'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
$checkout = "$lane\inference-churn"
$line = (Select-String -Path "$checkout\.github\workflows\ci.yml" -Pattern 'run: python -m pytest -q (.*)$').Matches[0].Groups[1].Value
$env:PYTHONPATH = $checkout
Push-Location $checkout
git rev-parse HEAD | Out-File "$out\library_list.head" -Encoding ascii
cmd /c "`"$lane\venv-inf\Scripts\python.exe`" -m pytest -q -p no:cacheprovider --continue-on-collection-errors $line > `"$out\library_list.log`" 2>&1"
"exit $LASTEXITCODE" | Out-File "$out\library_list.exit" -Encoding ascii
Pop-Location
Push-Location "$lane\nodes-lcm"
git rev-parse HEAD | Out-File "$out\nodes_tests.head" -Encoding ascii
cmd /c "`"$lane\nodes-lcm\.venv\Scripts\python.exe`" -m pytest -q -p no:cacheprovider tests/first_party_runtime packages/dinkster-nodes-sampling/tests > `"$out\nodes_tests.log`" 2>&1"
"exit $LASTEXITCODE" | Out-File "$out\nodes_tests.exit" -Encoding ascii
Pop-Location
