# Runs tests-unit/graph_lifetime_test.py on CPU for dinkster-inference checkouts in two lane environments that
# differ only in the dinkster-aimdo wheel: venv-e910 (b8f45125, before pool trim) and venv-2d6e (2d6e23a1).
# Writes the probe of each wheel, and per checkout and environment the log and the outcome of every test.
param([Parameter(Mandatory)] [string[]] $Checkouts, [Parameter(Mandatory)] [string] $Out)
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force $Out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
foreach ($venv in 'venv-e910', 'venv-2d6e') {
    $python = "$lane\$venv\Scripts\python.exe"
    Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue
    cmd /c "`"$python`" `"$PSScriptRoot\aimdo_trim_pool_probe.py`" > `"$Out\$venv.probe.json`" 2>&1"
    uv pip freeze --python $python 2>$null | Out-File "$Out\$venv.freeze.txt" -Encoding ascii
    foreach ($checkout in $Checkouts) {
        $head = git -C $checkout rev-parse HEAD
        $name = "$($head.Substring(0, 8))_$venv"
        $env:PYTHONPATH = $checkout
        Push-Location $checkout
        cmd /c "`"$python`" -m pytest -q -p no:cacheprovider -rA tests-unit/graph_lifetime_test.py > `"$Out\$name.log`" 2>&1"
        "$head $venv exit $LASTEXITCODE : $((Get-Content "$Out\$name.log" -Tail 1))"
        Pop-Location
    }
}
