param([Parameter(Mandatory)][string[]]$Libraries)
# Runs the global random stream audit on the SidePC GPU under its claim, once per library checkout.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$purpose = '2374 samplers drawing from the global random stream'
$claims = "$HOME\gpu-claims\gpu0.claims"
$locks = @()
try {
    foreach ($path in @('C:\gpu-claims\gpu0.lock', "$HOME\gpu-claims\gpu0.lock")) {
        $locks += [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose $uuid ACQUIRE"
    $env:CUDA_VISIBLE_DEVICES = '0'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    foreach ($library in $Libraries) {
        $env:PYTHONPATH = "$lane\$library"
        & "$lane\venv-inf\Scripts\python.exe" "$PSScriptRoot\global_rng_samplers.py" --device cuda --out "$lane\rng-audit\cuda_$library.json" *> "$lane\rng-audit\cuda_$library.log"
        "$((Get-Date).ToString('o')) $library exit $LASTEXITCODE" | Out-File "$lane\rng-audit\cuda_chain.log" -Encoding ascii -Append
    }
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE"
}
