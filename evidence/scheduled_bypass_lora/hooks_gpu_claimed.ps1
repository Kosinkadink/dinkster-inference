param([Parameter(Mandatory)][string]$Script, [Parameter(Mandatory)][string]$Label, [string[]]$Arguments = @(), [string]$Library = 'inference-hooks')
# Runs one scratch script on the SidePC GPU under the exclusive claim.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\gpu-run-hooks\$Label"
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$purpose = '2374 scheduled bypass LoRA hooks on the dynamic patcher'
$claims = "$HOME\gpu-claims\gpu0.claims"
[System.IO.Directory]::CreateDirectory($out) | Out-Null
$locks = @()
try {
    foreach ($path in @('C:\gpu-claims\gpu0.lock', "$HOME\gpu-claims\gpu0.lock")) {
        $locks += [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose $uuid ACQUIRE $Label"
    $env:CUDA_VISIBLE_DEVICES = '0'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONPATH = "$lane\$Library"
    git -C "$lane\$Library" rev-parse HEAD | Out-File "$out\library-head.txt" -Encoding ascii
    git -C "$lane\$Library" diff HEAD --stat | Out-File "$out\library-diff-stat.txt" -Encoding ascii
    & "$lane\venv-inf\Scripts\python.exe" -u "$PSScriptRoot\$Script" @Arguments *>> "$out\run.log"
    $code = $LASTEXITCODE
    "$((Get-Date).ToString('o')) END exit $code" | Out-File "$out\chain.log" -Encoding ascii -Append
    exit $code
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE $Label"
}
