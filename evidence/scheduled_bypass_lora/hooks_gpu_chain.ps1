param([Parameter(Mandatory)][ValidateSet('proto', 'main')][string]$Mode, [string]$Tag = 'run1', [string[]]$Extra = @())
# Holds the SidePC GPU claim for the whole run so nothing else shares the device.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\gpu-run-hooks\$Tag-$Mode"
$python = "$lane\venv-inf\Scripts\python.exe"
$library = if ($Mode -eq 'proto') { "$lane\inference-hooks" } else { "$lane\inference-main" }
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
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose $uuid ACQUIRE $Tag-$Mode"
    $env:CUDA_VISIBLE_DEVICES = '0'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'
    # The checkout under test takes precedence over the editable install in the environment.
    $env:PYTHONPATH = $library
    git -C $library rev-parse HEAD | Out-File "$out\library-head.txt" -Encoding ascii
    git -C $library status --short | Out-File "$out\library-status.txt" -Encoding ascii
    nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,utilization.gpu --format=csv | Out-File "$out\gpu-before.txt" -Encoding ascii
    "$((Get-Date).ToString('o')) START" | Out-File "$out\chain.log" -Encoding ascii -Append
    & $python -u "$PSScriptRoot\hooks_gpu.py" $Mode --out $out @Extra *>> "$out\run.log"
    $code = $LASTEXITCODE
    "$((Get-Date).ToString('o')) END exit $code" | Out-File "$out\chain.log" -Encoding ascii -Append
    nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,utilization.gpu --format=csv | Out-File "$out\gpu-after.txt" -Encoding ascii
    exit $code
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE $Tag-$Mode"
    "$((Get-Date).ToString('o')) CHAIN DONE" | Out-File "$out\chain.log" -Encoding ascii -Append
}
