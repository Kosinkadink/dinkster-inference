param([Parameter(Mandatory)][string]$Tag, [Parameter(Mandatory)][string]$Library, [Parameter(Mandatory)][ValidateSet('candidate', 'reference')][string]$Mode, [string[]]$Extra = @(), [string]$Venv = 'venv-inf', [string]$Nodes = '', [string]$Script = 'hooks_exact_gpu.py')
# Holds the SidePC GPU claim for the whole run so nothing else shares the device.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\gpu-run-hooks-exact\$Tag"
$python = "$lane\$Venv\Scripts\python.exe"
$libraryPath = "$lane\$Library"
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$purpose = '2374 scheduled LoRA hooks against the exact multi-call reference'
$claims = "$HOME\gpu-claims\gpu0.claims"
[System.IO.Directory]::CreateDirectory($out) | Out-Null
$locks = @()
try {
    foreach ($path in @('C:\gpu-claims\gpu0.lock', "$HOME\gpu-claims\gpu0.lock")) {
        $locks += [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose $uuid ACQUIRE $Tag"
    $env:CUDA_VISIBLE_DEVICES = '0'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'
    # The checkout under test takes precedence over the editable install in the environment.
    $env:PYTHONPATH = $libraryPath
    if ($Nodes) {
        # The models pack and the helper library of a dinkster-nodes checkout, for the hook LoRA node itself.
        $env:PYTHONPATH = "$libraryPath;$lane\$Nodes\packages\dinkster-nodes-models\src;$lane\$Nodes\packages\dinkster-pack-helpers\src"
        git -C "$lane\$Nodes" rev-parse HEAD | Out-File "$out\nodes-head.txt" -Encoding ascii
    }
    git -C $libraryPath rev-parse HEAD | Out-File "$out\library-head.txt" -Encoding ascii
    git -C $libraryPath status --short | Out-File "$out\library-status.txt" -Encoding ascii
    nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,utilization.gpu --format=csv | Out-File "$out\gpu-before.txt" -Encoding ascii
    "$((Get-Date).ToString('o')) START $Mode $($Extra -join ' ')" | Out-File "$out\chain.log" -Encoding ascii -Append
    # Another script of this directory takes no mode.
    $first = if ($Script -eq 'hooks_exact_gpu.py') { @($Mode) } else { @() }
    # Through cmd, so a line on stderr (the offloader's native log writes there) is logged instead of ending the run.
    $quoted = (@($python, '-u', "$PSScriptRoot\$Script") + $first + @('--out', $out) + $Extra | ForEach-Object { '"' + $_ + '"' }) -join ' '
    cmd /c "$quoted >> `"$out\run.log`" 2>&1"
    $code = $LASTEXITCODE
    "$((Get-Date).ToString('o')) END exit $code" | Out-File "$out\chain.log" -Encoding ascii -Append
    nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,utilization.gpu --format=csv | Out-File "$out\gpu-after.txt" -Encoding ascii
    exit $code
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE $Tag"
    "$((Get-Date).ToString('o')) CHAIN DONE" | Out-File "$out\chain.log" -Encoding ascii -Append
}
