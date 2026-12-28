param([Parameter(Mandatory)][string]$Check, [string]$Worktree = 'nodes-image-noise')
# Runs one private-generator CUDA check (void or svd from a nodes worktree, vae from an inference worktree) under the SidePC GPU claim.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$purpose = "2374 private generator CUDA check ($Check)"
$claims = "$HOME\gpu-claims\gpu0.claims"
$out = "$lane\private-generator"
New-Item -ItemType Directory -Force $out | Out-Null
$locks = @()
try {
    foreach ($path in @('C:\gpu-claims\gpu0.lock', "$HOME\gpu-claims\gpu0.lock")) {
        $locks += [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    $seen = (& nvidia-smi --query-gpu=uuid --format=csv,noheader).Trim()
    if ($seen -ne $uuid) { throw "GPU UUID is $seen, expected $uuid" }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose $uuid ACQUIRE"
    $env:CUDA_VISIBLE_DEVICES = '0'
    Remove-Item Env:\DINKSTER_ACCELERATOR -ErrorAction SilentlyContinue
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $head = (& git -C "$lane\$Worktree" rev-parse HEAD).Trim()
    if ($Check -eq 'vae') {
        # The inference worktree itself is the library under test.
        $env:PYTHONPATH = "$lane\$Worktree"
        & "$lane\venv-nodes-gpu\Scripts\python.exe" "$PSScriptRoot\private_generator_vae_cuda.py" *> "$out\cuda_${Check}_$head.txt"
    } else {
        $packages = "$lane\$Worktree\packages"
        $env:PYTHONPATH = "$packages\dinkster-nodes-void\src;$packages\dinkster-nodes-sd\src;$packages\dinkster-nodes-video\src;$packages\dinkster-pack-helpers\src"
        & "$lane\venv-nodes-gpu\Scripts\python.exe" "$PSScriptRoot\private_generator_cuda.py" $Check *> "$out\cuda_${Check}_$head.txt"
    }
    "exit $LASTEXITCODE"
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
    if ($locks.Count -eq 2) { Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE" }
}
