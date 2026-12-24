# Samples the MiniMax H3 reference pruning ratios 0.3 and 0.5 (and 0.7 again as a
# check) for two seeds with the library called directly, under the SidePC GPU claim.
# The disabled and 0.7 controls are the latents the earlier chain saved for the same
# seed and the same encoded reference; the repeated 0.7 run must equal the saved one.
param([int[]]$Seeds = @(2374, 41), [string]$Ratios = '0.7,0.3,0.5', [string[]]$Stages = @('sample', 'decode'))
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\gpu-run"
$python = "$lane\venv-inf\Scripts\python.exe"
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$claims = "$HOME\gpu-claims\gpu0.claims"
$chainLog = "$out\ratio-chain.log"
$locks = @()
try {
    foreach ($path in @('C:\gpu-claims\gpu0.lock', "$HOME\gpu-claims\gpu0.lock")) {
        $locks += [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread 2374 reference pruning ratios 0.3 and 0.5 $uuid ACQUIRE"
    $env:CUDA_VISIBLE_DEVICES = '0'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONUNBUFFERED = '1'
    $env:PYTHONPATH = ''
    $env:GPU_RUN_RATIOS = $Ratios
    foreach ($stage in $Stages) {
        foreach ($seed in $Seeds) {
            $tag = "ratios-seed-$seed"
            $run = "$out\$tag"
            $controls = if ($seed -eq 2374) { $out } else { "$out\seed-$seed" }
            [System.IO.Directory]::CreateDirectory($run) | Out-Null
            foreach ($name in @('latent_dense_1.pt', 'latent_pruned_1.pt')) {
                if (-not (Test-Path "$run\$name")) { Copy-Item "$controls\$name" "$run\$name" }
            }
            $env:GPU_RUN_SEED = "$seed"
            $env:GPU_RUN_TAG = $tag
            nvidia-smi --query-gpu=name,uuid,memory.total,memory.used,utilization.gpu --format=csv | Out-File "$run\gpu-before-$stage.txt" -Encoding ascii
            # Typed, so a one-element list is not unrolled to a string and splatted by character.
            [string[]]$arguments = if ($stage -eq 'sample') { 'sample', '--mode', 'ratios' } else { , 'decode' }
            "$((Get-Date).ToString('o')) START $stage seed $seed" | Out-File $chainLog -Encoding ascii -Append
            # A traceback on stderr must reach the log, not stop the wrapper.
            $ErrorActionPreference = 'Continue'
            & $python -u "$PSScriptRoot\gpu_run.py" @arguments *>> "$run\$stage.log"
            $ErrorActionPreference = 'Stop'
            $code = $LASTEXITCODE
            "$((Get-Date).ToString('o')) END $stage seed $seed exit $code" | Out-File $chainLog -Encoding ascii -Append
            if ($code -ne 0) { exit $code }
        }
    }
} finally {
    foreach ($lock in $locks) { $lock.Dispose() }
    Add-Content $claims "$((Get-Date).ToString('o')) $thread 2374 reference pruning ratios 0.3 and 0.5 RELEASE"
    "$((Get-Date).ToString('o')) CHAIN DONE" | Out-File $chainLog -Encoding ascii -Append
}
