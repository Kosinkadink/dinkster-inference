param([string]$Device = 'cuda')
# Runs the step noise outputs for main, the isolated branch without the fix, and the fixes, one process at a time.
# On CUDA it holds the SidePC GPU claim for all of them.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$purpose = '2374 seeded step noise of churn samplers and LCM Upscale'
$claims = "$HOME\gpu-claims\gpu0.claims"
$runs = @(
    @('main', 'inference-main', 'nodes-main'),
    @('isolated_unfixed', 'inference-ctx', 'nodes-main'),
    @('fixed', 'inference-churn', 'nodes-lcm'),
    @('main_inference_fixed_pack', 'inference-main', 'nodes-lcm')
)
$locks = @()
try {
    if ($Device -eq 'cuda') {
        foreach ($path in @('C:\gpu-claims\gpu0.lock', "$HOME\gpu-claims\gpu0.lock")) {
            $locks += [System.IO.File]::Open($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        }
        Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose $uuid ACQUIRE"
        $env:CUDA_VISIBLE_DEVICES = '0'
        Remove-Item Env:\DINKSTER_ACCELERATOR -ErrorAction SilentlyContinue
    } else {
        # An empty value does not hide the device from torch on this Windows host; -1 does.
        $env:CUDA_VISIBLE_DEVICES = '-1'
        $env:DINKSTER_ACCELERATOR = 'cpu'
    }
    $env:PYTHONDONTWRITEBYTECODE = '1'
    foreach ($run in $runs) {
        $env:PYTHONPATH = "$lane\$($run[1]);$lane\$($run[2])\packages\dinkster-nodes-sampling\src"
        & "$lane\venv-nodes-gpu\Scripts\python.exe" "$PSScriptRoot\step_noise_outputs.py" --out "$lane\step-noise" --device $Device --tag $run[0] *> "$lane\step-noise\${Device}_$($run[0]).log"
        "$((Get-Date).ToString('o')) $Device $($run[0]) exit $LASTEXITCODE" | Out-File "$lane\step-noise\chain.log" -Encoding ascii -Append
    }
} finally {
    if ($Device -eq 'cuda') {
        foreach ($lock in $locks) { $lock.Dispose() }
        Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE"
    }
}
