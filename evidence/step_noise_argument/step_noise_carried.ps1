param([string]$Device = 'cuda', [string]$Out = 'step-noise-carried')
# Runs the step noise outputs for main and for the library that carries the noise generator, one process at a time:
# without the generator, with it, and with Sampler LCM Upscale on the library's helper. On CPU it also records the
# per-step digests, and on both devices the no-churn outputs. On CUDA it holds the SidePC GPU claim for all of them.
$ErrorActionPreference = 'Stop'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\$Out"
$thread = 'T-01a2a798-fc4e-7125-a439-574e5c32480d'
$uuid = 'GPU-720010eb-edb5-6aa2-0c88-7b4db07d47b7'
$purpose = '2374 step noise with the carried noise generator'
$claims = "$HOME\gpu-claims\gpu0.claims"
$python = "$lane\venv-nodes-gpu\Scripts\python.exe"
$runs = @(
    @('main', 'inference-main', 'nodes-main', @()),
    @('fixed_uncarried', 'inference-churn', 'nodes-lcm', @()),
    @('fixed_carried', 'inference-churn', 'nodes-lcm', @('--carry-generator')),
    @('fixed_carried_shared_lcm', 'inference-churn', 'nodes-lcm', @('--carry-generator', '--shared-lcm-helper'))
)
New-Item -ItemType Directory -Force $out | Out-Null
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
    $ErrorActionPreference = 'Continue'
    foreach ($run in $runs) {
        $extra = $run[3]
        $env:PYTHONPATH = "$lane\$($run[1]);$lane\$($run[2])\packages\dinkster-nodes-sampling\src"
        & $python "$PSScriptRoot\step_noise_outputs.py" --out $out --device $Device --tag $run[0] @extra *> "$out\${Device}_$($run[0]).log"
        "$((Get-Date).ToString('o')) $Device outputs $($run[0]) exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
        if ($Device -eq 'cpu') {
            & $python "$PSScriptRoot\step_noise_steps.py" --out "$out\steps_cpu_$($run[0]).json" --tag $run[0] @extra *> "$out\steps_cpu_$($run[0]).log"
            "$((Get-Date).ToString('o')) $Device steps $($run[0]) exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
        }
    }
    foreach ($checkout in @('inference-main', 'inference-ctx', 'inference-churn')) {
        $env:PYTHONPATH = "$lane\$checkout"
        $head = (git -C "$lane\$checkout" rev-parse HEAD).Substring(0, 8)
        & $python "$PSScriptRoot\no_churn_outputs.py" $Device *> "$out\no_churn_${Device}_$head.txt"
        "$((Get-Date).ToString('o')) $Device no churn $head exit $LASTEXITCODE" | Out-File "$out\chain.log" -Encoding ascii -Append
    }
} finally {
    if ($Device -eq 'cuda') {
        foreach ($lock in $locks) { $lock.Dispose() }
        Add-Content $claims "$((Get-Date).ToString('o')) $thread $purpose RELEASE"
    }
}
