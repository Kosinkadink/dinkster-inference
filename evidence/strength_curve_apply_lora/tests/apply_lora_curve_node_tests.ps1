# Runs the models pack tests and the root hook and LoRA tests on CPU for the Apply LoRA candidate and for its
# base, one process at a time, in the candidate checkout's environment, which holds the dinkster-inference wheel.
# Candidate: its own checkout, no PYTHONPATH. Base: its checkout, with its models pack first on PYTHONPATH.
# The models pack is installed from the candidate checkout in place, as `uv sync` leaves it: the runtime tests
# refuse a pack module loaded from outside its pack root, so they cannot run against the pack's wheel.
$ErrorActionPreference = 'Continue'
$lane = Split-Path $PSScriptRoot -Parent
$out = "$lane\apply-lora-curve\tests"
$python = "$lane\nodes-apply-lora\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force $out | Out-Null
# An empty value does not hide the device from torch on this Windows host; -1 does.
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:DINKSTER_ACCELERATOR = 'cpu'
$env:PYTHONDONTWRITEBYTECODE = '1'
uv pip install --python $python --no-deps --force-reinstall -e "$lane\nodes-apply-lora\packages\dinkster-nodes-models" *> "$out\install.log"
$tests = 'packages/dinkster-nodes-models/tests tests/first_party_runtime/test_hook_lora.py tests/test_comfy_hook_scheduling_nodes.py tests/test_gpu_occupies_contract.py tests/test_first_party_node_ids.py'
foreach ($pair in @(@('nodes-apply-lora', 'candidate', ''), @('nodes-apply-lora-base', 'base', "$lane\nodes-apply-lora-base\packages\dinkster-nodes-models\src"))) {
    Push-Location "$lane\$($pair[0])"
    if ($pair[2]) { $env:PYTHONPATH = $pair[2] } else { Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue }
    git rev-parse HEAD | Out-File "$out\$($pair[1]).head" -Encoding ascii
    Remove-Item "$out\$($pair[1]).exit" -ErrorAction SilentlyContinue
    cmd /c "`"$python`" -m pytest -q -p no:cacheprovider $tests > `"$out\$($pair[1]).log`" 2>&1"
    "exit $LASTEXITCODE" | Out-File "$out\$($pair[1]).exit" -Encoding ascii
    Pop-Location
}
