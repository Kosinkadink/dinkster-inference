# Packed scratch pressure diagnostic

This diagnostic extends frozen inference db1926b980089b1f02ee244b2ddd8dd596592969 without changing library behavior. CPU controls validate exact-output rejection and the production queue's refusal/recovery using test doubles. Only a separately authorized CUDA run can establish native residency and physical transfers. Graph trim, physical OOM pressure, performance and overlapping jobs are outside its scope.

## CPU controls need no device

Use Python 3.12+, the repository test dependencies and its inference/native dependencies. In a fresh lane with CPU visibility already set, run:

```bash copy Copy CPU Controls
CUDA_VISIBLE_DEVICES='' DINKSTER_ACCELERATOR=cpu python tools/check_packed_pressure.py --cpu-controls
```

The command checks zero CUDA availability before the workload. It runs both native/converted packed-source refusal/recovery cases and the busy-scratch admission control in next_block_prefetch_test.py, plus the diagnostic's output/evidence gates. A one-ULP output difference fails: this is not an allclose test. Fake admission, missing retained readers, leaks, speculative pinning and uncorrelated transfer traces must fail acceptance. CPU transport doubles are not CUDA evidence.

## The proposed CUDA run is two sequential processes

No launch clearance accompanies this branch. The coordinator must commission an isolated machine worker with an exclusive claim. Do not reuse another worker's environment or change a live installation. Before claiming, prepare a clean exact diagnostic checkout, Python 3.12+, the inference pyproject dependencies, CUDA-capable Torch and the exact native wheel from Build Wheels run 52334079031, head 2d6e23a1063734efdd1635963c9a29cffad724fd. Retain the resolved dependency inventory and first-party pack digests required by the machine rules. No packages or checkpoints are downloaded by the diagnostic.

The Linux x86-64 wheel SHA256 is 1c787c6b856ac5e36a91ccb38ab9d2b8834a039b861fb45b5575dfefd6080a98. The loaded aimdo.so must hash to 86da530346f1cb9c934556911b957c1ce43cca05500cf3d5f31552f2a1fc45cd and expose callable control.trim_pool. The script checks that file before CUDA initialization and the sole mapped aimdo.so path after initialization. Version 0.6.2.post2 alone does not identify this build. Record the actual GPU UUID and idle baseline in the outer worker receipt; no older device result qualifies this hosted binary.

After separate clearance, the payload for each variant, inside the claim, is:

```bash copy Copy Bounded Payloads
PYTORCH_ALLOC_CONF=backend:cudaMallocAsync CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  timeout 120 "$PY" -B tools/check_packed_pressure.py \
  --destination native --output "$RESULTS/native"
PYTORCH_ALLOC_CONF=backend:cudaMallocAsync CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  timeout 120 "$PY" -B tools/check_packed_pressure.py \
  --destination converted --output "$RESULTS/converted"
```

PY and RESULTS are absolute paths to the commissioned interpreter and a new results root. Source the lane environment before the claim, and retain the claim's visibility and CUDA accelerator in each final child environment. Run no more than one process at a time, with a 300-second outer deadline. Stop before the second process if the first fails, another compute process appears or device memory does not return to the recorded idle baseline plus 64 MiB. Require at least 4 GiB driver-free before either process, and size available host RAM/disk for the environment, 64 MiB model weights, host packed buffers, traces and concurrent jobs. On X570, freshly check both enforced limits are finite, positive and <=350 W before each process; never change the limits. This proposal does not authorize RipperPC use.

Each process creates four asymmetric 2048x2048 FP32 Linear weights (64 MiB total), no checkpoints, and loads them through ModelPatcherDynamic. The diagnostic bounds its own VBAR watermark to one 32 MiB page. Current and next resident members fit there; the next unit's other two members require scratch. Converted mode casts to FP16 after placement without changing the source weights. A cold whole-unit demand pass warms both manager-owned scratch slots. Direct target-dtype tensor math supplies an independent output oracle; demand-only output must match it before any pressure test.

Pressure is occupied scratch, not a driver-memory shortage: the diagnostic owns both warmed slots with the existing scratch holds, fills them with a sentinel and registers their streams on its one MemoryJob. Lookahead must return scratch_busy with no partial planned source, while demand uses the existing reservation-accounted private-cast path and matches the oracle exactly. Demand must not overwrite either sentinel. Releasing the holds must let the next pass stage both existing packed sources, retain their readers through transfer and produce the same exact output. Speculative packing/registration fails the diagnostic. A subsequent, non-overlapping job must reproduce demand output.

Success requires two planned scratch records, nonzero retained packed bytes, exact output equality in both phases, zero readers/queue/cast/hold leftovers, and zero models/jobs/buffers after final cleanup. The profiler must correlate physical H2D copies to the packed-source gather ranges and account for exactly all admitted packed-source bytes. An admitted-unit counter or a CPU range alone cannot pass. result.json retains observations; trace.json supplies physical transfer evidence. A nonzero exit or success=false is a failure or setup stop, never a GPU qualification.
