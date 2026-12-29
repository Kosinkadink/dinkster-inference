# Host prefetch timing

This opt-in diagnostic targets inference base
5070e5a89225d4eb79b49e972f03d3b01106d92e. It changes no library files or default
behavior. It temporarily wraps Python callables and instruments the exact
consumer synchronization call in a compiled diagnostic copy of queue pop.
It checks the base prefetch source digest and restores callables on exit,
including failure. Use one isolated job on one thread; do not run concurrent
jobs while these process-local hooks are installed. Start a fresh process for
each diagnostic case.

## Capture one whole forward

The caller owns profiler setup, inference mode, cleanup and GPU safety. The
diagnostic starts no profiler and launches no workload. Import from the source
checkout, which must also supply the loaded model_prefetch module:

```python
from tools.trace_prefetch_host import HostTiming
import dinkster_inference.model_prefetch as pf

# The existing profiler must already be running here.
with HostTiming(pf) as host_timing:
    output = existing_forward()
# Stop the existing profiler, then export its trace as usual.
prof.stop()
prof.export_chrome_trace(str(out / "host-timing-step2.json"))
host_timing.write_summary(out / "host-timing-step2-summary.json")
```

For the nodebench progress-hook harness, create and enter HostTiming immediately
after prof.start() at n == 1. Exit it immediately before prof.stop() at n == 2;
the interval contains the entire selected sampler forward, not only its longest
gap. Export only after exit. On executor failure, exit the still-active context
in the outer finally before stopping the profiler. Do not replace or add any
synchronization in the existing harness. Disable its old sys.monitoring stage
counters for this diagnostic run so the two tracing mechanisms do not mix.

Keep cold/warm/uninstrumented timing runs unchanged, without HostTiming. Put
enabled results in a separate output directory and label them diagnostic.
This tool adds Python dispatch, timestamps and record_function overhead,
especially at per-module native unpins. Enabled times are not baseline
performance results, and differences against baseline are not speedups.

## Read the timeline and totals

The Chrome trace contains host_timing::<label>::<record id> scopes on the same
clock as its CUDA runtime, driver, copy and kernel events. Scope ids join to
summary records; no guessed epoch offset is needed. The summary's raw start_ns
and end_ns use perf_counter_ns and must not be directly subtracted from Chrome
timestamps. Core scope end marks core return; pop scope start marks next-pop
entry; the following core scope start marks next core. Queue ids and pop ids
keep the boundaries distinct across nested runners.

Scopes cover consumer_sync, cleanup_and_release, cast_cleanup, scratch_release,
native_unpin_writeback_release, native_fault_eviction, native_free_memory,
native_close_release, demand_pin_and_resolution, demand_resolution,
stage_admission_and_copy, stage_copy_submission and weight_admission_key.
The native unpin scope includes synchronous native writeback and release work.
Separate native writeback/release subphases are not observable from Python;
correlate cuMemUnmap/Release and memcpy events within that scope in the existing
CUDA trace. The stage-copy scope measures host submission, not GPU completion.
The demand-pin scope includes pinning and resolution on a demand miss; the
demand-resolution scope identifies consumption of a staged transfer.

Each label has inclusive and exclusive count, total, p50, p95 and maximum time,
plus union occupancy. Stage admission also reports success/refusal outcomes.
Percentiles use nearest rank (p50 uses the lower median).
Exclusive time subtracts the union of direct child intervals. Nested inclusive
totals overlap: never sum them. The sum of all exclusive totals equals the
forward body time for a properly nested capture. Forward-exclusive and
pop-exclusive time include uninstrumented host work and diagnostic overhead,
not a known product operation. GPU work overlaps host scopes and must not be
added to host-exclusive totals. The boundary distributions report core return
to next pop and core return to next core per queue, including final drain pops
only for the former. Failures close their scopes and are flagged in raw records.

There are no per-event disk writes, CUDA events, stream queries, waits or added
synchronization. Events remain in memory until reporting after the forward.
