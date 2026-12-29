"""Opt-in host diagnostics for inference 5070e5a8; never a benchmark mode."""

import ast
import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import threading
import time


BASE = "5070e5a89225d4eb79b49e972f03d3b01106d92e"
PREFETCH_SHA256 = "c359bc422d3f6f7398f5570b345dd34d6cd384bb07d723c7c97542d164fc053e"


def _union_ns(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
        else:
            merged.append((start, stop))
    return sum(stop - start for start, stop in merged)


def _distribution(values):
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "total_ms": sum(ordered) / 1e6,
        "p50_ms": ordered[(len(ordered) - 1) // 2] / 1e6 if ordered else 0,
        "p95_ms": ordered[(95 * len(ordered) + 99) // 100 - 1] / 1e6 if ordered else 0,
        "max_ms": max(ordered, default=0) / 1e6,
    }


class HostTiming:
    """Install temporary process-local hooks on the current thread for one forward.

    Start inside an active torch profiler, stop before stopping that profiler.
    No CUDA operation, sync, or disk write is added. Call write_summary only after
    the forward. Hooks are process-global while active: no concurrent jobs.
    """

    def __init__(self, prefetch):
        self.prefetch = prefetch
        self.records = []
        self.stack = []
        self.restore = []
        self.owner = None
        self.current_pop = None
        self.pops = 0

    @contextlib.contextmanager
    def scope(self, label, **metadata):
        if threading.get_ident() != self.owner:
            yield
            return
        ident = len(self.records)
        record = dict(id=ident, parent=self.stack[-1] if self.stack else None,
                      label=label, pop=self.current_pop, tid=threading.get_ident(), **metadata)
        self.records.append(record)
        # record_function uses the same profiler clock as CUDA runtime events.
        # The buffered perf_counter times measure the body inside these scopes.
        with self.record_function(f"host_timing::{label}::{ident}"):
            record["start_ns"] = time.perf_counter_ns()
            self.stack.append(ident)
            try:
                yield
            except BaseException:
                record["failed"] = True
                raise
            finally:
                record["end_ns"] = time.perf_counter_ns()
                self.stack.pop()

    def _patch(self, owner, name, replacement):
        original = getattr(owner, name)
        self.restore.append((owner, name, original))
        setattr(owner, name, replacement)

    def _wrap(self, owner, name, label):
        original = getattr(owner, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            if threading.get_ident() != self.owner:
                return original(*args, **kwargs)
            phase = label
            if label == "pin_modules":
                phase = "stage_copy_submission" if any(
                    self.records[i]["label"] == "stage_admission_and_copy" for i in self.stack
                ) else "demand_pin_and_resolution"
            with self.scope(phase):
                result = original(*args, **kwargs)
                if label == "stage_admission_and_copy":
                    self.records[self.stack[-1]]["result"] = result
                return result

        self._patch(owner, name, measured)

    def __enter__(self):
        if self.owner is not None or self.records:
            raise RuntimeError("HostTiming is single-use")
        pf = self.prefetch
        if hashlib.sha256(Path(pf.__file__).read_bytes()).hexdigest() != PREFETCH_SHA256:
            raise RuntimeError(f"host timing requires model_prefetch.py from {BASE}")
        import torch
        import dinkster_aimdo.model_vbar as vbar
        import dinkster_inference.model_management as mm

        self.owner = threading.get_ident()
        self.record_function = torch.profiler.record_function
        try:
            # Only this exact synchronization site is named consumer_sync.
            # Other synchronization calls remain untouched and visible in CUDA.
            original = pf.prefetch_queue_pop
            tree = ast.parse(inspect.getsource(original))
            anchors = 0
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "consumer_stream" and node.func.attr == "synchronize"):
                    node.args.insert(0, node.func)
                    node.func = ast.Name(id="_diagnostic_consumer_sync", ctx=ast.Load())
                    anchors += 1
            if anchors != 1 or hasattr(pf, "_diagnostic_consumer_sync"):
                raise RuntimeError("consumer synchronization anchor mismatch or diagnostic already installed")

            def sync(call):
                with self.scope("consumer_sync"):
                    return call()

            pf._diagnostic_consumer_sync = sync
            self.restore.append((pf, "_diagnostic_consumer_sync", None))
            # Compile only the diagnostic copy; preserve dynamic module globals.
            # The original callable is restored even if setup or the core fails.
            self.restore.append((pf, "prefetch_queue_pop", original))
            exec(compile(ast.fix_missing_locations(tree), "<host-timing-prefetch-pop>", "exec"), pf.__dict__)  # noqa: S102
            instrumented = pf.prefetch_queue_pop
            signature = inspect.signature(original)

            @functools.wraps(original)
            def pop(*args, **kwargs):
                if threading.get_ident() != self.owner:
                    return original(*args, **kwargs)
                # pop_enter precedes diagnostic binding and records that cost.
                with self.scope("pop", queue=id(args[0] if args else kwargs["queue"])):
                    parent_pop = self.current_pop
                    self.pops += 1
                    self.current_pop = self.pops
                    self.records[self.stack[-1]]["pop"] = self.current_pop
                    try:
                        bound = signature.bind(*args, **kwargs)
                        core = bound.arguments.get("core")
                        if core is not None:
                            def measured_core():
                                with self.scope("core"):
                                    return core()
                            bound.arguments["core"] = measured_core
                        return instrumented(*bound.args, **bound.kwargs)
                    finally:
                        self.current_pop = parent_pop

            pf.prefetch_queue_pop = pop
            for name, label in (
                ("cleanup_prefetched_modules", "cleanup_and_release"),
                ("_reap_retired_prefetches", "retirement_poll_or_wait"),
                ("pin_modules", "pin_modules"),
                ("resolve_pinned_modules", "demand_resolution"),
                ("_stage_next", "stage_admission_and_copy"),
                ("_staging_key", "weight_admission_key"),
            ):
                self._wrap(pf, name, label)
            for name, label in (("cleanup_cast_module", "cast_cleanup"),
                                ("release_scratch", "scratch_release")):
                self._wrap(mm, name, label)
            self._wrap(vbar.ModelVBAR, "unpin", "native_unpin_writeback_release")
            self._wrap(vbar.ModelVBAR, "fault", "native_fault_eviction")
            self._wrap(vbar.ModelVBAR, "free_memory", "native_free_memory")
            self._wrap(vbar.ModelVBAR, "close", "native_close_release")
            self.forward_scope = self.scope("forward")
            self.forward_scope.__enter__()
            return self
        except BaseException:
            self._restore()
            raise

    def _restore(self):
        for owner, name, original in reversed(self.restore):
            if original is None:
                delattr(owner, name)
            else:
                setattr(owner, name, original)
        self.restore.clear()
        self.owner = None

    def __exit__(self, *error):
        try:
            return self.forward_scope.__exit__(*error)
        finally:
            self._restore()

    def summary(self):
        if self.owner is not None:
            raise RuntimeError("stop host timing before reporting")
        records = self.records
        result = dict(base=BASE, diagnostic_enabled=True, units="milliseconds",
                      clock="perf_counter_ns", scopes={}, boundaries={})
        by_label, by_parent, cores_by_pop = {}, {}, {}
        for r in records:
            by_label.setdefault(r["label"], []).append(r)
            by_parent.setdefault(r["parent"], []).append(r)
            if r["label"] == "core":
                cores_by_pop.setdefault(r["pop"], []).append(r)
        for label, spans in sorted(by_label.items()):
            inclusive = [r["end_ns"] - r["start_ns"] for r in spans]
            exclusive = []
            for r in spans:
                children = [(max(r["start_ns"], c["start_ns"]), min(r["end_ns"], c["end_ns"]))
                            for c in by_parent.get(r["id"], ())]
                exclusive.append(r["end_ns"] - r["start_ns"] - _union_ns(children))
            result["scopes"][label] = dict(inclusive=_distribution(inclusive), exclusive=_distribution(exclusive),
                                          union_ms=_union_ns((r["start_ns"], r["end_ns"]) for r in spans) / 1e6)
            outcomes = {}
            for r in spans:
                if "result" in r:
                    outcomes[r["result"]] = outcomes.get(r["result"], 0) + 1
            if outcomes:
                result["scopes"][label]["outcomes"] = outcomes
        # Queue-local boundaries never pair different encoders or nested queues.
        queues = {}
        for r in records:
            if r["label"] == "pop":
                queues.setdefault((r["tid"], r["queue"]), []).append(r)
        gaps = {"core_return_to_next_pop": [], "core_return_to_next_core": []}
        for pops in queues.values():
            previous = None
            for pop in pops:
                cores = cores_by_pop.get(pop["pop"], ())
                if previous is not None:
                    if pop["start_ns"] >= previous:
                        gaps["core_return_to_next_pop"].append(pop["start_ns"] - previous)
                    if cores and cores[0]["start_ns"] >= previous:
                        gaps["core_return_to_next_core"].append(cores[0]["start_ns"] - previous)
                previous = cores[-1]["end_ns"] if cores else None
        result["boundaries"] = {key: _distribution(values) for key, values in gaps.items()}
        result["records"] = records
        return result

    def write_summary(self, path):
        Path(path).write_text(json.dumps(self.summary(), indent=2) + "\n")
