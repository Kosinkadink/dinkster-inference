"""Two hooked samplings on one patcher object, on CPU: the second must be refused, then succeed on retry.

LoRA A (+0.75) and LoRA B (-0.25) are read by the real Create Hook LoRA (MO) node. One dynamic
patcher holds the small flow model of hook_loader_cpu.py; every sampling builds a CFGGuider on
that same patcher object and runs euler, 12 steps, inside torch.inference_mode(). The library
gives a CPU caller the ordinary patcher whenever a dynamic one is constructed; that one choice
is switched off here, and no guard of the library is.

Stages:
- alone: plain, A and B, one after the other;
- overlap: a thread samples A and is held inside its 4th model call. While it is held, the
  main thread tries to sample B, then plain, on the same patcher. What the patcher and the
  model hold for hooks is compared before and after each try. Then A is let go;
- retry: after A has finished, B and then plain are sampled again.
Every model call records its thread, its memory job, the multipliers of the adapters on the
embed layer and a digest of its output, so a finished sampling can be compared with its run
alone call by call.

Usage: python hooks_same_patcher_cpu.py <output folder>
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
from unittest import mock

import hook_loader_cpu as base
import torch

import dinkster_inference.memory_reservations as memory_reservations
import dinkster_inference.model_patcher
from dinkster_inference import samplers
from dinkster_models.hook_lora import CreateHookLoraModelOnly

HOLD_AT_CALL = 4
WAIT = 60


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()[:16]


class Model(base.Model):
    def __init__(self):
        super().__init__()
        self.records = []
        self.hold = None

    def apply_model(self, x, timestep, c_crossattn=None, transformer_options={}, **kwargs):
        out = base.network_math(lambda name, value: getattr(self.diffusion_model, name)(value), x, timestep, c_crossattn)
        selected = self.dynamic_hook_adapters.selected(self.diffusion_model.embed) if hasattr(self, "dynamic_hook_adapters") else None
        job = memory_reservations.current()
        thread = threading.current_thread().name
        self.records.append({"thread": thread, "job": None if job is None else id(job), "sigma": float(timestep[0]),
                             "adapters": [] if selected is None else [float(entry[1].multiplier) for entry in selected.adapters],
                             "output": digest(out)})
        hold = self.hold
        if hold is not None and thread == hold["thread"] and sum(1 for record in self.records if record["thread"] == thread) == HOLD_AT_CALL:
            hold["reached"].set()
            hold["released_in_time"] = hold["resume"].wait(WAIT)
        return out


def main(folder):
    os.makedirs(folder, exist_ok=True)
    data = base.tensors(folder)
    execute = CreateHookLoraModelOnly.execute
    groups = {"plain": None,
              "A": execute(lora_name=data["assets"]["A"], strength_model=base.STRENGTHS["A"])["HOOKS"],
              "B": execute(lora_name=data["assets"]["B"], strength_model=base.STRENGTHS["B"])["HOOKS"]}
    expected_adapters = {"plain": [], "A": [base.STRENGTHS["A"]], "B": [base.STRENGTHS["B"]]}
    results = {
        "dinkster_inference_head": subprocess.run(["git", "-C", os.path.dirname(samplers.__file__), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "nodes_head": subprocess.run(["git", "-C", os.path.dirname(base.dinkster_models.__file__), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__, "cuda_devices": torch.cuda.device_count(), "hold_at_call": HOLD_AT_CALL,
        "sample_is_wrapped_by_the_library": getattr(samplers.CFGGuider.sample, "__wrapped__", None) is not None,
    }
    checks = {}
    kind = dinkster_inference.model_patcher.ModelPatcherDynamic
    aimdo = getattr(dinkster_inference.model_patcher, "comfy_aimdo", None) or dinkster_inference.model_patcher.dinkster_aimdo
    with mock.patch.object(aimdo.host_buffer, "HostBuffer", mock.MagicMock()), \
            mock.patch.object(kind, "__new__", lambda cls, *a, **k: object.__new__(cls)):
        model = Model()
        model.load_state_dict(data["state"], strict=False)
        patcher = kind(model, base.CPU, base.CPU)
        pristine = {key: value.clone() for key, value in model.state_dict().items()}

        def sample(label):
            """Sample `label` on the one patcher. Returns the output or the error, and this thread's model calls."""
            thread = threading.current_thread().name
            start = len(model.records)
            outcome = {}
            try:
                with torch.inference_mode():
                    guider = samplers.CFGGuider(patcher)
                    options = {} if groups[label] is None else {"hooks": groups[label]}
                    guider.set_conds([[data["positive"], dict(options)]], [[data["negative"], dict(options)]])
                    guider.set_cfg(base.CFG)
                    outcome["output"] = guider.sample(data["noise"].clone(), torch.zeros_like(data["noise"]), samplers.ksampler("euler"),
                                                      base.SIGMAS, disable_pbar=True, seed=7)
                    outcome["sampled_on"] = type(guider.model_patcher).__name__
            except Exception as error:
                outcome["error"] = {"type": type(error).__name__, "message": str(error)[:600],
                                    "is_admission_refused": isinstance(error, memory_reservations.AdmissionRefused),
                                    **{name: str(getattr(error, name)) for name in ("reason", "temporary", "device") if hasattr(error, name)}}
            outcome["calls"] = [record for record in model.records[start:] if record["thread"] == thread]
            return outcome

        def holds():
            """What the patcher and the model hold for hooks now."""
            adapters = getattr(model, "dynamic_hook_adapters", None)
            backup = getattr(patcher, "hook_patches_backup", None)
            state = model.state_dict()
            return {
                "hook_patches": sorted(id(key) for key in getattr(patcher, "hook_patches", {})),
                "hook_patches_backup": None if backup is None else sorted(id(key) for key in backup),
                "current_hooks": None if getattr(patcher, "current_hooks", None) is None else id(patcher.current_hooks),
                "cached_hook_patches": len(getattr(patcher, "cached_hook_patches", {})),
                "hook_mode": str(getattr(patcher, "hook_mode", None)),
                "forward_hooks": sum(len(module._forward_hooks) for module in model.modules()),
                "jobs_with_copies": None if adapters is None else len(adapters._jobs),
                "copies_outside_a_job": None if adapters is None else len(adapters._serial_weights),
                "weights": hashlib.sha256(b"".join(state[key].numpy().tobytes() for key in sorted(state))).hexdigest()[:16],
            }

        def summary(outcome, label):
            calls = outcome["calls"]
            return {"error": outcome.get("error"), "model_calls": len(calls), "sampled_on": outcome.get("sampled_on"),
                    "jobs": len({call["job"] for call in calls}), "every_call_in_a_memory_job": all(call["job"] is not None for call in calls),
                    "adapters_as_expected_at_every_call": all(call["adapters"] == expected_adapters[label] for call in calls)}

        def same_as(outcome, alone):
            return {"output_bit_identical": "output" in outcome and torch.equal(outcome["output"], alone["output"]),
                    "every_model_call_bit_identical": [call["output"] for call in outcome["calls"]] == [call["output"] for call in alone["calls"]]}

        # -- alone
        alone = {label: sample(label) for label in ("plain", "A", "B")}
        results["alone"] = {label: summary(outcome, label) for label, outcome in alone.items()}
        results["alone"]["A_differs_from_plain"] = not torch.equal(alone["A"]["output"], alone["plain"]["output"])
        results["alone"]["B_differs_from_A"] = not torch.equal(alone["B"]["output"], alone["A"]["output"])
        references = {"plain": base.reference(data, None)}
        for label in ("A", "B"):
            references[label] = base.reference(data, {label: groups[label].hooks[0].weights})
        for label, outcome in alone.items():
            results["alone"][label]["max_abs_difference_from_reference"] = float((outcome["output"].double() - references[label]).abs().max())
            checks[f"alone {label}: runs on the dynamic patcher with its adapters and matches the float64 reference"] = (
                results["alone"][label]["error"] is None and results["alone"][label]["sampled_on"] == "ModelPatcherDynamic"
                and results["alone"][label]["adapters_as_expected_at_every_call"] and results["alone"][label]["model_calls"] == len(base.SIGMAS) - 1
                and results["alone"][label]["max_abs_difference_from_reference"] <= base.TOLERANCE)
        checks["alone: the three outputs differ"] = results["alone"]["A_differs_from_plain"] and results["alone"]["B_differs_from_A"]
        at_rest = holds()

        # -- overlap
        hold = {"thread": "incumbent-A", "reached": threading.Event(), "resume": threading.Event()}
        model.hold = hold
        incumbent = {}
        worker = threading.Thread(target=lambda: incumbent.update(sample("A")), name="incumbent-A")
        worker.start()
        reached = hold["reached"].wait(WAIT)
        overlap = {"incumbent_reached_its_held_call": reached}
        tries = {}
        for label in ("B", "plain"):
            before = holds()
            attempt = {}
            tried = threading.Thread(target=lambda label=label: attempt.update(sample(label)), name=f"second-{label}")
            tried.start()
            tried.join(WAIT / 2)
            after = holds()
            tries[label] = {"returned_while_the_incumbent_was_held": not tried.is_alive(), **(summary(attempt, label) if attempt else {}),
                            "holds_unchanged_by_the_try": before == after, "holds_before": before, "holds_after": after}
        hold["resume"].set()
        worker.join(WAIT)
        for label in ("B", "plain"):
            checks[f"overlap: {label} is refused with AdmissionRefused, without a model call, while the incumbent is held"] = (
                reached and tries[label]["returned_while_the_incumbent_was_held"] and (tries[label].get("error") or {}).get("is_admission_refused") is True
                and tries[label]["model_calls"] == 0)
            checks[f"overlap: the refused {label} changes nothing the patcher or model holds for hooks"] = tries[label]["holds_unchanged_by_the_try"]
        overlap["tries"] = tries
        overlap["incumbent"] = {**summary(incumbent, "A"), **same_as(incumbent, alone["A"]), "released_in_time": hold.get("released_in_time"),
                                "thread_finished": not worker.is_alive()}
        checks["overlap: the incumbent finishes with its LoRA at every call, equal to its run alone at every call"] = (
            overlap["incumbent"]["error"] is None and overlap["incumbent"]["adapters_as_expected_at_every_call"]
            and overlap["incumbent"]["output_bit_identical"] and overlap["incumbent"]["every_model_call_bit_identical"]
            and overlap["incumbent"]["model_calls"] == len(base.SIGMAS) - 1)
        model.hold = None
        overlap["holds_after_the_incumbent_equal_those_at_rest"] = holds() == at_rest
        results["overlap"] = overlap

        # -- retry
        retry = {}
        for label in ("B", "plain"):
            outcome = sample(label)
            retry[label] = {**summary(outcome, label), **same_as(outcome, alone[label])}
            checks[f"retry: {label} runs after the release and equals its run alone at every call"] = (
                retry[label]["error"] is None and retry[label]["adapters_as_expected_at_every_call"]
                and retry[label]["output_bit_identical"] and retry[label]["every_model_call_bit_identical"])
        results["retry"] = retry
        end = holds()
        results["holds_at_rest"] = at_rest
        results["holds_at_the_end"] = end
        checks["end: nothing left, weights as loaded"] = (
            end == at_rest and end["jobs_with_copies"] == 0 and end["copies_outside_a_job"] == 0
            and all(torch.equal(model.state_dict()[key], value) for key, value in pristine.items())
            and all(model.dynamic_hook_adapters.selected(getattr(model.diffusion_model, name)) is None for name in base.LAYERS))

    results["checks"] = checks
    failed = not all(checks.values())
    lines = [f"dinkster-inference {results['dinkster_inference_head']}, dinkster-nodes {results['nodes_head']}, torch {torch.__version__}, "
             f"CUDA devices visible {torch.cuda.device_count()}"]
    for label in ("B", "plain"):
        one = results["overlap"]["tries"][label]
        lines.append(f"second job {label} while the incumbent is held: returned {one['returned_while_the_incumbent_was_held']}, model calls {one.get('model_calls')}, "
                     f"holds unchanged {one['holds_unchanged_by_the_try']}, error {one.get('error')}")
    lines.append(f"incumbent: {results['overlap']['incumbent']}")
    lines.append(f"retry: {results['retry']}")
    lines.extend(f"{'PASS' if ok else 'FAIL'} {name}" for name, ok in checks.items())
    lines.append(f"RESULT {'PASS' if not failed else 'FAIL'}: {sum(checks.values())} of {len(checks)} checks")
    with open(os.path.join(folder, "results.json"), "w", encoding="ascii") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(folder, "summary.txt"), "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
