"""Applies one named mutation to every copy of the reservations module the tests could
import, or with --restore puts them back. Each mutation takes one protection out; the
anchors are asserted, so a mutation that no longer applies stops the run."""
import os
import site
import sys

MUTATIONS = {
    "claims-left-are-not-given-back": [(
        "    finally:\n        for claim, _ in taken[given_back:]:\n            claim.release()\n    return bool(taken)\n",
        "    finally:\n        pass\n    return bool(taken)\n")],
    "work-is-done-where-a-block-joins-a-job": [(
        "        joined.users += 1\n    token = _CURRENT.set(joined)\n",
        "        joined.users += 1\n    settle()\n    token = _CURRENT.set(joined)\n")],
    "a-phased-call-looks-before-it-is-counted-out": [(
        "        with _looking_after():\n            # The call is under way from its first phase",
        "        with contextlib.nullcontext():\n            # The call is under way from its first phase"), (
        "            finally:\n                with LOCK:\n                    _CHANGING -= 1\n    return call\n",
        "            finally:\n                settle()\n                with LOCK:\n                    _CHANGING -= 1\n    return call\n")],
    "a-thread-that-takes-pins-looks": [(
        "    if LOCK._is_owned() or getattr(_TAKING_HERE, \"blocks\", 0):\n        return\n    while _do(_claim_work()):",
        "    if LOCK._is_owned():\n        return\n    while _do(_claim_work()):")],
    "a-trim-does-not-look-at-claims": [(
        "                and not any(_may_be(device, there) for _, there, _ in _TAKING_PINS.values())\n"
        "                and not any(left.claim.locked() and _may_be(device, left.device) for left in list(_LEFT)))\n",
        "                and not any(_may_be(device, there) for _, there, _ in _TAKING_PINS.values()))\n")],
}

copies = [os.path.join(root, "dinkster_inference", "memory_reservations.py") for root in [os.getcwd(), *site.getsitepackages()]]
copies = [path for path in copies if os.path.exists(path)]
assert copies
for path in copies:
    if sys.argv[1] == "--restore":
        os.replace(path + ".unmutated", path)
        continue
    source = open(path).read()
    open(path + ".unmutated", "w").write(source)
    for old, new in MUTATIONS[sys.argv[1]]:
        assert source.count(old) == 1, (sys.argv[1], path, old)
        source = source.replace(old, new)
    compile(source, path, "exec")
    open(path, "w").write(source)
    print("mutated", path, "with", sys.argv[1])
