"""Control: takes the block_streaming condition off the staging of the next block, in every
copy of the module the tests could import. The anchor is asserted."""
import os
import site

old = '    if prefetch is not None and lookahead and getattr(queue, "block_streaming", False):\n        _stage_next(queue, device)\n'
new = '    if prefetch is not None and lookahead:\n        _stage_next(queue, device)\n'
copies = [os.path.join(root, "dinkster_inference", "model_prefetch.py") for root in [os.getcwd(), *site.getsitepackages()]]
copies = [path for path in copies if os.path.exists(path)]
assert copies
for path in copies:
    source = open(path).read()
    assert source.count(old) == 1, path
    open(path, "w").write(source.replace(old, new))
    print("ungated", path)
