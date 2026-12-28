"""Probe: runs the queue cases without the block_streaming option, with the assertion of the
default case (no block is copied ahead of the one that runs) in place of the staging ones.
Both anchors are asserted."""
path = "tests-unit/next_block_prefetch_test.py"
source = open(path).read()
for old, new in (
    ('    if stop != "default":\n        options["block_streaming"] = True\n', '    assert "block_streaming" not in options\n'),
    ('        if stop == "default":\n            assert copied == modules[:len(output)]\n', '        if True:\n            assert copied == queued_modules[:len(output)]\n'),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
open(path, "w").write(source)
print("option off in", path)
