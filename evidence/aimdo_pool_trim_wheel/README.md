# The four graph-trim test failures come from the dinkster-aimdo wheel

Four cases of `tests-unit/graph_lifetime_test.py` failed on this Windows host in every CPU
list run of the integration heads. They pass with a dinkster-aimdo wheel that has
`trim_pool`. CPU only. Earlier results recorded with the older wheel stand as they are.

## Wheels

Both are `dinkster_aimdo-0.6.2.post2-cp312-abi3-win_amd64.whl` from the Build Wheels
workflow of Kosinkadink/dinkster-aimdo, artifact `wheels-windows-amd64`. The version and the
file name are the same; the content is not.

| | Older wheel | Wheel with pool trim |
| --- | --- | --- |
| Commit | b8f4512518295596aeba98b7c2c312e53f925716 | 2d6e23a1063734efdd1635963c9a29cffad724fd |
| Branch | `dev/combined-candidate-post2-2374` | `dev/device-pool-trim-2374` |
| Run, artifact | 52283370956, 18043748714 | 52334079031, 18066092028 |
| Artifact zip sha256 | not recorded | d575259d5a646d315d492675fc3bad92b2bbe49a7b16847aa82d628afe3f53f5, equal to the digest GitHub reports |
| Wheel sha256 | f77c56b7a3e0a30919449992dbce7c75165ddd58b1031384c6cdbb01de3d5799 | 7d93a6fe14a24a47c36d70086264a81a0d220d3ba3b7a82d9b4793d970893d55 |
| `dinkster_aimdo.control.trim_pool` | absent; no name or file mentions it | present, with `PoolTrim` |
| Lane environment | `venv-e910` | `venv-2d6e` |

`venv-2d6e` is a new environment with the packages `venv-e910` has, Python 3.12.14 and
torch 2.16.0+cu132 included; the two freeze lists differ in the dinkster-aimdo line only
(`venv-*.freeze.txt`, `venv-*.probe.json` from `aimdo_trim_pool_probe.py`).

## The four cases

`test_torch_capture_excludes_pressure_trim_without_an_allocation_graph_guard` with
`capture-first`, `trim-first`, `capture-error` and `capture-cancel`. The library takes
`trim_pool` from the allocator's control module and skips the trim when it is missing, so
with the older wheel the test's recorded trims stay empty (`assert [] == [75]`).

`tests-unit/graph_lifetime_test.py`, whole file, no CUDA device visible
(`aimdo_trim_pool_cases.ps1`):

| dinkster-inference head | `venv-e910` | `venv-2d6e` |
| --- | --- | --- |
| 7c55e36b1edd7a23e8250287fd014b3f06ed2171 | 4 failed, 49 passed | 53 passed |
| b197e75401dcf49abf0c87e274ea32c37f3e41e9 | 4 failed, 49 passed | 53 passed |
| f6b6145d4788453caa45bcd85ae05bb955085880 | 4 failed, 49 passed | 53 passed |

The four failures are the same four IDs on each head, and each of them passes with the
newer wheel.

## Not covered

- The other Windows host failures of the list were not rerun, and no GPU run was repeated.
- Nothing else was rerun in `venv-2d6e`: the harness evidence in the sibling folders was
  recorded in `venv-e910` or in the nodes environment, both with the older wheel.
