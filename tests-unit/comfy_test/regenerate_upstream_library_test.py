import tomllib

import pytest

from tools.regenerate_upstream_library import regenerate


def test_regenerate_carries_fork_changes_and_rewrites_upstream_scope(tmp_path):
    baseline = tmp_path / "baseline"
    upstream = tmp_path / "upstream"
    destination = tmp_path / "fork"
    (baseline / "comfy").mkdir(parents=True)
    (baseline / "comfy" / "library.py").write_text("import comfy\nvalue = 'base'\n")
    (upstream / "comfy").mkdir(parents=True)
    (upstream / "comfy" / "library.py").write_text("import comfy\nvalue = 'base'\nupstream = True\n")
    (upstream / "comfy_extras" / "mediapipe").mkdir(parents=True)
    (upstream / "comfy_extras" / "mediapipe" / "face.py").write_text("from comfy import sd\n")
    for name in ("comfy_test", "comfy_quant"):
        (baseline / "tests-unit" / name).mkdir(parents=True)
        (baseline / "tests-unit" / name / "upstream_test.py").write_text("import comfy\n")
        (upstream / "tests-unit" / name).mkdir(parents=True)
        (upstream / "tests-unit" / name / "upstream_test.py").write_text("import comfy\n")
    (upstream / "nodes.py").write_text("application = True\n")
    (upstream / "tests-unit" / "comfy_test" / "test_seedvr2_model.py").write_text("import comfy\nimport nodes\n")
    (upstream / "tests-unit" / "comfy_test" / "new_library_test.py").write_text("import comfy.library\n")
    (baseline / "node_helpers.py").write_text("import comfy\n")
    (upstream / "node_helpers.py").write_text("import comfy\n")
    (destination / "tests-unit" / "comfy_test").mkdir(parents=True)
    (destination / "tests-unit" / "comfy_test" / "upstream_sync_test.py").write_text("fixture = 'fork'\n")
    (destination / "tests-unit" / "comfy_test" / "upstream_test.py").write_text("import dinkster_inference\n")
    (destination / "node_helpers.py").write_text("import dinkster_inference\n")
    (destination / "application.py").write_text("keep = True\n")
    (destination / "dinkster_inference").mkdir()
    (destination / "dinkster_inference" / "library.py").write_text(
        "fork_only = True\nimport dinkster_inference\nvalue = 'base'\n"
    )
    (destination / "dinkster_inference" / "future_model.py").write_text("fork_only = True\n")
    for root in (baseline, upstream):
        examples = root / "comfy/comfy_types/examples"
        examples.mkdir(parents=True)
        (examples / "example_nodes.py").write_text(f"application = {str(root)!r}\n")
        (examples.parent / "README.md").write_text(str(root))
        (examples.parent / "node_typing.py").write_text(f"application = {str(root)!r}\n")
    (baseline / "requirements.txt").write_text("numpy>=1.25\ntyping-extensions\ncomfy-aimdo==0.6.2\n")
    (upstream / "requirements.txt").write_text("numpy>=1.26\ntyping-extensions\naiohttp>=3.11\ncomfy-aimdo==0.6.3\n")
    (destination / "pyproject.toml").write_text('[project]\ndependencies = [\n"numpy>=1.25",\n"dinkster-aimdo==0.6.2",\n]\n')
    (destination / "tools").mkdir()
    (destination / "tools/replaced_requirements.txt").write_text("# Kept.\ncomfy-aimdo==0.6.2 -> dinkster-aimdo\n")
    (upstream / "comfy/protocol.py").write_text(
        "from typing_extensions import Protocol\nfrom typing_extensions import TypeIs\n"
    )
    regenerate(baseline, upstream, destination)

    # The pin of a Dinkster build is not upstream's to move; what upstream now requires is recorded.
    assert tomllib.loads((destination / "pyproject.toml").read_text())["project"]["dependencies"] == [
        "numpy>=1.26", "dinkster-aimdo==0.6.2"]
    assert (destination / "tools/replaced_requirements.txt").read_text() == "# Kept.\ncomfy-aimdo==0.6.3 -> dinkster-aimdo\n"
    assert (destination / "dinkster_inference/protocol.py").read_text() == (
        "from typing import Protocol\nfrom typing_extensions import TypeIs\n"
    )
    assert not (destination / "dinkster_inference/comfy_types").exists()
    assert (destination / "dinkster_inference" / "library.py").read_text() == (
        "fork_only = True\nimport dinkster_inference\nvalue = 'base'\nupstream = True\n"
    )
    assert (destination / "dinkster_inference" / "mediapipe" / "face.py").read_text() == "from dinkster_inference import sd\n"
    assert (destination / "tests-unit" / "comfy_test" / "upstream_test.py").read_text() == "import dinkster_inference\n"
    assert not (destination / "tests-unit" / "comfy_test" / "test_seedvr2_model.py").exists()
    assert (destination / "tests-unit/comfy_test/new_library_test.py").read_text() == "import dinkster_inference.library\n"
    assert (destination / "tests-unit" / "comfy_test" / "upstream_sync_test.py").read_text() == "fixture = 'fork'\n"
    assert (destination / "node_helpers.py").read_text() == "import dinkster_inference\n"
    assert (destination / "application.py").read_text() == "keep = True\n"
    assert (destination / "dinkster_inference" / "future_model.py").read_text() == "fork_only = True\n"


@pytest.mark.parametrize("reverse", [False, True])
def test_regenerate_stops_on_an_overlapping_fork_change(tmp_path, reverse):
    baseline = tmp_path / "baseline"
    upstream = tmp_path / "upstream"
    destination = tmp_path / "fork"
    for root, value in ((baseline, "value = 'base'\n"), (upstream, "value = 'upstream'\n")):
        (root / "comfy").mkdir(parents=True)
        (root / "comfy" / "library.py").write_text(value)
        (root / "node_helpers.py").write_text("pass\n")
    (destination / "dinkster_inference").mkdir(parents=True)
    (destination / "dinkster_inference" / "library.py").write_text("value = 'fork'\n")
    (destination / "node_helpers.py").write_text("pass\n")

    with pytest.raises(SystemExit, match="cannot carry fork change"):
        regenerate(baseline, upstream, destination, reverse=reverse)
