import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


@pytest.mark.parametrize("tag", ["v1.2.3", "v1.2.4.dev7", "v1.2.4rc1", ""])
def test_release_builds_source_distribution_only_for_stable_tags(tmp_path, tag):
    workflow = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / ".github/workflows/release.yml").read_text()
    )
    [command] = [
        step["run"] for step in workflow["jobs"]["build"]["steps"]
        if "python -m build" in step.get("run", "")
    ]
    version = tag.removeprefix("v") or "1.2.3"
    (tmp_path / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools>=77"]\n'
        'build-backend = "setuptools.build_meta"\n'
        f'[project]\nname = "release-fixture"\nversion = "{version}"\n'
    )
    (tmp_path / "release_fixture.py").write_text("VALUE = 19\n")
    environment = {**os.environ, "RELEASE_TAG": tag}
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment["PATH"]
    subprocess.run(["bash", "-eu", "-c", command], cwd=tmp_path, env=environment, check=True)
    assert [path.name for path in (tmp_path / "dist").glob("*.whl")] == [
        f"release_fixture-{version}-py3-none-any.whl"
    ]
    assert [path.name for path in (tmp_path / "dist").glob("*.tar.gz")] == (
        [f"release_fixture-{version}.tar.gz"] if tag == "v1.2.3" else []
    )


@pytest.mark.parametrize("ci_branch,ci_source,expected", [("main", "selected", True), ("wrong", "selected", False), ("main", "wrong", False), (None, None, False)])
def test_release_tag_waits_for_exact_source_push_ci(tmp_path, ci_branch, ci_source, expected):
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/inference-release-tags.yml").read_text())
    [command] = [step["run"] for step in workflow["jobs"]["tag"]["steps"]
                 if step.get("name") == "Create immutable source tags"]
    (tmp_path / "tools").mkdir()
    source = "a810276ddbf8392b0a47a94484bbf248a751610e"
    release = {"version": "0.1.20.dev6435", "sourceCommit": source, "upstreamCommit": "upstream"}
    plan = [release, {**release, "version": "0.1.20.dev6439"}, {**release, "version": "0.1.20.dev6436"}]
    (tmp_path / "tools/inference_release.py").write_text(f"print({json.dumps(json.dumps(plan))})\n")
    if ci_source == "selected":
        ci_source = source
    runs = [] if ci_branch is None else [{"head_sha": ci_source, "head_branch": ci_branch, "event": "push"}]
    (tmp_path / "runs.json").write_text(json.dumps({"workflow_runs": runs}))
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/bash\nset -eu\nif [[ "$*" == *"/runs?"* ]]; then\ncat runs.json\nelse\necho "$*" >> mutations\necho object\nfi\n')
    gh.chmod(0o755)
    environment = {**os.environ, "PATH": os.pathsep.join((str(tmp_path), str(Path(sys.executable).parent), os.environ["PATH"])),
                   "SOURCE": "source", "REPOSITORY": "owner/repo", "RUNNER_TEMP": str(tmp_path),
                   "GITHUB_OUTPUT": str(tmp_path / "outputs"), "REPOSITORY_TOKEN": "fixture"}
    subprocess.run(["bash", "-eu", "-c", command], cwd=tmp_path, env=environment, check=True)
    mutations = tmp_path / "mutations"
    assert mutations.exists() == expected
    if expected:
        assert len(mutations.read_text().splitlines()) == 2
        assert "refs/tags/v0.1.20.dev6435" in mutations.read_text()


def test_dev_release_plan_includes_fork_packages_but_not_documentation_or_ci(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for name, field in (("AUTHOR_NAME", "%an"), ("AUTHOR_EMAIL", "%ae"),
                        ("COMMITTER_NAME", "%cn"), ("COMMITTER_EMAIL", "%ce")):
        monkeypatch.setenv(f"GIT_{name}", subprocess.check_output(
            ["git", "-C", str(root), "show", "-s", f"--format={field}", "HEAD"], text=True,
        ).strip())

    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()

    def commit(message):
        git("add", "-A")
        git("commit", "-m", message)
        return git("rev-parse", "HEAD")

    git("init", "-b", "upstream")
    (tmp_path / "upstream.txt").write_text("first\n")
    upstream = commit("Upstream baseline")
    (tmp_path / "upstream.txt").write_text("second\n")
    synced_upstream = commit("Upstream change")
    git("switch", "-c", "main", upstream)
    (tmp_path / "docs").mkdir()
    ledger = tmp_path / "docs/ledger.md"
    ledger.write_text(f"Upstream fork point: `{upstream}`.\n")
    (tmp_path / "dinkster_inference").mkdir()
    model = tmp_path / "dinkster_inference/model.py"
    model.write_text("VALUE = 1\n")
    project = tmp_path / "pyproject.toml"
    project.write_text('[project]\nversion = "0.1.2"\ndependencies = []\n')
    shutil.copytree(root / "tools", tmp_path / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    commit("Fork baseline")
    git("tag", "v0.1.2")
    model.write_text("VALUE = 2\n")
    fork = commit("Fork package change")
    (tmp_path / "README.md").write_text("Documentation only\n")
    (tmp_path / "dinkster_inference/README.md").write_text("Internal documentation\n")
    commit("Documentation change")
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/ci.yml").write_text("name: CI\n")
    project.write_text(project.read_text() + '\n[tool.ruff]\nline-length = 100\n')
    commit("CI and lint configuration")
    ledger.write_text(f"Upstream fork point: `{synced_upstream}`.\n")
    sync = commit("Upstream sync")
    project.write_text(project.read_text().replace("dependencies = []", 'dependencies = ["numpy"]'))
    dependency = commit("Shipped dependency change")
    (tmp_path / "dinkster_inference/model.json").write_text('{"channels": 4}\n')
    data = commit("Shipped model data")
    command = [sys.executable, str(tmp_path / "tools/inference_release.py"), "plan", "--source", "HEAD"]

    def expected(sha, upstream_sha):
        return {"version": f"0.1.3.dev{git('rev-list', '--count', sha)}",
                "sourceCommit": sha, "upstreamCommit": upstream_sha}

    releases = json.loads(subprocess.check_output(command, cwd=tmp_path, text=True))
    assert releases == [expected(fork, upstream), expected(sync, synced_upstream),
                        expected(dependency, synced_upstream), expected(data, synced_upstream)]
    git("tag", "-a", f"v{releases[0]['version']}", fork, "-m", json.dumps(releases[0]))
    assert json.loads(subprocess.check_output(command, cwd=tmp_path, text=True)) == releases[1:]


@pytest.mark.parametrize("changes", ["library", "application", "historical"])
def test_stable_release_uses_tag_scope_and_retains_fork_changes(tmp_path, changes, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    # Disposable histories inherit source identity rather than requiring host Git configuration.
    for name, field in (("AUTHOR_NAME", "%an"), ("AUTHOR_EMAIL", "%ae"),
                        ("COMMITTER_NAME", "%cn"), ("COMMITTER_EMAIL", "%ce")):
        identity = subprocess.check_output(
            ["git", "-C", str(root), "show", "-s", f"--format={field}", "HEAD"], text=True,
        ).strip()
        monkeypatch.setenv(f"GIT_{name}", identity)
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    def commit(message):
        git("add", "-A")
        git("commit", "-m", message)
        return git("rev-parse", "HEAD")

    git("init", "-b", "upstream")
    (repo / "comfy").mkdir()
    model = "TAG = 0\n" + "\n" * 20 + "FORK = 0\nBATCH = 4\n"
    (repo / "comfy/model.py").write_text(model)
    (repo / "node_helpers.py").write_text("import transformers\n")
    (repo / "requirements.txt").write_text("transformers>=4.50.3\n")
    (repo / "nodes.py").write_text("APPLICATION = True\n")
    original = "tests-unit/comfy_test/application_test.py"
    adaptation = "tests-unit/comfy_test/adapted_test.py"
    (repo / original).parent.mkdir(parents=True)
    (repo / original).write_text("import nodes\n")
    base = commit("Upstream stable baseline")
    git("update-ref", "refs/upstream-tags/v0.45.0", base)
    git("switch", "-c", "upstream-stable")
    if changes == "library":
        (repo / "comfy/model.py").write_text(model.replace("TAG = 0", "TAG = 3"))
        (repo / original).unlink()
    (repo / "partner_nodes.py").write_text("EXCLUDED = True\n")
    target = commit("Stable tag branch")
    git("update-ref", "refs/upstream-tags/v0.45.1", target)
    git("switch", "-c", "main", base)
    shutil.rmtree(repo / "comfy")
    (repo / original).unlink()
    (repo / "nodes.py").unlink()
    (repo / "dinkster_inference").mkdir()
    (repo / "dinkster_inference/model.py").write_text(model.replace("FORK = 0", "FORK = 19"))
    (repo / "dinkster_inference/fork_only.py").write_text("OWNED = 23\n")
    (repo / "docs").mkdir()
    (repo / "docs/ledger.md").write_text(f"Upstream fork point: `{base}`.\n")
    (repo / "pyproject.toml").write_text('[project]\nversion = "0.1.2"\ndependencies = ["transformers>=4.50.3"]\n')
    tools = Path(__file__).resolve().parents[1] / "tools"
    shutil.copytree(tools, repo / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "tools/fork_differences.txt").write_text("dinkster_inference/model.py\n")
    (repo / "tools/adapted_upstream_tests.json").write_text(json.dumps({adaptation: original}))
    (repo / adaptation).write_text("def test_adapted():\n    assert False, 'retained adaptation blocks CI'\n")
    fork_test = "tests-unit/comfy_test/fork_only_test.py"
    (repo / fork_test).write_text("def test_fork_only():\n    assert True\n")
    inventory = repo / "tools/library_files.txt"
    inventory.write_text("".join(f"tooling {p.relative_to(repo).as_posix()}\n"
                                 for p in sorted(repo.rglob("*"))
                                 if p.is_file() and ".git" not in p.parts))
    baseline = commit("Fork stable baseline")
    git("tag", "v0.1.2")
    newer_test = "tests-unit/comfy_test/master_only_test.py"
    if changes != "application":
        git("switch", "-c", "upstream-master", base)
        master_model = model.replace("TAG = 0", "TAG = 7")
        if changes == "historical":
            master_model = master_model.replace("BATCH = 4", "LIMIT = 8\nBATCH = LIMIT")
        else:
            master_model = master_model.replace("FORK = 0", "MASTER = 1\n\nFORK = 0")
        (repo / "comfy/model.py").write_text(master_model)
        (repo / "comfy/master_only.py").write_text("MASTER_ONLY = 11\n")
        (repo / "node_helpers.py").write_text("")
        (repo / newer_test).write_text("FIXTURE = 1\n")
        master = commit("Master-only inference changes")
        git("switch", "main")
        (repo / "node_helpers.py").write_text("")
        (repo / "pyproject.toml").write_text('[project]\nversion = "0.1.2"\ndependencies = []\n')
        (repo / "dinkster_inference/model.py").write_text(
            master_model.replace("FORK = 0", "FORK = 19"))
        (repo / "dinkster_inference/master_only.py").write_text("MASTER_ONLY = 11\n")
        (repo / newer_test).write_text("FIXTURE = 2\n")
        (repo / "tools/adapted_upstream_tests.json").write_text(json.dumps({adaptation: original, newer_test: newer_test}))
        inventory.write_text(inventory.read_text() + f"library dinkster_inference/master_only.py\ntests {newer_test}\n")
        (repo / "docs/ledger.md").write_text(f"Upstream fork point: `{master}`.\n")
        source = commit("Synced master")
    else:
        source = baseline
    previous = None
    if changes == "library":
        (repo / "docs/ledger.md").write_text(f"Upstream fork point: `{target}`.\n")
        git("add", "docs/ledger.md")
        previous_identity = {"upstreamTag": "v0.45.1", "upstreamTagCommit": target,
                             "version": "0.1.3", "mainSourceCommit": source}
        previous = git("commit-tree", git("write-tree"), "-p", source, "-p", target,
                       "-m", "Old preparation\n\n" + json.dumps(previous_identity))
        git("restore", "--source=HEAD", "--staged", "--worktree", "docs/ledger.md")
        git("update-ref", "refs/remotes/origin/release/upstream-v0.45.1", previous)
        git("update-ref", "refs/heads/release/upstream-v0.45.1", source)
    command = [sys.executable, str(repo / "tools/inference_release.py"), "plan", "--source", source]
    releases = json.loads(subprocess.check_output(command, cwd=repo, text=True))
    stable = next(row for row in releases if row.get("upstreamTag") == "v0.45.1")
    assert stable["upstreamTagCommit"] == target
    assert stable["version"] == "0.1.3"
    expected_model = model.replace("FORK = 0", "FORK = 19")
    if changes == "library":
        assert stable["releaseSource"] == "upstream-tag-branch"
        assert stable["branch"] == "release/upstream-v0.45.1"
        expected_model = expected_model.replace("TAG = 0", "TAG = 3")
        assert git("show", f"{stable['sourceCommit']}^1:docs/ledger.md") == git("show", f"{source}:docs/ledger.md")
    else:
        assert stable["releaseSource"] == "synced-main"
        assert stable["sourceCommit"] == baseline
        assert "branch" not in stable
    selected = stable["sourceCommit"]
    assert '"transformers>=4.50.3"' in git("show", f"{selected}:pyproject.toml")
    assert git("show", f"{selected}:dinkster_inference/model.py") == expected_model.strip()
    assert git("show", f"{selected}:dinkster_inference/fork_only.py") == "OWNED = 23"
    files = git("ls-tree", "-r", "--name-only", selected).splitlines()
    assert "partner_nodes.py" not in files
    assert "dinkster_inference/master_only.py" not in files
    assert fork_test in files
    assert (adaptation in files) == (changes != "library")
    newer = {} if changes == "application" else {newer_test: newer_test}
    assert stable["adaptedTestSources"] == {adaptation: original, **newer}
    assert stable["excludedAdaptedTests"] == ({adaptation: original, **newer} if changes == "library" else newer)
    assert newer_test not in files
    assert newer_test not in git("show", f"{selected}:tools/library_files.txt")
    if previous:
        git("merge-base", "--is-ancestor", previous, selected)
        assert adaptation not in git("show", f"{selected}:tools/library_files.txt")
    assert git("rev-parse", "HEAD") == source
    assert json.loads(subprocess.check_output(command, cwd=repo, text=True)) == releases
    git("tag", "-a", "v0.1.3", selected, "-m", json.dumps(stable))
    if changes == "historical":
        workflow = yaml.safe_load((tools.parent / ".github/workflows/release.yml").read_text())
        [command] = [step["run"] for step in workflow["jobs"]["build"]["steps"]
                     if step.get("name") == "Select and validate immutable release source"]
        manifest = tmp_path / "stable-main-release"
        manifest.mkdir()
        (manifest / "inference-main-release.json").write_text(json.dumps([stable]))
        environment = {**os.environ, "HISTORICAL": "true", "RELEASE_TAG": "",
                       "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(tmp_path / "outputs")}
        environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment["PATH"]
        subprocess.run(["bash", "-eu", "-c", command], cwd=repo, env=environment, check=True)
        assert git("rev-parse", "HEAD") == selected
        assert (tmp_path / "outputs").read_text() == "version=0.1.3\n"
    else:
        git("clone", "--bare", str(repo), str(tmp_path / "origin"))
        git("remote", "add", "origin", str(tmp_path / "origin"))
        git("switch", "--detach", selected)
        # actions/checkout replaces the fetched annotated tag with its event commit.
        git("update-ref", "refs/tags/v0.1.3", selected)
        workflow = yaml.safe_load((tools.parent / ".github/workflows/release.yml").read_text())
        [command] = [step["run"] for step in workflow["jobs"]["build"]["steps"]
                     if step.get("name") == "Select and validate immutable release source"]
        environment = {**os.environ, "HISTORICAL": "false", "RELEASE_TAG": "v0.1.3",
                       "GITHUB_OUTPUT": str(tmp_path / "outputs")}
        environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment["PATH"]
        subprocess.run(["bash", "-eu", "-c", command], cwd=repo, env=environment, check=True)
    assert json.loads((repo / "dinkster_inference/_release.json").read_text()) == stable
    assert json.loads((repo / "release-provenance.json").read_text()) == stable
    if changes != "library":
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", adaptation], cwd=repo,
                                text=True, capture_output=True)
        assert result.returncode == 1
        assert "retained adaptation blocks CI" in result.stdout
