"""Test impact selection (src/orrunfx/cloud/impact.py): PRs run only the tests a change can reach."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from orrunfx.cloud import impact as ti


def _write(root: Path, rel: str, text: str = "") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path
    _write(r, "src/orrunfx/__init__.py")
    _write(r, "src/orrunfx/core/__init__.py")
    _write(r, "src/orrunfx/core/engine.py", "from orrunfx.cloth import grading\nfrom . import util\n")
    _write(r, "src/orrunfx/core/util.py")
    _write(r, "src/orrunfx/cloth/__init__.py")
    _write(r, "src/orrunfx/cloth/grading.py", "from ..core.util import x\n")
    _write(r, "src/orrunfx/cloth/data/sizes.toml", "a = 1\n")
    _write(r, "src/orrunfx/audio/__init__.py")
    _write(r, "src/orrunfx/audio/modal.py")
    _write(r, "src/orrunfx/audio/cli.py", "import subprocess\nCMD = ['python', '-m', 'orrunfx.audio.modal']\n")
    _write(r, "tests/conftest.py")
    _write(r, "tests/orrunfx_testing.py")
    _write(r, "tests/cloth/test_grading.py", "from orrunfx.cloth.grading import grade\n")
    _write(r, "tests/core/test_engine.py", "import orrunfx.core.engine\n")
    _write(r, "tests/audio/conftest.py", "from orrunfx.audio import modal\n")
    _write(r, "tests/audio/test_cli.py", "from orrunfx.audio import cli\n")
    _write(r, "tests/app/test_window.py", "import orrunfx.core.engine\n")
    return r


def test_change_reaches_importers_through_the_graph(repo):
    sel, why = ti.select(repo, ["src/orrunfx/cloth/grading.py"], shared_fraction=1.0)
    # grading is imported by the engine, so the engine's users count too (imports only, no coverage map)
    assert sel == ["tests/app/test_window.py", "tests/cloth/test_grading.py", "tests/core/test_engine.py"]


def test_relative_imports_conftest_and_module_strings_count(repo):
    sel, _ = ti.select(repo, ["src/orrunfx/core/util.py"], shared_fraction=1.0)
    assert "tests/cloth/test_grading.py" in sel  # via "from ..core.util import x"
    sel, _ = ti.select(repo, ["src/orrunfx/audio/modal.py"], shared_fraction=1.0)
    assert sel == ["tests/audio/test_cli.py"]  # conftest import + "python -m orrunfx.audio.modal" string


def test_coverage_map_narrows_the_selection(repo):
    cov = {"files": {"src/orrunfx/cloth/grading.py": ["tests/cloth/test_grading.py"]}}
    sel, _ = ti.select(repo, ["src/orrunfx/cloth/grading.py"], shared_fraction=1.0, cov_map=cov)
    assert sel == ["tests/cloth/test_grading.py"]


def test_changed_test_runs_itself_and_docs_run_nothing(repo):
    assert ti.select(repo, ["tests/cloth/test_grading.py"])[0] == ["tests/cloth/test_grading.py"]
    assert ti.select(repo, ["docs/CLOTH.md", "README.md"])[0] == []


def test_data_file_maps_to_its_folder(repo):
    sel, why = ti.select(repo, ["src/orrunfx/cloth/data/sizes.toml"], shared_fraction=1.0)
    assert sel is None and "can't map" in why  # no module lives in cloth/data: whole suite
    # a data file next to modules maps to those modules' tests
    _write(repo, "src/orrunfx/cloth/table.json", "{}")
    sel, _ = ti.select(repo, ["src/orrunfx/cloth/table.json"], shared_fraction=1.0)
    assert "tests/cloth/test_grading.py" in sel


@pytest.mark.parametrize("changed, reason", [
    (["pyproject.toml"], "shared file"),
    ([".github/workflows/tests.yml"], "shared file"),
    (["tests/conftest.py"], "shared file"),
    (["native/orrunfx-core/src/lib.rs"], "unmapped"),
    (["src/orrunfx/cloth/gone.py"], "removed"),
    ([], "no changed-file list"),
])
def test_whole_suite_when_unsure(repo, changed, reason):
    sel, why = ti.select(repo, changed)
    assert sel is None and reason in why


def test_core_module_most_tests_use_runs_everything(repo):
    sel, why = ti.select(repo, ["src/orrunfx/core/engine.py"], shared_fraction=0.4)
    assert sel is None and "shared by" in why


def test_cli_select_and_build_map(repo, tmp_path, capsys):
    changed = tmp_path / "changed.txt"
    changed.write_text("tests/core/test_engine.py\n", encoding="utf-8")
    assert ti.main(["select", "--root", str(repo), "--changed", str(changed), "--map", str(tmp_path / "missing.json")]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "tests/core/test_engine.py" and "imports only" in out.err

    coverage = pytest.importorskip("coverage")
    cov_file = tmp_path / "cov.db"
    data = coverage.CoverageData(basename=str(cov_file))
    src = str(repo / "src/orrunfx/cloth/grading.py")
    data.set_context("tests/cloth/test_grading.py::test_one|run")
    data.add_lines({src: [1]})
    data.set_context("")
    data.add_lines({str(repo / "src/orrunfx/core/util.py"): [1]})
    data.write()
    out_map = tmp_path / "map.json"
    assert ti.main(["build-map", "--root", str(repo), "--coverage", str(cov_file), "--out", str(out_map)]) == 0
    m = json.loads(out_map.read_text(encoding="utf-8"))
    assert m["files"]["src/orrunfx/cloth/grading.py"]["tests"] == ["tests/cloth/test_grading.py"]
    assert m["files"]["src/orrunfx/core/util.py"]["tests"] == []  # import-time only: falls back to imports


def test_change_inside_a_function_selects_only_the_tests_that_ran_it(repo):
    _write(repo, "src/orrunfx/cloth/grading.py",
           "from ..core.util import x\n\n\ndef grade(p):\n    return p\n\n\ndef size(p):\n    return 2 * p\n")
    cov = {"files": {"src/orrunfx/cloth/grading.py": {
        "tests": ["tests/cloth/test_grading.py", "tests/core/test_engine.py"],
        "funcs": {"grade": ["tests/cloth/test_grading.py"], "size": ["tests/core/test_engine.py"]}}}}
    inside = {"filename": "src/orrunfx/cloth/grading.py", "patch": "@@ -4,2 +4,2 @@ def grade(p):\n def grade(p):\n-    return p\n+    return p + 0\n"}
    assert ti.select(repo, [inside], shared_fraction=1.0, cov_map=cov)[0] == ["tests/cloth/test_grading.py"]
    top = {"filename": "src/orrunfx/cloth/grading.py", "patch": "@@ -1,1 +1,1 @@\n-from ..core.util import x\n+from ..core.util import x, y\n"}
    assert ti.select(repo, [top], shared_fraction=1.0, cov_map=cov)[0] == [
        "tests/cloth/test_grading.py", "tests/core/test_engine.py"]  # module level: the whole file's tests


def test_test_data_runs_the_tests_that_name_it(repo):
    _write(repo, "tests/core/test_versions.py", "FILES = ['old-v1.orrun']\n")
    sel, _ = ti.select(repo, ["tests/data/scenes/old-v1.orrun"])
    assert sel == ["tests/core/test_versions.py"]
    sel, why = ti.select(repo, ["tests/data/other/unknown.bin"])
    assert sel is None and "can't map" in why


def test_changed_lines_from_a_patch():
    patch = "@@ -10,3 +10,4 @@ def f():\n a\n-b\n+c\n+d\n e\n\\ No newline at end of file\n"
    assert ti._changed_lines(patch) == [11, 11, 12]


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in bash on Linux")
@pytest.mark.parametrize("event", ["merge_group", "pull_request"])
def test_a_change_whose_files_cannot_be_listed_runs_every_test(tmp_path, event):
    """A queue compare over 300 files (PR 703) failed the step, and with it the queue run, instead."""
    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["jobs"]
    run = next(s["run"] for j in jobs.values() for s in j.get("steps", []) if s.get("id") == "impact")
    run = re.sub(r"\$\{\{ *(.*?) *\}\}", lambda m: event if m[1] == "github.event_name" else "x", run)
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\necho 'error: too many files' >&2\nexit 1\n")
    gh.chmod(0o755)
    out = tmp_path / "out"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "GITHUB_OUTPUT": str(out),
           "RUNNER_TEMP": str(tmp_path), "DEPS_ACTIONS": "false"}
    r = subprocess.run(["bash", "-e", "-c", run], env=env, cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.read_text() == "tests=all\n"
