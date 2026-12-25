"""The merge queue leaves out what the PR already passed on the same code, and nothing else (orrunfx.cloud.queue_reuse)."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from orrunfx.cloud import queue_reuse as qr

ROOT = Path(__file__).resolve().parents[2]
TREE, OTHER, SHA = "a" * 40, "b" * 40, "c" * 40
REF = f"refs/heads/gh-readonly-queue/main/pr-732-{SHA}"


class FakeGitHub:
    """A PR whose checks all passed on TREE; each test changes one thing."""

    def __init__(self):
        run = {"id": 7, "head_sha": SHA, "event": "pull_request", "head_repository": {"id": 1}, "repository": {"id": 1}}
        self.runs = [run, {**run, "id": 3}]
        names = [f"{job} part {k}" for job in qr.SYSTEMS.values() for k in (1, 2)]
        names += [*qr.SYSTEMS.values(), *qr.WHOLE_JOBS.values(), qr.INSTALLER]
        self.results = dict.fromkeys(names, "success")
        self.artifacts = {f"passed-{TREE}-{s}-{k}of2": False for s in qr.SYSTEMS for k in (1, 2)}  # name -> expired
        self.artifacts[f"installer-passed-{TREE}"] = False

    def call(self, method, path):
        assert method == "GET"
        if path == "pulls/732":
            return {"head": {"sha": SHA}}
        if path.startswith("actions/workflows/"):
            return {"workflow_runs": copy.deepcopy(self.runs)}
        assert path.startswith("actions/runs/7/artifacts"), path  # the newest run
        return {"total_count": len(self.artifacts), "artifacts": [{"name": n, "expired": e} for n, e in self.artifacts.items()]}

    def jobs(self, run_id):
        assert run_id == 7
        return [{"name": n, "conclusion": c} for n, c in self.results.items()]


def _check(gh, capsys, what="tests", ref=REF, tree=TREE):
    assert qr.main([what, "--repo", "o/r", "--ref", ref, "--tree", tree], gh=gh) == 0
    return dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())


def test_the_same_code_that_passed_is_reused(capsys):
    assert _check(FakeGitHub(), capsys) == {"run": "7", "zozo": "false", "blender": "false", "native": "false"}
    assert _check(FakeGitHub(), capsys, "installer") == {"installer": "false"}


def test_other_code_or_an_unknown_branch_is_tested_as_usual(capsys):
    for what in ("tests", "installer"):
        assert _check(FakeGitHub(), capsys, what, tree=OTHER) == {}
        assert _check(FakeGitHub(), capsys, what, tree="") == {}
        assert _check(FakeGitHub(), capsys, what, ref="refs/heads/main") == {}


@pytest.mark.parametrize("conclusion", ["failure", "skipped", "cancelled", None, "missing"])
def test_only_a_real_pass_counts(capsys, conclusion):
    def without(job):
        gh = FakeGitHub()
        if conclusion == "missing":
            del gh.results[job]
        else:
            gh.results[job] = conclusion
        return gh

    for job in (qr.LINUX, qr.WINDOWS, f"{qr.LINUX} part 2", f"{qr.WINDOWS} part 1"):
        assert _check(without(job), capsys) == {}, job
    for out, job in qr.WHOLE_JOBS.items():
        got = _check(without(job), capsys)
        assert got["run"] == "7" and out not in got, job  # that job runs again, the others are reused
    assert _check(without(qr.INSTALLER), capsys, "installer") == {}


def test_a_missing_list_a_fork_or_an_error_means_test_as_usual(capsys):
    for name in FakeGitHub().artifacts:
        what = "installer" if name.startswith("installer") else "tests"
        gh = FakeGitHub()
        del gh.artifacts[name]
        assert _check(gh, capsys, what) == {}, name
        gh = FakeGitHub()
        gh.artifacts[name] = True  # expired
        assert _check(gh, capsys, what) == {}, name
    for what in ("tests", "installer"):
        gh = FakeGitHub()
        gh.runs[0]["head_repository"]["id"] = 2
        gh.runs[1]["head_repository"]["id"] = 2
        assert _check(gh, capsys, what) == {}
        gh = FakeGitHub()
        gh.runs = []
        assert _check(gh, capsys, what) == {}
        gh = FakeGitHub()
        gh.jobs = lambda run_id: (_ for _ in ()).throw(RuntimeError("HTTP 502"))
        assert _check(gh, capsys, what) == {}


CONFTEST = """
def pytest_configure(config):
    from orrunfx_tier import TierPlugin
    config.pluginmanager.register(TierPlugin(), 'orrunfx-tier')
    config.addinivalue_line('markers', 'slow: slow')
"""
MODULE = """
import pytest
def test_quick(): pass
@pytest.mark.xdist_group("one")
def test_grouped(): pass
@pytest.mark.slow
def test_slow(): pass
def test_heavy(): pass
def test_skips(): pytest.skip("no driver")
@pytest.mark.parametrize("x", ["a@b", "c::d"])
def test_param(x): pass
@pytest.fixture
def bad_end():
    yield
    assert False
def test_teardown_fails(bad_end): pass
"""
QUICK = {"test_quick", "test_grouped", "test_param[a@b]", "test_param[c::d]"}


def _pytest(cwd, *args, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("ORRUNFX_", "PYTEST_"))}
    env = {**clean, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
           "ORRUNFX_DURATIONS_MAP": str(cwd / "none.json"), **env}
    r = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", *args, "tests"],
                       capture_output=True, text=True, cwd=cwd, env=env)
    return r.stdout + r.stderr


def _left(out):
    return set(re.findall(r"^(tests/test_m\d\.py::\S+) ", out, re.M))


def test_the_queue_runs_exactly_what_the_pr_did_not_pass(tmp_path):
    t = tmp_path / "tests"
    t.mkdir()
    (t / "conftest.py").write_text(CONFTEST)
    for i in range(3):
        (t / f"test_m{i}.py").write_text(MODULE)
    skip = "\n".join(f"tests/test_m{i}.py::test_heavy" for i in range(3))
    lists = tmp_path / "lists"
    for k in (1, 2):  # the PR's parts, as CI runs them
        _pytest(tmp_path, "-n", "2", "--dist", "loadgroup", "-m", "not slow", ORRUNFX_PR_TIER="1", ORRUNFX_PR_SKIP=skip,
                ORRUNFX_SHARD=f"{k}/2", ORRUNFX_PASSED_OUT=str(lists / f"part{k}" / f"passed-{k}.json"))
    passed = [p for f in lists.rglob("*.json") for p in json.loads(f.read_text())["passed"]]
    assert len(passed) == 3 * len(QUICK)
    rest = {f"tests/test_m{i}.py::{n}" for i in range(3) for n in ("test_slow", "test_heavy", "test_skips", "test_teardown_fails")}
    parts = [_left(_pytest(tmp_path, ORRUNFX_REUSE="1", ORRUNFX_PASSED_IN=str(lists), ORRUNFX_SHARD=f"{k}/2")) for k in (1, 2)]
    assert parts[0] | parts[1] == rest and not parts[0] & parts[1]
    # one part could not download the lists: it runs all of its modules, and still nothing falls between the parts
    alone = _left(_pytest(tmp_path, ORRUNFX_REUSE="1", ORRUNFX_PASSED_IN=str(tmp_path / "missing"), ORRUNFX_SHARD="1/2"))
    assert alone >= parts[0] and alone | parts[1] >= rest and not {i.split("::")[0] for i in alone} & {i.split("::")[0] for i in parts[1]}
    # lists that lie around change nothing unless the plan job allowed reuse
    assert len(_left(_pytest(tmp_path, ORRUNFX_PASSED_IN=str(lists)))) == 3 * 8


def test_the_workflows_reuse_in_the_merge_queue_only():
    def jobs(name):
        return yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))["jobs"]

    tests, app = jobs("tests.yml"), jobs("windows-app.yml")
    for job in (tests["where"], app["changes"]):
        step = next(s for s in job["steps"] if s.get("id") == "reuse")
        assert "github.event_name == 'merge_group'" in step["if"] and "||" not in step["if"]
    # the names queue_reuse looks for are the jobs' names, and the required checks still report
    assert (tests["linux-result"]["name"], tests["windows-result"]["name"]) == (qr.LINUX, qr.WINDOWS)
    assert {tests["zozo"]["name"], tests["blender"]["name"], tests["rust"]["name"]} == set(qr.WHOLE_JOBS.values())
    assert app["installer"]["name"] == qr.INSTALLER
    for name, system in (("test", "linux"), ("test-windows", "windows")):
        job = tests[name]
        assert "needs.where.outputs.reuse != ''" in job["env"]["ORRUNFX_REUSE"]
        assert job["env"]["ORRUNFX_PASSED_OUT"].startswith("${{ github.event_name == 'pull_request' && ")
        up = next(s for s in job["steps"] if str(s.get("with", {}).get("name", "")).startswith("passed-"))
        assert f"-{system}-" in up["with"]["name"] and "always()" not in up["if"]  # only a part that passed
        total = re.search(r"outputs\.(\w+) \}\}$", up["with"]["name"])[1]
        assert f"outputs.{total}" in job["env"]["ORRUNFX_SHARD"]
