"""The PR quick tier and the release gate (orrunfx.cloud.pr_tier, orrunfx.cloud.full_runs, docs/TESTING.md)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from orrunfx.cloud import full_runs, nightly, pr_tier

ROOT = Path(__file__).resolve().parents[2]



def _job_free_env():
    """The CI job's own tier and shard settings (ORRUNFX_SHARD etc.) must not reach a sub-pytest."""
    return {k: v for k, v in os.environ.items() if not k.startswith("ORRUNFX_") and k != "PYTEST_ADDOPTS"}

def test_map_merges_workers_and_keeps_the_larger_time(tmp_path):
    (tmp_path / "gw0.json").write_text(json.dumps({"tests/a.py::t": {"setup": 0.1, "call": 3.0}}))
    (tmp_path / "gw1.json").write_text(json.dumps({"tests/a.py::t": {"call": 9.5}, "tests/b.py::u": {"setup": 20}}))
    m = pr_tier.build(tmp_path)
    assert m["tests"]["tests/a.py::t"] == {"setup": 0.1, "call": 9.5, "teardown": 0.0}
    assert m["tests"]["tests/b.py::u"] == {"setup": 20.0, "call": 0.0, "teardown": 0.0}


def test_without_a_map_the_seed_balances_the_parts(tmp_path):
    seed = pr_tier.read_map(tmp_path / "none.json")
    assert len(seed["tests"]) > 50 and all(pr_tier.module_of(n).startswith("tests/") for n in seed["tests"])
    m = tmp_path / "map.json"
    name = next(iter(seed["tests"]))
    m.write_text(json.dumps({"version": 1, "tests": {name: {"setup": 0, "call": 0.5}}}))
    assert pr_tier.read_map(m)["tests"][name]["call"] == 0.5  # main's own times go over it


def test_a_cancelled_run_never_empties_the_map(tmp_path, monkeypatch):
    monkeypatch.setattr(pr_tier.read_map, "__defaults__", (None,))  # no seed: only the maps below
    """2026-12-21: a cancelled run saved a map of no tests; every part was then split by test count for a day."""
    old, out, parts = tmp_path / "old.json", tmp_path / "new.json", tmp_path / "parts"
    parts.mkdir()
    build = ["build", "--inputs", str(parts), "--out", str(out)]
    assert pr_tier.main(build) == 0 and not out.exists()  # nothing timed, no map before: nothing to save
    old.write_text(json.dumps({"version": 1, "tests": {"tests/a.py::t": {"setup": 0, "call": 9},
                                                       "tests/b.py::t": {"setup": 0, "call": 5}}}))
    assert pr_tier.main([*build, "--base", str(old)]) == 0
    assert set(json.loads(out.read_text())["tests"]) == {"tests/a.py::t", "tests/b.py::t"}
    (parts / "gw0.json").write_text(json.dumps({"tests/a.py::t": {"call": 2.0}}))
    pr_tier.main([*build, "--base", str(old)])
    got = json.loads(out.read_text())["tests"]
    assert got["tests/a.py::t"]["call"] == 2.0 and got["tests/b.py::t"]["call"] == 5  # the newer time, else the old


def test_times_are_kept_when_the_run_is_killed(tmp_path):
    t = tmp_path / "tests"
    t.mkdir()
    (t / "conftest.py").write_text(
        "import orrunfx_tier\n"
        "orrunfx_tier.SAVE_EVERY_S = -1.0\n"
        "def pytest_configure(config):\n"
        "    config.pluginmanager.register(orrunfx_tier.TierPlugin(), 'orrunfx-tier')\n")
    (t / "test_a.py").write_text("import os\n\ndef test_one():\n    pass\n\ndef test_killed():\n    os._exit(3)\n")
    env = {**_job_free_env(), "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
           "ORRUNFX_DURATIONS_OUT": str(tmp_path / "out")}
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly", "tests"],
                        capture_output=True, cwd=tmp_path, env=env).returncode
    assert rc == 3
    assert "tests/test_a.py::test_one" in pr_tier.build(tmp_path / "out")["tests"]


def test_a_failed_tests_time_is_not_kept(tmp_path):
    """2026-12-22: one broken nightly put 7,200 tests in the map at 0 s, and a part ran past its 60 minutes."""
    t = tmp_path / "tests"
    t.mkdir()
    (t / "conftest.py").write_text(
        "from orrunfx_tier import TierPlugin\n"
        "def pytest_configure(config):\n"
        "    config.pluginmanager.register(TierPlugin(), 'orrunfx-tier')\n")
    (t / "test_a.py").write_text("import pytest\n\n@pytest.fixture\ndef broken():\n    raise OSError\n\n"
                                 "def test_ok():\n    pass\n\ndef test_fails():\n    assert 0\n\n"
                                 "def test_errors(broken):\n    pass\n")
    env = {**_job_free_env(), "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
           "ORRUNFX_DURATIONS_OUT": str(tmp_path / "out")}
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                   capture_output=True, cwd=tmp_path, env=env)
    assert list(pr_tier.build(tmp_path / "out")["tests"]) == ["tests/test_a.py::test_ok"]


def test_heavy_lists_slow_calls_and_whole_modules_with_a_slow_fixture():
    m = {"tests": {
        "tests/gate.py::first": {"setup": 120, "call": 1},  # module fixture: the whole module goes
        "tests/gate.py::second": {"setup": 0, "call": 30},
        "tests/sim.py::long": {"setup": 0, "call": 9},
        "tests/sim.py::short": {"setup": 0, "call": 2},
        "tests/cloud/test_x.py::slow_guard": {"setup": 50, "call": 50},  # CI guards always run
    }}
    assert pr_tier.heavy(m, limit=8) == ["tests/gate.py::", "tests/sim.py::long"]


def test_deselect_rules():
    skip = {"tests/gate.py::", "tests/sim.py::long"}
    assert pr_tier.deselected("tests/gate.py::anything", skip)
    assert pr_tier.deselected("tests/sim.py::long", skip)
    assert pr_tier.deselected("tests/sim.py::long[cpu]", skip)
    assert not pr_tier.deselected("tests/sim.py::short", skip)
    assert pr_tier.deselected("tests/stress/test_ui_monkey.py::test_monkey[1]", set())
    assert not pr_tier.deselected("tests/stress/test_monkey_coverage.py::test_every_action", set())
    assert not pr_tier.deselected("tests/components/test_x.py::t", {"tests/components/test_x.py::"})


def test_no_map_means_the_seeds_heavy_tests(tmp_path):
    out = subprocess.run([sys.executable, "-m", "orrunfx.cloud.pr_tier", "heavy", "--map", str(tmp_path / "none.json")],
                         capture_output=True, text=True, check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert out.stdout.split("\n")[:-1] == pr_tier.heavy(pr_tier.read_map(None)) != []


def test_plugin_deselects_and_records_times(tmp_path):
    t = tmp_path / "tests"
    (t / "stress").mkdir(parents=True)
    (t / "conftest.py").write_text(
        "def pytest_configure(config):\n"
        "    from orrunfx_tier import TierPlugin\n"
        "    config.pluginmanager.register(TierPlugin(), 'orrunfx-tier')\n")
    (t / "test_a.py").write_text("def test_fast():\n    pass\n\ndef test_heavy():\n    pass\n")
    (t / "stress" / "test_ui_monkey.py").write_text("def test_monkey():\n    pass\n")
    (tmp_path / "map.json").write_text('{"tests": {"tests/test_a.py::test_heavy": {"call": 60}, "tests/test_a.py::test_fast": {"call": 1}}}')
    env = {**_job_free_env(), "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
           "ORRUNFX_PR_TIER": "1", "ORRUNFX_PR_MAP": str(tmp_path / "map.json"),
           "ORRUNFX_DURATIONS_OUT": str(tmp_path / "d")}
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly",
                          "tests"], capture_output=True, text=True, cwd=tmp_path, env=env)
    assert "1 passed, 2 deselected" in out.stdout, out.stdout + out.stderr
    assert "PR tier: 2 heavy tests left" in out.stdout
    times = json.loads(next((tmp_path / "d").glob("*.json")).read_text())
    assert set(times) == {"tests/test_a.py::test_fast"}


def test_release_gate_needs_every_full_run_green_on_the_commit():
    sha = "a" * 40
    runs = [
        {"name": "tests", "head_sha": sha, "event": "pull_request", "status": "completed", "conclusion": "success"},
        {"name": "tests", "head_sha": sha, "event": "push", "status": "completed", "conclusion": "failure"},
        {"name": "tests", "head_sha": sha, "event": "workflow_dispatch", "status": "completed", "conclusion": "success"},
        {"name": "gpu-tests", "head_sha": sha, "event": "push", "status": "in_progress", "conclusion": None},
        {"name": "ui-stress", "head_sha": "b" * 40, "event": "push", "status": "completed", "conclusion": "success"},
    ]
    assert full_runs.verdict(runs, sha) == {"tests": "passed", "gpu-tests": "running", "ui-stress": "missing"}
    runs[1]["conclusion"] = "failure"
    assert full_runs.verdict(runs[:2], sha)["tests"] == "failed"  # a PR run never counts


def test_main_and_nightly_still_run_everything_the_pr_tier_leaves_out():
    wf = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))
    # merges start no tests run of their own (Tora 2026-12-15): the queue and the nightly cover main
    assert {"workflow_dispatch", "merge_group"} <= set(on) and "push" not in on
    assert "tests" in nightly.BY_NAME
    for job in ("test", "test-windows"):
        env = wf["jobs"][job]["env"]
        assert "pull_request" in env["ORRUNFX_PR_TIER"], job  # the tier is on for PRs only
        restored = [s["with"]["path"] for s in wf["jobs"][job]["steps"] if "cache/restore" in s.get("uses", "")]
        assert env["ORRUNFX_PR_MAP"] in restored, job  # the part has the map that names the heavy tests
    for name in full_runs.REQUIRED.values():
        won = yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))
        won = won.get("on", won.get(True))
        assert "workflow_dispatch" in won, name  # the release gate starts a missing full run on the tag itself
        assert "push" in won or name.removesuffix(".yml") in nightly.BY_NAME, name  # and main gets full runs without a person


def test_changes_log_from_titles_history_and_decision_files(tmp_path, monkeypatch):
    from orrunfx.cloud import changes_log as cl
    g = tmp_path / "repo"
    g.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=g, check=True, capture_output=True)  # noqa: E731
    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    for subject in ("Gas sim: sparse pressure (#400)", "a direct commit", "UI design: old title (#319)",
                    "Fix | pipes in titles (#401)"):
        subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", subject], cwd=g, check=True,
                       env={**os.environ, "GIT_COMMITTER_DATE": "2026-12-14T12:00:00"})
    rows = cl.merged("HEAD", "2026-12-01", cwd=g)
    assert [(pr, area) for _, pr, area, _ in rows] == [(400, "Gas sim"), (319, "UI design"), (401, "")]
    hist = tmp_path / "h.md"
    hist.write_text("| 2026-12-13 | 319 | UI | Stage judge bugs, the hand-written row |\n")
    dec = tmp_path / "d"
    dec.mkdir()
    (dec / "2026-12-15-ci-tiers.md").write_text("Owner approved CI tiers.\n\nmore text\n")
    (dec / "README.txt").write_text("ignored")
    md = cl.table(list(reversed(rows)), cl.decisions(dec), cl.history(hist))
    lines = md.splitlines()[2:]
    assert lines[0] == "| 2026-12-15 | — | Decision | Owner approved CI tiers. |"
    assert "| 401 |  | Fix \\| pipes in titles |" in lines[1]
    assert "Stage judge bugs, the hand-written row" in md and "old title" not in md
    assert "(2 older rows" in cl.table(list(reversed(rows)), [], {}, limit=120)


def test_changes_log_files_are_not_hand_edited_tables():
    # every decision file is named by date so the log can sort it; CHANGES.md itself carries no rows
    from orrunfx.cloud import changes_log as cl
    for f in cl.DECISIONS.iterdir():
        assert cl._DECISION.match(f.name), f.name
    assert not any(line.startswith("| 20") for line in (cl.DECISIONS.parent / "CHANGES.md").read_text().splitlines())


def test_look_judge_issue_body_links_every_still():
    from orrunfx.cloud import look_judge
    md = look_judge.body("o/r", "pyro-look", "c" * 40, "77", ["pyro-look-77-a.png", "pyro-look-77-b.png"], "fire")
    assert "https://github.com/o/r/releases/download/look-tests/pyro-look-77-a.png" in md
    assert "actions/runs/77" in md and "cccccccccccc" in md and "Look for: fire" in md


def test_look_still_saves_only_when_collecting(tmp_path, monkeypatch):
    import numpy as np
    from orrunfx_testing import look_still
    img = np.zeros((4, 4, 3), np.uint8)
    monkeypatch.delenv("ORRUNFX_LOOK_OUT", raising=False)
    assert look_still("x", img) is None
    monkeypatch.setenv("ORRUNFX_LOOK_OUT", str(tmp_path))
    img[1, 2] = (255, 0, 0)
    path = look_still("hood_crown", img)
    import struct
    import zlib
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", data[16:24]) == (4, 4)
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    rows = zlib.decompress(idat)
    assert rows[1 * 13 + 1 + 2 * 3] == 255  # row 1 (filter byte + 4 px x 3), pixel 2, red


def test_hand_run_gates_run_nightly_without_a_person():
    for name in ("pyro-look.yml", "pod-crash-gate.yml", "gpu-tests.yml"):
        assert name.removesuffix(".yml") in nightly.BY_NAME, name
        if name != "gpu-tests.yml":
            assert "look_judge" in (ROOT / ".github/workflows" / name).read_text(encoding="utf-8"), name


def test_shards_cover_every_module_once_and_balance():
    m = {"tests": {"tests/a.py::x": {"call": 100}, "tests/b.py::x": {"call": 60}, "tests/c.py::x": {"call": 50},
                   "tests/d.py::x": {"setup": 30, "call": 1}, "tests/d.py::y": {"call": 1}}}
    ids = list(m["tests"]) + ["tests/e.py::new"]
    sec = pr_tier.module_seconds(ids, m)
    assert sec["tests/d.py::"] == 32 and sec["tests/e.py::"] == pr_tier.UNKNOWN_TEST_S
    assert pr_tier.module_seconds(ids, m, slow={i for i in ids if "/e.py" in i})["tests/e.py::"] == pr_tier.UNKNOWN_SLOW_S
    plan = pr_tier.shards(sec, 2)
    assert set(plan) == set(sec) and set(plan.values()) == {1, 2}
    load = {k: sum(s for mod, s in sec.items() if plan[mod] == k) for k in (1, 2)}
    assert abs(load[1] - load[2]) <= 50
    assert pr_tier.shards(sec, 2) == plan  # every shard job computes the same split


def test_teardown_time_counts_in_the_split(tmp_path):
    (tmp_path / "gw0.json").write_text(json.dumps({"tests/a.py::x": {"setup": 1, "call": 2, "teardown": 100}}))
    m = pr_tier.build(tmp_path)
    assert pr_tier.module_seconds(["tests/a.py::x"], m) == {"tests/a.py::": 103}
    assert pr_tier.heavy(m) == []  # what a PR leaves out still goes by the setup and the call


def test_windows_parts_are_split_by_windows_times():
    jobs = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["jobs"]
    win = jobs["test-windows"]
    assert "test-durations-win.json" in win["env"]["ORRUNFX_DURATIONS_MAP"]
    restore = [s for s in win["steps"] if s.get("with", {}).get("path") == "test-durations-win.json"]
    assert restore[0]["with"]["key"] == "${{ needs.where.outputs.windurkey }}"  # every part reads the same map
    saved = [s["with"]["key"] for s in jobs["windows-times"]["steps"] if "cache/save" in s.get("uses", "")]
    plan = next(s for s in jobs["where"]["steps"] if s.get("id") == "windurations")
    assert saved[0].startswith(plan["with"]["restore-keys"])


def test_plugin_shards_run_every_test_exactly_once(tmp_path):
    t = tmp_path / "tests"
    t.mkdir()
    (t / "conftest.py").write_text(
        "def pytest_configure(config):\n"
        "    from orrunfx_tier import TierPlugin\n"
        "    config.pluginmanager.register(TierPlugin(), 'orrunfx-tier')\n")
    for i in range(5):
        (t / f"test_m{i}.py").write_text("def test_one():\n    pass\n\ndef test_two():\n    pass\n")
    ran = 0
    for k in (1, 2, 3):
        env = {**_job_free_env(), "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
               "ORRUNFX_SHARD": f"{k}/3", "ORRUNFX_DURATIONS_MAP": str(tmp_path / "missing.json")}
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                             capture_output=True, text=True, cwd=tmp_path, env=env).stdout
        ran += int(out.split(" passed")[0].split()[-1]) if " passed" in out else 0
    assert ran == 10


def test_a_test_skipped_when_windows_was_timed_counts_as_on_linux():
    win = {"tests": {"tests/a.py::x": {"setup": 0.0, "call": 0.01}, "tests/a.py::y": {"call": 30.0}}}
    linux = {"tests": {"tests/a.py::x": {"setup": 5.0, "call": 70.0}, "tests/a.py::y": {"call": 9.0}, "tests/b.py::z": {"call": 4.0}}}
    got = pr_tier.at_least(win, linux)["tests"]
    assert got["tests/a.py::x"] == {"setup": 5.0, "call": 70.0, "teardown": 0.0}
    assert got["tests/a.py::y"]["call"] == 30.0 and got["tests/b.py::z"]["call"] == 4.0


def test_longest_modules_start_first_and_stay_together():
    ids = ["tests/a.py::x", "tests/b.py::x", "tests/b.py::y", "tests/c.py::x"]
    order = pr_tier.longest_first(ids, {"tests/a.py::": 1.0, "tests/b.py::": 9.0, "tests/c.py::": 60.0})
    assert [ids[i] for i in order] == ["tests/c.py::x", "tests/b.py::x", "tests/b.py::y", "tests/a.py::x"]


def test_plugin_starts_the_longest_module_first(tmp_path):
    t = tmp_path / "tests"
    t.mkdir()
    (t / "conftest.py").write_text(
        "def pytest_configure(config):\n"
        "    from orrunfx_tier import TierPlugin\n"
        "    config.pluginmanager.register(TierPlugin(), 'orrunfx-tier')\n")
    for name in ("a", "b", "c"):
        (t / f"test_{name}.py").write_text("def test_one():\n    pass\n\ndef test_two():\n    pass\n")
    (tmp_path / "map.json").write_text(json.dumps({"version": 1, "tests": {
        "tests/test_a.py::test_one": {"call": 1}, "tests/test_a.py::test_two": {"call": 1},
        "tests/test_b.py::test_one": {"call": 5}, "tests/test_b.py::test_two": {"call": 5},
        "tests/test_c.py::test_one": {"call": 0}, "tests/test_c.py::test_two": {"call": 300}}}))
    env = {**_job_free_env(), "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "tests")]),
           "ORRUNFX_SHARD": "1/1", "ORRUNFX_DURATIONS_MAP": str(tmp_path / "map.json")}
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-p",
                          "no:randomly", "tests"], capture_output=True, text=True, cwd=tmp_path, env=env).stdout
    ran = [ln.split("/")[-1] for ln in out.splitlines() if "::" in ln]
    assert ran == [f"test_{m}.py::test_{k}" for m in ("c", "b", "a") for k in ("one", "two")], out
