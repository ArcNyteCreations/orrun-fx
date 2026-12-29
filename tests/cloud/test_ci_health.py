"""Self-healing CI: rules that keep threads (and Tora) from nursing runs, and the CI doctor's decisions.

See docs/TESTING.md "Self-healing CI" and src/orrunfx/cloud/ci_doctor.py.
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from orrunfx.cloud import ci_doctor as d

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
NOW = dt.datetime(2026, 12, 12, 6, 0, tzinfo=dt.timezone.utc)


def _iso(minutes_ago: float) -> str:
    return (NOW - dt.timedelta(minutes=minutes_ago)).isoformat().replace("+00:00", "Z")


# ------------------------------------------------------------------------------------------- workflow rules
@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_jobs_on_our_own_runners_never_start_in_a_cancelled_run(path):
    """A job on a self-hosted runner (the 4090, the PC, a pod) gated with always() still started after its run was
    cancelled and held Obelisk for 3 hours (2026-12-15). Use !cancelled() there."""
    jobs = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("jobs", {})
    bad = [name for name, job in jobs.items()
           if "self-hosted" in str(job.get("runs-on", "")) and "always()" in str(job.get("if", ""))]
    assert not bad, f"{path.name}: self-hosted jobs gated with always(): {bad}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_job_has_a_timeout(path):
    # GitHub's default is 6 hours: a hung job held the PC's runner for 45+ minutes before anyone noticed
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    missing = [name for name, job in jobs.items() if "timeout-minutes" not in job]
    assert not missing, f"{path.name}: jobs without timeout-minutes: {missing}"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_ci_python_is_pinned_to_versions_with_wheels(path):
    # Python 3.14 on the PC had no wheels for some dependencies (OpenTimelineIO) and source builds broke on
    # Windows' path limit. CI uses 3.12/3.13 only, from setup-python or uv, never the machine's own Python.
    text = path.read_text(encoding="utf-8")
    for v in re.findall(r"python-version:\s*\"?([^\"\n]+)\"?", text) + re.findall(r"--python\s+\"?(\$\{\{[^}]*\}\}|\d[\d.]*)", text):
        assert v.strip() in ("3.12", "3.13") or "matrix.python" in v, f"{path.name}: Python {v}"
    for v in re.findall(r"python:\s*(\[[^\]]*\])", text):
        assert set(yaml.safe_load(v)) <= {"3.12", "3.13"}, f"{path.name}: matrix {v}"


def test_pr_test_jobs_rerun_once_and_time_out_hung_tests():
    jobs = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))["jobs"]
    for name in ("test", "test-windows"):
        assert "--reruns 1" in jobs[name]["env"]["PYTEST_CI"] and "--timeout=" in jobs[name]["env"]["PYTEST_CI"]
        runs = [s["run"] for s in jobs[name]["steps"] if "pytest" in s.get("run", "")]
        assert runs and all("$PYTEST_CI" in r for r in runs), name
        q = jobs[name]["env"]["ORRUNFX_QUARANTINE"]  # skipped on PRs and in the queue only: nightly runs them
        assert "needs.where.outputs.quarantine" in q and "pull_request" in q and "merge_group" in q
        assert "schedule" in jobs[name]["env"]["ORRUNFX_STRICT_TIMING"]  # speed limits fail only nightly
    # the PC's Windows CPU job must not open CUDA contexts beside the GPU runner's job (PR 43's 45-minute hang)
    win = [s for s in jobs["test-windows"]["steps"] if "pytest" in s.get("run", "")]
    assert all("self-hosted" in s["env"]["CUDA_VISIBLE_DEVICES"] for s in win)
    # CUDA hidden but Vulkan not = the NVIDIA driver crashes every process that opens a Vulkan device (issue 665)
    steps = jobs["test-windows"]["steps"]
    hide = [i for i, s in enumerate(steps) if "VK_DRIVER_FILES=" in s.get("run", "") and "VK_ICD_FILENAMES=" in s["run"]]
    assert len(hide) == 1 and "self-hosted" in steps[hide[0]]["if"] and hide[0] < steps.index(win[0])


def test_the_gpu_job_honours_the_quarantine_except_nightly():
    # gpu-tests reruns failed tests and its flaky warnings open `flaky` issues, but it never skipped them, so
    # two hood tests (issues 239, 251) kept main red on the PC for hours
    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-tests.yml").read_text(encoding="utf-8"))
    assert wf["permissions"]["issues"] == "read"
    start, test = wf["jobs"]["start"], wf["jobs"]["test"]
    assert start["outputs"]["quarantine"] == "${{ steps.quarantine.outputs.ids }}"
    lookup = next(s for s in start["steps"] if s.get("id") == "quarantine")["run"]
    assert "labels=flaky" in lookup and "Flaky test: " in lookup
    q = test["env"]["ORRUNFX_QUARANTINE"]
    assert "needs.start.outputs.quarantine" in q and "inputs.nightly" in q
    # every GPU pytest reruns a failure once, except the gpu_repeat gates, whose every run must pass
    assert all("--reruns 1" in s["run"] for s in test["steps"]
               if "pytest -q --gpu -p no:cacheprovider" in s.get("run", "") and "gpu_repeat" not in s["run"])


def test_apt_installs_retry():
    for path in WORKFLOWS:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "apt-get install" in line:
                assert "Acquire::Retries" in line, f"{path.name}: {line.strip()}"


def test_doctor_runs_on_githubs_runners_without_relying_on_cron():
    # GitHub's cron never fired in this repo (0 scheduled runs by December 12, 2026), so the doctor also runs
    # on every merge and is woken by every finished tests run. Still no workflow_run (runner security).
    data = yaml.safe_load((ROOT / ".github/workflows/ci-doctor.yml").read_text(encoding="utf-8"))
    on = data.get("on", data.get(True))
    assert set(on) == {"schedule", "workflow_dispatch", "push"} and on["push"]["branches"] == ["main"]
    assert data["jobs"]["tick"]["runs-on"] == "ubuntu-latest"
    assert data["permissions"]["actions"] == "write"
    assert data["concurrency"]["cancel-in-progress"] is False  # ticks queue, never pile up
    report = next(st for st in data["jobs"]["tick"]["steps"] if st.get("name") == "Daily CI health report")
    assert "if" not in report and "--if-stale 23" in report["run"]  # daily even when cron never fires
    tests = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    wake = tests["jobs"]["doctor"]
    assert wake["if"].startswith("always()") and wake["permissions"] == {"actions": "write"}
    assert set(wake["needs"]) == set(tests["jobs"]) - {"doctor"}
    assert "ci-doctor.yml/dispatches" in wake["steps"][0]["run"]


WALL_CLOCK_ASSERT = re.compile(r"assert\b[^\n]*(time\.time\(\)|perf_counter\(\)|monotonic\(\)|_timed\()")


def test_no_wall_clock_asserts_in_tests():
    # Shared runners slow a job by 2-5x at random: a time limit belongs in check_speed/assert_fast
    # (orrunfx_testing), which fail only on the nightly run. Loops that wait for something with a deadline
    # (`assert time.time() < end, "timed out"`) are hang guards, not speed checks, and are allowed.
    bad = []
    for p in (ROOT / "tests").rglob("*.py"):
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if WALL_CLOCK_ASSERT.search(line) and not re.search(r"<\s*(end|deadline)\b", line):
                bad.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not bad, "\n".join(bad)


def test_check_speed_warns_on_prs_and_fails_when_strict(monkeypatch):
    import orrunfx_testing as t

    monkeypatch.setattr(t, "STRICT_TIMING", False)
    with pytest.warns(UserWarning, match="fails only nightly"):
        t.assert_fast(2.0, 1.0, "x")
    monkeypatch.setattr(t, "STRICT_TIMING", True)
    with pytest.raises(AssertionError, match="took 2.00 s"):
        t.assert_fast(2.0, 1.0, "x")
    t.assert_fast(0.5, 1.0)


@pytest.mark.parametrize("runner, strict", [("github-hosted", False), ("self-hosted", True), (None, True)])
def test_nightly_speed_limits_are_strict_only_off_shared_runners(runner, strict):
    env = {k: v for k, v in os.environ.items() if k not in ("RUNNER_ENVIRONMENT", "ORRUNFX_NIGHTLY")}
    env["ORRUNFX_STRICT_TIMING"] = "1"
    if runner:
        env["RUNNER_ENVIRONMENT"] = runner
    out = subprocess.run([sys.executable, "-c", "import orrunfx_testing as t; print(t.STRICT_TIMING)"],
                         cwd=Path(__file__).parents[1], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == str(strict)


def test_a_test_that_passes_on_its_rerun_is_reported_and_a_quarantined_one_skipped(tmp_path):
    pytest.importorskip("pytest_rerunfailures")
    (tmp_path / "test_x.py").write_text(textwrap.dedent(f"""
        from pathlib import Path
        def test_flaky():
            p = Path({str(tmp_path / 'count')!r})
            n = int(p.read_text()) if p.exists() else 0
            p.write_text(str(n + 1))
            assert n >= 1
        def test_quarantined():
            assert False
    """))
    # The CI job's own tier and shard settings (ORRUNFX_SHARD etc.) must not reach the sub-pytest (#399, as in test_pr_tier).
    job_free = {k: v for k, v in os.environ.items() if not k.startswith("ORRUNFX_") and k != "PYTEST_ADDOPTS"}
    env = {**job_free, "GITHUB_ACTIONS": "true", "PYTHONPATH": os.pathsep.join([str(ROOT / "tests"), str(ROOT / "src")]),
           "ORRUNFX_QUARANTINE": "test_x.py::test_quarantined\n"}
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:randomly", "--reruns", "1",
                          "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(tmp_path)],
                         capture_output=True, text=True, env=env, cwd=tmp_path, timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "::warning title=flaky test::test_x.py::test_flaky" in out.stdout
    assert "1 skipped" in out.stdout


# ------------------------------------------------------------------------------------------- doctor decisions
def _job(conclusion="failure", failed_step=None, **kw):
    steps = [{"name": "Set up job", "conclusion": "success"}]
    if failed_step:
        steps.append({"name": failed_step, "conclusion": "failure"})
    return {"id": kw.pop("id", 1), "name": "ubuntu-latest / Python 3.13", "conclusion": conclusion, "steps": steps, **kw}


@pytest.mark.parametrize("step,log,cause", [
    ("Qt system libraries", "E: Failed to fetch ... 403 Forbidden", "infra"),
    ("Install", "", "infra"),
    ("Run docker/build-push-action@v6", "", "infra"),
    ("Tests, UI tests and phase-1 gate (CPU, in parallel)", "FAILED tests/x.py::t", "tests"),
    ("Tests, UI tests and phase-1 gate (CPU, in parallel)", "##[error]Process completed with exit code 137.", "infra"),
    ("Full test suite, with the tests that need a graphics card", "", "tests"),
    (None, "The runner has received a shutdown signal.", "infra"),
])
def test_failure_cause(step, log, cause):
    assert d.failure_cause(_job(failed_step=step), log) == cause


def test_retry_only_outside_causes_once_on_the_newest_run():
    run = {"name": "tests", "conclusion": "failure", "run_attempt": 1}
    apt = _job(failed_step="Qt system libraries")
    real = _job(id=2, failed_step="Tests, UI tests and phase-1 gate (CPU, in parallel)")
    assert d.should_retry(run, [apt], {}, newer_run_exists=False)
    assert not d.should_retry(run, [apt, real], {}, newer_run_exists=False)  # a real failure: no retry
    assert not d.should_retry({**run, "run_attempt": 2}, [apt], {}, newer_run_exists=False)  # once only
    assert not d.should_retry(run, [apt], {}, newer_run_exists=True)  # a newer commit already runs
    assert not d.should_retry({**run, "name": "sound-reference"}, [apt], {}, newer_run_exists=False)
    assert d.rerun_path({"id": 5, "name": "gpu-tests"}).endswith("/rerun")  # pod label carries the attempt
    assert d.rerun_path({"id": 5, "name": "tests"}).endswith("/rerun-failed-jobs")


def _stress_timeout() -> int:
    text = (Path(__file__).parents[2] / ".github/workflows/ui-stress.yml").read_text(encoding="utf-8")
    return int(re.findall(r"timeout-minutes: (\d+)", text)[0])


def test_overdue_is_relative_to_the_usual_time():
    job = {"status": "in_progress", "started_at": _iso(65)}
    assert d.is_overdue(job, 12.0, NOW)  # usual 12 min -> limit 60 (the floor)
    assert not d.is_overdue(job, 27.0, NOW)  # usual 27 min -> limit 67.5
    assert not d.is_overdue({**job, "status": "queued"}, 1.0, NOW)
    # the merge queue's Linux parts may run 80 minutes (tests.yml), so the doctor leaves them alone until then
    part = {"name": "ubuntu-latest / Python 3.13 part 4", "status": "in_progress"}
    assert not d.is_overdue({**part, "started_at": _iso(79)}, 25.0, NOW) and d.is_overdue({**part, "started_at": _iso(90)}, 25.0, NOW)
    assert d.overdue_limit(None) == d.OVERDUE_DEFAULT
    for usual in (None, 40.0):  # a random session's part ends itself, later than the usual limit
        assert d.overdue_limit(usual, "windows-latest stress 5") > _stress_timeout()
    # PR 225 (December 2026): a healthy 24-minute full run was cancelled next to a usual time of 3.6 min
    assert not d.is_overdue({"status": "in_progress", "started_at": _iso(24)}, 3.6, NOW)


def test_usual_time_ignores_skipped_and_selected_runs():
    history = [("t :: j", 1.0)] * 30 + [("t :: j", m) for m in (25.0, 30.0, 40.0)]
    assert d.usual_minutes(history) == {"t :: j": 40.0}  # p90 of the runs that did real work
    assert d.usual_minutes([("t :: k", 1.0)]) == {}  # only skipped runs: no history (default limit)


def test_flaky_annotations_and_quarantine_issues():
    anns = [{"title": "flaky test", "message": "tests/physics/test_physics_sanity.py::test_x[tiniest box]"},
            {"title": "something else", "message": "tests/a.py::b"}]
    assert d.flaky_ids(anns) == {"tests/physics/test_physics_sanity.py::test_x[tiniest box]"}
    issues = [{"title": "Flaky test: tests/a.py::b", "state": "open"}, {"title": "Other", "state": "open"},
              {"title": "Flaky test: tests/c.py::d", "state": "open", "pull_request": {}}]
    assert d.quarantine_from_issues(issues) == ["tests/a.py::b"]


def test_health_report_counts():
    runs = [
        {"id": 1, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1, "event": "pull_request",
         "created_at": _iso(100), "run_started_at": _iso(100), "updated_at": _iso(80)},
        {"id": 2, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 2, "event": "push",
         "created_at": _iso(120), "run_started_at": _iso(60), "updated_at": _iso(40)},
        {"id": 3, "name": "tests", "status": "completed", "conclusion": "failure", "run_attempt": 1, "event": "pull_request",
         "created_at": _iso(50), "run_started_at": _iso(50), "updated_at": _iso(30)},
        {"id": 4, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1, "event": "push",
         "created_at": _iso(60 * 30), "run_started_at": _iso(60 * 30), "updated_at": _iso(60 * 29)},  # outside window
    ]
    jobs = [
        {"id": 10, "run_id": 1, "name": "j", "conclusion": "success", "created_at": _iso(100), "started_at": _iso(99), "completed_at": _iso(89), "runner_name": "r"},
        {"id": 11, "run_id": 3, "name": "j", "conclusion": "failure", "created_at": _iso(50), "started_at": _iso(45), "completed_at": _iso(35),
         "runner_name": "r", "steps": [{"name": "Tests", "conclusion": "failure"}]},
        {"id": 12, "run_id": 2, "name": "j", "conclusion": "cancelled", "created_at": _iso(120), "started_at": _iso(119), "completed_at": _iso(40), "runner_name": "r"},
    ]
    h = d.health(runs, jobs, 24, NOW)
    assert (h["runs"], h["green_first_try"], h["green_after_retry"], h["failed"]) == (3, 1, 1, 1)
    assert h["failed_jobs_by_cause"] == {"tests": 1} and h["stuck_jobs"] == 1
    assert h["pr_tests_minutes_p50"] == 20.0
    md = d.report_markdown(h, ["tests/a.py::b"], None)
    assert "Green first try: 1" in md and "`tests/a.py::b`" in md and "Main: green" in md


class FakeGitHub:
    """Canned API answers keyed by path prefix; records writes (dry run)."""

    def __init__(self, answers):
        self.answers = answers
        self.writes = []
        self.reads = []

    def __call__(self, method, url, headers, body):
        path = url.split("/repos/o/r/", 1)[1]
        if method == "GET":
            self.reads.append(path)
        if method != "GET":
            self.writes.append((method, path, json.loads(body) if body else None))
            return 201, b"{}"
        for prefix, value in self.answers.items():
            if path.startswith(prefix):
                return 200, value.encode() if isinstance(value, str) else json.dumps(value).encode()
        return 200, b"[]"


def test_tick_cancels_stuck_retries_infra_and_quarantines_flaky():
    runs = [
        {"id": 1, "name": "tests", "status": "in_progress", "conclusion": None, "run_attempt": 1, "head_branch": "a",
         "event": "pull_request", "created_at": _iso(70), "updated_at": _iso(1), "html_url": "u1", "head_sha": "s1"},
        {"id": 2, "name": "tests", "status": "completed", "conclusion": "failure", "run_attempt": 1, "head_branch": "b",
         "event": "pull_request", "created_at": _iso(40), "updated_at": _iso(20), "html_url": "u2", "head_sha": "s2"},
        {"id": 3, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1, "head_branch": "main",
         "event": "push", "created_at": _iso(50), "updated_at": _iso(30), "html_url": "u3", "head_sha": "s3",
         "head_repository": {"full_name": "o/r"}},
    ]
    stuck = {"id": 11, "name": "windows-latest / Python 3.13", "status": "in_progress", "started_at": _iso(65)}
    ok = {"id": 31, "name": "windows-latest / Python 3.13", "conclusion": "success", "started_at": _iso(50), "completed_at": _iso(35)}
    apt = _job(id=21, failed_step="Qt system libraries")
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": runs},
        "actions/runs/1/jobs": {"jobs": [stuck]},
        "actions/runs/2/jobs": {"jobs": [apt]},
        "actions/runs/3/jobs": {"jobs": [ok]},
        "actions/runs/1": {"status": "completed"},
        "actions/jobs/": "E: 403 Forbidden",
        "commits/s2/check-runs": {"check_runs": []},
        "commits/s3/check-runs": {"check_runs": [{"id": 77, "name": "ubuntu-latest / Python 3.13", "output": {"annotations_count": 1}}]},
        "check-runs/77/annotations": [{"title": "flaky test", "message": "tests/x.py::test_y"}],
        "issues?": [],
    })
    gh = d.GitHub("o/r", token="t", transport=fake)
    notes = d.tick(gh, now=NOW, wait_cancel_s=0)
    writes = [(m, p) for m, p, _ in fake.writes]
    assert ("POST", "actions/runs/1/cancel") in writes and ("POST", "actions/runs/1/rerun-failed-jobs") in writes
    assert ("POST", "actions/runs/2/rerun-failed-jobs") in writes
    issue = next(b for m, p, b in fake.writes if p == "issues")
    assert issue["title"] == "Flaky test: tests/x.py::test_y" and issue["labels"] == ["flaky"]
    assert any(n.startswith("watchdog") for n in notes) and any(n.startswith("retry") for n in notes)


def test_a_test_that_drops_two_prs_from_the_merge_queue_is_quarantined():
    """2026-12-16: one Windows fuzz timeout knocked five PRs out of the queue in three hours. The second PR it
    drops quarantines it; a test that failed for one PR only is that PR's own bug and stays."""
    def qrun(id, pr, minutes_ago, event="merge_group"):
        return {"id": id, "name": "tests", "status": "completed", "conclusion": "failure", "run_attempt": 1,
                "head_branch": f"gh-readonly-queue/main/pr-{pr}-abc123", "event": event, "head_sha": f"q{id}",
                "created_at": _iso(minutes_ago + 20), "updated_at": _iso(minutes_ago), "html_url": f"u{id}",
                "head_repository": {"full_name": "o/r"}}
    def part(id, name="windows-latest / Python 3.13 part 2"):
        return _job(id=id, name=name, failed_step="Tests")
    fuzz = "tests/fuzz/test_fuzz_commands.py::test_any_command_sequence"
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": [qrun(1, 501, 30), qrun(2, 502, 90), qrun(3, 503, 100),
                                            qrun(4, 504, 60, event="pull_request"), qrun(5, 505, 60 * 8)]},
        "actions/runs/1/jobs": {"jobs": [part(11), _job(id=12, name="windows-latest / Python 3.13", failed_step="All parts")]},
        "actions/runs/2/jobs": {"jobs": [part(21)]},
        "actions/runs/3/jobs": {"jobs": [part(31, "ubuntu-latest / Python 3.13 part 1")]},
        "actions/runs/4/jobs": {"jobs": []},
        "commits/": {"check_runs": []},
        "actions/runs/5/jobs": {"jobs": [part(51)]},
        "actions/jobs/11/": f"[gw1] node down: Not properly terminated\nworker 'gw1' crashed while running '{fuzz}'\n"
                            "FAILED tests/cloud/test_runner_security.py::test_x - boom\n",
        "actions/jobs/21/": f"FAILED {fuzz} - Failed: Timeout >600.0s\n"
                            "FAILED tests/cloud/test_runner_security.py::test_x - boom\n",
        "actions/jobs/31/": "FAILED tests/core/test_own_bug.py::test_it - assert 1 == 2\n",
        "actions/jobs/51/": "FAILED tests/core/test_own_bug.py::test_it - assert 1 == 2\n",
        "issues?": [],
    })
    notes = d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    filed = [b for m, p, b in fake.writes if p == "issues"]
    assert [b["title"] for b in filed] == ["Flaky test: " + fuzz]  # not the guard test, not the one-PR failure
    assert filed[0]["labels"] == ["flaky"] and "#501" in filed[0]["body"] and "#502" in filed[0]["body"]
    assert any(n.startswith("queue:") for n in notes)

    fake.answers["issues?"] = [{"title": "Flaky test: " + fuzz}]  # already quarantined: no second issue
    fake.writes.clear()
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    assert not [b for m, p, b in fake.writes if p == "issues"]

    # fixed and closed after those drops: the old failures don't quarantine it again
    fake.answers["issues?"] = [{"title": "Flaky test: " + fuzz, "closed_at": _iso(10)}]
    fake.answers = {"issues?state=closed": fake.answers["issues?"], **fake.answers, "issues?": []}
    fake.writes.clear()
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    assert not [b for m, p, b in fake.writes if p == "issues"]


def test_jobs_waiting_for_an_obelisk_that_runs_nothing_move_to_a_pod():
    """2026-12-15: a power cut left GPU jobs queued for Obelisk for 7.5 h. After 25 min with nothing running there
    the doctor re-runs them (their pick then starts a pod); Windows-only jobs keep waiting."""
    def run(id, name, attempt=1):
        return {"id": id, "name": name, "status": "queued", "conclusion": None, "run_attempt": attempt,
                "head_branch": "main", "event": "push", "head_sha": f"s{id}", "created_at": _iso(60),
                "updated_at": _iso(1), "html_url": f"u{id}", "head_repository": {"full_name": "o/r"}}
    def job(id, name, minutes_ago, labels=("self-hosted", "local-gpu"), status="queued"):
        return {"id": id, "name": name, "status": status, "labels": list(labels), "created_at": _iso(minutes_ago)}
    runs = [run(1, "gpu-tests"), run(2, "slang-render"), run(3, "slang-render"), run(4, "vk-viewport"),
            run(5, "gpu-tests"), run(6, "gpu-tests", attempt=2)]
    answers = {
        "actions/runs?": {"workflow_runs": runs},
        "actions/runs/1/jobs": {"jobs": [job(11, "start", 40, labels=("ubuntu-latest",), status="completed"),
                                         job(12, "test", 30)]},
        "actions/runs/2/jobs": {"jobs": [job(21, "measure", 30)]},
        "actions/runs/3/jobs": {"jobs": [job(31, "measure (obelisk only)", 30)]},
        "actions/runs/4/jobs": {"jobs": [job(41, "gate", 30)]},
        "actions/runs/5/jobs": {"jobs": [job(51, "test", 10)]},  # not waited long enough yet
        "actions/runs/6/jobs": {"jobs": [job(61, "test", 30)]},  # already re-run once
        "actions/runs/": {"status": "completed"},
        "commits/": {"check_runs": []},
        "issues?": [],
    }
    fake = FakeGitHub(answers)
    notes = d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    writes = [(m, p) for m, p, _ in fake.writes if p.startswith("actions/runs/")]
    assert writes == [("POST", "actions/runs/1/cancel"), ("POST", "actions/runs/1/rerun"),
                      ("POST", "actions/runs/2/cancel"), ("POST", "actions/runs/2/rerun")]
    assert sum(n.startswith("reroute:") for n in notes) == 2

    # the runners API says Obelisk is busy (a long nightly the job list doesn't show): nothing moves
    fake = FakeGitHub(answers)
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0, runner_state=lambda: "busy")
    assert not [p for m, p, _ in fake.writes if p.startswith("actions/runs/")]
    # online but taking no jobs (wedged): moves, like offline
    fake = FakeGitHub(answers)
    notes = d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0, runner_state=lambda: "idle")
    assert any("online but takes no jobs" in n for n in notes)

    # something is running on Obelisk: it is busy, not off, so nothing moves
    answers["actions/runs/4/jobs"] = {"jobs": [job(41, "gate", 30, status="in_progress")]}
    fake = FakeGitHub(answers)
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    assert not [p for m, p, _ in fake.writes if p.startswith("actions/runs/")]


def test_shared_queue_failures():
    Q = d.QueueFailure
    def f(pr, start, end, *tests):
        return Q(pr, f"u{pr}", f"2026-12-16T0{start}:00:00Z", f"2026-12-16T0{end}:00:00Z", frozenset(tests))
    got = d.shared_queue_failures([f("1", 1, 2, "tests/a.py::t", "tests/b.py::t"), f("1", 3, 4, "tests/b.py::t"),
                                   f("2", 3, 4, "tests/a.py::t"), f("3", 1, 2, "tests/components/x.py::t"),
                                   f("4", 3, 4, "tests/components/x.py::t")])
    assert got == {"tests/a.py::t": [("1", "u1"), ("2", "u2")]}  # b failed twice for the SAME PR only
    # PR 6 was queued behind PR 5 (candidates side by side, 6's contains 5): 5's own bug, not shared
    assert d.shared_queue_failures([f("5", 1, 3, "tests/c.py::t"), f("6", 2, 4, "tests/c.py::t")]) == {}
    assert d.queue_pr({"head_branch": "gh-readonly-queue/main/pr-464-5371eeb"}) == "464"
    assert d.queue_pr({"head_branch": "claude/x"}) is None
    assert d.failed_or_crashed_tests("worker 'gw3' crashed while running 'tests/x.py::t[a b]'\nFAILED tests/y.py::u - e") \
        == ["tests/x.py::t[a b]", "tests/y.py::u"]
    assert d.obelisk_state([{"status": "online", "busy": True, "labels": [{"name": "local-gpu"}]}]) == "busy"
    assert d.obelisk_state([{"status": "online", "busy": False, "labels": [{"name": "local-gpu"}]},
                            {"status": "online", "busy": True, "labels": [{"name": "pc-ci"}]}]) == "idle"
    assert d.obelisk_state([{"status": "offline", "labels": [{"name": "local-gpu"}]}]) == "offline"
    # render jobs for any PC GPU (Obelisk's 4090 or MoonHome's 4080) count as waiting for the PCs too
    assert d.on_local_gpu({"labels": ["self-hosted", "gpu-render"]})
    assert not d.on_local_gpu({"labels": ["self-hosted", "pc-ci"]})


def test_fork_runs_and_guard_tests_never_quarantine_anything():
    """SEC-1 (review 2026-12-13): a fork PR prints its own `::warning title=flaky test::` lines; a test that guards
    CI itself must never be skipped, whoever files the issue."""
    def run(id, sha, repo, branch="x"):
        return {"id": id, "name": "tests", "status": "completed", "conclusion": "success", "run_attempt": 1,
                "head_branch": branch, "event": "pull_request", "created_at": _iso(30), "updated_at": _iso(10),
                "html_url": f"u{id}", "head_sha": sha, "head_repository": {"full_name": repo}}
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": [run(1, "f1", "evil/r"), run(2, "s2", "o/r")]},
        "commits/f1/check-runs": {"check_runs": [{"id": 71, "name": "linux", "output": {"annotations_count": 1}}]},
        "commits/s2/check-runs": {"check_runs": [{"id": 72, "name": "linux", "output": {"annotations_count": 2}}]},
        "check-runs/71/annotations": [{"title": "flaky test", "message": "tests/physics/test_a.py::test_b"}],
        "check-runs/72/annotations": [{"title": "flaky test", "message": "tests/cloud/test_runner_security.py::test_x"},
                                      {"title": "flaky test", "message": "tests/core/test_c.py::test_d"}],
        "issues?": [],
    })
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    filed = [b["title"] for m, p, b in fake.writes if p == "issues"]
    assert filed == ["Flaky test: tests/core/test_c.py::test_d"]
    issues = [{"title": "Flaky test: tests/components/test_drift.py::test_x"}, {"title": "Flaky test: tests/y.py::t"}]
    assert d.quarantine_from_issues(issues) == ["tests/y.py::t"]


def test_usual_time_comes_from_main_only():
    """SEC-25: a pull request decides how fast its own run is; it must not lower the limit for everyone."""
    runs = [_run(1, "tests", "success", 30, event="pull_request", branch="fast"),
            _run(2, "tests", "success", 40, head_repository={"full_name": "o/r"}),
            _run(4, "tests", "success", 35, event="pull_request", head_repository={"full_name": "evil/r"}),
            {**_run(9, "tests", None, 5), "status": "in_progress"}]  # a run going now: the limit is needed
    fast = {"id": 11, "name": "j", "conclusion": "success", "started_at": _iso(31), "completed_at": _iso(30)}
    fake = FakeGitHub({"actions/runs?": {"workflow_runs": runs}, "actions/runs/1/jobs": {"jobs": [fast]},
                       "actions/runs/9/jobs": {"jobs": []},
                       "actions/runs/2/jobs": {"jobs": []}, "actions/runs/4/jobs": {"jobs": [fast]}, "issues?": [],
                       "commits/": {"check_runs": []}})
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    read = [p.split("?")[0] for p in fake.reads]
    assert "actions/runs/2/jobs" in read  # main's own run counts
    assert "actions/runs/1/jobs" not in read and "actions/runs/4/jobs" not in read  # a fork's "main" PR does not


def test_tick_saves_the_hourly_api_budget():
    """2026-12-15: ticks on every merge used up the token's 1000 calls an hour and the required checks' plan
    job failed. Low budget: skip the tick. Main's history is read only for workflows with a run going, a few each."""
    class Budget(FakeGitHub):
        def __init__(self, answers, left):
            super().__init__(answers)
            self.left = left

        def __call__(self, method, url, headers, body):
            if url.endswith("/rate_limit"):
                return 200, json.dumps({"resources": {"core": {"remaining": self.left}}}).encode()
            return super().__call__(method, url, headers, body)

    mine = {"head_repository": {"full_name": "o/r"}}
    runs = [_run(i, "tests", "success", 100 - i, **mine) for i in range(1, 12)] + [_run(50, "ui-stress", "success", 50, **mine)]
    runs.append({**_run(99, "tests", None, 3), "status": "in_progress"})
    answers = {"actions/runs?": {"workflow_runs": runs}, "actions/runs/": {"jobs": []}, "issues?": [],
               "commits/": {"check_runs": []}}
    low = Budget(answers, 120)
    assert "skipped" in d.tick(d.GitHub("o/r", token="t", transport=low), now=NOW, wait_cancel_s=0)[0]
    assert low.reads == [] and low.writes == []
    ok = Budget(answers, 900)
    d.tick(d.GitHub("o/r", token="t", transport=ok), now=NOW, wait_cancel_s=0)
    hist = [p for p in ok.reads if p.startswith("actions/runs/") and "/jobs" in p and not p.startswith("actions/runs/99/")]
    assert len(hist) == d.HISTORY_RUNS  # the newest few tests runs; ui-stress has nothing going, so none
    assert not any(p.startswith("actions/runs/50/") for p in ok.reads)


# ------------------------------------------------------------------------------------- red main, any workflow
def _run(id, name, conclusion, minutes_ago, event="push", branch="main", **kw):
    return {"id": id, "name": name, "workflow_id": kw.pop("workflow_id", hash(name) % 10000), "status": "completed",
            "conclusion": conclusion, "event": event, "head_branch": branch, "created_at": _iso(minutes_ago),
            "updated_at": _iso(minutes_ago - 1), "html_url": f"u{id}", "head_sha": f"sha{id}", "run_attempt": 1, **kw}


def test_red_on_main_sees_every_workflow_including_files_that_never_start():
    bad_file = ".github/workflows/components-clean-install.yml"  # an invalid file is listed under its path
    runs = [
        _run(1, bad_file, "failure", 5),
        _run(2, "tests", "cancelled", 6),  # superseded: says nothing
        _run(3, "tests", "success", 30),
        _run(4, "tests", "failure", 60),  # older than the green one
        _run(5, "gpu-tests", "failure", 10, event="pull_request", branch="x"),  # a PR: not main
        _run(6, "vk-viewport", "failure", 10, event="workflow_dispatch"),  # hand-run experiment
        _run(7, "ui-stress", "failure", 12),
        _run(8, "mutation", "failure", 13, event="workflow_dispatch", actor={"login": "github-actions[bot]"}),  # nightly.yml
        _run(14, "slang-render", "failure", 13, event="workflow_dispatch", actor={"login": "someone"}),  # a thread's check
        _run(9, "gpu-image", "failure", 14),  # just re-run by the doctor
        _run(10, "windows-app", "startup_failure", 15),
        _run(11, "components-clean-install", "success", 20, event="workflow_dispatch", workflow_id=55),  # fixed, run by hand
        _run(12, ".github/workflows/components-clean-install.yml", "failure", 40, workflow_id=55),
        _run(13, "sound-reference", "failure", 20, event="workflow_dispatch"),  # a red hand run: an experiment
    ]
    red = d.red_on_main(runs, skip_ids=[9])
    assert [r["id"] for r in red] == [1, 7, 8, 10]


def test_red_summary_says_why():
    never = d.red_summary(_run(1, ".github/workflows/x.yml", "failure", 5), [], {})
    assert "never started" in never and "x.yml" in never
    job = _job(id=5, failed_step="Stress")
    job["name"] = "ubuntu-latest stress"
    s = d.red_summary(_run(2, "ui-stress", "failure", 5), [job], {5: "FAILED tests/stress/test_ui_monkey.py::test_monkey[5105] - x"})
    assert "`ubuntu-latest stress` failed in step `Stress` (tests)" in s and "test_monkey[5105]" in s


def _wf_runs(created):
    return {"workflow_runs": [{"created_at": created}]}


def test_tick_opens_one_issue_for_any_red_workflow_and_starts_a_missed_nightly():
    runs = [_run(1, ".github/workflows/components-clean-install.yml", "failure", 5),
            _run(2, "tests", "success", 10)]
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": runs},
        "actions/runs/1/jobs": {"jobs": []},
        "actions/runs/2/jobs": {"jobs": []},
        "actions/workflows/nightly.yml/runs": {"workflow_runs": []},  # no cron line arrived: start it
        "commits/": {"check_runs": []},
        "issues?": [],
    })
    notes = d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW + dt.timedelta(hours=6), wait_cancel_s=0)
    issue = next(b for m, p, b in fake.writes if p == "issues")
    assert issue["title"] == d.BROKEN_ISSUE and issue["labels"] == ["ci-broken"]
    assert "components-clean-install.yml" in issue["body"] and "never started" in issue["body"]
    dispatches = [(p, b) for m, p, b in fake.writes if p.endswith("/dispatches")]
    assert dispatches == [("actions/workflows/nightly.yml/dispatches", {"ref": "main"})]
    assert any(n.startswith("broken:") for n in notes) and any(n.startswith("nightly:") for n in notes)


def test_a_nightly_is_not_retried_outside_its_hours():
    bot = {"actor": {"login": "github-actions[bot]"}, "head_repository": {"full_name": "o/r"}}
    fake = FakeGitHub({"actions/runs?": {"workflow_runs": [_run(1, "gpu-tests", "failure", 10, event="workflow_dispatch", **bot)]},
                       "actions/runs/1/jobs": {"jobs": [_job(id=21, failed_step="Install")]},
                       "issues?": [], "commits/": {"check_runs": []},
                       "actions/workflows/nightly.yml/runs": {"workflow_runs": []}})
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)  # 22:00 Pacific
    assert not any("rerun" in p for m, p, b in fake.writes)


def test_tick_closes_the_issue_when_every_workflow_is_green():
    runs = [_run(1, "components-clean-install", "success", 5), _run(2, ".github/workflows/components-clean-install.yml",
            "failure", 50, workflow_id=hash("components-clean-install") % 10000), _run(3, "tests", "success", 10)]
    fresh = _wf_runs(_iso(60))
    fake = FakeGitHub({
        "actions/runs?": {"workflow_runs": runs},
        "actions/workflows/": fresh,
        "actions/runs/": {"jobs": []},
        "commits/": {"check_runs": []},
        "issues?state=open&labels=ci-broken": [{"number": 74, "title": d.BROKEN_ISSUE, "body": "old"}],
        "issues?": [],
    })
    d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
    assert ("PATCH", "issues/74", {"state": "closed"}) in fake.writes
    assert not any(p.endswith("/dispatches") for m, p, b in fake.writes)


def test_health_report_runs_once_a_day_without_cron():
    fake = FakeGitHub({"issues?": [{"number": 1, "updated_at": _iso(60 * 5)}]})
    gh = d.GitHub("o/r", token="t", transport=fake)
    assert not d.health_report_due(gh, 23, now=NOW) and d.health_report_due(gh, 4, now=NOW)
    assert d.health_report_due(d.GitHub("o/r", token="t", transport=FakeGitHub({"issues?": []})), 23, now=NOW)


def test_log_redirects_to_another_host_drop_the_token():
    import urllib.request
    h = d._NoAuthOffHost()
    req = urllib.request.Request("https://api.github.com/repos/o/r/actions/jobs/1/logs",
                                 headers={"Authorization": "Bearer secret", "Accept": "x"})
    off = h.redirect_request(req, None, 302, "Found", {}, "https://blob.example.net/log?sig=1")
    assert "Authorization" not in off.headers and off.headers.get("Accept") == "x"
    same = h.redirect_request(req, None, 302, "Found", {}, "https://api.github.com/other")
    assert same.headers.get("Authorization") == "Bearer secret"


def test_a_pod_with_a_broken_gpu_is_an_outside_cause():
    job = _job(id=3, failed_step="Full test suite, with the tests that need a graphics card")
    for log in ("Warp CUDA error 999: unknown error (in function init_cuda_driver)",
                "RuntimeError: Invalid device identifier: cuda:0"):
        assert d.failure_cause(job, log) == "infra"


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_retried_pod_workflows_rerun_whole(path):
    # A runner label with run_attempt means a fresh pod per attempt: re-running only the failed job would
    # wait for a pod the skipped start job never made.
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data.get("name") in d.RETRYABLE and "run_attempt" in path.read_text(encoding="utf-8"):
        assert data["name"] in d.RERUN_WHOLE, path.name


def test_pr_only_runs_audio_and_blender_when_their_code_changes():
    data = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    jobs = data["jobs"]
    for job, key in (("audio", "audio"), ("blender", "blender")):
        assert f"needs.where.outputs.{key} == 'true'" in jobs[job]["if"]
        assert key in jobs["where"]["outputs"]
    files = next(s for s in jobs["where"]["steps"] if s.get("id") == "files")["run"]
    assert "audio=true\\nblender=true" in files  # pushes and the nightly run everything


def test_the_watchdog_leaves_nightly_runs_alone():
    """2026-12-24: it cancelled the 4090 suite and the UI stress run after 95 to 105 minutes, though both are
    planned to take longer. One started by hand on main (a release's full run) gets the suite's planned time, and is
    still stopped when it takes far longer than that."""
    run = {"id": 1, "name": "gpu-tests", "status": "in_progress", "conclusion": None, "run_attempt": 1,
           "head_branch": "main", "event": "workflow_dispatch", "created_at": _iso(130), "updated_at": _iso(1),
           "html_url": "u1", "head_sha": "s1"}
    for actor, ran, cancelled in ((d.nightly.BOT, 125, False), ("someone", 125, False), ("someone", 400, True)):
        job = {"id": 11, "name": "test", "status": "in_progress", "started_at": _iso(ran)}
        fake = FakeGitHub({"actions/runs?": {"workflow_runs": [{**run, "actor": {"login": actor}}]},
                           "actions/runs/1/jobs": {"jobs": [job]}, "actions/runs/1": {"status": "completed"}, "issues?": []})
        d.tick(d.GitHub("o/r", token="t", transport=fake), now=NOW, wait_cancel_s=0)
        assert (("POST", "actions/runs/1/cancel") in [(m, p) for m, p, _ in fake.writes]) is cancelled
