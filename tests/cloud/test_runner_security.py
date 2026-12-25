"""orrun-fx is public and Tora's PC runs self-hosted runners: a stranger's pull request must never run there.

Two layers: the PC's own job guard (packaging/runners/job-guard.ps1, outside any pull request's reach), and
workflows that only route same-repo work to the PC.
"""
import json
import time
import sys
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
GUARD = ROOT / "packaging" / "runners" / "job-guard.ps1"
SETUP = ROOT / "packaging" / "runners" / "setup-runner-services.ps1"
SAME_REPO = "github.event.pull_request.head.repo.full_name == github.repository"
PC_MARKERS = ("self-hosted", "pc-ci", "local-gpu", "gpu-render", "pick-ci", "runpod pick ")


def _on(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data.get("on", data.get(True)) or {}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_pull_request_target(path):
    # pull_request_target runs with secrets on a fork's PR; together with a checkout of its code it is the
    # classic way in. Nothing here needs it.
    assert "pull_request_target" not in _on(path), path.name
    assert "workflow_run" not in _on(path), path.name


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_pc_routing_only_for_same_repo_pull_requests(path):
    text = path.read_text(encoding="utf-8")
    if "pull_request" not in _on(path) or not any(m in text for m in PC_MARKERS):
        return
    assert SAME_REPO in text, f"{path.name} can send pull-request jobs to the PC without a fork check"


def test_tests_workflow_keeps_forks_on_github_runners():
    data = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    where = data["jobs"]["where"]
    pick = next(st for st in where["steps"] if st.get("id") == "pick")
    assert SAME_REPO in pick["if"]
    # The PC's guard refuses merge_group, so queue runs never pick the PC (else the queue never lands a PR).
    assert "github.event_name != 'merge_group' &&" in pick["if"]
    # a skipped pick (fork PR) falls back to GitHub's Windows runner
    assert where["outputs"]["windows"] == "${{ steps.pick.outputs.windows || '\"windows-latest\"' }}"


def test_setup_installs_the_job_guard_where_jobs_cannot_edit_it():
    s = SETUP.read_text(encoding="utf-8")
    assert '$guard = Join-Path $wdDir "job-guard.ps1"' in s  # $wdDir: admin-only Program Files folder
    assert "ACTIONS_RUNNER_HOOK_JOB_STARTED=$guard" in s
    assert "Restart-Service (ServiceName $r)" in s
    assert s.index("icacls $wdDir") < s.index("Copy-Item -Force")


def test_a_refused_job_ends_whole():
    # exit 1 from the hook only skips normal steps; always() steps (a fork can add them) still ran on MoonHome
    # (2026-12-17). Refuse stops the job's Runner.Worker so nothing of the job runs.
    g = GUARD.read_text(encoding="utf-8")
    refuse = g[g.index("function Refuse"):]
    assert "Find-Worker" in refuse and "Stop-Process -Id $worker" in refuse
    assert refuse.index("Stop-Process -Id $worker") < refuse.index("exit 1")
    # only as the hook itself (no arguments): the guard tests below call it with arguments under their own CI
    # job's Runner.Worker, and stopping that ended the Windows test job (PR 518's first runs)
    assert "$AsHook = $PSBoundParameters.Count -eq 0" in g and "if ($script:AsHook) { Find-Worker }" in refuse


def test_guard_allows_only_orrun_fx_and_known_events():
    g = GUARD.read_text(encoding="utf-8")
    assert '$AllowedRepository = "ArcNyteCreations/orrun-fx"' in g
    assert re.search(r'@\("push", "schedule", "workflow_dispatch"\)', g)
    assert "pull_request.head.repo.full_name" in g


PWSH = shutil.which("pwsh") or shutil.which("powershell")


@pytest.fixture(scope="module")
def warm_pwsh(tmp_path_factory):
    """PowerShell's first start on a fresh runner builds its module cache, which can take most of a minute when
    every xdist worker starts it at once (issues 166/167: two guard cases failed together, then passed on the
    rerun). Start it once here, with room, so each guard case below only times the guard itself.
    Each worker has a cache folder of its own (Linux): PowerShell writes a start-up profile there at exit, and with
    several at once every later start crashed on a damaged one ("The given assembly name was invalid", 2026-12-25)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("pwsh-cache")))
        subprocess.run([PWSH, "-NoProfile", "-Command", "exit 0"], capture_output=True, timeout=300)
        yield


def _guard_env(**extra) -> dict:
    """The guard's environment for a test: never the live job's runner folders. With the real RUNNER_WORKSPACE
    (this suite runs on the PC's runner too) an allowed event stopped every python.exe in _work, the test run's
    own workers and controller (2026-12-19)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RUNNER_", "GITHUB_"))}
    env.update(extra)
    return env


@pytest.mark.skipif(PWSH is None, reason="PowerShell runs this on GitHub's Windows and Linux runners")
@pytest.mark.parametrize("event, repo, head, allowed", [
    ("push", "ArcNyteCreations/orrun-fx", None, True),
    ("schedule", "ArcNyteCreations/orrun-fx", None, True),
    ("workflow_dispatch", "ArcNyteCreations/orrun-fx", None, True),
    ("pull_request", "ArcNyteCreations/orrun-fx", "ArcNyteCreations/orrun-fx", True),
    ("pull_request", "ArcNyteCreations/orrun-fx", "stranger/orrun-fx", False),
    ("pull_request", "ArcNyteCreations/orrun-fx", None, False),  # fork deleted
    ("pull_request_target", "ArcNyteCreations/orrun-fx", "ArcNyteCreations/orrun-fx", False),
    ("issue_comment", "ArcNyteCreations/orrun-fx", None, False),
    ("push", "stranger/orrun-fx", None, False),
])
def test_guard_decisions(warm_pwsh, tmp_path, event, repo, head, allowed):
    payload = {"pull_request": {"head": {"repo": {"full_name": head} if head else None}}}
    ev = tmp_path / "event.json"
    ev.write_text(json.dumps(payload), encoding="utf-8")
    r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GUARD),
                        "-EventName", event, "-EventPath", str(ev), "-Repository", repo],
                       env=_guard_env(), capture_output=True, text=True, timeout=60)
    assert (r.returncode == 0) == allowed, r.stdout + r.stderr
    if not allowed:
        assert "Refused" in r.stdout


@pytest.mark.skipif(PWSH is None, reason="PowerShell runs this on GitHub's Windows and Linux runners")
def test_guard_refuses_a_missing_event_file(warm_pwsh, tmp_path):
    r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GUARD),
                        "-EventName", "pull_request", "-EventPath", str(tmp_path / "none.json"),
                        "-Repository", "ArcNyteCreations/orrun-fx"], env=_guard_env(), capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 1


@pytest.mark.skipif(PWSH is None, reason="PowerShell runs this on GitHub's Windows and Linux runners")
def test_guard_stops_leftovers_in_the_runners_work_folder_only(warm_pwsh, tmp_path):
    # a job cancelled while its test hung left python.exe running in _work; the next job failed at checkout
    exe = Path(sys.executable).resolve()
    work = tmp_path / "_work"
    (work / "orrun-fx").mkdir(parents=True)
    inside = work / "orrun-fx" / exe.name
    outside = tmp_path / "elsewhere" / exe.name
    outside.parent.mkdir()
    for p in (inside, outside):
        shutil.copy2(exe, p)
    nap = ["-c", "import time; time.sleep(120)"]
    left = subprocess.Popen([str(inside), *nap])
    mine = subprocess.Popen([str(outside), *nap])
    try:
        time.sleep(0.5)
        env = _guard_env(RUNNER_WORKSPACE=str(work / "orrun-fx"))
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GUARD),
                            "-EventName", "push", "-EventPath", str(tmp_path / "none.json"),
                            "-Repository", "ArcNyteCreations/orrun-fx", "-ClearLeftovers"], env=env, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        assert left.wait(timeout=10) is not None
        assert mine.poll() is None  # outside the work folder: untouched
        # without -ClearLeftovers (any call but the real hook's) nothing is stopped
        again = subprocess.Popen([str(inside), *nap])
        time.sleep(0.5)
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(GUARD),
                            "-EventName", "push", "-EventPath", str(tmp_path / "none.json"),
                            "-Repository", "ArcNyteCreations/orrun-fx"], env=env, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 0 and again.poll() is None, r.stdout + r.stderr
        again.kill()
    finally:
        for p in (left, mine):
            p.kill()


def test_windows_tests_cannot_hold_the_pc_runner_for_hours():
    data = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8"))
    assert data["jobs"]["test-windows"]["timeout-minutes"] <= 60


# Values someone can type: dispatch inputs, branch and tag names, and the text of PRs, issues, comments, reviews,
# commits and other runs. Numbers and hashes GitHub writes itself (`github.event.pull_request.number`) are fine.
UNTRUSTED_IN_SCRIPT = re.compile(
    r"\$\{\{[^}]*\b(inputs\.|github\.event\.inputs|github\.head_ref|github\.ref_name|github\.event\."
    r"(pull_request|issue|comment|head_commit|commits|review|review_comment|discussion|workflow_run|pages|release))[^}]*\}\}")
SAFE_EVENT_VALUE = re.compile(r"^\$\{\{\s*github\.event\.[\w.]+\.(number|sha|id)\s*\}\}$")
# Inputs used only as switches that pick between fixed flags (ci-doctor.yml).
SWITCHES = {"${{ (github.event.schedule == '7 6 * * *' || inputs.report) && ' ' || '--if-stale 23' }}"}
FIXED_FLAG = re.compile(r"^\$\{\{\s*inputs\.\w+\s*&&\s*'--[\w-]+'\s*\|\|\s*''\s*\}\}$")


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_typed_values_reach_scripts_as_env_not_pasted_in(path):
    """SEC-19 (review 2026-12-13): `${{ inputs.x }}` inside `run:` is pasted into the script before the shell
    reads it, so a quote in a dispatch input (or a branch name, PR title, commit message) becomes code; on the
    PC runner that runs as Tora's own account. Pass them through `env:` and quote "$VAR" instead."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    bad = []
    for name, job in (data.get("jobs") or {}).items():
        for step in job.get("steps") or []:
            for m in UNTRUSTED_IN_SCRIPT.finditer(step.get("run") or ""):
                if FIXED_FLAG.match(m.group(0)) or SAFE_EVENT_VALUE.match(m.group(0)) or m.group(0) in SWITCHES:
                    continue  # a boolean picking a fixed flag, or a number/hash GitHub writes
                bad.append(f"{name} / {step.get('name', '?')}: {m.group(0)}")
    assert not bad, bad


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_workflow_says_what_its_token_may_do(path):
    """SEC-16: with no `permissions:` the job token gets the repository's default, which may be write-all."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    jobs = (data.get("jobs") or {}).values()
    assert "permissions" in data or all("permissions" in j for j in jobs), path.name
