"""The PC's two runners share one RTX 4090: GPU jobs take packaging/runners/gpu-lock.ps1 so a timing gate on one
runner never measures beside a render on the other (viewport glass 1.2 ms vs its 0.6 ms budget, 2026-12-17)."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "packaging" / "runners" / "gpu-lock.ps1"
PWSH = shutil.which("pwsh") or shutil.which("powershell") or ""
GPU_JOBS = {
    "vk-viewport.yml": "gate",
    "slang-render.yml": "measure",
    "gpu-tests.yml": "test",
    "renderer-bench.yml": "bench",
}


def _job(wf: str, job: str) -> dict:
    data = yaml.safe_load((ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8"))
    jobs = data["jobs"]
    return jobs[job] if job in jobs else next(j for j in jobs.values() if "self-hosted" in str(j.get("runs-on")))


def _run(args: list[str], env: dict, log: Path) -> subprocess.Popen:
    """The lock script with its output in a file: the holder it starts may keep a pipe open (Linux) long after."""
    with log.open("w") as f:
        return subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT)


@pytest.mark.parametrize("wf", sorted(GPU_JOBS))
def test_pc_gpu_jobs_take_the_lock_before_their_gpu_steps(wf):
    job = _job(wf, GPU_JOBS[wf])
    steps = job["steps"]
    i = next(k for k, s in enumerate(steps) if "gpu-lock.ps1" in str(s.get("run", "")) and "-Acquire" in str(s.get("run", "")))
    lock = steps[i]
    assert lock["if"] == "runner.os == 'Windows'"  # pods are their own machines
    wait = int(lock["run"].split("-TimeoutMin")[1].split()[0])
    assert wait < lock["timeout-minutes"]  # the script goes ahead at its own limit; the step never times out
    # installs may run before the lock; nothing after it may come first that renders (the lock is after nvidia-smi
    # and the installs only)
    before = " ".join(str(s.get("name", s.get("run", s.get("uses", "")))) for s in steps[:i]).lower()
    assert not any(w in before for w in ("gate", "bench", "render", "test suite", "measure"))


@pytest.mark.parametrize("wf", ["slang-render.yml", "vk-viewport.yml"])
def test_checkout_ref_runs_take_the_lock_from_the_workflows_commit(wf):
    # a dispatch with checkout_ref of a branch from before the lock existed failed "gpu-lock.ps1 does not exist"
    # (hand round 17 on MoonHome, 2026-12-17)
    run = next(s["run"] for s in _job(wf, GPU_JOBS[wf])["steps"] if "-Acquire" in str(s.get("run", "")))
    assert 'git show FETCH_HEAD:packaging/runners/gpu-lock.ps1 > "$RUNNER_TEMP/gpu-lock.ps1"' in run
    assert '-File "$RUNNER_TEMP/gpu-lock.ps1" -Acquire' in run


@pytest.mark.skipif(not PWSH, reason="PowerShell runs this on GitHub's Windows and Linux runners")
def test_second_job_waits_until_the_first_job_ends(tmp_path):
    env = {**os.environ, "ORRUN_GPU_LOCK": str(tmp_path / "lock" / "gpu.lock")}
    nap = [sys.executable, "-c", "import time; time.sleep(300)"]
    job1, job2 = subprocess.Popen(nap), subprocess.Popen(nap)  # stand-ins for two jobs' Runner.Worker
    base = [PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(LOCK), "-Acquire"]
    log1, log2 = tmp_path / "job1.log", tmp_path / "job2.log"
    try:
        first = _run([*base, "-OwnerPid", str(job1.pid), "-Ready", str(tmp_path / "r1"), "-Who", "job1"], env, log1)
        assert first.wait(timeout=120) == 0 and "held for this job" in log1.read_text(), log1.read_text()
        args = [*base, "-OwnerPid", str(job2.pid), "-Ready", str(tmp_path / "r2"), "-Who", "job2", "-TimeoutMin", "3"]
        second = _run(args, env, log2)
        time.sleep(6)
        assert second.poll() is None and not (tmp_path / "r2").exists()  # job1 still holds the GPU
        job1.kill()  # job1 ends (any way): its holder lets go
        job1.wait()
        assert second.wait(timeout=120) == 0 and "held for this job" in log2.read_text(), log2.read_text()
        assert "job2" in (tmp_path / "lock" / "gpu.lock.owner").read_text()
    finally:
        for p in (job1, job2):
            p.kill()
            p.wait()  # reaped, so the holders see their jobs gone and exit


@pytest.mark.skipif(not PWSH, reason="PowerShell runs this on GitHub's Windows and Linux runners")
def test_a_job_that_ends_while_waiting_stops_waiting(tmp_path):
    env = {**os.environ, "ORRUN_GPU_LOCK": str(tmp_path / "gpu.lock")}
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()  # a worker that already ended: its holder gives up, and so does the wait
    log = tmp_path / "acquire.log"
    args = [PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(LOCK), "-Acquire"]
    r = _run([*args, "-OwnerPid", str(gone.pid), "-Ready", str(tmp_path / "r")], env, log)
    assert r.wait(timeout=120) == 0 and "ended while waiting" in log.read_text(), log.read_text()
