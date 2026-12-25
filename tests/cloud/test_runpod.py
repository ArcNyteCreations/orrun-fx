import shutil
import sys
# SPDX-License-Identifier: GPL-3.0-or-later
import datetime as dt
import json

import pytest

from orrunfx.cloud import runpod
from orrunfx.cloud.pc_hold import on_hold
from orrunfx.cloud.runpod import RunPodClient, RunPodError


@pytest.fixture(autouse=True)
def _first_attempt(monkeypatch):
    """CI re-runs of this job set GITHUB_RUN_ATTEMPT > 1, which sends every short pick to a pod."""
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, headers, json.loads(body) if body else None))
        status, payload = self.responses.pop(0)
        return status, (json.dumps(payload).encode() if payload is not None else b"")


NOW = dt.datetime(2026, 12, 11, 10, 0, tzinfo=dt.timezone.utc)


def test_runner_spec_is_ephemeral_and_self_limiting():
    spec = runpod.runner_pod_spec(repo="o/r", label="runpod-1-1", token="SECRET-123", minutes=45, now=NOW)
    assert spec["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": runpod.MIN_CUDA}
    assert spec["stopAt"] == "2026-12-11T10:45:00Z"
    assert spec["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
    assert spec["env"] == {"GH_REPO": "o/r", "GH_RUNNER_LABEL": "runpod-1-1", "GH_RUNNER_TOKEN": "SECRET-123",
                           "NVIDIA_DRIVER_CAPABILITIES": "all"}  # all: Vulkan for the Slang renderer checks
    script = spec["cmd"][0]
    assert "--ephemeral" in script and "unset GH_RUNNER_TOKEN" in script
    assert "SECRET-123" not in script  # token only travels as an env var


def test_runner_pods_only_land_on_hosts_whose_cuda_warp_can_use():
    """#381: a 12.4 host gave Warp >= 1.20 no CUDA device. The floor must keep up with the Warp pin."""
    import re
    from pathlib import Path

    pin = re.search(r'"warp-lang\s*>=\s*(\d+)\.(\d+)', (Path(__file__).parents[2] / "pyproject.toml").read_text())
    assert pin, "warp-lang pin not found in pyproject.toml"
    warp = (int(pin[1]), int(pin[2]))
    need = (13, 0) if warp >= (1, 20) else (12, 0)
    assert tuple(int(x) for x in runpod.MIN_CUDA.split(".")) >= need
    assert re.fullmatch(r"\d+\.\d+", runpod.MIN_CUDA)


@pytest.mark.parametrize("minutes", [0, 4, 1441])
def test_runner_spec_rejects_bad_deadline(minutes):
    with pytest.raises(ValueError):
        runpod.runner_pod_spec(repo="o/r", label="l", token="t", minutes=minutes)


def test_create_and_get_pod_send_auth_and_json():
    t = FakeTransport((201, {"id": "abc", "status": "PROVISIONING"}), (200, {"id": "abc", "status": "RUNNING"}))
    c = RunPodClient("KEY", transport=t)
    assert c.create_pod({"name": "x"})["id"] == "abc"
    assert c.get_pod("abc")["status"] == "RUNNING"
    method, url, headers, body = t.calls[0]
    assert (method, url, body) == ("POST", "https://api.runpod.io/v2/pods", {"name": "x"})
    assert headers["Authorization"] == "Bearer KEY"
    assert t.calls[1][:2] == ("GET", "https://api.runpod.io/v2/pods/abc")


@pytest.mark.parametrize("status,expected", [(204, True), (404, False), (409, False)])
def test_terminate_is_idempotent(status, expected):
    t = FakeTransport((status, None))
    assert RunPodClient("K", transport=t).terminate_pod("abc") is expected
    assert t.calls[0][3] == {"action": "terminate"}


def test_http_error_raises_with_detail():
    t = FakeTransport((401, {"error": "bad key"}))
    with pytest.raises(RunPodError, match="401.*bad key"):
        RunPodClient("K", transport=t).create_pod({})


def test_github_runner_online():
    runners = {"runners": [{"name": "runpod-1-1", "status": "offline"}, {"name": "runpod-2-1", "status": "online"}]}
    assert runpod.github_runner_online("o/r", "runpod-2-1", "pat", FakeTransport((200, runners)))
    assert not runpod.github_runner_online("o/r", "runpod-1-1", "pat", FakeTransport((200, runners)))
    with pytest.raises(RunPodError):
        runpod.github_runner_online("o/r", "x", "pat", FakeTransport((403, {})))


def test_wait_for_times_out_and_succeeds():
    clock = iter(range(100)).__next__
    assert not runpod.wait_for(lambda: False, timeout_s=3, sleep=lambda s: None, clock=clock)
    answers = iter([False, False, True])
    assert runpod.wait_for(lambda: next(answers), timeout_s=60, sleep=lambda s: None, clock=lambda: 0)


def test_cli_start_and_terminate(monkeypatch, capsys):
    monkeypatch.setenv("RUNPOD_API_KEY", "K")
    t = FakeTransport((201, {"id": "pod9"}), (204, None))
    monkeypatch.setattr(runpod, "RunPodClient", lambda key: RunPodClient(key, transport=t))
    assert runpod.main(["start-runner", "--repo", "o/r", "--label", "l", "--token", "tok"]) == 0
    assert capsys.readouterr().out.strip() == "pod9"
    assert runpod.main(["terminate", "pod9"]) == 0


def test_cli_requires_api_key(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        runpod.main(["terminate", "x"])


def _runners(*rs):
    return (200, {"runners": list(rs)})


def test_local_runner_free_checks_label_online_and_busy():
    free = {"name": "obelisk", "status": "online", "busy": False, "labels": [{"name": "self-hosted"}, {"name": "local-gpu"}]}
    busy = dict(free, busy=True)
    offline = dict(free, status="offline")
    other = dict(free, labels=[{"name": "self-hosted"}])
    assert runpod.local_runner_free("o/r", "local-gpu", "p", FakeTransport(_runners(free)))
    for r in (busy, offline, other):
        assert not runpod.local_runner_free("o/r", "local-gpu", "p", FakeTransport(_runners(r)))


@pytest.mark.parametrize("local,cloud,gpus,expected", [
    (True, True, 1, "local"),
    (True, False, 1, "local"),
    (False, True, 1, "cloud"),
    (True, True, 2, "cloud"),
    (False, False, 1, "none"),
    (True, False, 4, "none"),
])
def test_pick_target_prefers_local(local, cloud, gpus, expected):
    assert runpod.pick_target(local_free=local, cloud_ready=cloud, gpus_needed=gpus) == expected


def test_cli_pick(monkeypatch, capsys):
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(runpod, "local_queue", lambda repo, label, pat, **kw: 0)
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: False)
    assert runpod.main(["pick", "--repo", "o/r"]) == 0
    assert capsys.readouterr().out.strip() == "none"
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: True)
    runpod.main(["pick", "--repo", "o/r"])
    assert capsys.readouterr().out.strip() == "local"


def _ghcr(token_status=200, manifest_status=200, calls=None):
    def transport(method, url, headers, body):
        if calls is not None:
            calls.append((method, url, headers))
        if url.startswith("https://ghcr.io/token"):
            return token_status, json.dumps({"token": "anon"}).encode()
        return manifest_status, b""
    return transport


def test_image_public_uses_anonymous_token_then_manifest_head():
    calls = []
    assert runpod.image_public("ghcr.io/acme/img:latest", _ghcr(calls=calls))
    assert calls[0][1] == "https://ghcr.io/token?scope=repository:acme/img:pull"
    method, url, headers = calls[1]
    assert (method, url) == ("HEAD", "https://ghcr.io/v2/acme/img/manifests/latest")
    assert headers["Authorization"] == "Bearer anon"


@pytest.mark.parametrize("token_status, manifest_status", [(401, 200), (200, 401), (200, 404)])
def test_image_private_or_missing_is_not_public(token_status, manifest_status):
    assert not runpod.image_public("ghcr.io/acme/img:latest", _ghcr(token_status, manifest_status))


def test_image_public_only_for_ghcr():
    assert not runpod.image_public("docker.io/library/ubuntu:24.04", _ghcr())


def test_pick_image_falls_back_to_plain_cuda():
    assert runpod.pick_image("ghcr.io/a/b:latest", _ghcr()) == "ghcr.io/a/b:latest"
    assert runpod.pick_image("ghcr.io/a/b:latest", _ghcr(manifest_status=401)) == runpod.DEFAULT_IMAGE

    def offline(*_):
        raise OSError("no network")
    assert runpod.pick_image("ghcr.io/a/b:latest", offline) == runpod.DEFAULT_IMAGE


def test_bootstrap_skips_install_on_prebuilt_image():
    b = runpod.RUNNER_BOOTSTRAP
    assert "if [ ! -x /actions-runner/config.sh ]; then" in b
    assert b.index("apt-get install") < b.index("fi\ncd /actions-runner") < b.index("./config.sh")


def test_cli_pick_image(monkeypatch, capsys):
    monkeypatch.setattr(runpod, "pick_image", lambda image: f"picked:{image}")
    assert runpod.main(["pick-image", "--image", "ghcr.io/x/y:latest"]) == 0
    assert capsys.readouterr().out.strip() == "picked:ghcr.io/x/y:latest"


# -- routing: short jobs overflow to pods, long jobs keep the free local 4090 --------------


@pytest.mark.parametrize("kind,free,online,queued,cloud,expected", [
    ("short", True, True, 0, True, "local"),     # idle and nobody waiting: free GPU
    ("short", True, True, 2, True, "cloud"),     # others already queued for it: own pod now
    ("short", False, True, 0, True, "cloud"),    # busy: own pod now, no waiting
    ("short", False, False, 0, True, "cloud"),   # offline
    ("short", False, True, 0, False, "none"),    # busy and no RunPod key
    ("long", False, True, 3, True, "local"),     # busy: wait for the free GPU
    ("long", True, True, 0, True, "local"),
    ("long", False, False, 0, True, "cloud"),    # offline: pod
    ("long", False, False, 0, False, "none"),
])
def test_pick_target_short_overflows_long_waits(kind, free, online, queued, cloud, expected):
    got = runpod.pick_target(local_free=free, cloud_ready=cloud, kind=kind, local_online=online, local_queued=queued)
    assert got == expected


def test_pick_target_multi_gpu_always_cloud_and_rejects_bad_kind():
    assert runpod.pick_target(local_free=True, cloud_ready=True, gpus_needed=2, kind="long") == "cloud"
    with pytest.raises(ValueError):
        runpod.pick_target(local_free=True, cloud_ready=True, kind="medium")


def test_local_runner_online_ignores_busy():
    busy = {"name": "obelisk", "status": "online", "busy": True, "labels": [{"name": "local-gpu"}]}
    assert runpod.local_runner_online("o/r", "local-gpu", "p", FakeTransport(_runners(busy)))
    off = dict(busy, status="offline")
    assert not runpod.local_runner_online("o/r", "local-gpu", "p", FakeTransport(_runners(off)))


def test_local_queue_counts_queued_jobs_for_the_label():
    t = FakeTransport(
        (200, {"workflow_runs": [{"id": 1}]}),  # queued runs
        (200, {"jobs": [{"status": "queued", "labels": ["self-hosted", "local-gpu"]},
                        {"status": "queued", "labels": ["ubuntu-latest"]}]}),
        (200, {"workflow_runs": [{"id": 2}]}),  # in-progress runs
        (200, {"jobs": [{"status": "in_progress", "labels": ["self-hosted", "local-gpu"]},
                        {"status": "queued", "labels": ["self-hosted", "local-gpu"]}]}),
    )
    assert runpod.local_queue("o/r", "local-gpu", "p", t) == 2
    assert "status=queued" in t.calls[0][1] and "/runs/2/jobs" in t.calls[3][1]
    with pytest.raises(runpod.RunPodError):
        runpod.local_queue("o/r", "local-gpu", "p", FakeTransport((500, {})))


def test_cli_pick_kinds(monkeypatch, capsys):
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: True)
    monkeypatch.setattr(runpod, "local_queue", lambda repo, label, pat, **kw: 1)
    runpod.main(["pick", "--repo", "o/r"])
    assert capsys.readouterr().out.strip() == "cloud"  # someone is already waiting for the 4090
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: False)
    monkeypatch.setattr(runpod, "local_runner_online", lambda repo, label, pat: True)
    runpod.main(["pick", "--repo", "o/r", "--kind", "long"])
    assert capsys.readouterr().out.strip() == "local"


@pytest.mark.parametrize("minutes,approved,gpu,ask", [
    (20, False, runpod.DEFAULT_GPU, False),
    (60, False, runpod.DEFAULT_GPU, False),   # an hour on a 4090 stays on a 4090
    (90, False, runpod.DEFAULT_GPU, True),    # ~56 min on a faster card: ask Tora first, stay on a 4090
    (90, True, runpod.FAST_GPU, False),       # approved (or no reply in 10 min)
])
def test_pick_gpu_rules(minutes, approved, gpu, ask):
    c = runpod.pick_gpu(minutes, approved)
    assert (c.gpu, c.needs_approval) == (gpu, ask)


def test_pick_gpu_short_fast_run_needs_no_approval(monkeypatch):
    monkeypatch.setattr(runpod, "FAST_GPU_SPEEDUP", 3.0)
    c = runpod.pick_gpu(75)  # 25 min on the faster card
    assert c.gpu == runpod.FAST_GPU and not c.needs_approval and c.est_minutes == 25


def test_cli_pick_gpu(capsys):
    runpod.main(["pick-gpu", "--est-minutes", "90"])
    out = capsys.readouterr()
    assert out.out.strip() == runpod.DEFAULT_GPU and "go-ahead" in out.err
    runpod.main(["pick-gpu", "--est-minutes", "90", "--approved"])
    assert capsys.readouterr().out.strip() == runpod.FAST_GPU


def test_tiers_pick_4090_for_light_and_an_l40s_for_heavy(capsys):
    # tier "heavy" came with packages/splatchar (big splat fits); light keeps the 4090 rules
    assert runpod.pick_gpu_for_tier("light").gpu == runpod.DEFAULT_GPU
    assert runpod.pick_gpu_for_tier("light", 90, True).gpu == runpod.FAST_GPU
    assert runpod.pick_gpu_for_tier("heavy").gpu == runpod.HEAVY_GPU
    with pytest.raises(ValueError):
        runpod.pick_gpu_for_tier("huge")
    assert runpod.main(["pick-gpu", "--tier", "heavy"]) == 0
    assert capsys.readouterr().out.strip() == runpod.HEAVY_GPU


@pytest.mark.parametrize("minutes,kind", [(None, "short"), (5, "short"), (30, "short"), (31, "long"), (120, "long")])
def test_only_renders_over_30_minutes_wait_for_the_4090(minutes, kind):
    assert runpod.job_kind(minutes) == kind


def test_cli_pick_render_minutes(monkeypatch, capsys):
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: False)
    monkeypatch.setattr(runpod, "local_runner_online", lambda repo, label, pat: True)
    runpod.main(["pick", "--repo", "o/r", "--render-minutes", "10"])
    assert capsys.readouterr().out.strip() == "cloud"  # short render, 4090 busy: own pod now
    runpod.main(["pick", "--repo", "o/r", "--render-minutes", "45"])
    assert capsys.readouterr().out.strip() == "local"  # big render waits for the free 4090


def test_pick_ci_runner_uses_pc_only_as_last_resort():
    # hosted first: an idle PC is not used while GitHub's runners have room
    assert json.loads(runpod.pick_ci_runner(free=True, queued=0)) == "windows-latest"
    # hosted jobs stuck waiting for a slot + idle PC with nothing queued: the PC
    assert json.loads(runpod.pick_ci_runner(free=True, queued=0, hosted_backlog=3)) == ["self-hosted", "pc-ci"]
    assert json.loads(runpod.pick_ci_runner(free=True, queued=1, hosted_backlog=3)) == "windows-latest"
    assert json.loads(runpod.pick_ci_runner(free=False, queued=0, hosted_backlog=3)) == "windows-latest"
    assert json.loads(runpod.pick_ci_runner(free=False, queued=0, fallback="ubuntu-latest")) == "ubuntu-latest"


def test_hosted_backlog_counts_only_hosted_jobs_waiting_past_the_grace_time():
    now = 1_000_000.0
    def iso(t):
        import datetime as dt
        return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    jobs = [
        {"status": "queued", "labels": ["ubuntu-latest"], "created_at": iso(now - 600)},  # stuck: counts
        {"status": "queued", "labels": ["windows-latest"], "created_at": iso(now - 30)},  # just made
        {"status": "queued", "labels": ["self-hosted", "pc-ci"], "created_at": iso(now - 600)},  # PC
        {"status": "in_progress", "labels": ["ubuntu-latest"], "created_at": iso(now - 900)},
    ]
    def transport(method, url, headers, body):
        if "/jobs" in url:
            return 200, json.dumps({"jobs": jobs}).encode()
        if "status=queued" in url:
            return 200, json.dumps({"workflow_runs": [{"id": 1}]}).encode()
        return 200, json.dumps({"workflow_runs": []}).encode()
    assert runpod.hosted_backlog("o/r", "t", transport, now=now) == 1


def test_cli_pick_ci(monkeypatch, capsys):
    monkeypatch.delenv("GH_RUNNER_PAT", raising=False)
    assert runpod.main(["pick-ci", "--repo", "o/r"]) == 0
    assert json.loads(capsys.readouterr().out) == "windows-latest"  # forks get no secrets: hosted runner

    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: label == "pc-ci")
    monkeypatch.setattr(runpod, "local_queue", lambda repo, label, pat, **kw: 0)
    monkeypatch.setattr(runpod, "hosted_backlog", lambda repo, token, **kw: 0)
    runpod.main(["pick-ci", "--repo", "o/r"])
    assert json.loads(capsys.readouterr().out) == "windows-latest"  # hosted has room: PC stays free

    monkeypatch.setattr(runpod, "hosted_backlog", lambda repo, token, **kw: 4)
    runpod.main(["pick-ci", "--repo", "o/r"])
    assert json.loads(capsys.readouterr().out) == ["self-hosted", "pc-ci"]  # hosted full: last resort

    def boom(*a, **kw):
        raise OSError("network down")
    monkeypatch.setattr(runpod, "hosted_backlog", boom)
    runpod.main(["pick-ci", "--repo", "o/r"])
    out = capsys.readouterr()
    assert json.loads(out.out) == "windows-latest" and "could not check" in out.err


class _FakePods:
    def __init__(self, full=()):
        self.made, self.killed, self.full = [], [], set(full)

    def create_pod(self, spec):
        self.made.append(spec["cloud"])
        if spec["cloud"] in self.full:
            raise runpod.RunPodError("POST /pods -> HTTP 400: does not have the resources")
        return {"id": f"pod{len(self.made)}"}

    def terminate_pod(self, pod_id):
        self.killed.append(pod_id)
        return True


def test_launch_runner_replaces_a_stuck_pod():
    c = _FakePods()
    tries = iter([False, True])  # first pod never comes online, second does
    pod = runpod.launch_runner(c, lambda cloud: {"cloud": cloud}, lambda: True, 300, 2, wait=lambda p, t: next(tries))
    assert pod == "pod2" and c.killed == ["pod1"] and c.made == ["SECURE", "COMMUNITY"]
    c = _FakePods()
    with pytest.raises(runpod.RunPodError):
        runpod.launch_runner(c, lambda cloud: {"cloud": cloud}, lambda: False, 300, 1, wait=lambda p, t: False)
    assert c.killed == ["pod1", "pod2"]  # nothing left running
    c = _FakePods()
    assert runpod.launch_runner(c, lambda cloud: {"cloud": cloud}, lambda: False, 0, 2) == "pod1"  # no wait: one pod


def test_launch_runner_moves_on_when_a_cloud_has_no_capacity():
    c = _FakePods(full={"SECURE"})
    pod = runpod.launch_runner(c, lambda cloud: {"cloud": cloud}, lambda: True, 300, 2, wait=lambda p, t: True)
    assert pod == "pod2" and c.made == ["SECURE", "COMMUNITY"]


NO_4090 = (500, {"error": "There are no longer any instances available with the requested specifications."})


def test_no_free_4090_falls_back_to_community_then_l40s(monkeypatch, capsys):
    # Tora 2026-12-12: secure 4090, then community 4090, then an L40S only when no 4090 is free anywhere
    monkeypatch.setenv("RUNPOD_API_KEY", "K")
    t = FakeTransport(NO_4090, NO_4090, (201, {"id": "pod7"}))
    monkeypatch.setattr(runpod, "RunPodClient", lambda key: RunPodClient(key, transport=t))
    assert runpod.main(["start-runner", "--repo", "o/r", "--label", "l", "--token", "tok"]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "pod7" and "NVIDIA L40S" in out.err
    tried = [(c[3]["gpu"]["id"], c[3]["cloud"]) for c in t.calls]
    assert tried == [(runpod.DEFAULT_GPU, "SECURE"), (runpod.DEFAULT_GPU, "COMMUNITY"), ("NVIDIA L40S", "SECURE")]


def test_fallback_never_swaps_a_card_picked_on_purpose_or_hides_other_errors():
    assert runpod.fallback_chain(runpod.FAST_GPU) == [(runpod.FAST_GPU, "SECURE")]
    t = FakeTransport((401, {"error": "bad key"}))
    with pytest.raises(RunPodError, match="401"):
        runpod.create_with_fallback(RunPodClient("K", transport=t), lambda g, c: {"gpu": {"id": g}}, runpod.DEFAULT_GPU)
    assert len(t.calls) == 1
    t = FakeTransport(*[NO_4090] * 4)
    with pytest.raises(RunPodError, match="no capacity"):
        runpod.create_with_fallback(RunPodClient("K", transport=t), lambda g, c: {"gpu": {"id": g}, "cloud": c},
                                    runpod.DEFAULT_GPU, log=lambda m: None)
    assert len(t.calls) == 4


def test_bootstrap_checks_cuda_before_registering():
    s = runpod.RUNNER_BOOTSTRAP
    assert "cuInit" in s and s.index("cuInit") < s.index("./config.sh")


def test_a_pod_that_exits_early_is_replaced_at_once():
    class C:
        n = 0
        terminated = []

        def create_pod(self, spec):
            C.n += 1
            return {"id": f"pod{C.n}"}

        def terminate_pod(self, pid):
            C.terminated.append(pid)

    waited = []

    def wait(pred, t):
        waited.append(t)
        return pred()

    alive = {"pod1": False, "pod2": True}
    online = iter([False, True])
    pod = runpod.launch_runner(C(), lambda cloud: {"cloud": cloud}, lambda: next(online), 300, 2,
                               wait=wait, alive=alive.get, log=lambda m: None)
    assert pod == "pod2" and C.terminated == ["pod1"] and len(waited) == 2


def test_pod_alive_reads_exit_and_404():
    t = FakeTransport((200, {"desiredStatus": "RUNNING"}), (200, {"desiredStatus": "EXITED"}), (404, None))
    c = RunPodClient("K", transport=t)
    assert runpod.pod_alive(c, "a") and not runpod.pod_alive(c, "b") and not runpod.pod_alive(c, "c")


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="the pod's guard is bash on Linux")
def test_pod_runs_only_jobs_of_the_run_that_started_it(tmp_path):
    """SEC-2 (review 2026-12-13): the pod's label comes from the public run id, so a fork's job could ask for it.
    The job-started hook fails every job of another run (or repository) before any step."""
    import subprocess

    b = runpod.RUNNER_BOOTSTRAP
    assert b.index("job-guard.sh") < b.index("ACTIONS_RUNNER_HOOK_JOB_STARTED") < b.index("./config.sh")
    part = b[b.index("run_id="):b.index("export ACTIONS_RUNNER_HOOK")].replace("/actions-runner/", f"{tmp_path}/")
    env = {"PATH": "/usr/bin:/bin", "GH_RUNNER_LABEL": "runpod-12345-2", "GH_REPO": "ArcNyteCreations/orrun-fx"}
    subprocess.run(["bash", "-c", part], env=env, check=True)

    def guard(repo, run):
        e = {"PATH": "/usr/bin:/bin", "GITHUB_REPOSITORY": repo, "GITHUB_RUN_ID": run}
        return subprocess.run(["bash", str(tmp_path / "job-guard.sh")], env=e, capture_output=True).returncode

    assert guard("ArcNyteCreations/orrun-fx", "12345") == 0
    assert guard("ArcNyteCreations/orrun-fx", "12346") != 0  # a fork PR's run: same base repository, another run id
    assert guard("someone/orrun-fx", "12345") != 0
    assert guard("", "") != 0


def test_runner_checks_stop_early_and_list_each_runs_jobs_once():
    """#419: pick-ci read every run's jobs twice on every plan job and ran the token out of its hourly calls."""
    runpod._JOBS_SEEN.clear()
    runs = {"workflow_runs": [{"id": i, "created_at": f"2026-12-15T0{i}:00:00Z"} for i in range(1, 6)]}
    old = "2026-12-15T00:00:00Z"
    calls = []

    def transport(method, url, headers, body):
        calls.append(url)
        if "/jobs" in url:
            return 200, json.dumps({"jobs": [{"status": "queued", "labels": ["ubuntu-latest"], "created_at": old}]}).encode()
        return 200, json.dumps(runs).encode()

    now = runpod._dt.datetime(2026, 12, 15, 12, tzinfo=runpod._dt.timezone.utc).timestamp()
    assert runpod.hosted_backlog("o/r", "t", transport, now=now, limit=1) == 1
    assert sum("/jobs" in u for u in calls) == 1  # the oldest run already answers it
    assert runpod.local_queue("o/r", "pc-ci", "t", transport, limit=1) == 0  # must look at every run
    jobs_reads = [u for u in calls if "/jobs" in u]
    assert len(jobs_reads) == len(set(jobs_reads)) == 5  # each run's jobs fetched once
    runpod._JOBS_SEEN.clear()


def test_a_re_run_never_goes_back_to_the_local_gpu(monkeypatch, capsys):
    """The CI doctor re-runs GPU jobs stuck on an Obelisk that runs nothing; Obelisk may still say it is free."""
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setattr(runpod, "local_runner_free", lambda *a, **k: True)
    monkeypatch.setattr(runpod, "local_queue", lambda *a, **k: 0)
    assert runpod.main(["pick", "--repo", "o/r", "--local-label", "local-gpu", "--kind", "short"]) == 0
    assert capsys.readouterr().out.strip() == "local"
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert runpod.main(["pick", "--repo", "o/r", "--local-label", "local-gpu", "--kind", "short"]) == 0
    assert capsys.readouterr().out.strip() == "cloud"
    monkeypatch.setenv("RUNPOD_API_KEY", "")  # no pod possible: the local GPU after all
    runpod.main(["pick", "--repo", "o/r", "--local-label", "local-gpu", "--kind", "short"])
    assert capsys.readouterr().out.strip() == "local"


_CLOUD_FUNDED = runpod.cloud_funded


@pytest.fixture(autouse=True)
def _no_billing_calls(monkeypatch):
    """pick asks RunPod for the balance; tests never reach the network (unknown balance = funded, as before)."""
    monkeypatch.setattr(runpod, "cloud_funded", lambda key, transport=None: bool(key))
    monkeypatch.setattr(runpod.pc_hold, "on_hold", lambda repo, token="", **_: False)


@pytest.mark.parametrize("label", ["pc-ci", "local-gpu"])
def test_nothing_goes_to_the_pc_or_a_paid_pod_while_the_pc_is_in_use(monkeypatch, capsys, label):
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setattr(runpod, "local_runner_free", lambda *a, **k: True)
    monkeypatch.setattr(runpod, "local_queue", lambda *a, **k: 0)
    for held, want in ((True, "none"), (False, "local")):
        monkeypatch.setattr(runpod.pc_hold, "on_hold", lambda repo, token="", held=held: held)
        assert runpod.main(["pick", "--repo", "o/r", "--local-label", label]) == 0
        assert capsys.readouterr().out.split() == [want]


def test_a_workflow_can_tell_a_pc_in_use_from_one_that_is_off(monkeypatch, capsys):
    """slang-render skips its run while the PC is in use, and waits for a PC that is only off."""
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setattr(runpod, "local_runner_free", lambda *a, **k: False)
    for held, want in ((True, "held"), (False, "none")):
        monkeypatch.setattr(runpod.pc_hold, "on_hold", lambda repo, token="", held=held: held)
        assert runpod.main(["pick", "--repo", "o/r", "--local-label", "local-gpu", "--held-as", "held"]) == 0
        assert capsys.readouterr().out.split() == [want]


def test_the_hold_is_an_open_issue_and_no_answer_counts_as_held():
    def dead(url, token):
        raise OSError("no network")

    seen = []
    assert on_hold("o/r", "t", get=lambda url, token: seen.append(url) or [{"number": 1}])
    assert "state=open" in seen[0] and "labels=pc-in-use" in seen[0]
    assert not on_hold("o/r", "t", get=lambda url, token: [])
    assert on_hold("o/r", "t", get=dead, sleep=lambda s: None)


def _billing(status=200, data=None):
    def transport(method, url, headers, body):
        assert (method, url) == ("GET", runpod.API_URL + "/billing/balance")
        return status, json.dumps(data or {}).encode()

    return transport


@pytest.mark.parametrize(
    "status, data, funded",
    [
        (200, {"balanceAmount": 0.12, "billingMode": "PREPAID"}, False),
        (200, {"balanceAmount": 14.5, "billingMode": "PREPAID"}, True),
        (200, {"balanceAmount": 0.0, "billingMode": "POSTPAID"}, True),  # invoiced: never refused
        (403, {"error": "missing scope billing:read"}, True),  # can't tell: as before
        (200, {}, True),
    ],
)
def test_cloud_funded_reads_the_balance(status, data, funded):
    assert _CLOUD_FUNDED("key", _billing(status, data)) is funded
    assert _CLOUD_FUNDED("", _billing(status, data)) is False


def test_cli_pick_without_credit_waits_for_the_local_gpu(monkeypatch, capsys):
    # RunPod out of credit (HTTP 402 on every pod, 2026-12-17): the busy 4090 is still the place, never "cloud"
    monkeypatch.setenv("GH_RUNNER_PAT", "p")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")  # even a re-run, which otherwise always takes a pod
    monkeypatch.setattr(runpod, "cloud_funded", lambda key, transport=None: False)
    monkeypatch.setattr(runpod, "local_queue", lambda repo, label, pat, **kw: 3)
    monkeypatch.setattr(runpod, "local_runner_free", lambda repo, label, pat: False)
    monkeypatch.setattr(runpod, "local_runner_online", lambda repo, label, pat: True)
    assert runpod.main(["pick", "--repo", "o/r"]) == 0
    assert capsys.readouterr().out.strip() == "local"
    monkeypatch.setattr(runpod, "cloud_funded", lambda key, transport=None: True)
    runpod.main(["pick", "--repo", "o/r"])
    assert capsys.readouterr().out.strip() == "cloud"
    assert runpod.main(["funded"]) == 0
    assert capsys.readouterr().out.strip() == "yes"
