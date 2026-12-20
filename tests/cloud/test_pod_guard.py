"""RunPod spend guard: stop pods of ended runs, wait for a slot instead of failing at RunPod's 8-GPU limit."""
import json

import pytest

from orrunfx.cloud import pod_guard as g
from orrunfx.cloud.runpod import RunPodClient, RunPodError


class FakeRunPod:
    def __init__(self, pods):
        self.pods = pods
        self.terminated = []

    def __call__(self, method, url, headers, body):
        if method == "GET" and url.endswith("/pods"):
            live = [p for p in self.pods if p["id"] not in self.terminated]
            return 200, json.dumps(live).encode()
        if method == "POST" and url.endswith("/action"):
            self.terminated.append(url.split("/pods/")[1].split("/")[0])
            return 200, b"{}"
        raise AssertionError((method, url))


def _pod(i, name, status="RUNNING"):
    return {"id": f"p{i}", "name": name, "desiredStatus": status}


def test_reap_stops_only_ci_pods_whose_run_ended():
    fake = FakeRunPod([_pod(1, "runpod-100-1"), _pod(2, "runpod-200-1"), _pod(3, "my-render"),
                       _pod(4, "runpod-300-2", "EXITED"), _pod(5, "runpod-400-1")])
    runs = {100: "completed", 200: "in_progress", 300: "completed", 400: None}  # None: run unreadable
    stopped = g.reap(RunPodClient("K", transport=fake), "o/r", runs.get, log=lambda m: None)
    assert stopped == ["p1"]  # not a running run, a hand-made pod, an exited pod or an unknown run


def test_wait_for_slot_reaps_then_waits_then_gives_up():
    fake = FakeRunPod([_pod(i, f"runpod-{i}-1") for i in range(8)])
    status = {i: "in_progress" for i in range(8)}
    client = RunPodClient("K", transport=fake)
    t = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        t[0] += s
        status[3] = "completed"  # one run ends while we wait: its pod is reaped on the next pass

    n = g.wait_for_slot(client, "o/r", status.get, cap=8, wait_minutes=20, sleep=sleep, clock=lambda: t[0], log=lambda m: None)
    assert n == 7 and fake.terminated == ["p3"] and sleeps == [60]
    with pytest.raises(RunPodError, match="stayed busy"):
        g.wait_for_slot(client, "o/r", lambda r: "in_progress", cap=7, wait_minutes=2,
                        sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0], log=lambda m: None)


def test_every_pod_workflow_runs_the_guard_before_starting_a_pod():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    for p in root.glob("*.yml"):
        text = p.read_text(encoding="utf-8")
        if "runpod start-runner" not in text or p.name.startswith("char-gpu-"):
            continue  # char-gpu-* are covered by the reaping that every other pod start does
        assert "orrunfx.cloud.pod_guard" in text, p.name
        assert text.index("orrunfx.cloud.pod_guard") < text.index("runpod start-runner"), p.name


@pytest.mark.parametrize("name", ["pyro-look.yml", "pod-crash-gate.yml", "look-test.yml"])
def test_pod_gates_do_not_start_on_branch_pushes(name):
    from pathlib import Path

    import yaml

    data = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github" / "workflows" / name).read_text(encoding="utf-8"))
    on = data.get("on", data.get(True))
    # a push starts them on main only, or (since 2026-12-20, pyro-look and pod-crash-gate) never: nightly instead
    assert "push" not in on or on["push"]["branches"] == ["main"]


def test_split_gpu_runs_wait_for_every_part_and_their_pods_are_reaped():
    """gpu-tests split over N pods (orrunfx.cloud.gpu_plan) labels them runpod-<run>-<attempt>p<part>."""
    assert g.run_id({"name": "runpod-123-1p2"}) == 123 and g.run_id({"name": "runpod-123-1"}) == 123
    assert g.run_id({"name": "runpod-123-1-2"}) is None
    fake = FakeRunPod([_pod(i, f"runpod-{i}-1p1") for i in range(6)])
    client = RunPodClient("K", transport=fake)
    t = [0.0]
    status = {i: "in_progress" for i in range(6)}

    def sleep(s):
        t[0] += s
        status[0] = "completed"
    n = g.wait_for_slot(client, "o/r", status.get, cap=8, wait_minutes=20, need=3, sleep=sleep,
                        clock=lambda: t[0], log=lambda m: None)
    assert n == 5 and fake.terminated == ["p0"]  # 6 + 3 > 8: waited until one ended; 5 + 3 fits


def test_the_pod_job_guard_reads_the_run_id_of_a_part_label():
    import shutil
    import subprocess
    from orrunfx.cloud import runpod
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("no bash")
    line = next(ln for ln in runpod.RUNNER_BOOTSTRAP.splitlines() if ln.startswith("run_id=${GH_RUNNER_LABEL#runpod-}"))
    for label in ("runpod-4242-1", "runpod-4242-2p3"):
        out = subprocess.run([bash, "-c", f"GH_RUNNER_LABEL={label}; {line}; echo $run_id"], capture_output=True, text=True)
        assert out.stdout.strip() == "4242", label
