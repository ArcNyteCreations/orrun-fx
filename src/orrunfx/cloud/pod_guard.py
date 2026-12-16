# SPDX-License-Identifier: GPL-3.0-or-later
"""Keeps RunPod spend bounded: stops pods whose workflow run has ended, and waits for a free slot.

Every CI pod is named after its runner label, ``runpod-<run_id>-<attempt>`` (see runpod.py). Before a
workflow starts a pod it runs::

    python -m orrunfx.cloud.pod_guard --repo OWNER/NAME [--cap 8] [--wait-minutes 30]

which

1. **reaps**: terminates every ``runpod-*`` pod whose GitHub run has completed (cancelled, failed or
   finished without its cleanup job stopping the pod). A pod whose run is still going, or whose name is
   not a CI label (a pod started by hand), is left alone;
2. **waits for a slot**: RunPod allows 8 GPUs at a time on this account (GPU_CONCURRENCY_EXCEEDED past
   that). With ``--cap`` pods or more running, it waits (reaping each minute) instead of failing the job,
   and gives up after ``--wait-minutes`` with a clear error.

Environment: ``RUNPOD_API_KEY``; ``GITHUB_TOKEN`` (read access to Actions runs).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from orrunfx.cloud.runpod import RunPodClient, RunPodError, _urllib_transport

RUNPOD_GPU_LIMIT = 8  # RunPod's own per-account concurrency limit (GPU_CONCURRENCY_EXCEEDED)
# runpod-<run id>-<attempt>, or runpod-<run id>-<attempt>p<part> for a gpu-tests run split over pods
LABEL = re.compile(r"^runpod-(\d+)-(\d+)(?:p\d+)?$")
DONE_STATUSES = {"EXITED", "TERMINATED", "DEAD"}


def list_pods(client: RunPodClient) -> list[dict[str, Any]]:
    _, data = client._call("GET", "/pods")
    return data if isinstance(data, list) else data.get("pods", data.get("data", []))


def active(pods: list[dict]) -> list[dict]:
    return [p for p in pods if str(p.get("desiredStatus") or p.get("status") or "").upper() not in DONE_STATUSES]


def run_id(pod: dict) -> int | None:
    m = LABEL.match(pod.get("name") or "")
    return int(m.group(1)) if m else None


def github_run_status(repo: str, rid: int, token: str, transport=_urllib_transport) -> str | None:
    """'completed', 'in_progress', 'queued'... or None when the run cannot be read (left alone)."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "orrunfx-pod-guard"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    status, raw = transport("GET", f"https://api.github.com/repos/{repo}/actions/runs/{rid}", headers, None)
    if status != 200:
        return None
    return json.loads(raw).get("status")


def reap(client: RunPodClient, repo: str, run_status: Callable[[int], str | None],
         log=lambda m: print(m, file=sys.stderr)) -> list[str]:
    """Terminate active CI pods whose run has completed. Returns the pod ids stopped."""
    stopped = []
    for pod in active(list_pods(client)):
        rid = run_id(pod)
        if rid is None:
            continue
        if run_status(rid) == "completed":
            log(f"::notice::Stopping pod {pod.get('id')} ({pod.get('name')}): its run {rid} has ended")
            client.terminate_pod(pod["id"])
            stopped.append(pod["id"])
    return stopped


def wait_for_slot(client: RunPodClient, repo: str, run_status: Callable[[int], str | None], cap: int,
                  wait_minutes: float, sleep=time.sleep, clock=time.monotonic,
                  log=lambda m: print(m, file=sys.stderr), need: int = 1) -> int:
    """Reap, then wait until `need` more pods fit under `cap` (a split gpu-tests run starts several at once).
    Returns the active count when they do."""
    need = max(1, min(need, cap))
    deadline = clock() + wait_minutes * 60
    while True:
        reap(client, repo, run_status, log)
        n = len(active(list_pods(client)))
        if n + need <= cap:
            return n
        if clock() >= deadline:
            raise RunPodError(f"all {cap} pod slots stayed busy for {wait_minutes:g} minutes")
        log(f"{n} of {cap} pods busy; waiting for {need} free slot(s)")
        sleep(60)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.pod_guard")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cap", type=int, default=int(os.environ.get("ORRUNFX_POD_CAP", RUNPOD_GPU_LIMIT)))
    ap.add_argument("--wait-minutes", type=float, default=30)
    ap.add_argument("--need", type=int, default=1, help="pods this run is about to start (one per part)")
    ap.add_argument("--reap-only", action="store_true")
    a = ap.parse_args(argv)
    key = os.environ.get("RUNPOD_API_KEY", "")
    if not key:
        print("::notice::pod guard skipped: no RUNPOD_API_KEY", file=sys.stderr)
        return 0
    client = RunPodClient(key)
    token = os.environ.get("GITHUB_TOKEN", "")
    status = lambda rid: github_run_status(a.repo, rid, token)  # noqa: E731
    try:
        if a.reap_only:
            reap(client, a.repo, status)
        else:
            n = wait_for_slot(client, a.repo, status, a.cap, a.wait_minutes, need=a.need)
            print(f"{n} of {a.cap} pod slots in use; starting", file=sys.stderr)
    except (RunPodError, urllib.error.URLError, OSError) as e:
        if "slots stayed busy" in str(e):
            raise SystemExit(f"::error::{e}") from e
        print(f"::warning::pod guard could not check pods ({e}); starting anyway", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
