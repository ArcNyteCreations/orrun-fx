# SPDX-License-Identifier: GPL-3.0-or-later
"""Stamp a GPU check's result on the exact commit it tested, with the card and driver it ran on.

GPU checks (gpu-tests, slang-render, vk-viewport) often run by hand on a thread's branch, or on another commit
than the one their run belongs to (slang-render's ``checkout_ref``). Their result then sits in an Actions run that
nobody finds from the pull request, so threads ran the same 4090 gate again (judge round 2026-12-16,
docs/handoff/decisions/2026-12-16-ci-speed.md). This posts one commit status per check on the tested commit::

    gpu / slang-render   success   RTX 4090, driver 591.44, Windows (obelisk)

It shows in the pull request's checks beside the CPU tests, links to the run, and says which GPU it ran on, so a
result that differs between cards (the simkit cross-device bug of 2026-12-16) is visible at a glance. It is a
plain status, not a required check: merging never waits for it.

Usage (in a workflow step, after the check)::

    python -m orrunfx.cloud.gpu_stamp --repo OWNER/NAME --sha "$(git rev-parse HEAD)" --check slang-render \\
        --state "${{ job.status }}" --url "$RUN_URL"

Environment: ``GITHUB_TOKEN`` with ``statuses: write``. Standard library only; never fails the job.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import urllib.error
import urllib.request

GITHUB_API = "https://api.github.com"
CONTEXT_PREFIX = "gpu / "
STATES = {"success": "success", "failure": "failure", "cancelled": "error", "error": "error", "pending": "pending"}
MAX_DESCRIPTION = 140  # GitHub's limit for a status description


def describe(smi_csv: str, runner_os: str = "", runner_name: str = "") -> str:
    """'RTX 4090, driver 591.44, Windows (obelisk)' from ``nvidia-smi --query-gpu=name,driver_version
    --format=csv,noheader`` output (first GPU). Unknown parts are left out."""
    name, driver = "", ""
    line = next((ln for ln in smi_csv.splitlines() if ln.strip()), "")
    if line:
        parts = [p.strip() for p in line.split(",")]
        name = re.sub(r"^NVIDIA\s+(GeForce\s+)?", "", parts[0])
        driver = parts[1] if len(parts) > 1 else ""
    bits = [name or "unknown GPU"]
    if driver:
        bits.append(f"driver {driver}")
    where = runner_os + (f" ({runner_name})" if runner_name else "")
    if where.strip():
        bits.append(where.strip())
    return ", ".join(bits)[:MAX_DESCRIPTION]


def status_body(check: str, state: str, description: str, url: str) -> dict:
    return {"state": STATES.get(state, "error"), "context": CONTEXT_PREFIX + check,
            "description": description[:MAX_DESCRIPTION], "target_url": url}


def _smi() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def post(repo: str, sha: str, body: dict, token: str) -> int:
    req = urllib.request.Request(f"{GITHUB_API}/repos/{repo}/statuses/{sha}", data=json.dumps(body).encode(),
                                 method="POST", headers={"Authorization": f"Bearer {token}",
                                                         "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gpu_stamp", description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--check", required=True, help="the check's name, e.g. slang-render")
    ap.add_argument("--state", required=True, help="the job's status: success, failure or cancelled")
    ap.add_argument("--url", default="", help="link to the run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.sha):
        print(f"::warning::gpu_stamp: not a commit SHA: {a.sha!r}", file=sys.stderr)
        return 0
    desc = describe(_smi(), os.environ.get("RUNNER_OS", platform.system()), os.environ.get("RUNNER_NAME", ""))
    body = status_body(a.check, a.state, desc, a.url)
    print(f"{body['context']}: {body['state']} ({body['description']}) on {a.sha[:10]}")
    token = os.environ.get("GITHUB_TOKEN", "")
    if a.dry_run or not token:
        return 0
    try:
        post(a.repo, a.sha, body, token)
    except (urllib.error.URLError, OSError) as exc:  # a stamp never fails the check it reports
        print(f"::warning::gpu_stamp: could not post the status ({exc})", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
