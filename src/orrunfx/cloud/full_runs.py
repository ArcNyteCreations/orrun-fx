# SPDX-License-Identifier: GPL-3.0-or-later
"""Release gate: a commit is releasable only when the full runs passed on it (docs/TESTING.md "What runs where").

Pull requests run the quick tier (orrunfx.cloud.pr_tier); the whole suite, both Pythons, Windows' slow tests,
the GPU tests and the UI stress seeds run on every push to main, the nightly and a hand-started run. This checks
that each workflow in ``REQUIRED`` has a successful run of that kind on exactly this commit, so nothing a PR
left out can reach a tag untested. The release job runs it before it publishes anything.

    python -m orrunfx.cloud.full_runs check --repo OWNER/NAME --sha <commit> [--dispatch REF]

Exit 0 when every one passed; 1 with the list of missing or red workflows. ``--dispatch REF`` also starts each
missing one on REF (a tag or main) by workflow_dispatch, so a release never waits on a person to start them.
Environment: ``GITHUB_TOKEN`` (actions: read; actions: write for ``--dispatch``).
"""
from __future__ import annotations

import argparse
import sys
from typing import Iterable

from orrunfx.cloud.ci_doctor import GitHub

# workflow name -> its file (for dispatch)
REQUIRED = {"tests": "tests.yml", "gpu-tests": "gpu-tests.yml", "ui-stress": "ui-stress.yml"}
FULL_EVENTS = ("push", "schedule", "workflow_dispatch")


def verdict(runs: Iterable[dict], sha: str, required: Iterable[str] = REQUIRED) -> dict[str, str]:
    """workflow -> "passed" | "running" | "failed" | "missing" for its full runs on ``sha`` (any success wins)."""
    seen: dict[str, list[dict]] = {}
    for r in runs:
        if r.get("head_sha") == sha and r.get("event") in FULL_EVENTS:
            seen.setdefault(r.get("name", ""), []).append(r)
    out = {}
    for name in required:
        rs = seen.get(name, [])
        if any(r.get("conclusion") == "success" for r in rs):
            out[name] = "passed"
        elif any(r.get("status") != "completed" for r in rs):
            out[name] = "running"
        else:
            out[name] = "failed" if rs else "missing"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.full_runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--repo", required=True)
    c.add_argument("--sha", required=True)
    c.add_argument("--dispatch", metavar="REF", help="start the missing ones on this ref")
    a = ap.parse_args(argv)
    gh = GitHub(a.repo)
    v = verdict(gh.runs(pages=2, head_sha=a.sha), a.sha)
    for name, state in v.items():
        print(f"{name}: {state}")
        if state == "missing" and a.dispatch:
            gh.call("POST", f"actions/workflows/{REQUIRED[name]}/dispatches", {"ref": a.dispatch})
            print(f"  started {REQUIRED[name]} on {a.dispatch}")
    bad = [n for n, s in v.items() if s != "passed"]
    if bad:
        print(f"::error::not releasable: full runs not green on {a.sha[:7]}: {', '.join(bad)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
