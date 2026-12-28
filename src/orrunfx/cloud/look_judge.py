# SPDX-License-Identifier: GPL-3.0-or-later
"""Look checks without a person: post a look workflow's stills to a ``look-judge`` issue for a judge round.

The owner runs no tests by hand (2026-12-14). Look gates (pyro look, pod crash gate, the hood over hair) render
stills on the 4090 every night; this keeps one open issue per check, titled "Look check: <name>", whose body
links the newest stills (on the rolling ``look-tests`` pre-release), the commit and the run. A judge round reads
the newest one before a release (docs/handoff/PRE_RELEASE.md 2.6) and logs its verdict as a decision file.

    python -m orrunfx.cloud.look_judge post --repo OWNER/NAME --name gpu-nightly --sha SHA --run RUN_ID \\
        --asset gpu-nightly-123-campfire_0008.png [--asset ...] [--note "what to look for"]

Environment: ``GITHUB_TOKEN`` with issues: write.
"""
from __future__ import annotations

import argparse
import sys

from orrunfx.cloud.ci_doctor import GitHub

LABEL = "look-judge"
RELEASE = "look-tests"


def body(repo: str, name: str, sha: str, run: str, assets: list[str], note: str = "") -> str:
    base = f"https://github.com/{repo}/releases/download/{RELEASE}"
    lines = [f"Newest stills of **{name}** for a judge round (orrunfx.cloud.look_judge).", "",
             f"- Commit: {sha[:12]}", f"- Run: https://github.com/{repo}/actions/runs/{run}"]
    if note:
        lines += [f"- Look for: {note}"]
    lines += [""] + [f"![{a}]({base}/{a})" for a in assets]
    return "\n".join(lines) + "\n"


def post(gh: GitHub, name: str, text: str) -> str:
    title = f"Look check: {name}"
    gh.ensure_label(LABEL, "5319e7", "Newest look-gate stills for a judge round (orrunfx.cloud.look_judge)")
    found = [i for i in gh.issues(LABEL) if i.get("title") == title and "pull_request" not in i]
    if found:
        gh.call("PATCH", f"issues/{found[0]['number']}", {"body": text})
        return f"updated issue #{found[0]['number']}"
    made = gh.call("POST", "issues", {"title": title, "body": text, "labels": [LABEL]})
    return f"opened issue #{made.get('number')}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.look_judge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("post")
    p.add_argument("--repo", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--asset", action="append", default=[])
    p.add_argument("--note", default="")
    a = ap.parse_args(argv)
    print(post(GitHub(a.repo), a.name, body(a.repo, a.name, a.sha, a.run, sorted(a.asset), a.note)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
