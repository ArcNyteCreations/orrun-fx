"""The merge queue reuses what a pull request's own checks already passed on the same code (docs/TESTING.md "Merge queue").

A PR's checks run on GitHub's merge of the PR with main. When nothing else lands before the PR reaches the queue, the
queue's candidate has the same git tree, and running the same tests on it again proves nothing. So:

* every PR part that passed uploads the ids of the tests that passed there, in an artifact named after the tree it ran
  on (``passed-<tree>-<system>-<k>of<n>``); the installer job does the same (``installer-passed-<tree>``),
* the queue's plan job runs ``check``: it finds the PR's newest run and allows reuse only if that run's artifacts carry
  the candidate's tree, every part is there, and the jobs really succeeded (skipped, cancelled, missing: no),
* the queue's test parts then leave out exactly the tests in those lists (``tests/orrunfx_tier.py``). What the PR did
  not run or not pass (slow and heavy tests, a wider selection, skipped or rerun tests) still runs.

Anything unclear or unreadable means: test as if there were no PR run. Runs from forks are never reused.

CLI (in the workflows' plan jobs; prints ``key=value`` lines for ``$GITHUB_OUTPUT``)::

    python -m orrunfx.cloud.queue_reuse tests     --repo o/r --ref <merge_group.head_ref> --tree <sha>
    python -m orrunfx.cloud.queue_reuse installer --repo o/r --ref <merge_group.head_ref> --tree <sha>
"""
from __future__ import annotations

import argparse
import re
import sys

from orrunfx.cloud.ci_doctor import GitHub

LINUX, WINDOWS = "ubuntu-latest / Python 3.13", "windows-latest / Python 3.13"  # the required checks over the parts
SYSTEMS = {"linux": LINUX, "windows": WINDOWS}
# jobs that do the same on a PR and in the queue: output of the plan job that starts them -> the job's name
WHOLE_JOBS = {"zozo": "ZOZO cloth backend (CPU)", "blender": "Blender render (bpy)",
              "native": "Compiled core (Rust checks and fuzz)"}
INSTALLER = "build, install and self-test"


def pr_number(ref: str) -> int | None:
    """The PR a queue branch was made for: refs/heads/gh-readonly-queue/main/pr-732-<base sha>."""
    m = re.fullmatch(r"(?:refs/heads/)?gh-readonly-queue/.+/pr-(\d+)-[0-9a-f]{40}", ref)
    return int(m[1]) if m else None


def newest_run(gh: GitHub, ref: str, workflow: str) -> dict | None:
    """The newest run of ``workflow`` on the PR's head commit, or None (also for a PR from a fork)."""
    number = pr_number(ref)
    if number is None:
        return None
    sha = gh.call("GET", f"pulls/{number}")["head"]["sha"]
    runs = gh.call("GET", f"actions/workflows/{workflow}/runs?event=pull_request&head_sha={sha}&per_page=100")["workflow_runs"]
    if not runs:
        return None
    run = max(runs, key=lambda r: r["id"])
    ours = run["head_sha"] == sha and run["event"] == "pull_request" and run["head_repository"]["id"] == run["repository"]["id"]
    return run if ours else None


def passed_jobs(gh: GitHub, run: dict) -> tuple[set[str], set[str]]:
    """(names of the run's jobs that succeeded, names of those that did not), from its latest attempt."""
    jobs = gh.jobs(run["id"])
    if len(jobs) >= 100:
        raise RuntimeError("more jobs than one page lists")
    bad = {j["name"] for j in jobs if j["conclusion"] != "success"}
    return {j["name"] for j in jobs} - bad, bad


def artifact_names(gh: GitHub, run: dict) -> set[str]:
    got = gh.call("GET", f"actions/runs/{run['id']}/artifacts?per_page=100")
    if got["total_count"] > 100:
        raise RuntimeError("more artifacts than one page lists")
    return {a["name"] for a in got["artifacts"] if not a["expired"]}


def parts_complete(names: set[str], tree: str, system: str, passed: set[str]) -> bool:
    """Every part of ``system`` left its list for this tree, and the jobs behind them succeeded."""
    found = [m for n in names if (m := re.fullmatch(rf"passed-{tree}-{system}-(\d+)of(\d+)", n))]
    totals = {int(m[2]) for m in found}
    if len(totals) != 1:
        return False
    n = totals.pop()
    return ({int(m[1]) for m in found} == set(range(1, n + 1))
            and all(f"{SYSTEMS[system]} part {k}" in passed for k in range(1, n + 1)))


def check_tests(gh: GitHub, ref: str, tree: str) -> dict[str, str]:
    """Outputs for tests.yml's plan job: ``run`` (whose lists the parts download) and ``false`` for whole jobs the PR
    passed. Empty: test everything as usual."""
    run = newest_run(gh, ref, "tests.yml")
    if run is None:
        return {}
    passed, _ = passed_jobs(gh, run)
    if not {LINUX, WINDOWS} <= passed:
        return {}
    names = artifact_names(gh, run)
    if not all(parts_complete(names, tree, s, passed) for s in SYSTEMS):
        return {}
    return {"run": str(run["id"]), **{out: "false" for out, job in WHOLE_JOBS.items() if job in passed}}


def check_installer(gh: GitHub, ref: str, tree: str) -> dict[str, str]:
    run = newest_run(gh, ref, "windows-app.yml")
    if run is None or INSTALLER not in passed_jobs(gh, run)[0] or f"installer-passed-{tree}" not in artifact_names(gh, run):
        return {}
    return {"installer": "false"}


def main(argv: list[str] | None = None, gh: GitHub | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.queue_reuse")
    ap.add_argument("what", choices=["tests", "installer"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tree", required=True)
    a = ap.parse_args(argv)
    out: dict[str, str] = {}
    try:
        if not re.fullmatch(r"[0-9a-f]{40}", a.tree):
            raise ValueError(f"not a tree id: {a.tree!r}")
        out = (check_tests if a.what == "tests" else check_installer)(gh or GitHub(a.repo), a.ref, a.tree)
    except Exception as e:  # noqa: BLE001 - whatever could not be read, the queue tests as usual
        print(f"::warning::Could not read the PR's results, testing as usual: {type(e).__name__}: {e}", file=sys.stderr)
    print(f"tree {a.tree}: " + (f"reusing the PR's results {out}" if out else "nothing to reuse, testing as usual"), file=sys.stderr)
    for k, v in out.items():
        print(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
