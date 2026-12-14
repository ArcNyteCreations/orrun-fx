# SPDX-License-Identifier: GPL-3.0-or-later
"""The changes log, generated: merged PR titles plus logged decisions (docs/handoff/CHANGES.md says how).

Hand-edited rows in one shared table conflicted with every other open PR at each merge, and a PR with a merge
conflict silently gets no CI run. So nothing is appended by hand any more:

* **Merged PRs** come from git: every PR lands on main as one squash commit "Title (#N)" (or a merge commit
  "Merge pull request #N"), the same parsing as packaging/release/notes.py. The title's area prefix
  ("Gas sim: ...") is the track column. Say what changed in the PR title; details belong in the PR body.
* **Decisions** (the owner's, or a judge round's while the owner is away) are one file each in
  ``docs/handoff/decisions/`` named ``YYYY-MM-DD-short-name.md``; the first line is the row text. One file per
  decision never conflicts.
* Rows written by hand before the cutover stay in ``docs/handoff/CHANGES_BEFORE_2026-12-14.md``; a PR that has
  a hand-written row shows that text instead of its title.

    python -m orrunfx.cloud.changes_log [--ref origin/main] [--since 2026-12-13] [--out FILE]
    python -m orrunfx.cloud.changes_log --repo OWNER/NAME --issue    # update the pinned "Changes log" issue

The ``changes-log`` workflow runs the second form on every merge, so the log is always current on GitHub.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DECISIONS = ROOT / "docs" / "handoff" / "decisions"
HISTORY = ROOT / "docs" / "handoff" / "CHANGES_BEFORE_2026-12-14.md"
SINCE = "2026-12-13"  # the collaborator period starts here
ISSUE_TITLE = "Changes log"
LABEL = "changes-log"
LIMIT = 60_000  # an issue body takes 65,536 characters

_PR = re.compile(r"\s*\(#(\d+)\)\s*$")
_MERGE = re.compile(r"^Merge pull request #(\d+) from \S+$")
_AREA = re.compile(r"^([A-Za-z0-9][\w .&/+()-]{0,38}?):\s+(.+)$")
_ROW = re.compile(r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*(\d+)\s*\|\s*([^|]*?)\s*\|\s*(.+?)\s*\|\s*$")
_DECISION = re.compile(r"^(\d{4}-\d{2}-\d{2})-[\w.-]+\.md$")


def merged(ref: str = "origin/main", since: str = SINCE, cwd: Path = ROOT) -> list[tuple[str, int, str, str]]:
    """(date, PR, area, title) for each PR merged on ``ref``'s first-parent line since ``since``, oldest first."""
    out = subprocess.run(["git", "log", "--first-parent", "--reverse", f"--since={since}", "--date=short",
                          "--format=%cd%x1f%s%x1f%b%x1e", ref], cwd=cwd, check=True, capture_output=True,
                         text=True).stdout
    rows = []
    for rec in out.split("\x1e"):
        if not rec.strip():
            continue
        date, subject, body = (rec.strip("\n").split("\x1f") + ["", ""])[:3]
        m = _MERGE.match(subject)
        if m:
            pr, title = int(m.group(1)), (body.strip().splitlines() or [subject])[0]
        else:
            m = _PR.search(subject)
            if not m:
                continue  # a direct commit, not a PR
            pr, title = int(m.group(1)), _PR.sub("", subject).strip()
        a = _AREA.match(title)
        area, text = (a.group(1).strip(), a.group(2).strip()) if a else ("", title)
        rows.append((date, pr, area, text))
    return rows


def history(path: Path = HISTORY) -> dict[int, tuple[str, str]]:
    """PR -> (track, text) from the hand-written rows kept from before the cutover."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    out = {}
    for line in lines:
        m = _ROW.match(line)
        if m:
            out[int(m.group(2))] = (m.group(3), m.group(4))
    return out


def decisions(folder: Path = DECISIONS) -> list[tuple[str, str]]:
    """(date, text) for each decision file, oldest first; the text is the file's first non-empty line."""
    out = []
    for f in sorted(folder.glob("*.md")) if folder.is_dir() else []:
        m = _DECISION.match(f.name)
        if not m:
            continue
        first = next((ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
        out.append((m.group(1), first.lstrip("# ").strip()))
    return out


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def table(prs: list[tuple[str, int, str, str]], decided: list[tuple[str, str]], hand: dict[int, tuple[str, str]],
          limit: int | None = None) -> str:
    """The log as markdown, newest first."""
    rows = [(d, f"{pr}", hand[pr][0] if pr in hand else area, hand[pr][1] if pr in hand else text)
            for d, pr, area, text in prs]
    rows += [(d, "—", "Decision", text) for d, text in reversed(decided)]
    rows.sort(key=lambda r: r[0], reverse=True)  # stable: a day's rows stay newest first
    head = ("| Date | PR | Track | What changed / decision |\n|---|---|---|---|\n")
    body, n = "", 0
    for d, pr, track, text in rows:
        line = f"| {d} | {pr} | {_cell(track)} | {_cell(text)} |\n"
        if limit is not None and len(head) + len(body) + len(line) > limit:
            body += f"| | | | ({len(rows) - n} older rows: run `python -m orrunfx.cloud.changes_log`) |\n"
            break
        body += line
        n += 1
    return head + body


def render(ref: str = "origin/main", since: str = SINCE, limit: int | None = None) -> str:
    intro = ("Generated from merged PR titles and `docs/handoff/decisions/` by `python -m orrunfx.cloud.changes_log`"
             " (docs/handoff/CHANGES.md). Newest first.\n\n")
    return intro + table(list(reversed(merged(ref, since))), decisions(), history(), limit)


def _update_issue(repo: str, md: str) -> str:
    from orrunfx.cloud.ci_doctor import GitHub
    gh = GitHub(repo)
    gh.ensure_label(LABEL, "0e8a16", "Generated changes log (orrunfx.cloud.changes_log)")
    found = [i for i in gh.issues(LABEL) if i.get("title") == ISSUE_TITLE and "pull_request" not in i]
    if found:
        gh.call("PATCH", f"issues/{found[0]['number']}", {"body": md})
        return f"updated issue #{found[0]['number']}"
    made = gh.call("POST", "issues", {"title": ISSUE_TITLE, "body": md, "labels": [LABEL]})
    return f"opened issue #{made.get('number')}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.cloud.changes_log")
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--since", default=SINCE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--repo")
    ap.add_argument("--issue", action="store_true", help="write it to the open 'Changes log' issue (needs --repo)")
    a = ap.parse_args(argv)
    md = render(a.ref, a.since, LIMIT if a.issue else None)
    if a.out:
        a.out.write_text(md, encoding="utf-8")
    if a.issue:
        print(_update_issue(a.repo, md))
    elif not a.out:
        print(md)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### Changes log\n\n" + md[:LIMIT] + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
