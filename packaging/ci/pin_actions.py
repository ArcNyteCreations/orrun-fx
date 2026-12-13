"""Pin every `uses:` in .github/workflows to a full commit SHA (backlog B38).

A tag such as `actions/checkout@v4` can be moved by whoever controls the action's repo; a 40-hex commit SHA
cannot. This rewrites `uses: owner/repo[/path]@ref` to `uses: owner/repo[/path]@<sha>  # <tag>`, resolving
`ref` with `git ls-remote` against github.com. Lines already pinned keep their SHA unless `--update` is given.

    python packaging/ci/pin_actions.py            # pin new tag refs only
    python packaging/ci/pin_actions.py --update   # re-resolve every pinned line from its `# tag` comment
    python packaging/ci/pin_actions.py --check    # exit 1 if any line is not pinned (what the test checks)

Dependabot (`.github/dependabot.yml`, ecosystem `github-actions`) keeps the SHAs and comments current.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _files() -> list[Path]:
    """Every workflow plus the repo's own composite actions (.github/actions/*/action.yml)."""
    return sorted(WORKFLOWS.glob("*.y*ml")) + sorted((ROOT / ".github" / "actions").glob("*/action.y*ml"))
# `- uses: owner/repo/path@ref  # comment`; local actions (./...) and docker:// images are left alone
USES = re.compile(r"^(?P<lead>\s*(?:-\s+)?uses:\s+)(?P<action>[\w.-]+/[\w./-]+)@(?P<ref>[\w./-]+)(?P<rest>.*)$")
SHA = re.compile(r"^[0-9a-f]{40}$")
# a trailing `# v4.2.2` (or `# stable`) written by this script; any other comment after it is kept
COMMENT_TAG = re.compile(r"^\s*#\s*(?P<tag>v?\d[\w.-]*|stable|main|master)\b")


def unpinned(path: Path) -> list[tuple[int, str]]:
    """(line number, text) of each `uses:` line in a workflow that is not pinned to a full SHA."""
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = USES.match(line)
        if m and not SHA.match(m["ref"]):
            out.append((n, line.strip()))
    return out


def _remote_refs(repo: str) -> dict[str, str]:
    """{ref name: commit sha} of `repo` (owner/name) from `git ls-remote` (annotated tags peeled)."""
    out = subprocess.run(["git", "ls-remote", "--tags", "--heads", f"https://github.com/{repo}"],
                         check=True, capture_output=True, text=True).stdout
    refs: dict[str, str] = {}
    for row in out.splitlines():
        sha, name = row.split("\t")
        name = name.removeprefix("refs/tags/").removeprefix("refs/heads/")
        if name.endswith("^{}"):  # the commit an annotated tag points to wins over the tag object
            refs[name[:-3]] = sha
        else:
            refs.setdefault(name, sha)
    return refs


def _resolve(repo: str, ref: str, refs: dict[str, str]) -> tuple[str, str]:
    """(commit sha, most specific tag at that commit) for a tag or branch `ref` of `repo`."""
    if ref not in refs:
        raise SystemExit(f"{repo}@{ref}: no such tag or branch")
    sha = refs[ref]
    # name the pin by its most specific tag (v4 -> v4.2.2) so a reader knows the exact version
    same = [n for n, s in refs.items() if s == sha and (n == ref or n.startswith(ref + "."))]
    return sha, max(same, key=len, default=ref)


def pin(update: bool = False) -> int:
    cache: dict[tuple[str, str], tuple[str, str]] = {}
    remote: dict[str, dict[str, str]] = {}
    changed = 0
    for path in _files():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for i, line in enumerate(lines):
            m = USES.match(line.rstrip("\r\n"))
            if not m:
                continue
            ref, rest = m["ref"], m["rest"]
            if SHA.match(ref):
                c = COMMENT_TAG.match(rest)
                if not (update and c):
                    continue
                # --update follows the major series (v4.2.2 -> newest v4.x), keeping any further comment
                ref, rest = c["tag"].split(".")[0], rest[c.end():]
            repo = "/".join(m["action"].split("/")[:2])
            if (repo, ref) not in cache:
                if repo not in remote:
                    remote[repo] = _remote_refs(repo)
                cache[(repo, ref)] = _resolve(repo, ref, remote[repo])
            sha, tag = cache[(repo, ref)]
            c = COMMENT_TAG.match(rest)
            rest = rest[c.end():] if c else rest  # an old version comment is replaced, any other text kept
            new = f"{m['lead']}{m['action']}@{sha}  # {tag}{rest.rstrip()}\n"
            if new != line:
                lines[i] = new
                changed += 1
        path.write_text("".join(lines), encoding="utf-8")
    return changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="list unpinned lines, exit 1 if any")
    ap.add_argument("--update", action="store_true", help="re-resolve pinned lines from their # tag comment")
    a = ap.parse_args(argv)
    if a.check:
        bad = [(p.relative_to(ROOT).as_posix(), n, t) for p in _files() for n, t in unpinned(p)]
        for name, n, t in bad:
            print(f"{name}:{n}: {t}")
        return 1 if bad else 0
    print(f"pinned {pin(a.update)} line(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
