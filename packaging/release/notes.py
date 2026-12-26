# SPDX-License-Identifier: GPL-3.0-or-later
"""Release notes for a tag, from the pull requests merged since the last release tag (docs/RELEASES.md).

    python packaging/release/notes.py v0.1.0-rc.1 [--previous v0.0.9] [--out notes.md]

Reads only git: every PR lands on main as one squash commit titled "Title (#N)", so the first-parent log
between the previous ``v*`` tag and this one is the list of merged PRs. PR titles start with their area
("Gas sim: ...", "UI design: ..."), which groups them. CHANGES.md is the collaborator log, not release notes.
The release workflow (.github/workflows/windows-app.yml, job ``release``) puts the result on the GitHub release.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = "ArcNyteCreations/orrun-fx"
LIMIT = 120_000  # GitHub's release body takes 125,000 characters
_PR = re.compile(r"\s*\(#(\d+)\)\s*$")
_MERGE = re.compile(r"^Merge pull request #(\d+) from \S+$")
_AREA = re.compile(r"^([A-Za-z0-9][\w .&/+()-]{0,38}?):\s+(.+)$")
_KNOWN = re.compile(r"^-\s*(?:#(\d+)(?:\s+fixed-by\s+#(\d+))?\s*:\s*)?(.+)$")
KNOWN_FILE = Path(__file__).with_name("known-issues.md")
_CONVENTIONAL = {"docs": "Docs", "fix": "Fixes", "feat": "Features", "ci": "CI", "build": "Build", "test": "Tests",
                 "chore": "Maintenance", "refactor": "Maintenance", "perf": "Performance"}

UNSIGNED = """\
> **This installer is not code-signed.** Windows SmartScreen will say "Windows protected your PC" the first
> time you run it. Check the download first (below), then choose **More info > Run anyway**. Signing comes
> before the first stable release."""


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def previous_tag(tag: str, cwd: Path | None = None) -> str | None:
    """The nearest earlier ``v*`` tag behind ``tag`` on its history, or None for the first release."""
    try:
        return git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*", f"{tag}^", cwd=cwd).strip() or None
    except subprocess.CalledProcessError:
        return None


def merged(tag: str, previous: str | None, cwd: Path | None = None) -> list[tuple[int | None, str]]:
    """(PR number or None, title) for each first-parent commit after ``previous`` up to ``tag``, oldest first."""
    span = f"{previous}..{tag}" if previous else tag
    out = []
    for line in git("log", "--first-parent", "--reverse", "--format=%s%x1f%b%x1e", span, cwd=cwd).split("\x1e"):
        if not line.strip():
            continue
        subject, _, body = line.strip("\n").partition("\x1f")
        m = _MERGE.match(subject)
        if m:  # a merge commit: its PR title is the first body line
            out.append((int(m.group(1)), (body.strip().splitlines() or [subject])[0]))
            continue
        m = _PR.search(subject)
        out.append((int(m.group(1)) if m else None, _PR.sub("", subject).strip() if m else subject.strip()))
    return out


def known_issues(path: Path = KNOWN_FILE) -> list[tuple[int | None, int | None, str]]:
    """(issue or None, fixing PR or None, text) from known-issues.md; a missing file means none."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        m = _KNOWN.match(line.strip())
        if m:
            out.append((int(m.group(1)) if m.group(1) else None, int(m.group(2)) if m.group(2) else None,
                        m.group(3).strip()))
        elif line.strip() and not line.lstrip().startswith("#"):
            raise ValueError(f"{path.name}: not '- [#<issue> [fixed-by #<PR>]:] text': {line!r}")
    return out


def area(title: str) -> tuple[str, str]:
    """("Gas sim", "rest of title") for "Gas sim: rest of title"; "docs(handoff): x" -> ("Docs", "x")."""
    m = _AREA.match(title)
    if not m:
        return "Other", title
    head, rest = m.group(1).strip(), m.group(2).strip()
    kind = head.split("(", 1)[0].lower()
    if kind in _CONVENTIONAL:
        return _CONVENTIONAL[kind], rest
    return head[:1].upper() + head[1:], rest


def render(tag: str, previous: str | None, prs: list[tuple[int | None, str]], signed: bool = False,
           repo: str = REPO, known: list[tuple[int | None, int | None, str]] = ()) -> str:
    version = tag.removeprefix("v")
    preview = "-" in version
    channel = "preview" if preview else "stable"
    lines = [f"# Orrastra {version}", ""]
    lines += [f"{'Pre-release on the **preview** channel' if preview else 'Release on the **stable** channel'}. "
              "Windows 10/11, 64-bit. Help > Check for Updates looks at the "
              f"{channel} channel unless you change it in Preferences.", ""]
    if not signed:
        lines += [UNSIGNED, ""]
    merged_prs = {n for n, _ in prs if n is not None}
    still = [(i, text) for i, fix, text in known if fix is None or fix not in merged_prs]
    if still:
        lines += ["## Known limitations", ""]
        lines += [f"- {text} ([#{i}](https://github.com/{repo}/issues/{i}))" if i else f"- {text}" for i, text in still]
        lines += [""]
    exe = f"orrastra-{version}-setup.exe"
    lines += ["## Download and check", "",
              f"- `{exe}`: the installer (per-user, no admin needed).",
              "- `SHA256SUMS.txt`: in PowerShell, `Get-FileHash " + exe + "` must match its line.",
              f"- Build provenance: `gh attestation verify {exe} --repo {repo}` checks it was built by this "
              "repository's release workflow from this tag. The `.sigstore.json` files are the same attestations.",
              "- `orrunfx-sbom.cdx.json`: what the app froze in (CycloneDX). Outside tools: docs/COMPONENTS.md.", ""]
    by_area: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    loose = 0
    for number, title in prs:
        if number is None:
            loose += 1
            continue
        head, rest = area(title)
        by_area[head].append((number, title, rest))
    groups: dict[str, list[str]] = defaultdict(list)
    for head, rows in by_area.items():
        alone = len(rows) == 1 and head not in _CONVENTIONAL.values()  # a one-off prefix reads better whole
        for number, title, rest in rows:
            text = title if alone or not rest.split()[0].isalpha() else rest[:1].upper() + rest[1:]
            groups["Other" if alone else head].append(f"- {text} ([#{number}](https://github.com/{repo}/pull/{number}))")
    since = f"since {previous}" if previous else "in this first release"
    lines += [f"## Changes {since}", ""]
    if not groups:
        lines += ["No pull requests were merged.", ""]
    for head in sorted(groups, key=lambda h: (h in ("Other", "Docs", "Maintenance", "CI", "Tests"), h.lower())):
        lines += [f"### {head}", "", *groups[head], ""]
    if loose:
        lines += [f"Plus {loose} direct commit{'s' if loose != 1 else ''} without a pull request.", ""]
    if previous:
        lines += [f"Full diff: https://github.com/{repo}/compare/{previous}...{tag}", ""]
    text = "\n".join(lines)
    if len(text) > LIMIT:
        cut = text[:LIMIT].rsplit("\n", 1)[0]
        text = cut + f"\n\n(Cut to fit GitHub's limit; see https://github.com/{repo}/compare/{previous or ''}...{tag})\n"
    return text


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("tag", help="the release tag, e.g. v0.1.0-rc.1")
    p.add_argument("--previous", help="the last release tag (default: the nearest earlier v* tag)")
    p.add_argument("--signed", action="store_true", help="the installer is code-signed (drops the SmartScreen note)")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--out", help="write here instead of stdout")
    a = p.parse_args(argv)
    previous = a.previous or previous_tag(a.tag)
    text = render(a.tag, previous, merged(a.tag, previous), signed=a.signed, repo=a.repo, known=known_issues())
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
