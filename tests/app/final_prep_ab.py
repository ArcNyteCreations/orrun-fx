# SPDX-License-Identifier: GPL-3.0-or-later
"""``final_prep.py`` with main's code and with this branch's, one after the other on the same PC: a PC's own speed differs from day to
day by more than most changes do. Not a pytest file. slang-render workflow: cmd=tests/app/final_prep_ab.py, app=true, target=moonhome.

It puts main's files into this checkout, and the branch's back afterwards, so run it only in a checkout with nothing uncommitted.
Prints CODE main or CODE branch before each part."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ("src", "experimental/orrun-render/src")
ROUNDS = (("main", ("wall", "wood", "plate")), ("branch", ("wall", "wood", "plate")), ("main", ("wall",)), ("branch", ("wall", "why")))


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    if git("status", "--porcelain", "--untracked-files=no"):
        print("this checkout has uncommitted changes: commit them first")
        return 2
    mine, bad = git("rev-parse", "HEAD"), 0
    git("fetch", "-q", "--depth", "1", "origin", "main")
    code = {"main": git("rev-parse", "FETCH_HEAD"), "branch": mine}
    try:
        for k, (name, cases) in enumerate(ROUNDS):
            git("restore", f"--source={code[name]}", "--staged", "--worktree", "--", *CODE)
            print(f"CODE {name} {code[name][:8]}", flush=True)
            bad += subprocess.run([sys.executable, str(ROOT / "tests/app/final_prep.py"), f"slang-out/{k}_{name}", *cases], cwd=ROOT).returncode != 0
    finally:
        git("restore", f"--source={mine}", "--staged", "--worktree", "--", *CODE)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
