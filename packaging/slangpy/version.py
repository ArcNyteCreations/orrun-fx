# SPDX-License-Identifier: GPL-3.0-or-later
"""Names of Orrastra's own SlangPy build: ``python packaging/slangpy/version.py`` prints its version, tag and commit.

The version ends in a hash of the patch, so a changed patch can never be mistaken for the build that is already out."""

from __future__ import annotations

import hashlib
from pathlib import Path

UPSTREAM = "0.43.1"
COMMIT = "2f6c4625fdd2b3bd812ca6cd2802cf98bd89b248"  # tag v0.43.1 of https://github.com/shader-slang/slangpy (Apache-2.0)
PATCH = Path(__file__).with_name("release-lock.patch")


def version() -> str:
    text = PATCH.read_bytes().replace(b"\r\n", b"\n")
    return f"{UPSTREAM}+orrastra.p{hashlib.sha256(text).hexdigest()[:8]}"


def tag() -> str:
    return "slangpy-" + version().replace("+", "-")


if __name__ == "__main__":
    print(f"version={version()}\ntag={tag()}\ncommit={COMMIT}")
