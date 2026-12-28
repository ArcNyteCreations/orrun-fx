# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the user's own Blender is, so setup offers to download one only when there is none."""

from __future__ import annotations

import glob
import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path


def _version_key(path: str) -> tuple:
    digits = "".join(c if c.isdigit() or c == "." else " " for c in path).split()
    return tuple(int(p) for d in digits for p in d.split(".") if p) or (0,)


def candidates(env: Mapping[str, str] | None = None, platform: str | None = None) -> list[str]:
    """Places Blender usually lives, best first (newest version first within a folder)."""
    env = dict(os.environ) if env is None else env
    platform = platform or sys.platform
    out: list[str] = []
    if env.get("ORRUNFX_BLENDER"):
        out.append(env["ORRUNFX_BLENDER"])
    found = shutil.which("blender")
    if found:
        out.append(found)
    if platform.startswith("win"):
        roots = [env.get("ProgramFiles", r"C:\Program Files"), env.get("LOCALAPPDATA", "")]
        pats = [os.path.join(r, "Blender Foundation", "Blender*", "blender.exe") for r in roots if r]
        pats.append(os.path.join(env.get("LOCALAPPDATA", ""), "Programs", "Blender*", "blender.exe"))
        pats.append(os.path.join(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                                 "Steam", "steamapps", "common", "Blender", "blender.exe"))  # fmt: skip
    elif platform == "darwin":
        pats = ["/Applications/Blender*.app/Contents/MacOS/Blender"]
    else:
        pats = ["/opt/blender*/blender", os.path.expanduser("~/blender*/blender"), "/snap/bin/blender"]
    for pat in pats:
        out += sorted(glob.glob(pat), key=_version_key, reverse=True)
    return list(dict.fromkeys(out))


def installed(env: dict | None = None, platform: str | None = None) -> str | None:
    """The user's own Blender (not the copy Orrastra setup downloads), or None. The Components window
    shows it as found, so setup only offers to download Blender when there is none."""
    from .store import bundled_home, components_home

    ours = [h.resolve() for h in (components_home(), bundled_home()) if h is not None]
    for c in candidates(env, platform):
        p = Path(c)
        if p.is_file() and not any(h in p.resolve().parents for h in ours):
            return c
    return None
