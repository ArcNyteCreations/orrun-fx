# SPDX-License-Identifier: GPL-3.0-or-later
"""The version of the ``.orrun`` scene format.

Every saved scene carries ``"format": {"name": "orrun-scene", "version": N, "app": "<Orrastra version>"}``. A scene of an
earlier format is brought up to this one as it is read (scene/upgrade.py), from the build of 2026-12-29 on. One from before
that, or from a newer build, is refused with a clear message instead of being half read.

To change the format: bump ``FORMAT_VERSION``, add the ``Step`` that converts a scene of the version before to
scene/upgrade.py, and a row to docs/SCENE_FORMAT.md.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import upgrade

FORMAT_NAME = "orrun-scene"
FORMAT_VERSION = 69


class FormatError(ValueError):
    pass


def header(app_version: str) -> dict:
    return {"name": FORMAT_NAME, "version": FORMAT_VERSION, "app": app_version}


def version_of(data: dict) -> int:
    """The format a scene dict is in: this build's when it doesn't say (written by hand or by an agent)."""
    f = data.get("format")
    return f["version"] if isinstance(f, dict) else FORMAT_VERSION


def version_in(path: Path) -> int | None:
    """The format of a scene file, from its first lines; None when it can't be read or says none."""
    try:
        with path.open(encoding="utf-8") as f:
            head = f.read(400)
    except (OSError, ValueError):
        return None
    m = re.match(r'\s*\{\s*"format":\s*\{\s*"name":\s*"' + FORMAT_NAME + r'",\s*"version":\s*(\d+)', head)
    return int(m[1]) if m else None


def check_piece(v) -> int:
    """The scene format a piece saved outside a scene says it is in (upgrade.piece)."""
    if not isinstance(v, int) or isinstance(v, bool) or not upgrade.OLDEST <= v <= FORMAT_VERSION:
        raise FormatError(f"saved by another build of Orrastra (scene format {v!r}); this one opens {upgrade.OLDEST} to {FORMAT_VERSION}")
    return v


def upgraded(data: dict, under: dict | None = None) -> dict:
    """A checked scene dict in this build's format. ``under``: what lies under a layer (scene/compose.py)."""
    was = version_of(data)
    if was == FORMAT_VERSION:
        return data
    data = upgrade.run(data, was, FORMAT_VERSION, under)
    return {**data, "format": {**data["format"], "version": FORMAT_VERSION}}


def check(data: dict) -> dict:
    """``data`` in this build's format when it is a scene; raises FormatError with the reason when it is not. A scene written
    by hand or by an agent needs no header: it is read as this format. A layer (it holds only what it changes) comes back as
    it was saved: scene/compose.py upgrades it once it knows what lies under it."""
    if not isinstance(data, dict):
        raise FormatError("a scene file holds a JSON object")
    f = data.get("format")
    if f is None:
        return data
    if not isinstance(f, dict) or f.get("name") != FORMAT_NAME:
        raise FormatError(f"not an Orrastra scene (format {f!r})")
    v = f.get("version")
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise FormatError(f"scene format version must be a whole number, got {v!r}")
    if v > FORMAT_VERSION:
        raise FormatError(f"this scene was saved by Orrastra {f.get('app', 'a newer build')} (scene format {v}); this build opens "
                          f"formats up to {FORMAT_VERSION}. Update Orrastra to open it")
    if v < upgrade.OLDEST:
        raise FormatError(f"this scene was saved by an earlier build of Orrastra (scene format {v}); scenes open from format "
                          f"{upgrade.OLDEST} on (December 29, 2026)")
    block = data.get("compose")
    if isinstance(block, dict) and block and not block.get("flat"):
        return data
    return upgraded(data)
