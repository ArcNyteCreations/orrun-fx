# SPDX-License-Identifier: GPL-3.0-or-later
"""The version of the ``.orrun`` scene format.

Every saved scene carries ``"format": {"name": "orrun-scene", "version": N, "app": "<Orrun FX version>"}``. Until the
first release a build opens only the scenes of its own version (owner 2026-12-26): one from an earlier or a newer build
is refused with a clear message instead of being half read.

To change the format: bump ``FORMAT_VERSION`` and add a row to docs/SCENE_FORMAT.md. Write no steps that convert older files.
"""

from __future__ import annotations

FORMAT_NAME = "orrun-scene"
FORMAT_VERSION = 55


class FormatError(ValueError):
    pass


def header(app_version: str) -> dict:
    return {"name": FORMAT_NAME, "version": FORMAT_VERSION, "app": app_version}


def check(data: dict) -> dict:
    """``data`` when it is a scene of this format; raises FormatError with the reason when it is not. A scene written by
    hand or by an agent needs no header: it is read as this format."""
    if not isinstance(data, dict):
        raise FormatError("a scene file holds a JSON object")
    f = data.get("format")
    if f is None:
        return data
    if not isinstance(f, dict) or f.get("name") != FORMAT_NAME:
        raise FormatError(f"not an Orrun FX scene (format {f!r})")
    v = f.get("version")
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise FormatError(f"scene format version must be a whole number, got {v!r}")
    if v > FORMAT_VERSION:
        raise FormatError(f"this scene was saved by Orrun FX {f.get('app', 'a newer build')} (scene format {v}); this build opens "
                          f"format {FORMAT_VERSION}. Update Orrun FX to open it")
    if v < FORMAT_VERSION:
        raise FormatError(f"this scene was saved by an earlier build of Orrun FX (scene format {v}); this build opens only format "
                          f"{FORMAT_VERSION}. Scenes don't carry over between builds until the first release")
    return data
