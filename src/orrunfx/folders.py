# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's own folders, by name. The app was called Orrun FX until 2026-12-26; its folders were ``orrun-fx``.

A new install uses the new name. Where the old folder exists it stays in use (nothing is moved), so settings, the
library, downloaded tools and saved characters are still there after an update. Once the new folder holds files of
ours it is the one, even if an older version run later makes an ``orrun-fx`` again. Being there is not enough: Qt
keeps caches under the app's name and may make the new folder at any time.
"""
from __future__ import annotations

import sys
from pathlib import Path

APP = "Orrastra"
OLD = "orrun-fx"
# what this app writes in its folders
OURS = ("prefs.json", "live.json", "orrunfx.log", "logs", "autosave", "components", "library", "models", "assets",
        "characters", "nodes", "bakes", "spill", "simkit-shaders")


def folder_name() -> str:
    """``Orrastra`` on Windows, ``orrastra`` elsewhere (as those systems' own folders are written)."""
    return APP if sys.platform == "win32" else APP.lower()


def app_dir(base: str | Path) -> Path:
    """This app's folder in one of the user's data, settings or cache folders."""
    old, new = Path(base) / OLD, Path(base) / folder_name()
    return old if old.is_dir() and not any((new / n).exists() for n in OURS) else new


def home_dir(name: str, old: str) -> Path:
    """A folder of files for the person, ``~/Orrastra/<name>``; ``old`` is where it was, below the home folder.

    The whole old path has to exist, not only its first part: ``~/orrun-fx`` may be a copy of the source code."""
    before = Path.home() / old
    return before if before.is_dir() else Path.home() / APP / name


def qt_settings():
    """Window layouts, recent scenes and the like (the registry on Windows): the old ones if only they hold any."""
    from PySide6.QtCore import QSettings

    old, new = QSettings(OLD, OLD), QSettings(folder_name(), folder_name())
    for s in (old, new):
        s.setFallbacksEnabled(False)  # only its own values, not the system's
    return old if old.allKeys() and not new.allKeys() else new
