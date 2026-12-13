# SPDX-License-Identifier: GPL-3.0-or-later
"""Autosave and crash recovery for the app: never lose more than the last few seconds of work.

The engine already keeps an atomic recovery copy of the scene (Engine.enable_autosave: rewritten after
every change, and every few seconds of simulation with the cooked frame); this module turns it on for every
app session and offers the copy back after a crash.

Each running app writes ``session-<pid>.json`` in the autosave folder and deletes it on a clean exit. A file
whose process is no longer running is therefore what a crash (or a kill, or a power cut) left behind: the
next launch asks once whether to recover it. Recovering writes it out as a normal ``.orrun`` scene beside
it (kept, newest ten) and opens that, untitled, so Ctrl+S asks where to save it.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

KEEP_RECOVERED = 10


def autosave_dir() -> Path:
    """ORRUNFX_AUTOSAVE_DIR, else an ``autosave`` folder beside the log folder (errors.log_dir)."""
    if os.environ.get("ORRUNFX_AUTOSAVE_DIR"):
        return Path(os.environ["ORRUNFX_AUTOSAVE_DIR"])
    from .errors import log_dir

    return log_dir().parent / "autosave"


def enabled() -> bool:
    """Autosave is on unless ORRUNFX_AUTOSAVE is 0/off/false."""
    return os.environ.get("ORRUNFX_AUTOSAVE", "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def session_file(folder: Path | None = None, pid: int | None = None) -> Path:
    return (
        folder or autosave_dir()
    ) / f"session-{os.getpid() if pid is None else pid}.json"


def pid_alive(pid: int) -> bool:
    """Is a process with this id running now? (A reused id only delays a recovery offer to a later launch.)"""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@dataclass
class Leftover:
    path: Path
    saved_at: float
    frame: int
    objects: int

    def describe(self) -> str:
        when = time.strftime("%a %d %b, %H:%M", time.localtime(self.saved_at))
        things = f"{self.objects} object{'s' if self.objects != 1 else ''}"
        return f"saved {when}, {things}" + (
            f", cooked to frame {self.frame}" if self.frame else ""
        )


def leftovers(folder: Path | None = None) -> list[Leftover]:
    """Autosaves whose app is no longer running (a crash), newest first. Unreadable files are skipped."""
    folder = folder or autosave_dir()
    out = []
    for p in folder.glob("session-*.json") if folder.is_dir() else ():
        try:
            pid = int(p.stem.split("-", 1)[1])
        except ValueError:
            continue
        if pid_alive(pid):
            continue
        try:
            data = json.loads(p.read_text("utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if (
            not isinstance(data, dict)
            or data.get("orrunfx_autosave") != 1
            or not isinstance(data.get("scene"), dict)
        ):
            continue
        scene = data["scene"]
        objects = sum(
            len(v)
            for k, v in scene.items()
            if isinstance(v, list)
            and k not in ("markers", "coupling", "snaps", "attachments", "joints")
        )
        frame = data.get("frame") if isinstance(data.get("frame"), int) else 0
        out.append(
            Leftover(
                p, float(data.get("saved_at") or p.stat().st_mtime), frame, objects
            )
        )
    return sorted(out, key=lambda x: -x.saved_at)


def write_recovered(left: Leftover) -> Path:
    """Write the leftover's scene as a normal .orrun file beside it, delete the leftover, and return the path."""
    from ..scene import fileformat
    from ..scene.scene import Scene

    data = json.loads(left.path.read_text("utf-8"))
    stamp = time.strftime("%Y-%m-%d %H-%M-%S", time.localtime(left.saved_at))
    out = left.path.parent / f"Recovered {stamp}.orrun"
    scene, _ = fileformat.migrate(
        data["scene"]
    )  # older autosaves had no format header: they read as format 0
    Scene.from_dict(scene).save(out)  # with the format header, as save_scene writes it
    left.path.unlink(missing_ok=True)
    old = sorted(
        left.path.parent.glob("Recovered *.orrun"),
        key=lambda q: q.stat().st_mtime,
        reverse=True,
    )
    for q in old[KEEP_RECOVERED:]:
        q.unlink(missing_ok=True)
    return out


def discard(left: Leftover) -> None:
    left.path.unlink(missing_ok=True)
