# SPDX-License-Identifier: GPL-3.0-or-later
"""Autosave and crash recovery for the app: never lose more than the last few seconds of work.

The engine already keeps an atomic recovery copy of the scene (Engine.enable_autosave: rewritten after
every change, and every few seconds of simulation with the cooked frame); this module turns it on for every
app session and offers the copy back after a crash.

Each running app writes ``session-<pid>.json`` in the autosave folder and deletes it on a clean exit, with the
frames it baked (``drop_frames``). A file whose process is no longer running is therefore what a crash (or a kill, or a power cut) left behind: the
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


def cache_files(autosave: Path) -> list[Path]:
    """The frame cache a session's bake writes beside its autosave (Engine.bake): frames and checkpoints, the
    scene they were baked from, and the smoke and fire VDBs."""
    return [autosave.with_suffix(s) for s in (".orc", ".scene.json", ".gas")]


def adopt_cache(left: Path, autosave: Path) -> bool:
    """Move a crashed session's bake cache to this session's autosave names, so baking the recovered scene
    again carries on from its last checkpoint (the bake checks the scene is the same). Anything already there
    is replaced. False when there was nothing to move or a move failed (the next bake then starts over)."""
    import shutil

    pairs = [(a, b) for a, b in zip(cache_files(left), cache_files(autosave), strict=True) if a.exists()]
    done: list[tuple[Path, Path]] = []
    try:
        for src, dst in pairs:
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink(missing_ok=True)
            src.replace(dst)
            done.append((src, dst))
    except OSError:
        for src, dst in reversed(done):  # all or nothing: never half a cache under this session's names
            try:
                dst.replace(src)
            except OSError:
                pass
        return False
    return bool(done)


def drop_frames(engine, autosave: Path | None) -> None:
    """On a clean exit: delete the frames this session baked or recorded for itself, which can be gigabytes and
    which nothing can open again (a new session has its own names, a saved scene never points at them). Only the
    ``.orc`` and ``.gas`` of this session's own names go: a cache written to a path the user gave stays, and so do
    other sessions' files and the small ``.scene.json`` copy of the scene that was baked."""
    import shutil
    import tempfile

    own = {autosave.with_suffix(".orc")} if autosave is not None else set()
    rec = engine.recorder
    path = getattr(rec, "path", None)
    if path is not None:
        temp = Path(tempfile.gettempdir()) / "orrunfx-bakes"  # Engine.bake with autosave off
        if path.parent == temp and path.name.startswith(f"bake-{os.getpid()}-"):
            own.add(path)
        elif path.name == f"session-{os.getpid()}.orc":  # the autosave folder was changed after the bake
            own.add(path)
        if path in own:
            rec.close()  # Windows cannot delete an open file
            engine.recorder = None
    for orc in own:
        try:
            orc.unlink(missing_ok=True)
        except OSError:
            pass  # still open somewhere: a leftover file must not stop the app from closing
        shutil.rmtree(orc.with_suffix(".gas"), ignore_errors=True)


def discard(left: Leftover) -> None:
    import shutil

    left.path.unlink(missing_ok=True)
    for f in cache_files(left.path):  # its bake cache too: it can be gigabytes
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            f.unlink(missing_ok=True)
