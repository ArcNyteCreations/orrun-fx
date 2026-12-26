# SPDX-License-Identifier: GPL-3.0-or-later
"""Autosave and crash recovery for the app: never lose more than the last few seconds of work.

The engine already keeps an atomic recovery copy of the scene (Engine.enable_autosave: rewritten after
every change, and every few seconds of simulation with the cooked frame); this module turns it on for every
app session and offers the copy back after a crash.

Each running app writes ``session-<pid>.json`` in the autosave folder and deletes it on a clean exit, with the
frames it baked, unless a saved scene uses them (``keep_frames``). A file whose process is no longer running is therefore what a crash (or a kill, or a power cut) left behind: the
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
_UNREADABLE = (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError)  # a damaged cache or scene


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


def when(t: float) -> str:
    return time.strftime("%a %d %b, %H:%M", time.localtime(t))


@dataclass
class Leftover:
    path: Path
    saved_at: float
    frame: int
    objects: int
    scene_file: Path | None = None  # the user's own file it was open from, None when it had none

    def describe(self) -> str:
        things = f"{self.objects} object{'s' if self.objects != 1 else ''}"
        of = f"{self.scene_file.name}, " if self.scene_file is not None else ""
        return f"{of}saved {when(self.saved_at)}, {things}" + (
            f", cooked to frame {self.frame}" if self.frame else ""
        )

    def newer_file(self) -> Path | None:
        """The scene's own file when it was saved after this copy was made: it then holds everything the copy does."""
        try:
            f = self.scene_file
            return f if f is not None and f.stat().st_mtime >= self.saved_at else None
        except OSError:
            return None


def _shapes(graph) -> tuple[int, int]:
    """(shapes, nodes) of a saved graph: a shape is a field node that no other field node reads."""
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    if not isinstance(nodes, dict):
        return 0, 0
    fields = {
        n
        for n, v in nodes.items()
        if isinstance(v, dict)
        and str(v.get("type", "")).startswith("field_")
        and v["type"] != "field_to_mesh"
    }
    read = {
        link.get("from")
        for link in graph.get("links") or ()
        if isinstance(link, dict) and link.get("to") in fields
    }
    return len(fields - read), len(nodes)


def leftovers(folder: Path | None = None) -> list[Leftover]:
    """Autosaves whose app is no longer running (a crash), newest first. Unreadable files are skipped."""
    from ..scene import fileformat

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
        try:
            fileformat.check(scene)
        except fileformat.FormatError:
            continue  # another build's autosave: this one can't open it, so it is left where it is
        objects = sum(
            len(v)
            for k, v in scene.items()
            if isinstance(v, list)
            and k not in ("markers", "coupling", "snaps", "attachments", "joints")
        )
        shapes, nodes = _shapes(scene.get("graph"))
        objects += shapes
        if not objects and not nodes and not scene.get("lighting"):
            continue  # nothing was made: asking to recover an empty scene is only in the way
        frame = data.get("frame") if isinstance(data.get("frame"), int) else 0
        of = data.get("scene_path")
        file = Path(of) if isinstance(of, str) and of else None
        if file is not None and file.parent == folder:
            file = None  # a recovered copy, not a file the user named
        out.append(
            Leftover(
                p, float(data.get("saved_at") or p.stat().st_mtime), frame, objects, file
            )
        )
    return sorted(out, key=lambda x: -x.saved_at)


def set_aside(left: Leftover) -> None:
    """Keep an autosave as a file that is not asked about again."""
    try:
        left.path.replace(left.path.with_name(left.path.stem.replace("session-", "old-") + ".json"))
    except OSError:
        pass  # another program holds it: it is asked about again next time


def write_recovered(left: Leftover) -> Path:
    """Write the leftover's scene as a normal .orrun file beside it, delete the leftover, and return the path."""
    from ..scene import fileformat
    from ..scene.scene import Scene

    data = json.loads(left.path.read_text("utf-8"))
    stamp = time.strftime("%Y-%m-%d %H-%M-%S", time.localtime(left.saved_at))
    out = left.path.parent / f"Recovered {stamp}.orrun"
    scene = fileformat.check(data["scene"])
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


def own_cache(engine, autosave: Path | None) -> Path | None:
    """The frame cache this session baked or recorded for itself (never one written to a path the user gave)."""
    import tempfile

    path = getattr(engine.recorder, "path", None)
    if path is not None:
        temp = Path(tempfile.gettempdir()) / "orrunfx-bakes"  # Engine.bake with autosave off
        if path.parent == temp and path.name.startswith(f"bake-{os.getpid()}-"):
            return path
        if path.name == f"session-{os.getpid()}.orc":  # the autosave folder may have changed after the bake
            return path
    return autosave.with_suffix(".orc") if autosave is not None else None


def _release(engine, orc: Path) -> None:
    if getattr(engine.recorder, "path", None) == orc:
        engine.recorder.close()  # Windows cannot move or delete an open file
        engine.recorder = None


def drop_frames(engine, autosave: Path | None) -> None:
    """On a clean exit: delete the frames this session made for itself when no saved scene uses them (see
    ``keep_frames``). They can be gigabytes and nothing can open them again. Other sessions' files stay, and so does
    the small ``.scene.json`` copy of the scene that was baked."""
    import shutil

    orc = own_cache(engine, autosave)
    if orc is None:
        return
    _release(engine, orc)
    try:
        orc.unlink(missing_ok=True)
    except OSError:
        pass  # still open somewhere: a leftover file must not stop the app from closing
    shutil.rmtree(orc.with_suffix(".gas"), ignore_errors=True)
    orc.with_suffix(".where").unlink(missing_ok=True)


def kept_file(scene_path: Path, folder: Path) -> Path:
    """The name a saved scene's bake is kept under between sessions (``cache_files`` adds the endings)."""
    import hashlib

    where = os.path.normcase(os.path.abspath(scene_path))
    return folder / f"kept-{hashlib.sha256(where.encode()).hexdigest()[:20]}.json"


def _first_change(orc: Path, scene) -> int | None:
    """The first frame of the bake ``orc`` that ``scene`` would simulate differently; None when all of it holds."""
    from ..core.framecache import open_reader
    from ..core.simcache import first_changed_frame
    from ..scene.scene import Scene

    end = max((f for f in open_reader(orc).frames() if f >= 0), default=0)
    return first_changed_frame(Scene.load(orc.with_suffix(".scene.json")), scene, scene.settings.fps, end=end)


def keep_frames(engine, autosave: Path | None, scene_path: Path | None) -> bool:
    """Before a saved scene is left (closed, or another one opened): put this session's bake away under the scene
    file's name, for ``restore_frames`` when it is opened again. False, touching nothing, when there is no bake, the
    scene was never saved, or the saved file simulates differently from frame 0 (the bake is of no use to it)."""
    from ..core.framecache import open_reader
    from ..scene.scene import Scene

    orc = own_cache(engine, autosave)
    if scene_path is None or orc is None or not orc.exists() or not Path(scene_path).exists():
        return False
    try:
        if max((f for f in open_reader(orc).frames() if f >= 0), default=0) < 1:
            return False  # emptied by a reset
    except _UNREADABLE:
        return False
    try:
        # a scene built from layers is compared once composed, when it is opened again
        if not json.loads(Path(scene_path).read_text("utf-8")).get("compose") \
                and _first_change(orc, Scene.load(scene_path)) == 0:
            return False
    except _UNREADABLE:
        pass  # cannot tell: keep it, a bake can take hours
    folder = autosave.parent if autosave is not None else autosave_dir()
    kept = kept_file(scene_path, folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        _release(engine, orc)
        if not adopt_cache(orc.with_suffix(".json"), kept):
            return True  # could not be moved (another drive, a locked file): left where it is, never deleted
        kept.with_suffix(".where").write_text(os.path.abspath(scene_path), "utf-8")
        orc.with_suffix(".where").unlink(missing_ok=True)
    except OSError:
        return True
    prune_kept(folder)
    return True


def restore_frames(engine, autosave: Path | None, scene_path: Path) -> dict:
    """After a saved scene is opened: bring back the bake ``keep_frames`` put away for it. Returns what the app shows
    ({"frames", "gas_frames"}), or {} when there is none or an edit made it out of date (a bake then still carries on
    from the last checkpoint before the edit)."""
    from ..core.cache import CacheRecorder

    folder = autosave.parent if autosave is not None else autosave_dir()
    for w in folder.glob("session-*.where"):
        give_back(w)  # a crash left it under that session's name
    kept = kept_file(scene_path, folder)
    if not kept.with_suffix(".orc").exists():
        return {}
    own = engine._bake_file()
    try:
        own.parent.mkdir(parents=True, exist_ok=True)
        _release(engine, own)
        if not adopt_cache(kept, own.with_suffix(".json")):
            return {}
        own.with_suffix(".where").write_text(os.path.abspath(scene_path), "utf-8")
        if _first_change(own, engine.scene) is not None:
            return {}
        engine.recorder = CacheRecorder(own, resume=True)
    except _UNREADABLE:
        return {}
    return {"frames": len(engine.recorder.frames), "gas_frames": len(engine._baked_gas_frames())}


def give_back(where: Path) -> bool:
    """A session that had a saved scene's bake open died: put the bake back under the scene's name (``where`` is the
    file ``restore_frames`` left beside it). False when it is not a dead session's, or no longer fits the scene."""
    from ..scene.scene import Scene

    try:
        if pid_alive(int(where.stem.split("-", 1)[1])):
            return False
        scene = Path(where.read_text("utf-8"))
        kept, orc = kept_file(scene, where.parent), where.with_suffix(".orc")
        if kept.with_suffix(".orc").exists() or not orc.exists() or not scene.exists():
            return False
        if not json.loads(scene.read_text("utf-8")).get("compose") and _first_change(orc, Scene.load(scene)) == 0:
            return False
        if not adopt_cache(where, kept):
            return False
        where.replace(kept.with_suffix(".where"))
    except (IndexError, *_UNREADABLE):
        return False
    return True


def prune_kept(folder: Path) -> None:
    """Delete the kept bakes of scene files that are gone (their folder is there, the file is not)."""
    import shutil

    for w in folder.glob("kept-*.where"):
        try:
            scene = Path(w.read_text("utf-8"))
            if scene.exists() or not scene.parent.is_dir():
                continue  # still used, or on a drive that is not connected now
            for f in cache_files(w):
                if f.is_dir():
                    shutil.rmtree(f, ignore_errors=True)
                else:
                    f.unlink(missing_ok=True)
            w.unlink(missing_ok=True)
        except (OSError, ValueError):
            continue


def discard(left: Leftover) -> None:
    import shutil

    left.path.unlink(missing_ok=True)
    give_back(left.path.with_suffix(".where"))  # a bake a saved scene uses is not part of what is discarded
    left.path.with_suffix(".where").unlink(missing_ok=True)
    for f in cache_files(left.path):  # its bake cache too: it can be gigabytes
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            f.unlink(missing_ok=True)
