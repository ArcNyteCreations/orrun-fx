# SPDX-License-Identifier: GPL-3.0-or-later
"""Interactive simulation in its own process, so a solver crash or running out of memory while the artist
plays a sim never takes the app (and the open scene) down with it.

``SimProcess`` (app side) starts ``python -m orrunfx.core.livesim`` (the installed app: ``--livesim``), sends it
the scene, and steps it frame by frame. Each frame comes back as a viewport ``Snapshot`` (plain numpy arrays,
app/snapshot.py). When the process dies, ``step`` raises ``SimCrashed`` with the last frame it reached, and
``restart`` starts a fresh process that, with a frame cache, carries on from the cache's last checkpoint.

Messages are length-prefixed pickles over the process's stdin and stdout; the worker moves Python's and the
solvers' own prints to stderr first, so nothing else lands in the stream. Requests are tuples:

    ("load", scene_dict, cache_path or None, rss_limit, reserve, checkpoint_seconds)
                              -> ("ok", snapshot); again for another scene in the same process
    ("unload",)               -> ("ok", None), after a last checkpoint when recording; the cache file is closed
    ("step", frames)          -> one ("frame", snapshot) per frame, then ("ok", stats)
                                 or ("stopped", reason, stats) when the memory guard stops it after a checkpoint
    ("reset",)                -> ("ok", snapshot)
    ("snapshot",)             -> ("ok", snapshot)
    ("call", name, kwargs)    -> ("ok", result): any Engine command (get_scene_stats, export_cache, ...)
    ("quit",)                 -> ("ok", None), after a last checkpoint when recording

Any failure the worker survives comes back as ("error", message).
"""

from __future__ import annotations

import gc
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from typing import Any, BinaryIO

import numpy as np

_LEN = struct.Struct("<Q")


class SimCrashed(RuntimeError):
    """The simulation process died. ``frame`` is the last frame it sent; ``exit_code`` and ``log`` say how."""

    def __init__(self, frame: int, exit_code: int | None, log: str):
        super().__init__(f"the simulation process stopped at frame {frame} (exit code {exit_code})")
        self.frame, self.exit_code, self.log = frame, exit_code, log


class SimError(RuntimeError):
    """The simulation refused or failed a request; the process is still running."""


def _send(f: BinaryIO, msg: Any) -> None:
    data = pickle.dumps(msg, protocol=5)
    f.write(_LEN.pack(len(data)) + data)
    f.flush()


def _recv(f: BinaryIO) -> Any:
    head = f.read(_LEN.size)
    if len(head) < _LEN.size:
        raise EOFError
    n = _LEN.unpack(head)[0]
    data = f.read(n)
    if len(data) < n:
        raise EOFError
    return pickle.loads(data)  # noqa: S301 - our own child process, over its private pipe


# -- frames through shared memory ------------------------------------------------------------------------
# A frame's big arrays (fluid points, meshes) skip the pipe: the worker copies them into a ring of slots in
# shared memory and sends only the small rest. The app copies them out and marks the frame consumed in the
# ring's header, and the worker never writes a slot the app has not read yet.
SLOTS = 4
INLINE = int(os.environ.get("ORRUNFX_LIVESIM_INLINE", 1 << 16))  # smaller arrays go through the pipe
_HEADER = 64


def _attach(name: str) -> shared_memory.SharedMemory:
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python 3.13+: the worker owns it
    except TypeError:  # older Python: stop the resource tracker from unlinking the worker's block
        shm = shared_memory.SharedMemory(name=name)
        try:
            from multiprocessing import resource_tracker

            resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
        return shm


class _Ring:
    """Worker side: SLOTS slots of shared memory, regrown (under a new name) when a frame outgrows them."""

    def __init__(self):
        self.shm: shared_memory.SharedMemory | None = None
        self.slot = 0
        self.seq = 0
        self.parent = os.getppid()

    def pack(self, obj) -> tuple:
        bufs: list = []
        data = pickle.dumps(obj, protocol=5, buffer_callback=lambda b: b.raw().nbytes < INLINE or bufs.append(b))
        if not bufs:
            return data, None
        raws = [b.raw() for b in bufs]
        need = sum(r.nbytes for r in raws)
        if self.shm is None or need > self.slot:
            self.close()
            self.slot = max(1 << 20, int(need * 1.25) + 4095 & ~4095)
            self.shm = shared_memory.SharedMemory(create=True, size=_HEADER + SLOTS * self.slot)
            self._consumed()[0] = self.seq  # every earlier frame went through the old block
        seq, self.seq = self.seq, self.seq + 1
        done = self._consumed()
        while seq - int(done[0]) >= SLOTS:  # the app has not read the frame this slot held
            if os.getppid() != self.parent:  # the app is gone: nobody will read it
                self.close()
                os._exit(0)
            time.sleep(0.0005)
        base = _HEADER + (seq % SLOTS) * self.slot
        spans, off = [], base
        for r in raws:
            self.shm.buf[off:off + r.nbytes] = r.cast("B")
            spans.append((off, r.nbytes))
            off += r.nbytes
        return data, (self.shm.name, seq, spans)

    def _consumed(self) -> np.ndarray:
        return np.ndarray((1,), np.int64, buffer=self.shm.buf)

    def close(self) -> None:
        if self.shm is not None:
            self.shm.close()
            self.shm.unlink()
            self.shm = None


class _Reader:
    """App side: attaches to the worker's ring and copies each frame out of it."""

    def __init__(self):
        self.shm: shared_memory.SharedMemory | None = None

    def unpack(self, data: bytes, ref):
        if ref is None:
            return pickle.loads(data)  # noqa: S301 - our own child process
        name, seq, spans = ref
        if self.shm is None or self.shm.name.lstrip("/") != name.lstrip("/"):
            self.close()
            self.shm = _attach(name)
        bufs = [bytearray(self.shm.buf[o:o + n]) for o, n in spans]
        np.ndarray((1,), np.int64, buffer=self.shm.buf)[0] = seq + 1  # the slot may be written again
        return pickle.loads(data, buffers=bufs)  # noqa: S301

    def close(self) -> None:
        if self.shm is not None:
            try:
                self.shm.close()
            except BufferError:
                pass
            self.shm = None


# -- app side --------------------------------------------------------------------------------------------
class SimProcess:
    """One simulation running in a child process.

    >>> sim = SimProcess(engine.scene, cache="shot.orc")
    >>> for snap in sim.step(24): viewport.show(snap)
    """

    def __init__(self, scene, cache: str | os.PathLike | None = None, rss_limit: int | None = None,
                 reserve: int | None = None, checkpoint_seconds: float | None = None, env: dict | None = None):
        self.scene_dict = scene.to_dict() if hasattr(scene, "to_dict") else dict(scene)
        self.cache = os.fspath(cache) if cache is not None else None
        self.rss_limit, self.reserve, self.checkpoint_seconds = rss_limit, reserve, checkpoint_seconds
        self.env = env
        self.frame = 0
        self.proc: subprocess.Popen | None = None
        self._log: deque[bytes] = deque(maxlen=200)  # the process now lasts the session: keep only the tail
        self._frames = _Reader()
        self.snapshot = self.start()

    # -- lifetime
    def start(self):
        """Start the process and build the scene in it; returns the first snapshot (frame 0, or the frame a
        frame cache's checkpoint carries on from)."""
        from .commands import _worker_env

        cmd = [sys.executable, *(["--livesim"] if getattr(sys, "frozen", False) else ["-m", "orrunfx.core.livesim"])]
        self._log = deque(maxlen=200)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     env=self.env or _worker_env())
        err = self.proc.stderr
        threading.Thread(target=lambda: self._log.extend(err), daemon=True).start()
        try:
            return self._load()
        except BaseException:
            self.kill()  # a scene the sim refuses (empty, unstable) must not leave a process behind
            raise

    def load(self, scene, cache: str | os.PathLike | None = None):
        """Build another scene in this same process, from frame 0 or the frame cache's last checkpoint. Far
        quicker than a new process (no start-up, the shaders already loaded): an edit while playing
        sent one per edit, and a new process each time took seconds (ui-stress, December 2026). Raises
        SimError when the sim refuses the scene; the process then holds no scene until the next load."""
        self.scene_dict, self.frame, self.stopped = None, 0, None  # until it is built, no scene matches this process
        scene_dict = scene.to_dict() if hasattr(scene, "to_dict") else dict(scene)
        self.cache = os.fspath(cache) if cache is not None else None
        self.snapshot = self._load(scene_dict)
        self.scene_dict = scene_dict
        return self.snapshot

    def unload(self) -> None:
        """Drop the scene, after a last checkpoint when recording, and close its frame cache (the app may use the
        file again). The process stays, ready for ``load``."""
        self._request(("unload",))

    def _load(self, scene_dict: dict | None = None):
        snap = self._request(("load", self.scene_dict if scene_dict is None else scene_dict, self.cache,
                              self.rss_limit, self.reserve, self.checkpoint_seconds))
        self.frame, self.stopped = snap.frame, None
        return snap

    def restart(self):
        """A fresh process after a crash (or to clear GPU state); with a frame cache it carries on from the
        cache's last checkpoint, otherwise from frame 0."""
        self.kill()
        if self.scene_dict is None:  # the last scene was refused: nothing to carry on
            raise SimError("no scene is loaded")
        self.snapshot = self.start()
        return self.snapshot

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self, timeout: float = 30.0) -> None:
        """Stop the process cleanly (a last checkpoint when recording)."""
        if self.alive:
            try:
                self._request(("quit",))
                self.proc.wait(timeout)
            except (SimCrashed, SimError, subprocess.TimeoutExpired):
                pass
        self.kill()

    def kill(self) -> None:
        self._frames.close()
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            for f in (self.proc.stdin, self.proc.stdout):
                try:
                    f.close()
                except OSError:
                    pass
            self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- work
    def step(self, frames: int = 1, on_frame=None) -> list:
        """Step ``frames`` frames. Each frame's snapshot goes to ``on_frame`` as it arrives; returns the snapshots.
        Raises SimCrashed when the process dies, SimError when the sim refuses (unstable, bad scene)."""
        if not self.alive:
            raise SimCrashed(self.frame, self.proc.returncode if self.proc else None, self.log)
        self.stopped = None
        _send(self.proc.stdin, ("step", int(frames)))
        out = []
        while True:
            msg = self._read()
            if msg[0] == "frame":
                snap = self._frames.unpack(msg[1], msg[2])
                self.frame, self.snapshot = snap.frame, snap
                out.append(snap)
                if on_frame is not None:
                    on_frame(snap)
            elif msg[0] == "ok":
                return out
            elif msg[0] == "stopped":
                self.stopped = msg[1]
                return out
            else:
                raise SimError(msg[1])

    stopped: str | None = None  # why the memory guard stopped the last step, if it did

    def reset(self):
        self.snapshot = self._request(("reset",))
        self.frame = self.snapshot.frame
        return self.snapshot

    def call(self, name: str, **kwargs):
        """Run an Engine command in the simulation process."""
        return self._request(("call", name, kwargs))

    @property
    def log(self) -> str:
        return b"".join(list(self._log)[-40:]).decode("utf-8", "replace")[-4000:]

    def _request(self, msg):
        if not self.alive:
            raise SimCrashed(self.frame, self.proc.returncode if self.proc else None, self.log)
        try:
            _send(self.proc.stdin, msg)
        except (BrokenPipeError, OSError):
            self._crashed()
        reply = self._read()
        if reply[0] == "ok":
            return reply[1]
        raise SimError(reply[1])

    def _read(self):
        try:
            return _recv(self.proc.stdout)
        except (EOFError, OSError, pickle.UnpicklingError):
            self._crashed()

    def _crashed(self):
        code = self.proc.wait() if self.proc is not None else None
        time.sleep(0.05)  # let the stderr reader catch the last lines
        raise SimCrashed(self.frame, code, self.log)


# -- the simulation process ------------------------------------------------------------------------------
def serve(inp: BinaryIO | None = None, out: BinaryIO | None = None) -> int:
    if out is None:
        out = os.fdopen(os.dup(1), "wb")  # the private channel to the app
        os.dup2(2, 1)  # every print (ours, a library's, a solver's) goes to stderr from now on
        sys.stdout = sys.stderr
    inp = inp or sys.stdin.buffer

    from .snapshot import snapshot
    from . import commands as C
    from .cache import CacheRecorder
    from .memguard import MemoryGuard

    crash_at = int(os.environ.get("ORRUNFX_TEST_CRASH_AT", "-1"))  # tests: die hard at this frame
    e: C.Engine | None = None
    guard = None
    ring = _Ring()
    try:
        return _serve(inp, out, e, guard, ring, crash_at, snapshot, C, CacheRecorder, MemoryGuard)
    finally:
        ring.close()


def _serve(inp, out, e, guard, ring, crash_at, snapshot, C, CacheRecorder, MemoryGuard) -> int:
    import faulthandler

    # A request still running after this many seconds writes every thread's stack to stderr (the app's log of
    # this process), so a frame that never ends says where it is stuck. 0: off.
    stacks = float(os.environ.get("ORRUNFX_LIVESIM_STACKS", "0") or 0)
    while True:
        try:
            msg = _recv(inp)
        except EOFError:
            return 0  # the app went away
        if stacks > 0:
            faulthandler.dump_traceback_later(stacks, repeat=True)
        try:
            kind = msg[0]
            if kind == "load":
                _, scene, cache, rss_limit, reserve, every = msg
                _unload(e)  # a scene before this one: its cache file is finished and closed
                e = guard = None  # a scene the sim refuses leaves none behind
                gc.collect()  # the old scene's arrays go before the new one takes memory
                if every is not None:
                    C.CHECKPOINT_SECONDS = float(every)
                elif os.environ.get("ORRUNFX_CHECKPOINT_SECONDS"):
                    C.CHECKPOINT_SECONDS = float(os.environ["ORRUNFX_CHECKPOINT_SECONDS"])
                new = C.Engine(C.scene_from_data(scene))
                try:
                    if cache:
                        new.recorder = CacheRecorder(cache, resume=True)
                        new._resume_recording = True  # carry on from the cache's last checkpoint
                    new.build()
                except BaseException:
                    if new.recorder is not None:
                        new.recorder.close()  # the app may open the file again
                    raise
                e = new
                guard = MemoryGuard(reserve=reserve, rss_limit=rss_limit, adapter=e.sim.adapter)
                _send(out, ("ok", snapshot(e)))
            elif kind == "unload":
                _unload(e)
                e = guard = None
                gc.collect()
                _send(out, ("ok", None))
            elif kind == "step":
                eng, stopped = _loaded(e), None
                for _ in range(int(msg[1])):
                    t0 = time.perf_counter()
                    eng.step(1)
                    if eng.sim.frame == crash_at:
                        os.abort()  # like a segfault in a solver: no cleanup runs
                    _send(out, ("frame", *ring.pack(snapshot(eng, (time.perf_counter() - t0) * 1000.0))))
                    stopped = guard.check() if guard is not None else None
                    if stopped is not None:
                        if eng.recorder is not None:
                            eng.recorder.record(eng.sim, checkpoint=True)  # a restart carries on from here
                        break
                stats = eng.get_scene_stats()
                _send(out, ("stopped", stopped, stats) if stopped else ("ok", stats))
            elif kind == "reset":
                eng = _loaded(e)
                eng.reset()
                _send(out, ("ok", snapshot(eng)))
            elif kind == "snapshot":
                _send(out, ("ok", snapshot(_loaded(e))))
            elif kind == "call":
                _send(out, ("ok", getattr(_loaded(e), msg[1])(**msg[2])))
            elif kind == "quit":
                _unload(e)
                _send(out, ("ok", None))
                return 0
            else:
                _send(out, ("error", f"unknown request {kind!r}"))
        except Exception as ex:  # noqa: BLE001 - reported to the app, which stays up
            _send(out, ("error", str(ex) if type(ex).__name__ == "CommandError" and str(ex) else f"{type(ex).__name__}: {ex}"))  # (a refusal is a sentence)
        finally:
            if stacks > 0:
                faulthandler.cancel_dump_traceback_later()


def _loaded(e):
    """The loaded scene's engine; a refused or unloaded scene leaves none, and the request is refused."""
    if e is None:
        raise RuntimeError("no scene is loaded")
    return e


def _unload(e) -> None:
    """A last checkpoint into the scene's frame cache when recording, then the file is closed."""
    if e is not None and e.recorder is not None:
        if e.sim is not None and e.recorder.path is not None:
            e.recorder.record(e.sim, checkpoint=True)
        e.recorder.close()
        e.recorder = None


if __name__ == "__main__":
    sys.exit(serve())
