# SPDX-License-Identifier: GPL-3.0-or-later
"""The Pose tool's live flesh in a process of its own (anatomical rig A7).

Posing a character shows its muscles, fat and skin following the controls: a one-character
``CharacterSolver`` at the crowd tier poses the body each time the controls move. That solve is about 70
small Warp kernels; run on a thread of the app it waited for Python's lock at each one while the window
drew and the engine keyed the pose, so a 45 ms pose took 0.1 to 0.4 s and a released pose up to 2 s to
show. In its own process it never waits on the app, and a crash in it never takes the app down.

``FleshProcess`` (app side) starts ``python -m orrunfx.core.liveflesh`` (the installed app:
``--liveflesh``); one process serves every character posed in a session. It holds the last ``HOLD`` bodies
built (the Pose tool's, the onion ghosts', a playblast's characters), so posing them in turn never rebuilds.
Messages are length-prefixed pickles over its stdin and stdout (``livesim._send`` / ``_recv``):

    ("build", name, package, position, flesh, device)  -> ("ok", triangles, device) or ("error", message)
    ("pose", euler, activation, key)                    -> ("mesh", points float32 (V, 3), ms) or ("error", message)
    ("quit",)                                           -> the process ends

``pose`` poses the held body ``key`` (``body_key`` of its build: (name, package, position, flesh repr, device))
with muscle ``activation`` ({muscle: 0..1}, or None).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import numpy as np

from .livesim import _recv, _send

TIER = "crowd"  # the skinned muscle and fat field, no dynamics: one step is settled
HOLD = 4  # bodies the process keeps built (least recently posed goes first)


class FleshError(RuntimeError):
    pass


class FleshProcess:
    """The worker process, shared by everything that poses flesh in this app (``shared()``). ``call`` is one
    request and its answer, under a lock, so callers on several threads never mix their messages."""

    def __init__(self, env: dict | None = None):
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.log: list[bytes] = []
        self.held: dict[tuple, np.ndarray] = {}  # the bodies the process holds -> skin triangles (oldest first)
        self.device = "cpu"

    def _start(self) -> None:
        from .commands import _worker_env

        frozen = getattr(sys, "frozen", False)
        cmd = [sys.executable, *(["--liveflesh"] if frozen else ["-m", "orrunfx.core.liveflesh"])]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     env=self.env or _worker_env())
        err = self.proc.stderr
        self.log = []
        threading.Thread(target=lambda: self.log.extend(err), name="live-flesh-log", daemon=True).start()
        self.held = {}

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def call(self, msg: tuple) -> tuple:
        """Send one request and read its answer; starts the process first if needed. A process that cannot
        start or dies raises ``FleshError`` with the end of its log (the next call starts a fresh one)."""
        with self.lock:
            return self._call(msg)

    def _call(self, msg: tuple) -> tuple:
        try:
            if not self.alive:
                self._start()
            _send(self.proc.stdin, msg)
            return _recv(self.proc.stdout)
        except Exception as e:  # noqa: BLE001 - died, could not start, or a garbled answer: all the same here
            tail = b"".join(self.log[-20:]).decode(errors="replace")[-800:]
            self.kill()
            raise FleshError(f"the live flesh process stopped ({type(e).__name__}): {tail.strip() or e}") from None

    def _build(self, build: tuple) -> tuple:
        key = body_key(*build)
        reply = self._call(("build", *build))
        if reply[0] != "ok":
            self.held.pop(key, None)
            raise FleshError(reply[1])
        _hold(self.held, key, reply[1])
        self.device = reply[2]
        return reply[1], reply[2]

    def build(self, name: str, package: str, position, flesh: dict, device: str) -> tuple:
        """Make the process hold this body (no work when it already does): (triangles, device it runs on)."""
        with self.lock:
            return self._build((name, package, tuple(position), dict(flesh), device))

    def pose(self, build: tuple, euler: dict, activation: dict | None = None) -> tuple:
        """Pose the body ``build`` = (name, package, position, flesh, device) (built first when the process does
        not hold it) with muscle ``activation``: (points, triangles, ms). One locked step, so another caller can
        never drop the body between the build and the pose."""
        key = body_key(*build)
        with self.lock:
            if key not in self.held:
                self._build(build)
            tris = self.held[key]
            _hold(self.held, key, tris)
            reply = self._call(("pose", euler, activation, key))
            if reply[0] != "mesh":
                raise FleshError(str(reply[1]))
            return reply[1], tris, float(reply[2])

    def kill(self) -> None:
        p, self.proc = self.proc, None
        self.held = {}
        if p is None:
            return
        if p.poll() is None:
            p.kill()
        p.wait()
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except OSError:
                pass

    def close(self) -> None:
        """Stop the process: politely when it is idle; a process busy (or hung) in a request is killed, which
        also frees the caller waiting on it (it reads the end of the pipe)."""
        if not self.lock.acquire(timeout=2.0):
            p = self.proc
            if p is not None and p.poll() is None:
                p.kill()
            return
        try:
            if self.alive:
                try:
                    _send(self.proc.stdin, ("quit",))
                    self.proc.wait(5)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            self.kill()
        finally:
            self.lock.release()


_SHARED: FleshProcess | None = None
_SHARED_LOCK = threading.Lock()


def shared() -> FleshProcess:
    """The app's one live flesh process (started on first use, stopped when the app exits)."""
    global _SHARED
    with _SHARED_LOCK:
        if _SHARED is None:
            import atexit

            _SHARED = FleshProcess()
            atexit.register(_SHARED.close)
        return _SHARED


def body_key(name: str, package: str, position, flesh: dict, device: str) -> tuple:
    """The key a body is held by, on both sides."""
    return (name, package, tuple(float(x) for x in position), repr(sorted(dict(flesh).items())), device)


def _hold(held: dict, key, value) -> None:
    """Most recently used last; past HOLD the oldest goes. Both sides run this on the same requests, so the
    app's list always matches what the process holds."""
    held.pop(key, None)
    held[key] = value
    while len(held) > HOLD:
        held.pop(next(iter(held)))


# ---------------------------------------------------------------------------------------------- worker side
def _build(name: str, package: str, position, flesh: dict, device: str):
    from ..scene.scene import Character, Scene
    from ..solvers.character import CharacterSolver

    scene = Scene()
    scene.characters = [Character(name, package, tier=TIER, position=tuple(position),
                                  flesh={k: v for k, v in flesh.items() if k != "mode"})]  # fmt: skip
    solver = CharacterSolver()
    solver.build(scene, device)
    return solver


def serve(inp=None, out=None) -> int:
    if out is None:
        out = os.fdopen(os.dup(1), "wb")  # the private channel to the app
        os.dup2(2, 1)  # every print (ours, Warp's) goes to stderr from now on
        sys.stdout = sys.stderr
    inp = inp or sys.stdin.buffer
    solvers: dict[tuple, object] = {}
    while True:
        try:
            msg = _recv(inp)
        except EOFError:
            return 0
        op = msg[0]
        if op == "quit":
            return 0
        try:
            if op == "build":
                name, package, position, flesh, device = msg[1:]
                key = body_key(name, package, position, flesh, device)
                solver = solvers.get(key)
                if solver is None:
                    with _scoped(device):
                        solver = _build(name, package, position, flesh, device)
                tris = np.asarray(solver.skin_mesh(key[0])[1], np.int32)
                _hold(solvers, key, solver)
                _send(out, ("ok", tris, device))
            elif op == "pose":
                euler, act, key = (*msg[1:], None, None)[:3]
                key = key if key is not None else (next(reversed(solvers)) if solvers else None)
                if key not in solvers:
                    raise RuntimeError("no body built yet")
                from ..character.core.flesh.pose import world_from_spec

                solver = solvers[key]
                _hold(solvers, key, solver)
                t0 = time.perf_counter()
                run = solver.runs[0]
                with _scoped(key[4]):
                    run.world = world_from_spec(run.ch, euler)
                    run.flesh.set_pose(run.world, act or None)
                    run.flesh.step_frame()
                    pts = np.asarray(solver.skin_mesh(key[0])[0], np.float32)
                _send(out, ("mesh", pts, 1000.0 * (time.perf_counter() - t0)))
            else:
                _send(out, ("error", f"unknown request {op!r}"))
        except Exception as e:  # noqa: BLE001 - the app shows the message; the process keeps serving
            _send(out, ("error", f"{type(e).__name__}: {e}"))


def _scoped(device: str):
    import contextlib

    if not device.startswith("cuda"):
        return contextlib.nullcontext()
    import warp as wp

    return wp.ScopedDevice(device)


if __name__ == "__main__":
    sys.exit(serve())
