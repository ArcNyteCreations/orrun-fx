# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate A7 "drag a control" end to end, as the app runs it (docs/characters/anatomical-rig.md, "Drag speed").

``splatchar.rig.drag_gate`` times the IK, the reach colours and the flesh solve inside one process. The app
does more per mouse move: the flesh is posed in the live flesh process (``core.liveflesh``, so its time
includes the pipe), and the posed skin is drawn. This bench times every part on one device:

* ``ik_ms``, ``reach_ms``: the Pose tool's update on the UI thread (``control.solve`` with ``DRAG_ITERS``,
  ``control.reach``);
* ``flesh_ms``: one ``pose`` round trip to the live flesh process (send, pose, mesh back);
* ``draw_ms``: the body drawn with the viewport's own buffers and mesh shader (``gl_body.BodyBuffers``, normals
  and upload included) into a 1920 x 1080, 4x multisampled target, finished on the GPU (``glFinish``);
* ``total_ms`` = all four: the time until a mouse move shows on screen. ``ui_ms`` = IK + reach + draw is what
  the UI thread itself spends (the flesh runs beside it).

    PYOPENGL_PLATFORM=egl python -m orrunfx.app.drag_bench --device cuda:0 --json drag_bench.json

Without an OpenGL context (no EGL) the draw is reported as not measured, never guessed. On GitHub Actions the
numbers are also printed as ``::notice::`` lines, so a GPU pod's run shows them on the run's page.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

GATE_MS = 16.0
WIDTH, HEIGHT, SAMPLES = 1920, 1080, 4


class _Target:
    """A multisampled colour + view-normal + depth target like the viewport's solid pass (gl_solid)."""

    def __init__(self, w: int, h: int, samples: int):
        from OpenGL import GL

        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        self.rbs = GL.glGenRenderbuffers(3)
        for i, (fmt, att) in enumerate(((GL.GL_RGBA8, GL.GL_COLOR_ATTACHMENT0),
                                        (GL.GL_RGBA16F, GL.GL_COLOR_ATTACHMENT1),
                                        (GL.GL_DEPTH_COMPONENT24, GL.GL_DEPTH_ATTACHMENT))):  # fmt: skip
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.rbs[i])
            GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, fmt, w, h)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, att, GL.GL_RENDERBUFFER, self.rbs[i])
        GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("the multisampled target is incomplete")
        GL.glViewport(0, 0, w, h)


class BodyDraw:
    """Draws one posed body the way ``GLViewport._draw_characters`` does, in a headless context."""

    def __init__(self, width: int = WIDTH, height: int = HEIGHT, samples: int = SAMPLES):
        from OpenGL import GL

        from .gl_body import BodyBuffers, egl_context
        from .gl_viewport import _MESH_FS, _MESH_VS, _compile, look_at, perspective

        self.dpy, self.ctx, self.vendor = egl_context()
        self.target = _Target(width, height, samples)
        self.prog = _compile(_MESH_VS, _MESH_FS)
        self.buffers = BodyBuffers()
        self.aspect = width / height
        self._look_at, self._perspective = look_at, perspective
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_MULTISAMPLE)

    def frame_on(self, points: np.ndarray) -> None:
        lo, hi = points.min(0), points.max(0)
        c, r = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
        eye = c + np.array([0.0, -2.6 * r, 0.4 * r])
        self.eye = eye.astype(np.float32)
        self.vp = (self._perspective(40.0, self.aspect, 0.01, 100.0) @ self._look_at(eye, c)).astype(np.float32)

    def draw(self, name: str, mesh: dict) -> float:
        """Clear, draw the body, finish: milliseconds (normals and upload included)."""
        from OpenGL import GL

        p = self.prog
        t0 = time.perf_counter()
        GL.glClearColor(0.16, 0.16, 0.17, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glUseProgram(p)
        for name_, m in (("viewProj", self.vp), ("model", np.eye(4, dtype=np.float32))):
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(p, name_), 1, GL.GL_TRUE, m)
        GL.glUniformMatrix3fv(GL.glGetUniformLocation(p, "viewRot"), 1, GL.GL_TRUE, np.eye(3, dtype=np.float32))
        GL.glUniform3f(GL.glGetUniformLocation(p, "eye"), *self.eye)
        GL.glUniform3f(GL.glGetUniformLocation(p, "light"), 0.4, -0.6, 0.7)
        GL.glUniform3f(GL.glGetUniformLocation(p, "base"), 0.72, 0.7, 0.66)
        n = self.buffers.bind(name, mesh)
        GL.glDrawElements(GL.GL_TRIANGLES, n, GL.GL_UNSIGNED_INT, None)
        GL.glFinish()
        return 1000.0 * (time.perf_counter() - t0)


def _human_package(where: str) -> str:
    from splatchar.full_body import zanatomy_body
    from splatchar.package import publish

    return str(publish(zanatomy_body(), where, note="drag bench").path)


def drag_bench(device: str = "cpu", steps: int = 40, warm: int = 5, package: str | None = None,
               draw: bool = True) -> dict:  # fmt: skip
    """Time ``steps`` drag updates of the full human's hand on ``device``; per-part medians in ms."""
    steps = max(1, int(steps))
    from splatchar.rig import control
    from splatchar.rig.drag_gate import DRAG_ITERS, _hand

    from ..core.liveflesh import FleshProcess
    from ..solvers.character import rig_limits

    tmp = None
    if package is None:
        tmp = tempfile.TemporaryDirectory()
        package = _human_package(tmp.name)
    lim = rig_limits(package)  # the limits the Pose tool uses (shared cache)
    if lim is None:
        raise RuntimeError(f"cannot read the character package {package}")
    out: dict = {"device": device, "joints": lim.J, "dofs": lim.D, "gate_ms": GATE_MS}
    painter, why = None, None
    if draw:
        try:
            painter = BodyDraw()
            out["gl"] = painter.vendor
        except Exception as e:  # noqa: BLE001 - no GL here: the draw is not measured, the rest still is
            why = f"{type(e).__name__}: {e}"
    proc = FleshProcess()
    try:
        build = ("bench", package, (0.0, 0.0, 0.0), {}, device)
        tris, ran_on = proc.build(*build)
        out["flesh_device"] = ran_on
        hand = _hand(lim)
        q = np.zeros(lim.D)
        _, tr = lim.world(q[None])
        start = tr[0, lim.sk.index(hand)].copy()
        parts: dict[str, list[float]] = {k: [] for k in ("ik_ms", "reach_ms", "flesh_ms", "draw_ms")}
        for i in range(warm + steps):
            a = 2.0 * np.pi * i / max(steps, 1)
            target = start + 0.12 * np.array([0.0, -np.sin(a), 1.0 - np.cos(a)])
            t0 = time.perf_counter()
            q = control.solve(lim, [control.Goal(hand, tuple(target), chain=2)], q, iters=DRAG_ITERS, starts=0).q
            t1 = time.perf_counter()
            control.reach(lim, q)
            t2 = time.perf_counter()
            pts, tris, _ms = proc.pose(build, control.euler_of(lim, q))
            t3 = time.perf_counter()
            mesh = {"points": pts, "triangles": tris}
            d = None
            if painter is not None:
                if i == 0:
                    painter.frame_on(pts)
                d = painter.draw("bench", mesh)
            if i >= warm:
                parts["ik_ms"].append(1000.0 * (t1 - t0))
                parts["reach_ms"].append(1000.0 * (t2 - t1))
                parts["flesh_ms"].append(1000.0 * (t3 - t2))
                if d is not None:
                    parts["draw_ms"].append(d)
        out["control"] = hand
        out["skin_points"], out["skin_triangles"] = len(pts), len(tris)
    finally:
        proc.close()
        if tmp is not None:
            tmp.cleanup()
    for k, v in parts.items():
        out[k] = round(float(np.median(v)), 2) if v else None
    if painter is not None:
        # a paint that draws the same pose again (orbit, highlight, second pass) uploads nothing now
        again = [painter.draw("bench", mesh) for _ in range(10)]
        out["redraw_ms"] = round(float(np.median(again)), 2)
        out["uploads"] = painter.buffers.uploads
    else:
        out["draw_ms"], out["draw_unmeasured"] = None, why
    draw_ms = out["draw_ms"] or 0.0
    out["ui_ms"] = round(out["ik_ms"] + out["reach_ms"] + draw_ms, 2)
    out["total_ms"] = round(out["ik_ms"] + out["reach_ms"] + out["flesh_ms"] + draw_ms, 2)
    soft = any(w in (out.get("gl") or "").lower() for w in ("llvmpipe", "softpipe", "swrast", "software"))
    out["gl_software"] = soft  # a CPU rasteriser: the draw time says nothing about a GPU
    out["passed"] = out["draw_ms"] is not None and not soft and out["total_ms"] < GATE_MS
    return out


def notices(r: dict) -> list[str]:
    """The result as GitHub ``::notice::`` lines (one summary, one per part)."""
    verdict = ("PASSED" if r["passed"] else "draw not measured" if r.get("draw_ms") is None else
               "software OpenGL, draw not representative" if r.get("gl_software") else "MISSED")  # fmt: skip
    head = (f"::notice title=A7 drag gate ({r['device']})::{verdict}: {r['total_ms']} ms per mouse move "
            f"(gate {r['gate_ms']}); UI thread {r['ui_ms']} ms")
    parts = ", ".join(f"{k[:-3]} {r[k]}" for k in ("ik_ms", "reach_ms", "flesh_ms", "draw_ms", "redraw_ms")
                      if r.get(k) is not None)  # fmt: skip
    body = (f"::notice title=A7 drag parts (ms)::{parts}; skin {r.get('skin_points')} points / "
            f"{r.get('skin_triangles')} triangles; GL {r.get('gl') or r.get('draw_unmeasured')}")
    return [head, body]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--json", help="write the result here")
    ap.add_argument("--no-draw", action="store_true")
    a = ap.parse_args(argv)
    if not a.no_draw and "OpenGL" not in sys.modules:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    r = drag_bench(a.device, a.steps, a.warm, draw=not a.no_draw)
    print(json.dumps(r, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)
    if os.environ.get("GITHUB_ACTIONS"):
        for line in notices(r):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
