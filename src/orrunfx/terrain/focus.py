# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the ground must be fine: the camera's way through the shot (docs/TERRAIN.md "Fine ground that follows the
camera").

A **way** is the camera's position, direction and view angle frame by frame, in runs: a cut starts a new run, so the
ground between two setups isn't built. As text (the Follow Camera node keeps it, so a scene file holds the whole recipe
and the node stays a pure function of its settings): ``frame x y z dx dy dz fov; ...`` with ``|`` between runs. Points
typed by hand are ``x y; x y; ...``.

``lines`` turns a way into the lines on the ground the rings are built round. Each has an offset: how many metres
farther than its distance over the ground it counts as. From a camera 100 m up nobody sees 2 cm, so its line starts at a
coarser ring; so does the spot a camera looks at from afar, less so through a long lens.
"""

from __future__ import annotations

import math

import numpy as np

COLS = 8  # frame, eye (3), direction (3), fov
WIDE = math.tan(math.radians(25.0))  # the half view angle the fine radius is meant for
JUMP = 8.0  # a step this many times the usual one is a cut (cameras without cut marks)


class FocusError(ValueError):
    pass


def dump(runs: list[np.ndarray]) -> str:
    return " | ".join("; ".join(" ".join(f"{v:.6g}" for v in row) for row in r) for r in runs)


def parse(text: str) -> list[np.ndarray]:
    """Runs of (n, 8); points typed as ``x y`` are a camera on the ground (its height and direction unknown: NaN)."""
    out = []
    for run in str(text or "").split("|"):
        rows = []
        for i, part in enumerate(p for p in run.replace("\n", ";").split(";") if p.strip()):
            try:
                v = [float(x) for x in part.replace(",", " ").split()]
            except ValueError:
                raise FocusError(f"'{part.strip()[:40]}' is not a point: write 'x y; x y'") from None
            if len(v) in (2, 3):
                v = [float(i), v[0], v[1], *[math.nan] * 5]
            if len(v) != COLS or not np.isfinite(v[:3]).all():
                raise FocusError(f"'{part.strip()[:40]}' is not a point: write 'x y; x y'")
            rows.append(v)
        if rows:
            out.append(np.array(rows, np.float64))
    return out


def camera_way(scene, until: int = 0) -> list[np.ndarray]:
    """The way of the camera a render looks through (core/render_camera.py: camera nodes, else the settings' own), split at
    cuts; [] without one. ``until``: the shot's last frame, 0 = found from the keys and cuts (:func:`_frames`)."""
    from ..core import render_camera as RC

    nodes = RC.moves(scene) and any(RC.camera_of(scene, f) for f in (0, *RC.cut_frames(scene)))
    if not nodes and getattr(scene.render, "camera", None) is None:
        return []
    f0, f1 = _frames(scene, until, nodes)
    paths: dict = {}  # solved once a camera, not once a frame

    def at(f: int):
        use = RC.camera_of(scene, f) if nodes else ""
        if not use:
            return RC.camera_at(scene, f, "")
        if use not in paths:
            from ..camera import solve

            paths[use] = solve.path(scene, use, f1)
        return paths[use].at(f)

    rows = []
    for f in range(f0, f1 + 1):
        cam = at(f)
        if cam is None:
            continue
        eye, to = np.asarray(cam["eye"], float), np.asarray(cam["target"], float)
        d = (to - eye) / max(float(np.linalg.norm(to - eye)), 1e-9)
        rows.append([f, *eye, *d, float(cam.get("fov", 40.0))])
    if not rows:
        return []
    R = np.array(rows)
    cuts = {*_cuts(R), *(int(i) for i in np.searchsorted(R[:, 0], RC.cut_frames(scene)) if 0 < i < len(R))}
    return [_thin(r) for r in np.split(R, sorted(cuts))]


LONG = 250  # frames read of a camera that moves by itself (an orbit, a rig), when nothing says how long the shot is


def _frames(scene, until: int, nodes: bool) -> tuple[int, int]:
    """First and last frame of the shot: the keys and cuts there are, or :data:`LONG` for camera nodes that move without."""
    from ..core import render_camera as RC

    if not RC.moves(scene):
        return 1, 1
    a = getattr(scene, "anim", None) or {}
    at = [k[0] if not isinstance(k, dict) else k.get("frame", k.get("f", 1)) for st in (a, *(a.get("layers") or []))
          for p in RC.PATHS for k in (st.get("channels") or {}).get(p, [])]
    if nodes:
        from ..camera import solve

        used = set()
        for f in (0, *RC.cut_frames(scene)):
            if use := RC.camera_of(scene, f):
                used |= set(solve._upstream(scene.graph, use)["nodes"])
        chans = [c for k in used for c in (scene.graph["nodes"][k].get("anim") or {}).values()]
        keys = [k[0] for c in chans if isinstance(c, list) for k in c]
        at += [*keys, *RC.cut_frames(scene)]
        if not keys:
            at += [1, LONG]
    if not at:
        return 1, max(until, 1)
    f0 = int(math.floor(min(at)))
    return f0, max(until or int(math.ceil(max(at))), f0)


def _cuts(R: np.ndarray) -> list[int]:
    if len(R) < 3:
        return []
    step = np.linalg.norm(np.diff(R[:, 1:4], axis=0), axis=1)
    usual = max(float(np.median(step)), 0.02)
    return [int(i) + 1 for i in np.nonzero(step > JUMP * usual + 0.5)[0]]


def _thin(R: np.ndarray, far: float = 0.05) -> np.ndarray:
    """The run without the frames a straight line between its neighbours already gives to ``far`` metres (and as much
    in direction): a pan over 500 frames is a few points."""
    keep = np.zeros(len(R), bool)
    keep[[0, -1]] = True
    todo = [(0, len(R) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        t = ((R[a + 1:b, 0] - R[a, 0]) / (R[b, 0] - R[a, 0]))[:, None]
        e = np.abs(R[a + 1:b, 1:7] - (R[a, 1:7] * (1 - t) + R[b, 1:7] * t)).max(1)
        zoom = np.abs(R[a + 1:b, 7] - (R[a, 7] * (1 - t[:, 0]) + R[b, 7] * t[:, 0])) * 0.05  # a degree of lens counts as 5 cm
        e = np.maximum(e, zoom)
        i = int(e.argmax())
        if e[i] > far:
            keep[a + 1 + i] = True
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return R[keep]


def stretch(runs: list[np.ndarray], frame: float, length: int, ahead: float = 0.0) -> list[np.ndarray]:
    """The part of the way round ``frame``: the stretch of ``length`` frames it is in plus a quarter, and at least
    ``ahead`` metres of the way, on both sides. The ground ahead is there before the camera is, it is the same for every
    frame of the stretch, and where it ends is ``ahead`` metres from the camera or more when the stretch changes."""
    if length <= 0 or not runs:
        return runs
    first = min(r[0, 0] for r in runs)
    k = math.floor((frame - first) / length)
    a, b = first + (k - 0.25) * length, first + (k + 1.25) * length
    out = []
    for r in runs:
        lo, hi = max(_walk(r, first + k * length, -ahead, a), r[0, 0]), min(_walk(r, first + (k + 1) * length, ahead, b), r[-1, 0])
        if lo > hi:
            continue
        f = np.unique(np.concatenate([[lo, hi], r[(r[:, 0] > lo) & (r[:, 0] < hi), 0]]))
        out.append(np.stack([np.interp(f, r[:, 0], r[:, c]) if c else f for c in range(COLS)], 1))
    return out or [runs[-1][-1:]] if frame > first else out or [runs[0][:1]]


def _walk(r: np.ndarray, frame: float, metres: float, least: float) -> float:
    """The frame ``metres`` along the run from ``frame`` (back when negative), or ``least`` when that is farther off."""
    if not metres or not r[0, 0] <= frame <= r[-1, 0]:
        return least
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.nan_to_num(r[:, 1:4]), axis=0), axis=1))])
    want = float(np.interp(frame, r[:, 0], s)) + metres
    if metres < 0:
        return min(least, float(r[max(int(np.searchsorted(s, want, side="right")) - 1, 0), 0]))
    return max(least, float(r[min(int(np.searchsorted(s, want)), len(r) - 1), 0]))


def _offset(dist: float, fov: float, radius: float) -> float:
    zoom = 1.0 if not math.isfinite(fov) else math.tan(math.radians(min(max(fov, 1.0), 170.0)) / 2) / WIDE
    return max(dist * zoom - radius, 0.0)


def lines(runs: list[np.ndarray], height, radius: float, look_at: bool = True, far: float = 2000.0) -> list[tuple[np.ndarray, float]]:
    """[(points (n, 2), offset)] on the ground. ``height(x, y)`` reads the terrain."""
    out = []
    for r in runs:
        h = height(r[:, 1], r[:, 2])
        up = np.where(np.isfinite(r[:, 3]), r[:, 3] - h, 0.0)
        out.append((r[:, 1:3], _offset(float(np.abs(up).min()), float("nan"), radius)))
        if not look_at or not np.isfinite(r[:, 4]).all():
            continue
        hit, dist = _look(r, height, far)
        run: list[int] = []
        for i in range(len(r) + 1):  # frames that see the ground, together while they do
            if i < len(r) and np.isfinite(dist[i]):
                run.append(i)
                continue
            if run:
                near = float(dist[run].min())
                if near > 0.5 * radius:  # else the ground under the camera is that ground
                    out.append((hit[run], _offset(near, float(r[run, 7].min()), radius)))
            run = []
    return out


def _look(r: np.ndarray, height, far: float) -> tuple[np.ndarray, np.ndarray]:
    """Where each frame's view centre meets the ground (n, 2) and how far that is (inf: it doesn't)."""
    s = np.concatenate([[0.0], np.geomspace(0.25, far, 160)])
    X, Y, Z = (r[:, 1 + a, None] + s * r[:, 4 + a, None] for a in range(3))
    under = Z < height(X.ravel(), Y.ravel()).reshape(X.shape)
    dist = np.where(under.any(1), s[under.argmax(1)], np.inf)
    dist[under[:, 0]] = np.inf  # the camera itself is in the ground
    d = np.where(np.isfinite(dist), dist, 0.0)[:, None]
    return r[:, 1:3] + d * r[:, 4:6], dist
