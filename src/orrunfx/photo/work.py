# SPDX-License-Identifier: GPL-3.0-or-later
"""The slow parts of the photo commands, each a function of plain data. Answers are remembered for a while, so the Photo window can have
one worked out beside the app and then send the command, which finds it done."""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import land as L
from . import models, outline
from .lens import PhotoCamera
from .solve import Found, Known, Shore, solve, to_land

KEPT = 12
MOST_POINTS = 400_000  # in one outline, about 5 MB in the scene file
_DONE: OrderedDict = OrderedDict()
_LOCK = threading.Lock()


def _once(kind: str, key, make):
    k = f"{kind} {json.dumps(key, sort_keys=True, default=float)}"
    with _LOCK:
        if k in _DONE:
            _DONE.move_to_end(k)
            return _DONE[k]
    got = make()
    with _LOCK:
        _DONE[k] = got
        while len(_DONE) > KEPT:
            _DONE.popitem(last=False)
    return got


def stamp(path: str) -> list:
    """What tells one state of a file from another."""
    s = Path(path).stat()
    return [str(Path(path).resolve()), s.st_size, s.st_mtime_ns]


def picture(path: str) -> np.ndarray:
    return _once("picture", stamp(path), lambda: outline.read(path))


def nearness(path: str) -> np.ndarray:
    return _once("near", stamp(path), lambda: models.nearness(picture(path)))


def sky(path: str) -> np.ndarray:
    return _once("sky", stamp(path), lambda: models.sky(picture(path), str(stamp(path))))


def mask_of(rings, size: tuple[int, int]) -> np.ndarray:
    """An outline kept as rings (pixels) as a soft mask of the photo: each pixel holds how much of it is inside."""
    return outline.filled(rings, (size[1], size[0]))


def rings_of(mask: np.ndarray, smallest: float) -> list:
    """The mask's outlines in pixels, rounded to a twentieth, ready for the scene file."""
    rs = outline.rings(mask, 0.5, smallest, 0.1)
    if (n := sum(map(len, rs))) > MOST_POINTS:
        raise ValueError(f"this outline is too ragged to keep ({n:,} points): raise the smallest patch, or lower the range")
    return [(np.round((r + 0.5) * 20) / 20).tolist() for r in rs]


def cut_out(mask: np.ndarray, cuts: list) -> np.ndarray:
    """``mask`` without ``cuts``, and without the slivers left along the edge of one and in the gap between two: outlines of neighbours
    never quite meet."""
    from scipy.ndimage import distance_transform_edt as far

    wide = mask.shape[1]
    edge, gap = max(3.0, 0.004 * wide), max(6.0, 0.012 * wide)
    m = mask * (1.0 - np.stack(cuts).max(axis=0))
    off = np.sort(np.stack([far(c <= 0.5) if (c > 0.5).any() else np.full(mask.shape, np.inf) for c in cuts]), axis=0)
    clear = off[0] > edge
    if len(cuts) > 1:
        clear &= off[1] > gap
    core = (m > 0.5) & clear
    if not core.any():
        return np.zeros_like(m)
    return m * (far(~core) <= 1.5 * np.where(clear | (len(cuts) < 2), edge, gap))  # what hangs on to something bigger stays


def trace(path: str, how: dict) -> tuple[list, float | None]:
    """The rings (pixels) of what ``how`` asks for, and how sure the network was (None for a colour). ``how``: clicks [[x, y, add]], box,
    size; or like = True for everything of the clicked colours, within ``reach``; ``smallest`` in pixels, and without the
    sky unless a click is in it; ``without``: rings to cut out."""

    def make():
        rgb = picture(path)
        clicks = [(float(x), float(y), bool(on)) for x, y, on in how.get("clicks", ())]
        if how.get("like"):
            m = outline.same_colour(rgb, [c[:2] for c in clicks if c[2]], [c[:2] for c in clicks if not c[2]], float(how["reach"]))
            if models.available():  # clouds look like snow; but one who clicks the sky wants it
                up = sky(path)
                if not any(on and up[min(int(y), up.shape[0] - 1), min(int(x), up.shape[1] - 1)] > 0.5 for x, y, on in clicks):
                    m = m * (1.0 - up)
            sure = None
        else:
            m, sure = models.outline(rgb, str(stamp(path)), clicks, how.get("box"), how.get("size", "auto"))
        if how.get("without"):
            m = cut_out(m, [mask_of(rings, (rgb.shape[1], rgb.shape[0])) for rings in how["without"]])
        return rings_of(m, float(how.get("smallest", 0.0))), sure

    return _once("trace", [stamp(path), how], make)


def known_of(data: dict) -> Known:
    pts = data.get("points", ())
    ln = data.get("length")
    return Known(np.array([p["px"] for p in pts], float).reshape(-1, 2), np.array([p["at"] for p in pts], float).reshape(-1, 3),
                 np.array([p.get("weight", 1.0) for p in pts], float), [(k["axis"], tuple(k["from"]), tuple(k["to"])) for k in data.get("lines", ())],
                 tuple(data["origin"]) if data.get("origin") else None, (ln["axis"], tuple(ln["from"]), tuple(ln["to"]), float(ln["metres"])) if ln else None)


def _camera_key(c: PhotoCamera) -> list:
    return [list(c.size), c.eye.tolist(), c.turn.tolist(), c.focal, list(c.shift), list(c.bend)]


def find(path: str, data: dict, start: PhotoCamera, free, move: bool, land: L.Land | None, land_key: str, skyline: bool = False, sky_from: str = "",
         shore: str = "", water: list | None = None, near: float = 30.0, around: bool = False) -> Found:
    """The camera, from the photo's ``data`` and, with ``skyline`` or ``shore`` (the name of the water's outline), the land. ``sky_from``: an
    outline of the sky, in place of the networks'. ``water``: a place [x, y] in the water, else it is where the outline falls."""
    known = known_of(data)
    rings = {o["name"]: o["rings"] for o in data.get("outlines", ())}

    def make():
        if not skyline and not shore:
            return solve(known, start, free, move)
        assert land is not None
        line = L.skyline(mask_of(rings[sky_from], start.size) if sky_from else sky(path)) if skyline else None
        view = L.View(land)
        ground = None
        x0, y0, x1, y1 = land.box
        if x0 <= start.eye[0] <= x1 and y0 <= start.eye[1] <= y1 and start.eye[2] - _ground(land)(*start.eye[:2]) < 50.0:  # not from the air
            ground = _ground(land)
        first = start
        if shore and line is not None:  # turned right first, so that the water is where the land has it
            first = to_land(known, start, view, line, free=tuple(f for f in free if f == "focal"), around=around, rounds=4).camera
        edge = points = None
        if shore:
            m = mask_of(rings[shore], start.size)
            edge, points = Shore(m), _shore_points(land, view, first, m, water)
        return to_land(known, replace(first, eye=start.eye), view, line, edge, points, free, move, near, ground, around=around and not shore)

    key = [stamp(path) if skyline and not sky_from else None, {k: v for k, v in data.items() if k in ("points", "lines", "origin", "length")},
           [rings.get(sky_from) if skyline else None, rings.get(shore)], _camera_key(start), list(free), move, land_key, skyline, shore, water, near, around]
    return _once("find", key, make)


def _ground(land: L.Land):
    return lambda x, y: float(land.height(np.array([x], float), np.array([y], float))[0])


def _shore_points(land: L.Land, view: L.View, cam: PhotoCamera, mask: np.ndarray, water) -> np.ndarray:
    ys, xs = np.nonzero(mask > 0.99)
    if water is None:
        some = np.linspace(0, len(ys) - 1, min(len(ys), 4000)).astype(int) if len(ys) else np.zeros(0, int)
        p = L.hit(view.table(cam), cam.rays(np.stack([xs[some] + 0.5, ys[some] + 0.5], 1)))
        p = p[np.isfinite(p[:, 0])]
        if not len(p):
            return np.zeros((0, 3))
        z = np.round(p[:, 2], 1)  # level water: more of the outline falls on that height than on any other
        level, n = np.unique(z, return_counts=True)
        on = p[np.abs(z - level[np.argmax(n)]) < 0.06]
        water = on[np.argmin(np.linalg.norm(on[:, :2] - np.median(on[:, :2], 0), axis=1)), :2]
    x0, y0, x1, y1 = land.box
    far = 1.5 * float(np.linalg.norm(np.asarray(water[:2], float) - cam.eye[:2]))
    return L.shoreline(land, None, float(water[0]), float(water[1]), min(max(far, 20.0), max(x1 - x0, y1 - y0)))


def lay(path: str, rings: list, cam: PhotoCamera, land: L.Land, land_key: str, cell: float, close: float, smallest: float, leave_front: bool) -> L.Laid:
    def make():
        t = L.for_camera(land, cam)
        front = L.in_front(nearness(path), t, cam) if leave_front else None
        return L.lay(mask_of(rings, cam.size), cam, land, t, cell, close, smallest, front)

    return _once("lay", [stamp(path) if leave_front else None, rings, _camera_key(cam), land_key, cell, close, smallest, leave_front], make)


def forget() -> None:
    with _LOCK:
        _DONE.clear()
