# SPDX-License-Identifier: GPL-3.0-or-later
"""Finds the camera that took a photo: one least-squares fit over all that is known, in pixels of the photo.

* points: a place in the photo and the same place in the scene;
* lines: something that runs along the world's x, y or z axis (its vanishing point; the two-line method of fSpy and BLAM);
* the skyline: where the land ends against the sky, against the photo's own.

The first guess for points is the orthogonal iteration of Lu, Hager and Mjolsness (2000), tried for many lenses and headings;
for lines the closed form of two vanishing points (Caprile and Torre 1990)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .lens import PhotoCamera

AXES = {"x": (1.0, 0, 0), "-x": (-1.0, 0, 0), "y": (0, 1.0, 0), "-y": (0, -1.0, 0), "z": (0, 0, 1.0), "-z": (0, 0, -1.0)}
FREE = ("focal", "shift", "k1", "k2")
FOCALS = (0.8, 1.1, 1.5, 2.0, 2.8, 4.0, 6.0, 10.0)  # half picture widths: 14 mm to 180 mm on a full frame
SKY_SHARP = 3.0  # px: a skyline further off than this counts less and less (trees, a cloud taken for a peak)


class SolveError(ValueError):
    """The camera can't be found from what was given (the message says what is missing)."""


@dataclass
class Known:
    """What is known about a photo. Weights are how much a point or line counts, 1 as usual."""

    px: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    at: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    weight: np.ndarray | None = None
    lines: list = field(default_factory=list)  # (axis, (x0, y0), (x1, y1)) drawn the way the axis points
    origin: tuple | None = None  # the pixel of the world's origin
    length: tuple | None = None  # (axis, pixel, pixel, metres) along the axis through the origin

    def weights(self) -> np.ndarray:
        return np.ones(len(self.px)) if self.weight is None else np.asarray(self.weight, float)


@dataclass
class Found:
    camera: PhotoCamera
    error: float  # px, root mean square over the points and lines
    each: list[float]  # px, per point
    each_line: list[float]
    free: tuple[str, ...]  # what of the lens was fitted
    place_unsure: float  # metres (one standard deviation, for clicks one pixel off); inf when the place isn't pinned down
    sky: float | None = None  # px, the median over the skyline
    notes: list[str] = field(default_factory=list)


def _spin(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-15:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class _Knobs:
    """The numbers being fitted, as one vector: turn (3), place (3), then the lens's free ones."""

    def __init__(self, start: PhotoCamera, place: bool, free: tuple[str, ...], span: float):
        self.start, self.place, self.free, self.span = start, place, free, span
        self.n = 3 + 3 * place + sum(2 if f == "shift" else 1 for f in free)

    def camera(self, v: np.ndarray) -> PhotoCamera:
        s, i = self.start, 3
        turn = s.turn @ _spin(v[:3]).T
        eye = s.eye
        if self.place:
            eye, i = s.eye + self.span * v[3:6], 6
        focal, shift, bend = s.focal, s.shift, list(s.bend)
        for f in self.free:
            if f == "focal":
                focal = s.focal * math.exp(float(np.clip(v[i], -3, 3)))
            elif f == "shift":
                shift = (s.shift[0] + v[i], s.shift[1] + v[i + 1])
                i += 1
            else:
                k = int(f[1]) - 1
                bend[k] = s.bend[k] + v[i]
            i += 1
        return replace(s, eye=eye, turn=turn, focal=focal, shift=shift, bend=(bend[0], bend[1]))


def line_error(cam: PhotoCamera, lines) -> np.ndarray:
    """Pixels each line's ends are off a line through its middle to the axis's vanishing point."""
    out = np.zeros(len(lines))
    for i, (axis, a, b) in enumerate(lines):
        s = cam.slopes([a, b])
        d = cam.turn @ np.asarray(AXES[axis], float)  # right, up, forward
        mid = s.mean(0)
        way = d[:2] - mid * d[2]  # from the middle towards the vanishing point, also when that is endless
        half = 0.5 * (s[1] - s[0])
        size = np.linalg.norm(way)
        out[i] = 0.0 if size < 1e-12 else (half[0] * way[1] - half[1] * way[0]) / size * cam.focal * cam.size[0] / 2.0
    return out


def _residual(cam: PhotoCamera, k: Known, sky) -> np.ndarray:
    out = []
    if len(k.px):
        p, z = cam.project(k.at)
        w, h = cam.size
        r = np.clip(p - k.px, -20.0 * w, 20.0 * w)
        r[z <= 0] = 20.0 * w
        out.append((r * k.weights()[:, None]).ravel())
    if k.lines:
        out.append(line_error(cam, k.lines))
    if sky is not None:
        ridge, line, weight = sky
        out.append(weight * _soft(sky_error(cam, ridge, line)))
    return np.concatenate(out) if out else np.zeros(1)


def _soft(e: np.ndarray) -> np.ndarray:
    """Grows as the root once past SKY_SHARP, so far-off places can't pull the whole fit."""
    a = np.abs(e) / SKY_SHARP
    return np.sign(e) * SKY_SHARP * np.sqrt(2.0 * (np.sqrt(1.0 + a * a) - 1.0))


def sky_error(cam: PhotoCamera, ridge: np.ndarray, line: np.ndarray) -> np.ndarray:
    """How far (px, square to the skyline) each point of the land's ridge is from the photo's skyline ``line`` (a height for each
    column; NaN where it isn't known)."""
    p, z = cam.project(ridge)
    x = p[:, 0] - 0.5
    ok = (z > 0) & (x >= 0) & (x <= len(line) - 1)
    out = np.zeros(len(ridge))
    i = np.clip(x, 0, len(line) - 1.001)
    j = np.where(ok, i, 0).astype(int)
    t = np.where(ok, i, 0) - j
    y = line[j] * (1 - t) + line[np.minimum(j + 1, len(line) - 1)] * t
    lo, hi = np.maximum(j - 3, 0), np.minimum(j + 3, len(line) - 1)
    steep = (line[hi] - line[lo]) / np.maximum(hi - lo, 1)
    e = (p[:, 1] - y) / np.sqrt(1.0 + steep**2)
    good = ok & np.isfinite(e)
    out[good] = e[good]
    return out


def _fit(start: PhotoCamera, k: Known, free, place: bool, sky=None):
    from scipy.optimize import least_squares

    span = float(np.linalg.norm(k.at - start.eye, axis=1).mean()) if len(k.at) else 1.0
    knobs = _Knobs(start, place, tuple(free), max(span, 1e-6))
    if sky is None:
        run = lambda v: _residual(knobs.camera(v), k, None)  # noqa: E731
    else:
        run = lambda v: _residual(knobs.camera(v), k, sky)  # noqa: E731
    got = least_squares(run, np.zeros(knobs.n), x_scale="jac", max_nfev=200, method="trf")
    return knobs.camera(got.x), float(got.cost), got.jac, knobs


# -- first guesses ------------------------------------------------------------------------------------------------------
def _from_points(k: Known, size, focals, base: PhotoCamera) -> list[PhotoCamera]:
    out = []
    mid = k.at.mean(0)
    X = k.at - mid
    scale = max(float(np.linalg.norm(X, axis=1).max()), 1e-9)
    X = X / scale
    turns = [np.array([[math.cos(a), math.sin(a), 0], [0, 0, 1.0], [-math.sin(a), math.cos(a), 0]]) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    tip = [np.array([[1, 0, 0], [0, math.cos(t), math.sin(t)], [0, -math.sin(t), math.cos(t)]]) for t in (0.0, -0.8, 0.8)]
    for focal in focals:
        cam = replace(base, size=size, focal=focal)
        s = cam.slopes(k.px)
        v = np.concatenate([s, np.ones((len(s), 1))], 1)
        V = v[:, :, None] * v[:, None, :] / (v * v).sum(1)[:, None, None]
        G = np.linalg.pinv(np.eye(3) - V.mean(0)) / len(v)
        found = []
        for R in (t @ r for r in turns for t in tip):
            for _ in range(40):
                q = X @ R.T
                t = G @ np.einsum("nij,nj->i", V - np.eye(3), q)
                y = np.einsum("nij,nj->ni", V, q + t)
                U, _S, W = np.linalg.svd((y - y.mean(0)).T @ (X - X.mean(0)))
                R = U @ np.diag([1, 1, -np.linalg.det(U @ W)]) @ W  # (right, up, forward) is left-handed
            q = X @ R.T
            t = G @ np.einsum("nij,nj->i", V - np.eye(3), q)
            q = q + t
            if (q[:, 2] > 0).all():
                found.append((float(np.linalg.norm(q[:, :2] / q[:, 2:] - s)), R, t))
        found.sort(key=lambda f: f[0])
        for _e, R, t in found[:2]:
            out.append(replace(cam, turn=R, eye=mid - scale * (R.T @ t)))
    return out


def _vanish(cam: PhotoCamera, lines) -> np.ndarray:
    """Where lines meet: a direction (right, up, forward) of the camera."""
    N = []
    for _axis, a, b in lines:
        s = np.concatenate([cam.slopes([a, b]), np.ones((2, 1))], 1)
        c = np.cross(s[0], s[1])
        N.append(c / max(np.linalg.norm(c), 1e-15) * np.linalg.norm(s[1] - s[0]))
    return np.linalg.svd(np.asarray(N))[2][-1]


def _from_lines(k: Known, base: PhotoCamera, focal_free: bool) -> list[PhotoCamera]:
    by: dict[str, list] = {}
    for ln in k.lines:
        by.setdefault(ln[0][-1], []).append(ln)
    two = [a for a in "xyz" if len(by.get(a, ())) >= 2]
    out: list[PhotoCamera] = []
    for a, b in itertools.combinations(two, 2):
        va, vb = _vanish(base, by[a]), _vanish(base, by[b])
        focals = [base.focal]
        if focal_free and abs(va[2]) > 1e-9 and abs(vb[2]) > 1e-9:
            # slopes are per focal length: at another focal f', they are s * f / f'
            pa, pb = va[:2] / va[2], vb[:2] / vb[2]
            q = -float(pa @ pb)
            if q > 1e-6:
                focals = [base.focal * math.sqrt(q), base.focal]
        for f in focals:
            g = f / base.focal
            da, db = (v * [1 / g, 1 / g, 1.0] for v in (va, vb))
            da, db = da / np.linalg.norm(da), db / np.linalg.norm(db)
            for sa, sb in itertools.product((1, -1), repeat=2):
                x, y = sa * da, sb * db
                y = y - x * (x @ y)
                y /= max(np.linalg.norm(y), 1e-12)
                i, j = "xyz".index(a), "xyz".index(b)
                turn = np.zeros((3, 3))
                turn[:, i], turn[:, j], turn[:, 3 - i - j] = x, y, np.cross(x, y)
                if np.linalg.det(turn) > 0:  # (right, up, forward) is left-handed, the world is right-handed
                    turn[:, 3 - i - j] *= -1.0
                out.append(replace(base, turn=turn, focal=f))
    return out


def _agrees(cam: PhotoCamera, lines) -> int:
    """How many lines run the way they were drawn."""
    n = 0
    for axis, a, b in lines:
        s = cam.slopes([a, b])
        d = cam.turn @ np.asarray(AXES[axis], float)
        n += bool((s[1] - s[0]) @ (d[:2] - s.mean(0) * d[2]) > 0)
    return n


def _placed(cam: PhotoCamera, k: Known, notes: list[str]) -> PhotoCamera:
    """The camera moved so that the origin (and a known length) are where the photo shows them."""
    if k.origin is None:
        return cam
    d = np.append(cam.slopes([k.origin])[0], 1.0)  # the origin seen from the camera, one metre ahead
    far = max(float(np.linalg.norm(cam.eye)), 1e-6)
    ahead = far / np.linalg.norm(d)
    if k.length is not None:
        axis, p, q, metres = k.length
        e = cam.turn @ np.asarray(AXES[axis], float)
        s = []
        for px in (p, q):  # where along the axis through the origin each end is nearest to being seen
            r = np.append(cam.slopes([px])[0], 1.0)
            A = np.stack([e, -r], 1)
            s.append(float(np.linalg.lstsq(A, -d, rcond=None)[0][0]))
        if abs(s[1] - s[0]) < 1e-9:
            raise SolveError("the known length runs straight at the camera; draw it along another axis")
        ahead = metres / abs(s[1] - s[0])
    else:
        notes.append("no known length: the camera's distance is kept as it was")
    return replace(cam, eye=-ahead * (cam.turn.T @ d))


# -- the fit --------------------------------------------------------------------------------------------------------------
def solve(known: Known, start: PhotoCamera, free=("focal",), place: bool = True, trust_start: bool = False) -> Found:
    """The camera. ``start`` gives the photo's size and what is held; its place and angle are used as a first guess too.
    ``free`` names what of the lens may change, of :data:`FREE`. ``place``: whether the camera may move."""
    if bad := set(free) - set(FREE):
        raise SolveError(f"free holds {', '.join(FREE)}, not {sorted(bad)}")
    n, lines = len(known.px), known.lines
    if len(known.at) != n:
        raise SolveError("every point needs a place in the photo and one in the scene")
    notes: list[str] = []
    free = tuple(f for f in FREE if f in free)
    axes = [a for a in "xyz" if sum(ln[0][-1] == a for ln in lines) >= 2]
    place = place and n > 0
    if n < 3 and len(axes) < 2 and not (trust_start and n + len(lines)):
        raise SolveError("not enough to go by: pair 4 points or more, or draw 2 lines along each of 2 axes")
    given, asked = 2 * n + len(lines), 3 + 3 * place
    while free and given < asked + sum(2 if f == "shift" else 1 for f in free):
        notes.append(f"{NAMES[free[-1]]} held: that needs more points or lines")
        free = free[:-1]
    if given < asked and not trust_start:
        raise SolveError(f"{n} points are too few to say where the camera stood: pair {math.ceil(asked / 2)} or more")
    base = replace(start, bend=start.bend)
    guesses = [start] if trust_start or place or not lines else []
    if n >= 3 and place:
        guesses += _from_points(known, start.size, FOCALS if "focal" in free else (start.focal,), base)
    if len(axes) >= 2:
        turned = _from_lines(known, base, "focal" in free)
        most = max((_agrees(c, lines) for c in turned), default=0)
        turned = [c for c in turned if _agrees(c, lines) == most]
        if place and n:  # with the turn known, where the camera stands is a small linear fit
            turned = [replace(c, eye=_stand(c, known)) for c in turned]
        guesses += turned
    best = None
    first = tuple(f for f in free if f == "focal")
    ranked = sorted(guesses, key=lambda c: float((_residual(c, known, None) ** 2).sum()))
    for g in ranked[:8]:
        cam, cost, jac, knobs = _fit(g, known, first, place)
        if first != free:
            cam, cost, jac, knobs = _fit(cam, known, free, place)
        if not 0.05 < cam.focal < 500 or (n and (cam.project(known.at)[1] <= 0).any()):
            continue
        if lines and not trust_start:
            cost += 1e12 * (len(lines) - _agrees(cam, lines))
        if best is None or cost < best[1]:
            best = cam, cost, jac, knobs
    if best is None:
        raise SolveError("no camera sees these points like that: look for a point paired with the wrong place")
    cam, _cost, jac, knobs = best
    if not n:
        cam = _placed(cam, known, notes)
    return report(cam, known, free, jac, knobs, notes)


NAMES = {"focal": "Focal length", "shift": "Optical center", "k1": "Distortion", "k2": "Distortion, edges"}


def _stand(cam: PhotoCamera, k: Known) -> np.ndarray:
    d = cam.rays(k.px)
    P = np.eye(3) - d[:, :, None] * d[:, None, :]
    return np.linalg.lstsq(P.sum(0), np.einsum("nij,nj->i", P, k.at), rcond=None)[0]


def report(cam: PhotoCamera, known: Known, free, jac, knobs, notes, sky=None) -> Found:
    each = np.linalg.norm(cam.project(known.at)[0] - known.px, axis=1) if len(known.px) else np.zeros(0)
    lines = np.abs(line_error(cam, known.lines))
    e = np.concatenate([each, lines])
    unsure = 0.0
    if knobs.place:
        U, S, W = np.linalg.svd(jac, full_matrices=False)
        weak = S < 1e-7 * S.max()
        C = (W.T / np.where(weak, 1.0, S) ** 2) @ W
        unsure = math.inf if (np.abs(W[weak][:, 3:6]) > 1e-3).any() or len(S) < knobs.n else knobs.span * math.sqrt(max(float(np.trace(C[3:6, 3:6])), 0.0))
    return Found(cam, float(np.sqrt((e * e).mean())) if len(e) else 0.0, each.tolist(), lines.tolist(), tuple(free), unsure, sky, notes)


def to_skyline(known: Known, start: PhotoCamera, line: np.ndarray, ridge_of, free=("focal",), place: bool = False, rounds: int = 12) -> Found:
    """Fit the camera so that the land ends where the photo's sky begins. ``line``: the skyline's height (px) for each column, NaN
    where unknown. ``ridge_of(camera)`` gives the land's skyline as world points. Points and lines count along with it."""
    free = tuple(f for f in FREE if f in free)
    cam, best = start, None
    w = start.size[0]
    if np.isfinite(line).sum() < 0.1 * w:
        raise SolveError("too little sky is seen in this photo to match the land's skyline")
    cam = _aimed(start, line, ridge_of(start))
    for i in range(rounds):
        ridge = ridge_of(cam)
        if len(ridge) < 20:
            raise SolveError("the land has no skyline in this view: turn the camera roughly the right way first")
        weight = 40.0 / math.sqrt(len(ridge))  # the whole skyline counts as much as a few dozen points
        use = free if i >= 2 else tuple(f for f in free if f == "focal")  # the lens's finer ones once it nearly fits
        new, _cost, jac, knobs = _fit(cam, known, use, place, (ridge, line, weight))
        off = np.abs(sky_error(new, ridge_of(new), line))
        mid = float(np.median(off))
        if best is None or mid < best[0]:
            best = mid, new, jac, knobs, use
        if np.linalg.norm(new.turn - cam.turn) < 1e-7 and np.linalg.norm(new.eye - cam.eye) < 1e-4 and i > 2:
            break
        cam = new
    mid, cam, jac, knobs, use = best
    return report(cam, known, use, jac, knobs, [], mid)


def _aimed(cam: PhotoCamera, line: np.ndarray, ridge: np.ndarray) -> PhotoCamera:
    """Turned sideways and up in whole pixels to where the skylines agree best, so that a rough start is good enough."""
    if len(ridge) < 20:
        return cam
    w = cam.size[0]
    p, z = cam.project(ridge)
    p = p[(z > 0)]
    order = np.argsort(p[:, 0])
    land = np.interp(np.arange(w) + 0.5, p[order, 0], p[order, 1])
    best = (math.inf, 0, 0.0)
    step = max(w // 400, 1)
    x = np.arange(0, w, step)
    for dx in range(-w // 5, w // 5 + 1, step):
        on = (x - dx >= 0) & (x - dx < w)
        d = line[x[on]] - land[x[on] - dx]
        d = d[np.isfinite(d)]
        if len(d) < 0.4 * len(x):
            continue
        dy = float(np.median(d))
        e = float(np.abs(d - dy).mean())
        if e < best[0]:
            best = e, dx, dy
    _e, dx, dy = best
    # turn so that what is seen at the middle moves by (dx, dy)
    a, b = math.atan(2.0 * dx / w / cam.focal), math.atan(2.0 * dy / w / cam.focal)
    about_up = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    about_right = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return replace(cam, turn=about_right @ about_up @ cam.turn)
