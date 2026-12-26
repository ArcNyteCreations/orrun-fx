# SPDX-License-Identifier: GPL-3.0-or-later
"""Finds the camera that took a photo: one least-squares fit over all that is known, in pixels of the photo.

* points: a place in the photo and the same place in the scene;
* lines: something that runs along the world's x, y or z axis (its vanishing point; the two-line method of fSpy and BLAM);
* the skyline: where the land ends against the sky, against the photo's own;
* a shoreline: the edge of level water on the land, against its outline in the photo. A far skyline tells the angles well and the
  place badly; a shore below the camera tells the place.

The first guess for points is the orthogonal iteration of Lu, Hager and Mjolsness (2000), tried for many lenses and headings;
for lines the closed form of two vanishing points (Caprile and Torre 1990)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .lens import PhotoCamera, looking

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
    shore: float | None = None  # px, the median over the shoreline that is in sight
    water: float | None = None  # how much of the water in the photo and of the land's, together, is water in both (0 to 1)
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


def _residual(cam: PhotoCamera, k: Known, sky=None, shore=None) -> np.ndarray:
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
    if shore is not None:
        points, off, weight = shore
        out.append(weight * _soft(off(cam, points)))
    return np.concatenate(out) if out else np.zeros(1)


def _soft(e: np.ndarray) -> np.ndarray:
    """Grows as the root once past SKY_SHARP, so far-off places can't pull the whole fit."""
    a = np.abs(e) / SKY_SHARP
    return np.sign(e) * SKY_SHARP * np.sqrt(2.0 * (np.sqrt(1.0 + a * a) - 1.0))


def sky_error(cam: PhotoCamera, ridge: np.ndarray, line: np.ndarray) -> np.ndarray:
    """How far (px, square to the skyline) each point of the land's ridge is from the photo's skyline ``line``: a height for each
    column, NaN where it isn't known, -inf where the land fills the column up to the top and inf where the sky does to the bottom.
    Points beside the photo are held against its edge column, or a fit could bring its error down by turning away from the land; give
    only those that are in the picture (:func:`_inside`)."""
    p, z = cam.project(ridge)
    w, h = cam.size
    x = np.clip(p[:, 0] - 0.5, 0, w - 1)
    j = x.astype(int)
    c = np.arange(w)
    with np.errstate(invalid="ignore"):
        steep = (line[np.minimum(c + 3, w - 1)] - line[np.maximum(c - 3, 0)]) / (np.minimum(c + 3, w - 1) - np.maximum(c - 3, 0))
    square = np.sqrt(1.0 + np.where(np.isfinite(steep), steep, 0.0) ** 2)

    def beside(k):
        """The error against column ``k``."""
        at = line[k]
        with np.errstate(invalid="ignore"):
            e = (p[:, 1] - at) / square[k]
        e = np.where(np.isneginf(at), np.maximum(p[:, 1], 0.0), np.where(np.isposinf(at), np.minimum(p[:, 1] - h, 0.0), e))
        return np.where(np.isnan(at), 0.0, e)

    # from one column to the next without a jump, or a fit stops dead with a point on the brink of one
    e = beside(j) + (beside(np.minimum(j + 1, w - 1)) - beside(j)) * (x - j)
    return np.where(z > 0, e, 20.0 * w)


def _on_line(cam: PhotoCamera, ridge: np.ndarray, line: np.ndarray) -> np.ndarray:
    """The error (px, never negative) where the photo has a skyline to compare with."""
    ridge = _inside(cam, ridge)
    if not len(ridge):
        return np.zeros(0)
    x = np.clip(np.rint(cam.project(ridge)[0][:, 0] - 0.5), 0, len(line) - 1).astype(int)
    return np.abs(sky_error(cam, ridge, line))[np.isfinite(line[x])]


def _inside(cam: PhotoCamera, ridge: np.ndarray) -> np.ndarray:
    p, z = cam.project(ridge)
    return ridge[(z > 0) & (p[:, 0] >= 0) & (p[:, 0] <= cam.size[0])]


def _fit(start: PhotoCamera, k: Known, free, place: bool, sky=None, shore=None, hold=None):
    from scipy.optimize import least_squares

    span = float(np.linalg.norm(k.at - start.eye, axis=1).mean()) if len(k.at) else 1.0
    knobs = _Knobs(start, place, tuple(free), max(span, 1e-6))

    def run(v):
        cam = knobs.camera(v)
        e = _residual(cam, k, sky, shore)
        return e if hold is None else np.concatenate([e, hold(cam)])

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
    may_move, place = place, place and n > 0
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
    ranked = sorted(guesses, key=lambda c: float((_residual(c, known) ** 2).sum()))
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
    if not n and may_move:
        cam = _placed(cam, known, notes)
    return report(cam, known, free, jac, knobs, notes)


NAMES = {"focal": "Focal length", "shift": "Optical center", "k1": "Distortion", "k2": "Distortion, edges"}


def _stand(cam: PhotoCamera, k: Known) -> np.ndarray:
    d = cam.rays(k.px)
    P = np.eye(3) - d[:, :, None] * d[:, None, :]
    return np.linalg.lstsq(P.sum(0), np.einsum("nij,nj->i", P, k.at), rcond=None)[0]


def report(cam: PhotoCamera, known: Known, free, jac, knobs, notes, sky=None, shore=None, water=None) -> Found:
    each = np.linalg.norm(cam.project(known.at)[0] - known.px, axis=1) if len(known.px) else np.zeros(0)
    lines = np.abs(line_error(cam, known.lines))
    e = np.concatenate([each, lines])
    unsure = 0.0
    if knobs.place:
        U, S, W = np.linalg.svd(jac, full_matrices=False)
        weak = S < 1e-7 * S.max()
        C = (W.T / np.where(weak, 1.0, S) ** 2) @ W
        unsure = math.inf if (np.abs(W[weak][:, 3:6]) > 1e-3).any() or len(S) < knobs.n else knobs.span * math.sqrt(max(float(np.trace(C[3:6, 3:6])), 0.0))
    return Found(cam, float(np.sqrt((e * e).mean())) if len(e) else 0.0, each.tolist(), lines.tolist(), tuple(free), unsure, sky, shore, water, notes)


class Shore:
    """How far (px) places are from the edge of ``mask`` (h, w; over a half on the water), less than 0 inside it."""

    def __init__(self, mask: np.ndarray, step: int = 2):
        from scipy.ndimage import distance_transform_edt

        on = np.pad(mask[step // 2 :: step, step // 2 :: step] > 0.5, 1, mode="edge")
        self.step, self.size = step, (mask.shape[1], mask.shape[0])
        self.far = step * (distance_transform_edt(~on) - distance_transform_edt(on)) if on.any() and not on.all() else None

    def small(self, size: tuple[int, int]) -> np.ndarray:
        """The mask as a small picture, (h, w) bool."""
        assert self.far is not None
        (w, h), (W, H) = size, self.size
        y, x = (np.arange(h) + 0.5) * H / h / self.step + 0.5, (np.arange(w) + 0.5) * W / w / self.step + 0.5
        return self.far[np.ix_(np.clip(y.astype(int), 0, self.far.shape[0] - 1), np.clip(x.astype(int), 0, self.far.shape[1] - 1))] < 0

    def __call__(self, cam: PhotoCamera, points: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        p, z = cam.project(points)
        w, h = self.size
        q = np.clip(p, 0, [w, h])
        beside = np.linalg.norm(np.clip(p - q, -1e5, 1e5), axis=1)  # a place that left the picture is that much further off
        d = map_coordinates(self.far, [q[:, 1] / self.step + 0.5, q[:, 0] / self.step + 0.5], order=1, mode="nearest", output=np.float64)
        return np.where(z > 0, np.abs(d) + beside, 20.0 * w)


def to_land(known: Known, start: PhotoCamera, view, line: np.ndarray | None = None, water: Shore | None = None, shore: np.ndarray | None = None,
            free=("focal",), place: bool = False, near: float = 30.0, ground=None, rounds: int = 20, around: bool = False) -> Found:
    """Fit the camera to the land: its skyline to the photo's (``line``: a height for each column, as :func:`sky_error` takes it), and
    the points ``shore`` (n, 3) round level water to the water's outline in the photo. ``view`` is a :class:`land.View`. Points and
    lines count along with them.

    With ``place`` the camera may move; it is held to about ``near`` metres (one standard deviation) of where it starts and, with
    ``ground(x, y)``, to its height over the ground there (within half a metre).
    ``around``: every heading is tried for the first look, not only those near the start's."""
    free = tuple(f for f in FREE if f in free)
    if line is None and shore is None:
        raise SolveError("give a skyline or a shoreline to match")
    if line is not None and np.isfinite(line).sum() < 0.1 * start.size[0]:
        raise SolveError("too little sky is seen in this photo to match the land's skyline")
    if shore is not None and (water is None or water.far is None):
        raise SolveError("the water's outline is empty")
    cam = start
    if line is not None:
        cam = _zoomed(start, line, view, "focal" in free)[0]
        if around:
            cam = _faced(known, start, view, line, "focal" in free)
    over = None if ground is None else start.eye[2] - ground(start.eye[0], start.eye[1])

    def holding(c0: PhotoCamera):
        plane = None
        if ground is not None:  # flat for one round: the fit needs smooth slopes and the ground may have none
            x, y = c0.eye[:2]
            plane = float(ground(x, y)), float(ground(x + 1, y) - ground(x - 1, y)) / 2, float(ground(x, y + 1) - ground(x, y - 1)) / 2

        def held(c: PhotoCamera) -> np.ndarray:
            d = (c.eye - spot) / hold
            if plane is not None:
                d[2] = (c.eye[2] - plane[0] - plane[1] * (c.eye[0] - x) - plane[2] * (c.eye[1] - y) - over) / (0.5 if spot is start.eye else 0.1)
            return d

        return held

    def seen_shore(c: PhotoCamera) -> np.ndarray:
        assert shore is not None
        s = _inside(c, shore)
        return s[view.sees(c, s)] if len(s) else s

    level = 0.0 if shore is None else float(np.median(shore[:, 2]))
    spot, hold = start.eye, near
    if place and shore is not None and water is not None and line is not None and not len(known.at) and not len(known.lines):
        cam = _stood(cam, start, view, line, water, level, near, ground, "focal" in free)
        spot, hold = cam.eye, 0.1 * near  # only finer from here
    best, since = None, 0
    for i in range(rounds):
        sky = edge = None
        if line is not None:
            ridge = _inside(cam, view.ridge(cam))
            if len(ridge) < 20:
                raise SolveError("the land has no skyline in this view: turn the camera roughly the right way first")
            sky = ridge, line, 40.0 / math.sqrt(len(ridge))  # the whole skyline counts as much as a few dozen points
        if shore is not None:
            s = seen_shore(cam)
            if len(s) < 20:
                raise SolveError("the water isn't in this view: turn the camera roughly the right way first")
            edge = s, water, 40.0 / math.sqrt(len(s))
        use = free if i >= 4 else tuple(f for f in free if f == "focal")  # turn first, then the place, then the lens's finer ones
        move = place and i >= 2
        new, _cost, jac, knobs = _fit(cam, known, use, move, sky, edge, holding(cam) if move else None)
        ends: list[float | None] = [None, None, None]
        if line is not None:
            off = _on_line(new, view.ridge(new), line)
            ends[0] = float(np.median(off)) if len(off) >= 20 else math.inf
        if shore is not None and water is not None:
            s = seen_shore(new)
            ends[1] = float(np.median(np.abs(water(new, s)))) if len(s) >= 20 else math.inf
            ends[2] = same_water(new, view, water, level)
        total = sum(e for e in ends[:2] if e is not None) + (0.0 if ends[2] is None else 20.0 * (1.0 - ends[2]))
        placed = spot is not start.eye
        if best is None or total < best[0] or (i <= 4 and not placed):  # what a freer round finds counts over a stiffer one's
            best, since = (total, new, jac, knobs, use, ends), i
        still = np.linalg.norm(new.turn - cam.turn) < 3e-5 and np.linalg.norm(new.eye - cam.eye) < 0.02 * max(near, 0.1)
        if not math.isfinite(total) or (still and i > 4) or (placed and i > max(since, 4) + 2):
            break
        cam = new
    assert best is not None
    total, cam, jac, knobs, use, ends = best
    if not math.isfinite(total):
        raise SolveError("no camera near this one sees the land like that: turn it roughly the right way first, or pair some points")
    notes = []
    if ends[2] is not None and ends[2] < 0.6:
        notes.append("the land hides or misplaces much of this water from here: start nearer to where the photo was taken, or let the camera move further")
    return report(cam, known, use, jac, knobs, notes, *ends)


def _few(size: tuple[int, int]) -> tuple[int, int]:
    return 240, max(8, round(240 * size[1] / size[0]))


def same_water(cam: PhotoCamera, view, water: Shore, level: float) -> float:
    """The part of the photo's water and the land's, together, that is water in both. Told on a small picture."""
    c = cam.scaled(_few(cam.size))
    wet, seen = water.small(c.size), view.level(c, level, view.quick(c)[0])
    return float((seen & wet).sum() / max((seen | wet).sum(), 1))


def _stood(cam: PhotoCamera, start: PhotoCamera, view, line, water: Shore, level: float, near: float, ground, zoom: bool) -> PhotoCamera:
    """The place round the start from where the land's water looks most like the photo's, with the skyline matched at each: a fit sees only
    the shore that is in sight, so it can't tell by itself that a rise hides half the lake. Tried on a small picture."""
    w, h = _few(cam.size)
    k = w / cam.size[0]
    few = line[np.clip(((np.arange(w) + 0.5) / k).astype(int), 0, len(line) - 1)] * k
    wet = water.small((w, h))
    over = None if ground is None else start.eye[2] - ground(*start.eye[:2])

    def tried(x: float, y: float, base: PhotoCamera) -> tuple[float, PhotoCamera]:
        c = replace(base, size=(w, h), eye=np.array([x, y, start.eye[2] if over is None else ground(x, y) + over]))
        t, ridge = view.quick(c)
        c = _aimed(c, few, ridge)[0]
        for _ in range(2):
            if len(r := _inside(c, ridge)) < 20:
                return -math.inf, c
            c = _fit(c, Known(), ("focal",) if zoom else (), False, (r, few, 40.0 / math.sqrt(len(r))))[0]
        off = _on_line(c, ridge, few)
        seen = view.level(c, level, t)
        far2 = ((x - start.eye[0]) ** 2 + (y - start.eye[1]) ** 2) / near**2
        return float((seen & wet).sum() / max((seen | wet).sum(), 1)) - 0.3 * float(np.median(off)) - 0.01 * far2, c

    best = tried(*cam.eye[:2], cam)
    for step in (near * 0.6, near * 0.2, near * 0.07, near * 0.025):
        x, y = best[1].eye[:2]
        reach = 3 if step > near * 0.5 else 2
        got = [tried(x + i * step, y + j * step, best[1]) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) if i or j]
        best = max([best, *got], key=lambda g: g[0])
    return replace(best[1], size=cam.size)


def _faced(known: Known, start: PhotoCamera, view, line: np.ndarray, zoom: bool) -> PhotoCamera:
    """Of all headings the one whose skyline is most like the photo's: each is slid into place, the best few are fitted."""
    wide = 2.0 * math.atan(1.0 / start.focal)
    n = max(3, math.ceil(2.0 * math.pi / (0.35 * wide)))
    level = start.turn[2] * [1, 1, 0]
    if np.linalg.norm(level) < 1e-3:
        level = np.array([0.0, 1.0, 0.0])
    first = looking(np.zeros(3), level)  # level, whatever the start's tilt is: photos of a skyline nearly are
    tried = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        about = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        c, off = _aimed(replace(start, turn=first @ about.T), line, view.rough(start))
        tried.append((off, i, c))
    tried.sort()
    best = (math.inf, start)
    for _off, _i, c in tried[:4]:
        c = _zoomed(c, line, view, zoom)[0]
        for _ in range(2):
            ridge = _inside(c, view.rough(c))
            if len(ridge) < 20:
                break
            c = _fit(c, known, ("focal",) if zoom else (), False, (ridge, line, 40.0 / math.sqrt(len(ridge))))[0]
        off = _on_line(c, view.rough(c), line)
        if len(off) >= 20 and (e := float(np.minimum(off, 30.0).mean())) < best[0]:
            best = e, c
    return best[1]


def _zoomed(cam: PhotoCamera, line: np.ndarray, view, zoom: bool) -> tuple[PhotoCamera, float]:
    """The best of :func:`_aimed` with the lens as it is and, with ``zoom``, somewhat longer and shorter."""
    tries = [replace(cam, focal=cam.focal * k) for k in ((1.0, 0.94, 1.06, 0.88, 1.13, 0.8, 1.25, 0.65, 1.5) if zoom else (1.0,))]
    return min((_aimed(c, line, view.rough(c)) for c in tries), key=lambda got: got[1])


def _aimed(cam: PhotoCamera, line: np.ndarray, ridge: np.ndarray) -> tuple[PhotoCamera, float]:
    """Turned sideways and up in whole pixels to where the skylines agree best, so that a rough start is good enough; and how far (px)
    they are apart then."""
    if len(ridge) < 20:
        return cam, math.inf
    w = cam.size[0]
    p, z = cam.project(ridge)
    p = p[(z > 0) & (np.abs(p[:, 0] - w / 2) < 2 * w)]
    if len(p) < 20:
        return cam, math.inf
    order = np.argsort(p[:, 0])
    land = np.interp(np.arange(w) + 0.5, p[order, 0], p[order, 1], left=np.nan, right=np.nan)
    best = (math.inf, 0, 0.0)
    step = max(w // 400, 1)
    x = np.arange(0, w, step)
    known_columns = int(np.isfinite(line[x]).sum())
    for dx in range(-w // 5, w // 5 + 1, step):
        on = (x - dx >= 0) & (x - dx < w)
        d = line[x[on]] - land[x[on] - dx]
        d = d[np.isfinite(d)]
        if len(d) < 0.4 * known_columns:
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
    return replace(cam, turn=about_right @ about_up @ cam.turn), best[0]
