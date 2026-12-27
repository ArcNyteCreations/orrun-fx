# SPDX-License-Identifier: GPL-3.0-or-later
"""Every lamp of the scene in Lit (docs/plans/lit-lamps.md): the lamps as rows for ``shaders/film.slang``, and the
shadow maps of the strongest ones, kept until what casts them or the lamp itself changes.

The strongest sun (or moon) keeps the film pass's own large shadow map; everything here is the other lamps. A point
lamp's shadow is six square views round it, an area lamp's five (nothing shines behind it), a spot's one as wide as
its cone, another sun's one from far off. All are layers of one depth texture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .geometry import look_at, ortho, perspective
from .raster import vk_proj

MAX_LAMPS = 256  # lamps in the shader's loop; weaker ones past it are left out
MAX_FACES = 96  # shadow views at once (16 point lamps); weaker lamps past it shine without a shadow
FINE_FACES = 24  # up to this many views are 1024 pixels wide, more are 512: at most 100 MB
FRAME_TRIANGLES = 20_000_000  # shadow triangles drawn in one frame while the window is live: the rest wait a frame
FACE_FOV = math.radians(94.0)  # a little over a quarter turn, so soft edges find their neighbours' depth
PART = 0.8  # metres: a longer area lamp is cut into up to four, each with its own shadow, as one point can't stand for all of it
PART_FACES = 48  # shadow views up to which there is room for that
SPOT_FOV = math.radians(130.0)  # the widest spot that one view can hold
KINDS = {"sun": 0, "point": 1, "spot": 2, "area": 3}


def upright(direction, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(the way it shines, its local X, its local Y): Y as near to up as it can be, as the renderer turns lamps."""
    f = np.asarray(direction, float)
    n = float(np.linalg.norm(f))
    f = f / n if n > 0 else np.array([0.0, 0.0, -1.0])
    x = np.cross((0.0, 0.0, 1.0), -f)
    k = float(np.linalg.norm(x))
    x = x / k if k > 1e-6 else np.array([1.0, 0.0, 0.0])
    y = np.cross(-f, x)
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    return f, c * x + s * y, c * y - s * x


@dataclass
class Face:
    """One shadow view: its layer, the matrices it is drawn with now, and what it was last drawn from."""

    layer: int
    want: tuple = ()  # (view, projection, eye, far, near, tan of half its angle; 0: parallel)
    drawn: tuple | None = None  # ``want`` when the map was drawn (the shader reads the map with this)
    casters: Any = None  # what cast it then
    turn: int = 0  # when: the longest ago goes first


@dataclass
class LampSet:
    """The rows and views of one frame."""

    rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 32), np.float32))
    views: list = field(default_factory=list)  # per lamp: {side: (view, proj, eye, far, near, tan)}
    names: list = field(default_factory=list)
    left_out: int = 0


def _views(li, f, u, v, centre, radius: float) -> dict[int, tuple]:
    """The shadow views of a lamp: 0 ahead, 1 behind, 2 and 3 along X, 4 and 5 along Y."""
    p = np.asarray(li.position, float)
    if li.kind == "sun":
        eye = np.asarray(centre, float) - f * radius * 2.0
        up = v if abs(f[2]) > 0.99 else (0.0, 0.0, 1.0)
        far = radius * 4.0
        return {0: (look_at(eye, eye + f, up), ortho(-radius, radius, -radius, radius, 0.01, far), eye, far, 0.01, 0.0)}
    # (in steps of two, so that what moves a little doesn't change every view)
    far = 2.0 ** math.ceil(math.log2(float(np.linalg.norm(p - centre)) + radius + 0.1))
    # what is inside the bulb casts nothing; and depth has no more than seven digits: nearer than this, walls far off let light through
    near = min(max(0.01, far / 4000.0, 0.9 * float(li.size) if li.kind != "area" else 0.0), 0.5 * far)
    ways = {0: (f, v), 1: (-f, v), 2: (u, v), 3: (-u, v), 4: (v, f), 5: (-v, f)}
    fov = FACE_FOV
    if li.kind == "spot" and math.radians(li.spot_angle) + 0.07 <= SPOT_FOV:
        ways, fov = {0: ways[0]}, math.radians(li.spot_angle) + 0.07
    elif li.kind in ("spot", "area"):
        ways.pop(1)
    proj = perspective(fov, 1.0, near, far)
    return {k: (look_at(p, p + d, up), proj, p, far, near, math.tan(fov / 2.0)) for k, (d, up) in ways.items()}


def _parts(li, n: int) -> list:
    """An area lamp as ``n`` equal ones side by side along its longer edge."""
    sx, sy = li.size_xy()
    _, u, v = upright(li.direction, li.roll)
    k = math.sqrt(math.pi / 4.0) if li.shape in ("disk", "ellipse") else 1.0  # a rectangle as large as the disk
    sx, sy = max(k * sx, 1e-3), max(k * sy, 1e-3)
    along, long = (u, sx) if sx >= sy else (v, sy)
    size = {"size": sx / n, "size_y": sy} if sx >= sy else {"size": sx, "size_y": sy / n}
    p = li.effective_power() / n
    return [replace(li, shape="rectangle", power=p, exposure=0.0, normalize=True, **size,
                    position=tuple(np.asarray(li.position, float) + along * long * ((i + 0.5) / n - 0.5))) for i in range(n)]


def _cut(lamps: list) -> list:
    """The lamps, the long area ones in parts, strongest first, while there is room for the shadows of all."""
    def faces(li) -> int:
        return 0 if not li.cast_shadow else {"sun": 1, "area": 5}.get(li.kind, 6)

    room, out = PART_FACES - sum(map(faces, lamps)), []
    for li in lamps:
        n = 1
        if li.kind == "area":
            n = min(4, math.ceil(max(li.size_xy()) / PART)) if li.cast_shadow else 1
            n = max(1, min(n, 1 + room // 5))
            room -= 5 * (n - 1)
        out += _parts(li, n) if li.kind == "area" else [li]
    return out


def lamp_set(lights, key=None, centre=(0.0, 0.0, 0.0), radius: float = 10.0) -> LampSet:
    """The enabled lamps other than ``key`` as shader rows (eight float4 each), strongest at ``centre`` first."""
    on = [li for li in lights if li is not key and li.effective_power() > 0.0 and max(li.effective_color()) > 0.0]
    # how much light one can put on the scene: at its middle, or at its own edge of it when it hangs inside
    reach = max(0.25 * radius, 0.1)

    def strength(li) -> float:
        p = li.effective_power()
        if li.kind == "sun":
            return p
        d = max(float(np.linalg.norm(np.asarray(li.position, float) - centre)) - radius, reach)
        return p / ((math.pi if li.kind == "area" else 4.0 * math.pi) * d * d)

    on.sort(key=strength, reverse=True)
    out = LampSet(left_out=max(0, len(on) - MAX_LAMPS))
    rows = []
    for li in _cut(on[:MAX_LAMPS]):
        f, u, v = upright(li.direction, li.roll)
        p, col, size = li.effective_power(), np.asarray(li.effective_color(), float), max(float(li.size), 1e-3)
        cos_half, area, hu, hv = -1.0, 0.0, u, v
        if li.kind == "sun":
            size = math.tan(math.radians(float(li.size)) / 2.0)
        elif li.kind == "area":
            sx, sy = li.size_xy()
            hu, hv = 0.5 * sx * u, 0.5 * sy * v
            area = sx * sy
            p /= math.pi * area
            size = 0.5 * math.sqrt(area)
        else:
            p /= 4.0 * math.pi  # (checked against Cycles; Look.irradiance_at gives a point or spot lamp pi times less)
            if li.kind == "spot":
                cos_half = math.cos(math.radians(li.spot_angle) / 2.0)
        views = _views(li, f, u, v, np.asarray(centre, float), radius) if li.cast_shadow else {}
        rows.append([*li.position, KINDS[li.kind], *f, size, *(col * p), cos_half, li.diffuse, li.glossy,
                     max(float(li.spot_blend), 0.0), area, *hu, 0.0, *hv, 0.0, *([-1.0] * 6),
                     float(len(views) == 1), 0.0])
        out.views.append(views)
        out.names.append((li.name, li.kind, sum(x[:2] == (li.name, li.kind) for x in out.names)))
    if rows:
        out.rows = np.asarray(rows, np.float32)
    return out


def _same_view(a, b) -> bool:
    return a is not None and len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def _same_casters(a, b) -> bool:
    """Two frames' notes of what was drawn (raster.Raster.note): the same arrays, in the same places."""
    return a is not None and len(a) == len(b) and all(
        x[1] == y[1] and len(x[0]) == len(y[0]) and all(p is q for p, q in zip(x[0], y[0], strict=True))
        for x, y in zip(a, b, strict=True))


def _pick(c, want: tuple, side: int):
    """The copies one shadow view sees, as fine as it sees them: where the camera is doesn't matter, so the view can be kept."""
    view, proj, eye, _, _, half = want
    f, r, u = -view[2, :3], view[0, :3], view[1, :3]
    if not half:  # parallel rays: as from very far off
        wide = 1.0 / abs(float(proj[0, 0]))
        eye, half = np.asarray(eye, float) - f * 1000.0 * wide, 1e-3
    return c.pick(eye, (f, r, u), 2.0 * math.atan(half), 1.0, side)


class LampShadows:
    """The shadow views of a device's lamps, drawn again only when they would look different."""

    def __init__(self, raster):
        self.R = raster
        self.side = 0
        self.tex = None
        self.faces: dict[tuple, Face] = {}
        self.waiting = False  # some view still shows an older scene: the window should draw another frame
        self.drawn = 0  # views drawn by the last ``update`` (tests)
        self._turn = 0

    def _make(self, n: int, fine: bool) -> None:
        """Room for ``n`` views; a new texture forgets what the old one held."""
        import slangpy as spy

        side = 1024 if fine and n <= FINE_FACES else 512
        layers = next(k for k in (6, 12, FINE_FACES, 48, MAX_FACES) if n <= k)
        if self.tex is None or side != self.side or layers > self.tex.array_length:
            self.tex = self.R.dev.create_texture(
                type=spy.TextureType.texture_2d_array, format=spy.Format.d32_float, width=side, height=side,
                array_length=layers, usage=spy.TextureUsage.depth_stencil | spy.TextureUsage.shader_resource)
            self.side, self.faces = side, {}

    def update(self, enc, lamps: LampSet, casters, draw, whole: bool, fine: bool = True) -> None:
        """Bring the views up to date: ``draw(along, pixel)`` records what casts into the open pass
        (``along``: the way its rays go when they are parallel, else None; ``pixel``: a texel's width, at 1 m unless parallel).
        ``whole``: all of them now (a picture); else about ``FRAME_TRIANGLES`` a frame, the ones never drawn first."""
        self.waiting, self.drawn = False, 0
        wanted, n = {}, 0
        for name, views in zip(lamps.names, lamps.views, strict=True):
            if n + len(views) <= MAX_FACES:
                n += len(views)
                wanted.update({(name, side): v for side, v in views.items()})
        if not wanted:
            self.faces = {}
            return
        self._make(len(wanted), fine)
        assert self.tex is not None  # _make just did it
        self.faces = {k: f for k, f in self.faces.items() if k in wanted}
        free = sorted(set(range(self.tex.array_length)) - {f.layer for f in self.faces.values()}, reverse=True)
        for k, v in wanted.items():
            f = self.faces.get(k) or self.faces.setdefault(k, Face(free.pop()))
            f.want = v
        stale = [f for f in self.faces.values() if not (_same_view(f.drawn, f.want) and _same_casters(f.casters, casters))]
        stale.sort(key=lambda f: f.turn)  # (stable: the strongest lamps first)
        self._turn += 1
        R, spent = self.R, 0
        for i, f in enumerate(stale):
            if i and not whole and spent >= FRAME_TRIANGLES:
                self.waiting = True
                break
            view, proj, eye, _, _, half = f.want
            R.begin_targets(enc, [], self.tex, layer=f.layer)
            R.set_camera(view, proj, eye, view[2, :3])
            R.cull = vk_proj(proj) @ view
            R.pick = lambda c, f=f: _pick(c, f.want, self.side)
            R.triangles = 0
            try:
                draw(None if half else -view[2, :3], self._texel(proj, half))
            finally:
                R.cull = R.pick = None
                R.end()
            spent += R.triangles
            f.drawn, f.casters, f.turn = f.want, casters, self._turn
            self.drawn += 1

    def _texel(self, proj, half: float) -> float:
        return 2.0 * half / self.side if half else 2.0 / (self.side * abs(proj[0, 0]))

    def block(self, lamps: LampSet, exposure: float) -> dict:
        """The film block's lamp fields."""
        rows, views = lamps.rows.copy(), []
        for i, name in enumerate(lamps.names):
            for side in lamps.views[i]:
                f = self.faces.get((name, side))
                if f is None or f.drawn is None:
                    continue
                view, proj, _, far, near, half = f.drawn
                rows[i, 24 + side] = len(views)
                views.append(np.concatenate([(vk_proj(proj) @ view).ravel(), [f.layer, near, far, self._texel(proj, half)]]))
        R = self.R
        none = R.no_lamps()
        return none if not len(rows) else {
            "lamp_n": len(rows), "lamp_least": 5e-4 / max(float(exposure), 1e-9),
            "lamp_rows": R.buffer(rows, cols=4),
            "lamp_views": R.buffer(np.asarray(views, np.float32), cols=4) if views else none["lamp_views"],
            "lamp_maps": self.tex if views else none["lamp_maps"], "lamp_side": float(max(self.side, 1))}

