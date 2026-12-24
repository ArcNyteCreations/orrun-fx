# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene map: every object in the scene as a cheap proxy, seen from above, from the side or in its own orbit.

Owner 2026-12-19 ("Map has to work"): a map of the objects in the scene around you, from the "one stage" mockup
(docs/plans/scene-map.md). Objects are boxes; brick objects (field models) add the centres of their occupied
bricks as points. Never meshes and never splats (owner card 2026-12-19: boxes + brick points), so a whole town
stays cheap. The map has its own camera (:class:`MapCamera`): moving it never moves the shot camera.

Nothing here imports Qt: the app's Map drawer, the headless ``scene_map`` command and the tests share it. The
drawing is in ``render/scene_map_draw.py``.

Find filters (``parse_query``) are the same text in the Find page and the map:

- bare words match the object's name (any part, any case);
- ``type:<kind>`` its kind (``rigid_box``, ``fluid_block``... or a short word: rigid, fluid, gas, cloth, debris...);
- ``near:<name>`` within 10 m of that object's box, ``near:<name>,<metres>`` within that distance;
- ``above:<metres>`` / ``below:<metres>``: the box reaches above / below that height.

Terms all have to hold. Unknown ``key:`` words are names, so a name with a colon still finds itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MAX_BRICK_POINTS = 4096  # per brick object: the finest level with at most this many bricks
NEAR_DEFAULT = 10.0  # metres for near:<name> with no distance
POINT_SIZE = 0.05  # m: a proxy for an object that is only a point (a character before its body exists)
VOLUME_KINDS = ("fluid_block", "gas_domain", "mpm_domain", "weather")  # boxes things sit inside: picked only when nothing else is
_BOX = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float)  # unit-cube corners, x fastest

# short words for type: (a word matches every kind it lists; a full kind name always matches itself)
TYPE_WORDS = {
    "rigid": ("rigid_box",), "box": ("rigid_box", "animated_box"), "fluid": ("fluid_block",),
    "water": ("fluid_block",), "liquid": ("fluid_block",), "gas": ("gas_domain", "gas_source"),
    "smoke": ("gas_domain", "gas_source"), "fire": ("gas_source",), "mpm": ("mpm_domain", "mpm_body"),
    "sand": ("mpm_body",), "snow": ("mpm_body",), "cloth": ("garment", "strap"), "garment": ("garment",),
    "debris": ("breakable",), "breakable": ("breakable",), "metal": ("metal_sheet",), "sheet": ("metal_sheet",),
    "collider": ("mesh_collider", "field_collider", "animated_box"), "character": ("character",),
    "body": ("character",), "hair": ("hair",), "hardware": ("hardware",), "brick": ("brick",),
    "field": ("brick",), "model": ("brick",), "domain": VOLUME_KINDS[:3],
}


@dataclass
class Proxy:
    """One object on the map: its name, kind, box corners (8, 3), its rough shape as a few boxes (``parts``, each
    (8, 3); None when the one box is its shape) and, for brick objects, occupied-brick centres."""

    name: str
    kind: str
    corners: np.ndarray
    points: np.ndarray | None = None
    parts: list[np.ndarray] | None = None

    @property
    def boxes(self) -> list[np.ndarray]:
        """What the map draws and picks: the shape boxes, or the one box."""
        return self.parts if self.parts else [self.corners]

    @property
    def lo(self) -> np.ndarray:
        return self.corners.min(0)

    @property
    def hi(self) -> np.ndarray:
        return self.corners.max(0)

    def as_dict(self) -> dict:
        lo, hi = self.lo, self.hi
        out = {"name": self.name, "kind": self.kind, "lo": [round(float(v), 4) for v in lo],
               "hi": [round(float(v), 4) for v in hi], "centre": [round(float(v), 4) for v in (lo + hi) / 2]}
        if self.points is not None:
            out["brick_points"] = len(self.points)
        if self.parts:
            out["shape_boxes"] = len(self.parts)
        return out


def box(lo, hi) -> np.ndarray:
    """The 8 corners of the axis-aligned box lo..hi."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return lo + _BOX * (hi - lo)


def oriented_box(centre, rotation, half) -> np.ndarray:
    """The 8 corners of a box at ``centre`` turned by ``rotation`` (3x3) with half sizes ``half``."""
    local = (_BOX * 2 - 1) * np.asarray(half, float)
    return local @ np.asarray(rotation, float).T + np.asarray(centre, float)


MAX_SHAPE_BOXES = 8
SHAPE_SAMPLE = 2048
_SHAPE_CACHE: dict = {}  # sampled points -> boxes: the map redraws often, the shapes rarely change


def _volume(lo, hi, eps) -> float:
    return float(np.prod(np.maximum(hi - lo, 0.0) + eps))


def shape_boxes(points, max_boxes: int = MAX_SHAPE_BOXES, pad: float = 0.0, min_gain: float = 0.03
                ) -> list[np.ndarray] | None:
    """An object's rough shape as up to ``max_boxes`` axis-aligned boxes round its points (a person: trunk, head,
    arms and legs; an L-shaped house: its two wings), or None when one box already fits it. Greedy: split the box
    whose cut saves the most empty space, at one of a few cut places along each axis, while a cut saves at least
    ``min_gain`` of the whole box. ``pad`` grows every box (brick centres: half a brick)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 16 or max_boxes < 2:
        return None
    key = (hash(pts.tobytes()), len(pts), max_boxes, pad, min_gain)
    if key in _SHAPE_CACHE:
        return _SHAPE_CACHE[key]
    if len(_SHAPE_CACHE) > 512:
        _SHAPE_CACHE.clear()
    got = _SHAPE_CACHE[key] = _shape_boxes(pts, max_boxes, pad, min_gain)
    return got


def _shape_boxes(full, max_boxes, pad, min_gain) -> list[np.ndarray] | None:
    pts = full
    if len(pts) > SHAPE_SAMPLE:  # cut on a sample, then grow the boxes over every point
        pts = pts[np.linspace(0, len(pts) - 1, SHAPE_SAMPLE).astype(int)]
    lo, hi = pts.min(0), pts.max(0)
    eps = max(float(np.linalg.norm(hi - lo)) * 0.02, 2 * pad, 1e-6)  # flat things still have some size
    whole = _volume(lo, hi, eps)
    groups = [pts]
    while len(groups) < max_boxes:
        best = None
        for gi, g in enumerate(groups):
            if len(g) < 8:
                continue
            glo, ghi = g.min(0), g.max(0)
            vol = _volume(glo, ghi, eps)
            for ax in range(3):
                if ghi[ax] - glo[ax] < eps:
                    continue
                vals = np.sort(g[:, ax])
                cuts = [vals[int(q * (len(vals) - 1))] for q in (0.2, 0.35, 0.5, 0.65, 0.8)]
                cuts.append(vals[int(np.argmax(np.diff(vals)))])  # the widest gap: where two parts come apart
                for cut in cuts:
                    a, b = g[g[:, ax] <= cut], g[g[:, ax] > cut]
                    if len(a) < 4 or len(b) < 4:
                        continue
                    gain = vol - _volume(a.min(0), a.max(0), eps) - _volume(b.min(0), b.max(0), eps)
                    if best is None or gain > best[0]:
                        best = (gain, gi, a, b)
        if best is None or best[0] < min_gain * whole:
            break
        _, gi, a, b = best
        groups[gi:gi + 1] = [a, b]
    if len(groups) < 2:
        return None
    glo = np.stack([g.min(0) for g in groups])
    ghi = np.stack([g.max(0) for g in groups])
    if len(full) > len(pts):  # a point no box holds goes to the nearest box, which grows to hold it
        held = np.zeros(len(full), bool)
        for a, b in zip(glo, ghi, strict=True):
            held |= np.all((full >= a) & (full <= b), axis=1)
        loose = full[~held]
        if len(loose):
            out = np.maximum(glo[None] - loose[:, None], 0) + np.maximum(loose[:, None] - ghi[None], 0)
            near = np.argmin((out ** 2).sum(2), axis=1)
            for k in np.unique(near):
                mine = loose[near == k]
                glo[k], ghi[k] = np.minimum(glo[k], mine.min(0)), np.maximum(ghi[k], mine.max(0))
    return [box(a - pad, b + pad) for a, b in zip(glo, ghi, strict=True)]


def _euler(deg) -> np.ndarray:
    rx, ry, rz = (math.radians(float(v)) for v in deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _static_points(obj) -> np.ndarray | None:
    """World points of an object whose data holds a point list (meshes, colliders), at its start pose."""
    pts = getattr(obj, "points", None)
    if pts is None or not len(pts):
        return None
    try:
        p = np.asarray(pts, float).reshape(-1, 3)
    except ValueError:
        return None
    return p * float(getattr(obj, "scale", None) or 1.0) + np.asarray(getattr(obj, "position", None) or (0, 0, 0), float)


def _static_corners(obj) -> np.ndarray | None:
    """Corners from what the object's own data says (its start pose), or None when it has no place of its own."""
    g = lambda k: getattr(obj, k, None)  # noqa: E731
    if g("ground_center") is not None:  # weather: its patch of ground (the sky is kilometres wide)
        c, half = np.asarray(g("ground_center"), float), 0.5 * float(g("ground_size") or 0.0)
        return box(c - (half, half, 0.0), c + (half, half, 0.0))
    if g("flow") is not None and g("attach_to"):
        return None  # a tap: with the box it rides on
    if g("flow") is not None and any(g("rotation") or ()):
        from ..coupling.forces import _rotate

        lo, hi = np.asarray(g("lo"), float), np.asarray(g("hi"), float)
        return 0.5 * (lo + hi) + (box(lo, hi) - 0.5 * (lo + hi)) @ _rotate(g("rotation")).T
    if g("lo") is not None and g("hi") is not None:
        return box(g("lo"), g("hi"))
    if g("attach_to") is not None and g("solver") == "force":  # wind, a vortex or a magnet: where it stands
        if g("attach_to"):
            return None  # with the box it rides on
        r = 0.25 if g("type") == "wind" and g("shape") == "everywhere" else min(float(g("radius") or 0.0), 1.0)
        return box(np.asarray(g("position"), float) - r, np.asarray(g("position"), float) + r)
    p = _static_points(obj)
    if p is not None:
        return box(p.min(0), p.max(0))
    if g("half_extents") is not None:
        half = np.asarray(g("half_extents"), float)
        keys = g("keys") or []
        pos = g("position")
        if pos is None and keys:
            pos, rot = keys[0].position, getattr(keys[0], "rotation", (0, 0, 0))
        else:
            rot = g("rotation") or (0, 0, 0)
        if pos is None or not np.any(half):
            return None
        return oriented_box(pos, _euler(rot), half)
    if g("center") is not None and g("size") is not None:
        c, s = np.asarray(g("center"), float), np.asarray(g("size"), float)
        return box(c - s / 2, c + s / 2)
    size = g("size")
    if size is not None and g("position") is not None:  # a metal sheet: size across, thickness through
        w, d = size
        half = np.array([w / 2, d / 2, max(float(g("thickness") or 0.0), 1e-3) / 2])
        return oriented_box(g("position"), _euler(g("rotation") or (0, 0, 0)), half)
    if g("start") is not None and g("end") is not None and not isinstance(g("start"), float | int):  # a strap
        p = np.array([g("start"), g("end"), *(g("path") or ())], float)
        pad = float(g("width") or 0.0) / 2
        return box(p.min(0) - pad, p.max(0) + pad)
    panels = g("panels")
    if panels:  # a garment before it is simulated: its panels where they were placed
        pts = []
        for pn in panels:
            out = np.asarray(pn.outline, float)
            if len(out):
                R = _euler(getattr(pn, "rotation", (0, 0, 0)))
                loc = np.c_[out, np.zeros(len(out))] @ R.T + np.asarray(pn.position, float)
                pts.append(loc)
        if pts:
            p = np.concatenate(pts)
            return box(p.min(0), p.max(0))
        return None
    if g("position") is not None:  # characters and field colliders before their bodies exist: a marker
        p = np.asarray(g("position"), float)
        return box(p - POINT_SIZE, p + POINT_SIZE)
    return None


def brick_points(gen, limit: int = MAX_BRICK_POINTS) -> tuple[np.ndarray, np.ndarray] | None:
    """Centres of a brick generation's occupied bricks at the finest level with at most ``limit`` bricks (the
    narrow band round the surface, never the dense top when a finer level fits), and the store's box."""
    levels = int(getattr(gen, "levels", 0))
    if not levels:
        return None
    origin, cell = np.asarray(gen.origin, float), float(gen.cell)
    best = None
    for lv in range(levels):
        coord = np.asarray(gen.level(lv)[0], np.int64).reshape(-1, 3)
        if len(coord):
            best = (lv, coord)
            if len(coord) <= limit:
                break
    if best is None:
        return None
    lv, coord = best
    if len(coord) > limit:  # even the top is too many: thin evenly
        coord = coord[np.linspace(0, len(coord) - 1, limit).astype(int)]
    side = 8 * cell * (1 << lv)
    pts = origin + (coord + 0.5) * side
    return pts, box(pts.min(0) - side / 2, pts.max(0) + side / 2)


def proxies(scene, shown: dict[str, np.ndarray] | None = None, brick_gen=None, hidden=(),
            shapes: dict[str, np.ndarray] | None = None) -> list[Proxy]:
    """One proxy per object of ``scene`` (every kind it holds) and per brick object.

    shown: name -> corners (8, 3) where the shown frame has the object somewhere else than its data says (the
    app's simulated bodies, posed characters, draped cloth). brick_gen: name -> the brick object's generation
    (``Engine.brick_gen``); without it a brick object has no proxy. shapes: name -> world points as the shot
    shows the object (a posed character's mesh, draped cloth), for its rough shape. Objects with no place yet are
    left out.
    """
    from ..core.commands import _kind_of

    shown = shown or {}
    shapes = shapes or {}
    out: list[Proxy] = []
    for obj in scene.objects():
        if obj.name in hidden:
            continue
        try:
            kind = _kind_of(obj)
        except StopIteration:
            kind = type(obj).__name__.lower()
        c = shown.get(obj.name)
        pts = shapes.get(obj.name)
        if pts is None and c is None:
            pts = _static_points(obj)  # a moved body's start-pose points would be in the wrong place
        c = np.asarray(c, float) if c is not None else _static_corners(obj)
        if c is not None and np.all(np.isfinite(c)):
            out.append(Proxy(obj.name, kind, c, parts=shape_boxes(pts) if pts is not None else None))
    for b in getattr(scene, "bricks", None) or []:
        name = b.get("name", "")
        if name in hidden or brick_gen is None:
            continue
        try:
            got = brick_points(brick_gen(name))
        except Exception:  # noqa: BLE001 - a store that is not loaded is simply not on the map
            got = None
        if got is not None:
            side = float(np.ptp(got[1], 0).min()) if len(got[0]) < 2 else _brick_side(got)
            out.append(Proxy(name, "brick", got[1], got[0], parts=shape_boxes(got[0], pad=side / 2)))
    return out


def _brick_side(got) -> float:
    """The brick size behind brick_points' answer: its box is the centres' box grown by half a brick."""
    pts, corners = got
    return float(np.max(corners.max(0) - pts.max(0)) * 2)


def bounds(items: list[Proxy]) -> tuple[np.ndarray, np.ndarray] | None:
    if not items:
        return None
    c = np.concatenate([p.corners for p in items])
    return c.min(0), c.max(0)


# -- Find filters -------------------------------------------------------------------------------------------------
@dataclass
class Query:
    words: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    near: list[tuple[str, float]] = field(default_factory=list)
    above: float | None = None
    below: float | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.words or self.types or self.near or self.above is not None or self.below is not None)


def parse_query(text: str) -> Query:
    q = Query()
    for tok in str(text or "").split():
        key, sep, val = tok.partition(":")
        key = key.lower()
        if not sep or not val or key not in ("type", "near", "above", "below"):
            q.words.append(tok.lower())
        elif key == "type":
            q.types.append(val.lower())
        elif key == "near":
            name, _, dist = val.partition(",")
            try:
                q.near.append((name, float(dist) if dist else NEAR_DEFAULT))
            except ValueError:
                q.errors.append(f"near:{val}: the distance must be metres, as near:{name},5")
                q.near.append((name, NEAR_DEFAULT))
        else:
            try:
                setattr(q, key, float(val.rstrip("m")))
            except ValueError:
                q.errors.append(f"{tok}: {key} takes metres, as {key}:20")
    return q


def _type_ok(kind: str, word: str) -> bool:
    return word == kind or kind in TYPE_WORDS.get(word, ()) or kind.startswith(word + "_")


def box_gap(alo, ahi, blo, bhi) -> float:
    """Distance between two axis-aligned boxes (0 when they touch or overlap)."""
    d = np.maximum(0.0, np.maximum(np.asarray(blo) - ahi, np.asarray(alo) - bhi))
    return float(np.linalg.norm(d))


def matches(items: list[Proxy], query: Query | str) -> list[Proxy]:
    """The proxies the Find filter keeps, in order. A near: name that is not in the scene keeps nothing."""
    q = parse_query(query) if isinstance(query, str) else query
    if q.empty:
        return list(items)
    by_name = {p.name: p for p in items}
    anchors = []
    for name, dist in q.near:
        a = by_name.get(name) or next((p for p in items if p.name.lower() == name.lower()), None)
        if a is None:
            return []
        anchors.append((a, dist))
    out = []
    for p in items:
        lo, hi = p.lo, p.hi
        nm = p.name.lower()
        if any(w not in nm for w in q.words):
            continue
        if q.types and not any(_type_ok(p.kind, t) for t in q.types):
            continue
        if any(a is p or box_gap(lo, hi, a.lo, a.hi) > d for a, d in anchors):
            continue
        if q.above is not None and hi[2] < q.above:
            continue
        if q.below is not None and lo[2] > q.below:
            continue
        out.append(p)
    return out


def height_slice(items: list[Proxy], lo: float | None, hi: float | None) -> list[Proxy]:
    """The proxies that reach into the height range lo..hi (None: open on that side)."""
    out = []
    for p in items:
        z0, z1 = float(p.corners[:, 2].min()), float(p.corners[:, 2].max())
        if (lo is None or z1 >= lo) and (hi is None or z0 <= hi):
            out.append(p)
    return out


# -- the map's own camera -------------------------------------------------------------------------------------------
VIEWS = ("plan", "side", "3d")
_VIEW_ANGLES = {"plan": (90.0, 90.0), "side": (90.0, 0.0), "3d": (45.0, 35.264)}  # yaw, pitch (degrees)


class MapCamera:
    """An orthographic camera for the map: Plan looks straight down (north, +Y, up the screen), Side looks along
    +Y (height up the screen), 3D orbits. It belongs to the map: the shot camera never moves with it."""

    def __init__(self, view: str = "plan"):
        self.target = np.zeros(3)
        self.scale = 40.0  # pixels per metre
        self.view = "plan"
        self.yaw = self.pitch = 0.0
        self.set_view(view)

    def set_view(self, view: str) -> None:
        if view not in VIEWS:
            raise ValueError(f"view must be one of {', '.join(VIEWS)}, not {view!r}")
        self.view = view
        yaw, pitch = _VIEW_ANGLES[view]
        self.yaw, self.pitch = math.radians(yaw), math.radians(pitch)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward (into the screen), right and up, in world space."""
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        f = np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), -sp])
        r = np.array([math.sin(self.yaw), -math.cos(self.yaw), 0.0])
        u = np.cross(r, f)
        return f, r, u

    def project(self, p, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> screen (N, 2) and depth along the view (N,), larger = farther."""
        f, r, u = self.basis()
        rel = np.atleast_2d(np.asarray(p, float)) - self.target
        sx = w * 0.5 + (rel @ r) * self.scale
        sy = h * 0.5 - (rel @ u) * self.scale
        return np.stack([sx, sy], 1), rel @ f

    def ray(self, x: float, y: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """The view ray through a pixel: (origin far in front of everything, unit direction)."""
        f, r, u = self.basis()
        p = self.target + ((x - w * 0.5) / self.scale) * r + ((h * 0.5 - y) / self.scale) * u
        return p - f * 1e6, f

    def fit(self, lo, hi, w: int, h: int, margin: float = 0.9) -> None:
        """Show the whole box lo..hi."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            return
        self.target = (lo + hi) / 2
        xy, _ = self.project(box(lo, hi), w, h)
        span = np.maximum(np.ptp(xy, 0) / self.scale, 1e-3)
        self.scale = float(np.clip(margin * min(w / span[0], h / span[1]), 1e-4, 1e6))

    def orbit(self, dx: float, dy: float) -> None:
        """Drag in 3D: turn round the target (degrees per pixel 0.4). Plan and Side switch to 3D first."""
        if self.view != "3d":
            self.view = "3d"
        self.yaw -= math.radians(dx * 0.4)
        self.pitch = float(np.clip(self.pitch + math.radians(dy * 0.4), math.radians(-89), math.radians(89.9)))

    def pan(self, dx: float, dy: float) -> None:
        _, r, u = self.basis()
        self.target = self.target - (dx / self.scale) * r + (dy / self.scale) * u

    def zoom(self, factor: float, at: tuple[float, float] | None = None, w: int = 0, h: int = 0) -> None:
        """Zoom by ``factor`` (>1 closer), keeping the world point under ``at`` (pixels) where it is."""
        factor = float(np.clip(factor, 1e-3, 1e3))
        if at is not None and w and h:
            _, r, u = self.basis()
            ox, oy = at[0] - w * 0.5, h * 0.5 - at[1]
            before = ox / self.scale * r + oy / self.scale * u
            self.scale = float(np.clip(self.scale * factor, 1e-4, 1e6))
            after = ox / self.scale * r + oy / self.scale * u
            self.target = self.target + before - after
        else:
            self.scale = float(np.clip(self.scale * factor, 1e-4, 1e6))

    def state(self) -> dict:
        return {"view": self.view, "target": [float(v) for v in self.target], "scale": self.scale,
                "yaw": math.degrees(self.yaw), "pitch": math.degrees(self.pitch)}


def _ray_aabb(o, d, lo, hi) -> float | None:
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)
    t0, t1 = (lo - o) * inv, (hi - o) * inv
    tn, tf = float(np.max(np.minimum(t0, t1))), float(np.min(np.maximum(t0, t1)))
    return tn if tf >= max(tn, 0.0) else None


def pick(cam: MapCamera, items: list[Proxy], x: float, y: float, w: int, h: int, pad_px: float = 3.0) -> str | None:
    """The object under the pixel: the nearest box the view ray meets; boxes things sit in (fluid, gas and MPM
    domains) only when nothing else is there. A few pixels of slack so thin and small objects can be clicked."""
    o, d = cam.ray(x, y, w, h)
    pad = pad_px / cam.scale
    best = None
    for p in items:
        hits = [t for c in p.boxes if (t := _ray_aabb(o, d, c.min(0) - pad, c.max(0) + pad)) is not None]
        if not hits:
            continue
        t = min(hits)
        key = (p.kind in VOLUME_KINDS, t)
        if best is None or key < best[0]:
            best = (key, p.name)
    return best[1] if best else None


# -- the shot camera ------------------------------------------------------------------------------------------------
def shot_frustum(eye, target, fov: float, aspect: float, length: float | None = None, up=(0.0, 0.0, 1.0)
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The shot camera's apex (3,) and the four corners (4, 3) of its view ``length`` metres out (default: to
    the target and half again), top-left, top-right, bottom-right, bottom-left. ``fov`` is vertical, radians."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    dist = float(np.linalg.norm(f))
    f = f / max(dist, 1e-9)
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-9:  # looking straight up or down: any right will do
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    L = float(length) if length is not None else max(dist * 1.5, 1e-3)
    ty = math.tan(0.5 * fov)
    tx = ty * aspect
    c = [eye + L * (f + sx * tx * r + sy * ty * u) for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return eye, np.array(c)


def shot_camera_of(scene, view_camera=None) -> dict | None:
    """The shot camera as {"eye", "target", "fov" (radians), "aspect", "source"}: the render settings' camera when
    set, else the viewport's (an OrbitCamera, in the app), else None."""
    rs = getattr(scene, "render", None)
    aspect = (rs.width / max(1, rs.height)) if rs is not None else 16 / 9
    cam = getattr(rs, "camera", None) if rs is not None else None
    if cam:
        return {"eye": np.asarray(cam["eye"], float), "target": np.asarray(cam["target"], float),
                "fov": math.radians(float(cam.get("fov", 40.0))), "aspect": aspect, "source": "render settings"}
    if view_camera is not None:
        return {"eye": np.asarray(view_camera.eye(), float), "target": np.asarray(view_camera.target, float),
                "fov": float(view_camera.fov), "aspect": aspect, "source": "viewport"}
    return None


def label(p: Proxy, ground: float = 0.0) -> str:
    """The map's label for a picked object: its name, and how high it is when that is far above the ground."""
    up = float(p.lo[2]) - ground
    return f"{p.name} · {up:,.0f} m up" if up >= 20.0 else p.name


def summary(items: list[Proxy]) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    for p in items:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    b = bounds(items)
    return {"objects": len(items), "kinds": kinds,
            "bounds": None if b is None else [[round(float(v), 4) for v in b[0]], [round(float(v), 4) for v in b[1]]]}
