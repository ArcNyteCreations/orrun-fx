# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt layers on brick generations (docs/SCULPT_MODE.md "On bricks").

A layer's strokes are replayed dab by dab by the compiled core (``orrunfx_core.SculptStroke``, native/orrunfx-core
src/sculpt.rs) into two single-level brick generations on the layer's lattice (vertex ``g`` at ``g * cell``):

- the **base**: the field under the layer, put into a brick the first time a dab reaches it;
- the **work**, one per corrective key: the base with the key's strokes.

A brick the strokes never changed is the same page in both, so the layer's correction (``Correction``: work - base)
costs nothing where they share it, Undo hands back the exact generations, and a save writes only the chunks a stroke
changed (unified/genstore.py). Python here only drives the dabs: symmetry copies, the body's rest map, the tissue
gate and the painted mask (a ``canvas.Canvas``, not distances), and the field evaluations that fill new bricks.
"""

from __future__ import annotations

import math
import hashlib
import threading
from typing import Any, cast

import numpy as np

from .brushes import WHOLE_STROKE, Stroke, StrokeError, copies, product
from .canvas import Canvas, Lazy

BAND = 8.0  # cells either side of the surface an 8-bit page holds (1/16 cell steps)
# A body layer is sampled at posed points taken back to its rest frames, and at a deep bend (an elbow past its
# corrective's key) those land up to ~2 cm under the rest skin: its pages hold twice as far (1/8 cell steps).
BODY_BAND = 16.0
MARGIN = 2048  # bricks of room around where a layer starts (a grab can carry the surface this far)
PAGE = 512


def _core():
    from ..core import native

    core = native._core
    if core is None or not hasattr(core, "SculptStroke"):
        raise StrokeError("sculpting needs the compiled core (native/orrunfx-core); reinstall Orrun FX")
    return core


def empty_gen(cell: float, near, band: float = BAND) -> object:
    """An empty single-level generation on the lattice of ``cell`` metres holding distances within ``band`` cells,
    with room around world point ``near``."""
    core = _core()
    g = np.floor(np.asarray(near, np.float64) / cell).astype(np.int64)
    org = (np.floor_divide(g, 8) - MARGIN) * 8
    return core.BrickGen([float(v) * cell for v in org], float(cell), float(band), 1.0, False, [0, 0, 0], [0, 0, 0], -1.0,
                         [np.zeros((0, 3), np.int32)], [np.zeros((0, PAGE), np.uint8)], np.zeros(0, np.uint32),
                         np.zeros((0, 10), np.uint8))  # fmt: skip


class Correction:
    """One keyed grid of a layer: work - base, read trilinearly on the layer's lattice (0 where they agree).

    A ``measured`` layer's work holds true distances to the moved surface (every stroke of it has ``remeasure``), so
    given the field under it (``child``) ``sample`` answers the change to that work's own distance instead of adding
    the two pages' difference to a distance measured from the old surface."""

    __slots__ = ("_slope", "_stats", "base", "cell", "measured", "work")

    def __init__(self, work, base, measured: bool = False):
        self.work, self.base = work, base
        self.cell = float(work.cell)
        self.measured = bool(measured)
        self._stats = None
        self._slope = None

    def stats(self) -> dict:
        if self._stats is None:
            self._stats = _core().sculpt_correction_stats(self.work, self.base)
        return self._stats

    def tall(self):
        """The box (lo, hi) where a measured layer's surface is past the band from the field's under it, or None."""
        return self.stats()["tall"] if self.measured else None

    def sample(self, p: np.ndarray, child: np.ndarray | None = None) -> np.ndarray:
        """What the layer adds to the field under it at world points; ``child``: that field's distance there."""
        p = np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3))
        if not self.stats()["bricks"]:
            return np.zeros(len(p))
        if self.measured and child is not None:
            c = np.ascontiguousarray(np.asarray(child, np.float64).reshape(-1))
            return np.asarray(_core().sculpt_layer_distance(self.work, self.base, p, c, self.tall())) - c
        return np.asarray(_core().sculpt_correction(self.work, self.base, p))

    def bounds(self):
        s = self.stats()
        if s["lo"] is None:
            return None
        return np.asarray(s["lo"], np.float64), np.asarray(s["hi"], np.float64)

    def reach(self) -> float:
        """How far the correction moves the surface outward at most (metres)."""
        return max(-float(self.stats()["min"]), 0.0)

    def extent(self) -> float:
        """The largest change either way (metres)."""
        s = self.stats()
        return max(-float(s["min"]), float(s["max"]), 0.0)

    def slope(self) -> float:
        """An upper bound on what the correction adds to the field's gradient."""
        if not self.measured:
            return float(self.stats()["slope"])
        if self._slope is None:
            s = _core().sculpt_correction_stats(self.work, self.base, True)
            self._slope = max(float(s["work_slope"]) - 1.0, 0.0) + 0.1
        return self._slope

    def empty(self) -> bool:
        return not self.stats()["bricks"]

    def digest(self) -> str:
        kind = "|measured" if self.measured else ""
        return hashlib.sha1(f"{self.work.hash()}|{self.base.hash()}{kind}".encode()).hexdigest()[:20]

    def nbytes(self) -> int:
        return int(self.work.nbytes())


class GenBand:
    """A layer's weighted corrections as a recipe ``band`` store (``orrunfx.fields.core.band``: sample, slope)."""

    def __init__(self, parts: list[tuple[Correction, float]]):
        self.parts = [(c, float(w)) for c, w in parts if w != 0 and not c.empty()]
        self.cell = self.parts[0][0].cell if self.parts else 1.0
        self.tiles: dict = {}  # no float tiles: the corrections live in brick generations
        self.wants_child = any(c.measured for c, _ in self.parts)  # sample(p, child): see Correction

    def sample(self, p: np.ndarray, child: np.ndarray | None = None) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.zeros(len(p))
        for c, w in self.parts:
            out += w * c.sample(p, child)
        return out

    def box(self):
        """The box holding every surface point the layer moved past its band (lo, hi), or None."""
        bs = [c.bounds() for c, _ in self.parts if c.tall() is not None]
        return (np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0)) if bs else None

    def slope(self) -> float:
        return sum(c.slope() * abs(w) for c, w in self.parts)

    def reach(self) -> float:
        return sum(c.extent() * abs(w) for c, w in self.parts)

    def nbytes(self) -> int:
        return sum(c.nbytes() for c, _ in self.parts)

    def digest(self) -> str:
        h = hashlib.sha1()
        for c, w in self.parts:
            h.update(f"{c.digest()}:{w!r};".encode())
        return "gband-" + h.hexdigest()[:20]

    def register(self) -> str:
        from ..fields.core.band import STORES

        sid = self.digest()
        STORES[sid] = cast("Any", self)  # duck-typed as a BandStore (sample, slope, reach)
        return sid


class LayerGens:
    """A layer's replayed state: the base generation, a work generation per corrective key, the painted mask."""

    __slots__ = ("base", "cell", "hidden", "mask", "mask_known", "measured", "sets", "works")

    def __init__(self, cell: float, base, works: dict | None = None, mask: Canvas | None = None,
                 sets: Canvas | None = None, hidden: frozenset = frozenset()):
        self.cell = float(cell)
        self.base = base
        self.works: dict = dict(works or {})
        self.mask = mask if mask is not None else Canvas(cell)
        self.sets = sets if sets is not None else Canvas(cell)  # face set ids (0 = none), sculpt/ops.py
        self.hidden: frozenset = frozenset(hidden)  # hidden face sets: protected like the mask
        self.measured: bool | None = None  # whether every stroke ends re-measured (None: no stroke yet)
        self.mask_known = True  # False for a state taken from a node's stored generations (no mask kept)

    @staticmethod
    def start(cell: float, near, band: float = BAND) -> LayerGens:
        return LayerGens(cell, empty_gen(cell, near, band))

    def copy(self) -> LayerGens:
        """A copy to go on from (generations are immutable, so only the mask is copied)."""
        out = LayerGens(self.cell, self.base, self.works, self.mask.copy(), self.sets.copy(), self.hidden)
        out.mask_known, out.measured = self.mask_known, self.measured
        return out

    def work(self, key):
        return self.works.get(key, self.base)

    def grids(self) -> dict:
        """{key: Correction}, the layer's keyed corrections."""
        return {k: Correction(w, self.base, bool(self.measured)) for k, w in self.works.items()}

    def field(self, key, base_fn, near: bool = False):
        """World points -> the field with this layer's ``key`` strokes on it. ``near``: only right within the band
        (a dab finding the surface), without looking over the whole layer first."""
        w = self.works.get(key)
        corr = Correction(w, self.base, bool(self.measured)) if w is not None else None

        def f(q):
            q = np.asarray(q, np.float64).reshape(-1, 3)
            d = np.asarray(base_fn(q), np.float64).reshape(-1)
            if corr is None:
                return d
            if near:
                q = np.ascontiguousarray(q)
                if corr.measured:
                    return np.asarray(_core().sculpt_layer_distance(corr.work, corr.base, q, np.ascontiguousarray(d)))
                return d + np.asarray(_core().sculpt_correction(corr.work, corr.base, q))
            return d + corr.sample(q, d)

        return f

    def all_gens(self) -> list:
        return [self.base, *self.works.values()]

    def nbytes(self) -> int:
        """Bytes this state holds beyond the base (what remembering it costs, roughly)."""
        return sum(int(w.nbytes()) for w in self.works.values()) + self.mask.nbytes() + self.sets.nbytes()


def _touches(base_fn, built: float, pts: np.ndarray, r: float) -> bool:
    """Whether any dab centre is within a radius of the surface (the base, moved by at most what the layer built)."""
    return bool((np.abs(np.asarray(base_fn(pts), np.float64)) < 2.0 * r + built).any())


def replay(lg: LayerGens, key, st: Stroke, base_fn, gate: Lazy | None = None, to_canvas=None, on_dab=None,
           target: Lazy | None = None) -> None:
    """Every dab of a stroke, through its symmetry copies, into ``lg`` (the work generation of ``key`` and the
    base). ``base_fn``: world points -> the field under the layer. ``to_canvas``: optional map of world dab centres
    into the layer's own space (a body's rest pose). ``on_dab(work, dirty)``: called after each dab with the work
    generation and the bricks it changed or added (the live viewport's update). ``target``: the distance to the
    surface the Project brush goes to, on the layer's lattice (without one its strokes change nothing)."""
    from . import ops as OP

    if isinstance(st, OP.Op):
        OP.apply(lg, key, st, base_fn)
        return
    if not len(st.dabs) or (st.brush == "project" and target is None):
        return
    core = _core()
    if st.brush != "mask":
        lg.measured = st.remeasure and lg.measured is not False
    params = st.to_dict()
    params.pop("dabs", None)
    maps = copies(st)
    o = np.asarray(st.origin, np.float64)
    built = None
    for i, (M, off) in enumerate(maps):
        pts = product(st.dabs[:, :3] - o, M.T) + o + off
        if to_canvas is not None:
            pts = np.asarray(to_canvas(pts), np.float64)
        if i and st.brush not in WHOLE_STROKE:
            if built is None:
                w = lg.works.get(key)
                built = Correction(w, lg.base).extent() if w is not None else 0.0
            if not _touches(base_fn, built, pts, st.radius):
                continue  # a mirror copy that lands on nothing (one arm, no other side): nothing to do
        s = core.SculptStroke(lg.work(key), lg.base, params)
        if st.brush in WHOLE_STROKE:
            if len(pts) > 1:
                _dab(s, lg, key, st, base_fn, gate, pts[0], float(st.dabs[-1, 3]), pts[-1] - pts[0])
        else:
            # the hand's own moves (an older stroke's: sculpt.rs)
            pull = st.brush == "snake_hook" and st.remeasure and not st.old_pull
            for j, (p, pr) in enumerate(zip(pts, st.dabs[:, 3], strict=True)):
                _dab(s, lg, key, st, base_fn, gate, p, float(pr), p - pts[j - 1] if pull and j else None, target)
                if on_dab is not None:
                    w, lg.base, dirty = s.commit()
                    lg.works[key] = w
                    on_dab(w, dirty)
        if st.remeasure and st.brush != "mask":
            _remeasure(s, base_fn)
        w, lg.base, dirty = s.commit()
        if on_dab is not None and st.remeasure:
            on_dab(w, dirty)
        if st.brush != "mask":
            lg.works[key] = w


def _remeasure(s, base_fn) -> None:
    """The distances a stroke changed, measured again from its surface; bricks the front runs into are filled."""
    for _ in range(4):
        need = s.remeasure()
        if not len(need):
            return
        _fill(s, need, base_fn)
    s.remeasure(force=True)


def _fill(s, need, base_fn) -> None:
    pts = s.corners(need)
    pages = getattr(base_fn, "pages", None)
    vals = np.asarray(base_fn(pts), np.float64) if pages is None else pages(base_fn, pts)
    s.fill(need, np.ascontiguousarray(vals.reshape(len(need), PAGE)))


class Pages:
    """The field under a layer at whole pages, remembered: a stroke still being drawn is replayed from its start for
    every preview, then once more when it is let go, and each time asks the field the same pages. A page is found by
    where its first vertex is, so this can't change a value, only save working it out."""

    MOST = 16_384  # pages kept (4 KB each)

    def __init__(self):
        self.kept: dict[bytes, np.ndarray] = {}
        self.lock = threading.Lock()

    def __call__(self, base_fn, pts) -> np.ndarray:
        pts = np.ascontiguousarray(np.asarray(pts, np.float64).reshape(-1, PAGE, 3))
        keys = [p.tobytes() for p in pts[:, :: PAGE - 1]]  # the first and last vertex: where, and how far apart
        with self.lock:
            have = [self.kept.get(k) for k in keys]
        miss = [i for i, v in enumerate(have) if v is None]
        if miss:
            new = np.asarray(base_fn(pts[miss].reshape(-1, 3)), np.float64).reshape(-1, PAGE)
            with self.lock:
                for i, v in zip(miss, new, strict=True):
                    have[i] = self.kept[keys[i]] = v.copy()
                while len(self.kept) > self.MOST:
                    self.kept.pop(next(iter(self.kept)))
        return np.stack(have) if have else np.zeros((0, PAGE))


def with_pages(base_fn, pages: Pages):
    """``base_fn`` with its pages remembered in ``pages``."""

    def f(q):
        return base_fn(q)

    f.pages = pages  # ty: ignore[missing-attribute]
    return f


NOT_ONTO = ("grab", "elastic_grab", "boolean")  # brushes that act where the dab is, not on the surface under it


def _onto(lg: LayerGens, key, base_fn, c: np.ndarray, r: float) -> np.ndarray:
    """A dab centre farther from the surface than the pages hold (a stroke replayed on a field that moved) brought
    onto it along the exact field's gradient, as the brush would: the pages only hold distances within BAND cells,
    and beyond that their gradient is flat."""
    f = lg.field(key, base_fn, near=True)
    lim, h = 0.5 * float(lg.base.band) * lg.cell, lg.cell
    for _ in range(3):
        d = float(f(c)[0])
        if not abs(d) >= lim:
            break
        e = np.eye(3) * h
        v = f(np.concatenate([c + e, c - e]))
        g = (v[:3] - v[3:]) / (2 * h)
        n = math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])  # not np.linalg.norm: see brushes.product
        if n < 1e-9:
            break
        c = c - float(np.clip(d, -r, r)) * g / n
    return c


def _dab(s, lg: LayerGens, key, st: Stroke, base_fn, gate, c, pressure: float, delta, target=None) -> None:
    if st.brush not in NOT_ONTO:
        r = st.radius * (max(pressure, 0.05) if st.pressure_radius else 1.0)
        c = _onto(lg, key, base_fn, np.asarray(c, np.float64), r)
    c = [float(v) for v in c]
    d = None if delta is None else [float(v) for v in delta]
    g0, g1 = s.patch(c, pressure, d)
    need = s.missing(g0, g1)
    if len(need):
        _fill(s, need, base_fn)
    ga = None if gate is None else np.ascontiguousarray(gate.gather(g0, g1), np.float64)
    mk = np.ascontiguousarray(lg.mask.gather(g0, g1), np.float64) if lg.mask.blocks else None
    from .ops import hidden_mask

    hid = hidden_mask(lg, g0, g1)
    if hid is not None:
        mk = hid if mk is None else np.maximum(mk, hid)
    if st.face_set and st.brush == "mask":  # paint a face set where the dab reaches past half strength
        w = s.dab(c, pressure, d, ga, hid)
        if w is not None:
            v = 0.0 if st.invert else float(st.face_set)
            lg.sets.scatter(g0, np.full(w.shape, v), where=w > 0.3)
        return
    to = np.ascontiguousarray(target.gather(g0, g1), np.float64) if st.brush == "project" and target is not None else None
    w = s.dab(c, pressure, d, ga, mk, to)
    if w is not None:  # the mask brush: paint the mask with the dab's weights
        sign = -1.0 if st.invert else 1.0
        strength = st.strength * (1.0 if st.pressure_radius else pressure)
        m = lg.mask.gather(g0, g1).astype(np.float64)
        lg.mask.scatter(g0, np.clip(m + sign * w * max(strength, 0.05) * 2.0, 0.0, 1.0), where=w > 0)
