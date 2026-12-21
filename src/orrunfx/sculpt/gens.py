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

import hashlib
from typing import Any, cast

import numpy as np

from .brushes import WHOLE_STROKE, Stroke, StrokeError, copies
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
    """One keyed grid of a layer: work - base, read trilinearly on the layer's lattice (0 where they agree)."""

    __slots__ = ("_stats", "base", "cell", "work")

    def __init__(self, work, base):
        self.work, self.base = work, base
        self.cell = float(work.cell)
        self._stats = None

    def stats(self) -> dict:
        if self._stats is None:
            self._stats = _core().sculpt_correction_stats(self.work, self.base)
        return self._stats

    def sample(self, p: np.ndarray) -> np.ndarray:
        p = np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3))
        if not self.stats()["bricks"]:
            return np.zeros(len(p))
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
        return float(self.stats()["slope"])

    def empty(self) -> bool:
        return not self.stats()["bricks"]

    def digest(self) -> str:
        return hashlib.sha1(f"{self.work.hash()}|{self.base.hash()}".encode()).hexdigest()[:20]

    def nbytes(self) -> int:
        return int(self.work.nbytes())


class GenBand:
    """A layer's weighted corrections as a recipe ``band`` store (``splatchar.model.band``: sample, slope)."""

    def __init__(self, parts: list[tuple[Correction, float]]):
        self.parts = [(c, float(w)) for c, w in parts if w != 0 and not c.empty()]
        self.cell = self.parts[0][0].cell if self.parts else 1.0
        self.tiles: dict = {}  # no float tiles: the corrections live in brick generations

    def sample(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.zeros(len(p))
        for c, w in self.parts:
            out += w * c.sample(p)
        return out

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
        from splatchar.model.band import STORES

        sid = self.digest()
        STORES[sid] = cast("Any", self)  # duck-typed as a BandStore (sample, slope, reach)
        return sid


class LayerGens:
    """A layer's replayed state: the base generation, a work generation per corrective key, the painted mask."""

    __slots__ = ("base", "cell", "hidden", "mask", "mask_known", "sets", "works")

    def __init__(self, cell: float, base, works: dict | None = None, mask: Canvas | None = None,
                 sets: Canvas | None = None, hidden: frozenset = frozenset()):
        self.cell = float(cell)
        self.base = base
        self.works: dict = dict(works or {})
        self.mask = mask if mask is not None else Canvas(cell)
        self.sets = sets if sets is not None else Canvas(cell)  # face set ids (0 = none), sculpt/ops.py
        self.hidden: frozenset = frozenset(hidden)  # hidden face sets: protected like the mask
        self.mask_known = True  # False for a state taken from a node's stored generations (no mask kept)

    @staticmethod
    def start(cell: float, near, band: float = BAND) -> LayerGens:
        return LayerGens(cell, empty_gen(cell, near, band))

    def copy(self) -> LayerGens:
        """A copy to go on from (generations are immutable, so only the mask is copied)."""
        out = LayerGens(self.cell, self.base, self.works, self.mask.copy(), self.sets.copy(), self.hidden)
        out.mask_known = self.mask_known
        return out

    def work(self, key):
        return self.works.get(key, self.base)

    def grids(self) -> dict:
        """{key: Correction}, the layer's keyed corrections."""
        return {k: Correction(w, self.base) for k, w in self.works.items()}

    def all_gens(self) -> list:
        return [self.base, *self.works.values()]

    def nbytes(self) -> int:
        """Bytes this state holds beyond the base (what remembering it costs, roughly)."""
        return sum(int(w.nbytes()) for w in self.works.values()) + self.mask.nbytes() + self.sets.nbytes()


def _touches(base_fn, built: float, pts: np.ndarray, r: float) -> bool:
    """Whether any dab centre is within a radius of the surface (the base, moved by at most what the layer built)."""
    return bool((np.abs(np.asarray(base_fn(pts), np.float64)) < 2.0 * r + built).any())


def replay(lg: LayerGens, key, st: Stroke, base_fn, gate: Lazy | None = None, to_canvas=None, on_dab=None) -> None:
    """Every dab of a stroke, through its symmetry copies, into ``lg`` (the work generation of ``key`` and the
    base). ``base_fn``: world points -> the field under the layer. ``to_canvas``: optional map of world dab centres
    into the layer's own space (a body's rest pose). ``on_dab(work, dirty)``: called after each dab with the work
    generation and the bricks it changed or added (the live viewport's update)."""
    from . import ops as OP

    if isinstance(st, OP.Op):
        OP.apply(lg, key, st, base_fn)
        return
    if not len(st.dabs):
        return
    core = _core()
    params = st.to_dict()
    params.pop("dabs", None)
    maps = copies(st)
    o = np.asarray(st.origin, np.float64)
    built = None
    for i, (M, off) in enumerate(maps):
        pts = (st.dabs[:, :3] - o) @ M.T + o + off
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
            for p, pr in zip(pts, st.dabs[:, 3], strict=True):
                _dab(s, lg, key, st, base_fn, gate, p, float(pr), None)
                if on_dab is not None:
                    w, lg.base, dirty = s.commit()
                    lg.works[key] = w
                    on_dab(w, dirty)
        w, lg.base, _ = s.commit()
        if st.brush != "mask":
            lg.works[key] = w


NOT_ONTO = ("grab", "elastic_grab", "boolean")  # brushes that act where the dab is, not on the surface under it


def _onto(lg: LayerGens, key, base_fn, c: np.ndarray, r: float) -> np.ndarray:
    """A dab centre farther from the surface than the pages hold (a stroke replayed on a field that moved) brought
    onto it along the exact field's gradient, as the brush would: the pages only hold distances within BAND cells,
    and beyond that their gradient is flat."""
    w = lg.works.get(key)
    corr = Correction(w, lg.base) if w is not None else None

    def f(q):
        q = np.asarray(q, np.float64).reshape(-1, 3)
        d = np.asarray(base_fn(q), np.float64).reshape(-1)
        return d + corr.sample(q) if corr is not None else d

    lim, h = 0.5 * float(lg.base.band) * lg.cell, lg.cell
    for _ in range(3):
        d = float(f(c)[0])
        if not abs(d) >= lim:
            break
        e = np.eye(3) * h
        v = f(np.concatenate([c + e, c - e]))
        g = (v[:3] - v[3:]) / (2 * h)
        n = float(np.linalg.norm(g))
        if n < 1e-9:
            break
        c = c - float(np.clip(d, -r, r)) * g / n
    return c


def _dab(s, lg: LayerGens, key, st: Stroke, base_fn, gate, c, pressure: float, delta) -> None:
    if st.brush not in NOT_ONTO:
        r = st.radius * (max(pressure, 0.05) if st.pressure_radius else 1.0)
        c = _onto(lg, key, base_fn, np.asarray(c, np.float64), r)
    c = [float(v) for v in c]
    d = None if delta is None else [float(v) for v in delta]
    g0, g1 = s.patch(c, pressure, d)
    need = s.missing(g0, g1)
    if len(need):
        vals = np.asarray(base_fn(s.corners(need)), np.float64).reshape(len(need), PAGE)
        s.fill(need, np.ascontiguousarray(vals))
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
    w = s.dab(c, pressure, d, ga, mk)
    if w is not None:  # the mask brush: paint the mask with the dab's weights
        sign = -1.0 if st.invert else 1.0
        strength = st.strength * (1.0 if st.pressure_radius else pressure)
        m = lg.mask.gather(g0, g1).astype(np.float64)
        lg.mask.scatter(g0, np.clip(m + sign * w * max(strength, 0.05) * 2.0, 0.0, 1.0), where=w > 0)
