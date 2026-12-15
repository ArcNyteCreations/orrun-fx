# SPDX-License-Identifier: GPL-3.0-or-later
"""A sculpt layer: its strokes, replayed into grids on whatever comes in (M3).

``cook`` replays a layer's strokes on a base field and returns its grids (one per corrective key; key ``None`` for
plain strokes) and the painted mask. Replays are remembered by the strokes so far, so adding a stroke replays only
that stroke, and undoing one goes back to a grid already made.

On a plain field the layer becomes a ``band`` node (``band_node``); on a character body it becomes a ``BodyLayer``
(``body.SculptedBody.with_layer``). ``to_brick_layer`` writes a layer into a U1 brick store as an ``offset`` layer
with its tissue, driver and frames in the layer's tags and bind.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .brushes import WHOLE_STROKE, Stroke, StrokeError, replay
from .canvas import Canvas, Lazy

TARGETS = ("surface", "bone", "muscle", "fat", "skin", "detail")
CACHE_BYTES = 256 << 20  # remembered replays
MAX_STROKES = 5000


@dataclass
class Spec:
    """A layer's data, as the Sculpt Layer node holds it."""

    strokes: list[Stroke] = field(default_factory=list)
    keys: list = field(default_factory=list)  # per stroke: the corrective key (driver angle) or None
    raw: list = field(default_factory=list)  # the strokes as given (for hashing)


def parse(text) -> Spec:
    """Strokes from the node's text (a JSON list of stroke objects)."""
    if isinstance(text, str):
        try:
            data = json.loads(text or "[]")
        except json.JSONDecodeError as e:
            raise StrokeError(f"strokes are not JSON: {e.msg}") from None
    else:
        data = text
    if not isinstance(data, list):
        raise StrokeError("strokes are a list")
    if len(data) > MAX_STROKES:
        raise StrokeError(f"a layer holds at most {MAX_STROKES} strokes; start another layer")
    sp = Spec()
    for i, d in enumerate(data):
        if not isinstance(d, dict):
            raise StrokeError(f"stroke {i + 1} is not an object")
        try:
            sp.strokes.append(Stroke.from_dict(d))
        except StrokeError as e:
            raise StrokeError(f"stroke {i + 1}: {e}") from None
        k = d.get("key")
        sp.keys.append(None if k is None else round(float(k), 3))
        sp.raw.append(d)
    return sp


def auto_cell(lo, hi, target: str = "surface") -> float:
    """A grid cell for a layer on an object of bounds [lo, hi]: 1/256 of its longest side (detail: 1/1024)."""
    ext = float(np.max(np.asarray(hi) - np.asarray(lo)))
    return max(ext / (1024 if target == "detail" else 256), 1e-5)


# -- replays, remembered ---------------------------------------------------------------------------------------------
_lock = threading.Lock()
_cooking: dict[str, threading.Lock] = {}  # one lock per layer state being cooked
_cache: OrderedDict[str, tuple[dict, Canvas]] = OrderedDict()


def _bytes(entry) -> int:
    grids, mask = entry
    return sum(g.nbytes() for g in grids.values()) + mask.nbytes()


def _remember(key: str, entry) -> None:
    with _lock:
        _cache[key] = entry
        _cache.move_to_end(key)
        total = sum(_bytes(e) for e in _cache.values())
        while total > CACHE_BYTES and len(_cache) > 1:
            _, old = _cache.popitem(last=False)
            total -= _bytes(old)


def _recall(key: str):
    with _lock:
        e = _cache.get(key)
        if e is not None:
            _cache.move_to_end(key)
        return e


def support(spec: Spec, cell: float, reach: float) -> float:
    """How far from the surface it was made on a layer can change the field: the widest brush (its dabs sit on the
    surface), plus how far a grab carried it, plus the layer's own reach and the grid's interpolation."""
    far = 0.0
    for st in spec.strokes:
        moved = float(np.linalg.norm(st.dabs[-1, :3] - st.dabs[0, :3])) if st.brush in WHOLE_STROKE else 0.0
        far = max(far, 1.5 * st.radius + moved)
    return far + abs(reach) + 2.0 * cell


def cook(spec: Spec, base_key: str, base_fn, cell: float, gate=None) -> tuple[dict, Canvas]:
    """The layer's grids ({key: Canvas}) and mask, replayed on the field ``base_fn`` (world points -> distance).
    One cook of the same layer at a time: the scene's cook, the viewport's mesher and a pick often ask for the same
    layer at once, and the later ones then find the first one's result in the cache instead of replaying it."""
    key = hashlib.sha1(f"{base_key}|{cell!r}|{json.dumps(spec.raw, sort_keys=True, default=float)}|"
                       f"{spec.keys!r}".encode()).hexdigest()
    with _lock:
        lk = _cooking.setdefault(key, threading.Lock())
    try:
        with lk:  # the same layer: wait for the first cook and take its result from the cache
            return _cook(spec, base_key, base_fn, cell, gate)
    finally:
        with _lock:
            if not lk.locked():
                _cooking.pop(key, None)


def _cook(spec: Spec, base_key: str, base_fn, cell: float, gate=None) -> tuple[dict, Canvas]:
    h = hashlib.sha1(f"{base_key}|{cell!r}".encode())
    hashes = []
    for d, k in zip(spec.raw, spec.keys, strict=True):
        h.update(json.dumps(d, sort_keys=True, default=float).encode())
        h.update(repr(k).encode())
        hashes.append(h.hexdigest())
    start, grids, mask = 0, {}, Canvas(cell)
    for i in range(len(hashes) - 1, -1, -1):
        e = _recall(hashes[i])
        if e is not None:
            start = i + 1
            grids = {k: g.copy() for k, g in e[0].items()}
            mask = e[1].copy()
            break
    base = Lazy(cell, base_fn)
    if gate is not None and not isinstance(gate, Lazy):
        gate = Lazy(cell, gate)
    for i in range(start, len(spec.strokes)):
        st, k = spec.strokes[i], spec.keys[i]
        g = grids.get(k)
        if g is None:
            g = grids[k] = Canvas(cell)
        replay(g, base, st, mask, gate)
        if i >= len(hashes) - 2:  # the last two states: the next stroke, and its undo, start from them
            _remember(hashes[i], ({kk: gg.copy() for kk, gg in grids.items()}, mask.copy()))
    for g in grids.values():
        g.prune()
    return grids, mask


# -- on a plain field ------------------------------------------------------------------------------------------------
def band_node(child: str, grid: Canvas, opacity: float = 1.0) -> tuple[dict, object]:
    """A recipe ``band`` node adding ``opacity`` times the grid to ``child``'s distance, and the band store it names
    (hold it until a field holds it: stores are kept only weakly)."""
    g = grid
    if opacity != 1.0:
        g = Canvas(grid.cell)
        g.add(grid, opacity)
    st = g.to_band()
    return {"kind": "band", "child": child, "band": st.register(), "reach": max(g.reach(), 0.0) * 1.01}, st


# -- into a brick store ----------------------------------------------------------------------------------------------
def to_brick_layer(store, grid: Canvas, name: str, tissue: str = "surface", opacity: float = 1.0,
                   driver: str = "", key=None, frames: dict | None = None):
    """Write a layer's grid into a U1 ``BrickStore`` (built at rest) as an ``offset`` edit layer. The tissue,
    driver and corrective key go in the layer's tags, the rest frames in its bind."""
    b = grid.bounds()
    if b is None:
        raise ValueError(f"layer {name!r} is empty")
    lo, hi = b
    tags = {"tissue": tissue}
    if driver:
        tags["driver"] = driver
    if key is not None:
        tags["key"] = float(key)
    band = grid.to_band()
    return store.offset(lambda p: band.sample(p), (lo, hi), opacity=opacity, name=name, tags=tags,
                        bind=({"frames": frames} if frames else None))  # fmt: skip
