# SPDX-License-Identifier: GPL-3.0-or-later
"""A sculpt layer: its strokes, replayed into brick generations on whatever comes in (M3, on bricks since the Rust
brick core).

``cook`` replays a layer's strokes on a base field and returns its ``gens.LayerGens``: the base generation, a work
generation per corrective key (key ``None`` for plain strokes) and the painted mask. Replays are remembered by the
strokes so far, so adding a stroke replays only that stroke, and undoing one goes back to generations already made
(they share every page a stroke did not change, so remembering them is cheap). ``remember`` puts a state made
elsewhere (a live stroke, a saved scene) where ``cook`` finds it.

On a plain field the layer becomes a ``band`` node reading its corrections (``band_node``); on a character body it
becomes a ``BodyLayer`` (``body.SculptedBody.with_layer``). ``to_brick_layer`` writes a layer into a U1 brick store
as an ``offset`` layer with its tissue, driver and frames in the layer's tags and bind.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .brushes import WHOLE_STROKE, Stroke, StrokeError
from .canvas import Lazy
from .gens import BAND, Correction, GenBand, LayerGens, Pages, replay, with_pages

TARGETS = ("surface", "bone", "muscle", "fat", "skin", "detail")
CACHE_BYTES = 256 << 20  # remembered replays
MAX_STROKES = 5000


@dataclass
class Spec:
    """A layer's data, as the Sculpt Layer node holds it."""

    strokes: list[Stroke] = field(default_factory=list)
    keys: list = field(default_factory=list)  # per stroke: the corrective key (driver angle) or None
    raw: list = field(default_factory=list)  # the strokes as given (for hashing)
    onto: str = ""  # what the Project strokes go to, by content (they replay when it changes)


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
            if "op" in d:
                from .ops import parse as parse_op

                sp.strokes.append(parse_op(d))  # ty: ignore[invalid-argument-type] - ops replay beside strokes
            else:
                sp.strokes.append(Stroke.from_dict(d))
        except StrokeError as e:
            raise StrokeError(f"stroke {i + 1}: {e}") from None
        k = d.get("key")
        sp.keys.append(None if k is None else round(float(k), 3))
        sp.raw.append(d)
    return sp


def measured(spec: Spec) -> bool | None:
    """Whether every stroke that moves the surface ends re-measured (None: no such stroke yet)."""
    s = [st.remeasure for st in spec.strokes if isinstance(st, Stroke) and st.brush != "mask"]
    return all(s) if s else None


def auto_cell(lo, hi, target: str = "surface") -> float:
    """A grid cell for a layer on an object of bounds [lo, hi]: 1/256 of its longest side (detail: 1/1024)."""
    ext = float(np.max(np.asarray(hi) - np.asarray(lo)))
    return max(ext / (1024 if target == "detail" else 256), 1e-5)


# -- replays, remembered ---------------------------------------------------------------------------------------------
_lock = threading.Lock()
_cooking: dict[str, threading.Lock] = {}  # one lock per layer state being cooked
_cache: OrderedDict[str, LayerGens] = OrderedDict()


_pages: OrderedDict[str, Pages] = OrderedDict()  # the pages of the last few fields strokes were made on
PAGE_FIELDS = 3


def _pages_of(base_key: str) -> Pages:
    with _lock:
        got = _pages.setdefault(base_key, Pages())
        _pages.move_to_end(base_key)
        while len(_pages) > PAGE_FIELDS:
            _pages.popitem(last=False)
        return got


def _remember(key: str, entry: LayerGens) -> None:
    with _lock:
        _cache[key] = entry
        _cache.move_to_end(key)
        total = sum(e.nbytes() for e in _cache.values())
        while total > CACHE_BYTES and len(_cache) > 1:
            _, old = _cache.popitem(last=False)
            total -= old.nbytes()


def _recall(key: str) -> LayerGens | None:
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
        if not isinstance(st, Stroke):
            continue  # ops change the mask and face sets, never the surface
        moved = float(np.linalg.norm(st.dabs[-1, :3] - st.dabs[0, :3])) if st.brush in WHOLE_STROKE else 0.0
        far = max(far, 1.5 * st.radius + moved)
    return far + abs(reach) + 2.0 * cell


def state_keys(spec: Spec, base_key: str, cell: float) -> list[str]:
    """The cache key of the layer after each of its strokes (a chain: each names everything before it)."""
    h = hashlib.sha1(f"{base_key}|{cell!r}".encode())
    out = []
    for d, k in zip(spec.raw, spec.keys, strict=True):
        h.update(json.dumps(d, sort_keys=True, default=float).encode())
        h.update(repr(k).encode())
        if spec.onto and d.get("brush") == "project":
            h.update(spec.onto.encode())
        out.append(h.hexdigest())
    return out


def remember(spec: Spec, base_key: str, cell: float, state: LayerGens) -> None:
    """Remember ``state`` as the layer after all of ``spec``'s strokes (a live stroke's result, a loaded scene's)."""
    keys = state_keys(spec, base_key, cell)
    if keys:
        _remember(keys[-1], state)


def recall(spec: Spec, base_key: str, cell: float) -> LayerGens | None:
    """The layer after all its strokes if it is remembered (no replay), else None."""
    keys = state_keys(spec, base_key, cell)
    return _recall(keys[-1]) if keys else None


def cook(spec: Spec, base_key: str, base_fn, cell: float, gate=None, near=None, stored: str = "",
         band: float = BAND, target=None) -> LayerGens:
    """The layer's generations and mask, replayed on the field ``base_fn`` (world points -> distance). ``near``: a
    world point the layer's lattice is laid out around (the first dab when left out).
    One cook of the same layer at a time: the scene's cook, the viewport and a pick often ask for the same layer at
    once, and the later ones then find the first one's result in the cache instead of replaying it. ``stored``: the
    node's ``gens`` parameter (``stored_text``): the state it names is used as is when it fits. ``band``: cells
    either side of the surface the pages hold (part of ``base_key`` when not the default). ``target``: layer
    points -> the distance to what the Project brush goes to (``spec.onto`` names it)."""
    key = hashlib.sha1(f"{base_key}|{cell!r}|{json.dumps(spec.raw, sort_keys=True, default=float)}|"
                       f"{spec.keys!r}|{spec.onto}".encode()).hexdigest()
    with _lock:
        lk = _cooking.setdefault(key, threading.Lock())
    try:
        with lk:  # the same layer: wait for the first cook and take its result from the cache
            return _cook(spec, base_key, base_fn, cell, gate, near, stored, band, target)
    finally:
        with _lock:
            if not lk.locked():
                _cooking.pop(key, None)


def _near(spec: Spec, near):
    if near is not None:
        return near
    for st in spec.strokes:
        if isinstance(st, Stroke) and len(st.dabs):
            return st.dabs[0, :3]
    return (0.0, 0.0, 0.0)


def _cook(spec: Spec, base_key: str, base_fn, cell: float, gate=None, near=None, stored: str = "",
          band: float = BAND, target=None) -> LayerGens:
    hashes = state_keys(spec, base_key, cell)
    if hashes and _recall(hashes[-1]) is None:
        kept = from_stored(stored, spec, base_key, cell)
        if kept is not None:
            _remember(hashes[-1], kept)
    start, state = 0, None
    for i in range(len(hashes) - 1, -1, -1):
        e = _recall(hashes[i])
        if e is not None and (e.mask_known or i == len(hashes) - 1):
            start, state = i + 1, e
            break
    if start == len(hashes) and state is not None:
        return state
    state = state.copy() if state is not None else LayerGens.start(cell, _near(spec, near), band)
    base_fn = with_pages(base_fn, _pages_of(base_key))
    if gate is not None and not isinstance(gate, Lazy):
        gate = Lazy(cell, gate)
    if target is not None:
        target = Lazy(cell, target)
    for i in range(start, len(spec.strokes)):
        replay(state, spec.keys[i], spec.strokes[i], base_fn, gate, target=target)
        if i >= len(hashes) - 2:  # the last two states: the next stroke, and its undo, start from them
            _remember(hashes[i], state.copy())
    return state


# -- the state a node keeps (undo, saves: no replay) ----------------------------------------------------------------
def stored_text(spec: Spec, base_key: str, cell: float, state: LayerGens) -> str:
    """The Sculpt Layer node's ``gens`` parameter for ``state``: the content hashes of its generations and the key
    of the strokes and field they were made from. Undo steps and saved scenes keep those generations
    (core/commands.py ``_store_refs``), so the layer comes back from them instead of replaying its strokes."""
    keys = state_keys(spec, base_key, cell)
    if not keys:
        return ""
    works = [[k, w.hash()] for k, w in sorted(state.works.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0))]
    return json.dumps({"v": 1, "state": keys[-1], "cell": cell, "base": state.base.hash(), "works": works},
                      separators=(",", ":"))  # fmt: skip


def _stored(text) -> dict | None:
    if not text:
        return None
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(d, dict) or d.get("v") != 1 or not isinstance(d.get("base"), str):
        return None
    works = d.get("works")
    if not isinstance(works, list) or not all(isinstance(w, list) and len(w) == 2 and isinstance(w[1], str)
                                              for w in works):  # fmt: skip
        return None
    return d


def stored_hashes(text) -> list[str]:
    """The generations a node's ``gens`` parameter names (none for an empty or unreadable one)."""
    d = _stored(text)
    if d is None:
        return []
    return [d["base"], *(w[1] for w in d["works"])]


def from_stored(text, spec: Spec, base_key: str, cell: float) -> LayerGens | None:
    """The layer state a node's ``gens`` parameter names, when it was made from these strokes on this field and
    its generations are held (unified.gen.lookup), else None (the cook replays). The painted mask is not kept:
    a later stroke on a layer with mask strokes replays it whole."""
    from ..unified.gen import lookup

    d = _stored(text)
    keys = state_keys(spec, base_key, cell)
    if d is None or not keys or d.get("state") != keys[-1]:
        return None
    base = lookup(d["base"])
    works = {}
    try:
        for k, h in d["works"]:
            if isinstance(k, bool):
                return None
            works[None if k is None else round(float(k), 3)] = lookup(h)
    except (TypeError, ValueError):  # not what Sculpt mode writes: replay
        return None
    if base is None or any(w is None for w in works.values()):
        return None
    st = LayerGens(cell, base, works)
    st.measured = measured(spec)
    st.mask_known = not any(not isinstance(s, Stroke) or s.brush == "mask" for s in spec.strokes)
    return st


# -- on a plain field ------------------------------------------------------------------------------------------------
def band_node(child: str, state: LayerGens, opacity: float = 1.0) -> tuple[dict, object] | None:
    """A recipe ``band`` node adding ``opacity`` times the layer's corrections (every key: on a plain field keyed
    strokes have no joint, so they count fully) to ``child``'s distance, and the store it names (hold it until a
    field holds it: stores are kept only weakly). None when the layer changes nothing."""
    st = GenBand([(c, opacity) for c in state.grids().values()])
    if not st.parts:
        return None
    node = {"kind": "band", "child": child, "band": st.register(), "reach": st.reach() * 1.01}
    box = st.box()
    if box is not None:  # built up past the band: how far is not in the pages, where it is
        node["box"] = [[float(v) for v in b] for b in box]
    return node, st


# -- into a brick store ----------------------------------------------------------------------------------------------
def to_brick_layer(store, grid: Correction, name: str, tissue: str = "surface", opacity: float = 1.0,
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
    return store.offset(grid.sample, (lo, hi), opacity=opacity, name=name, tags=tags,
                        bind=({"frames": frames} if frames else None))  # fmt: skip
