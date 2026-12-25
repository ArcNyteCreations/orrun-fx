# SPDX-License-Identifier: GPL-3.0-or-later
"""Zones and Bake: loops and frame-to-frame state in the one graph (node networks N4, docs/NODE_GRAPH.md).

A **zone** is a start node and an end node joined by a ``zone`` wire, with the nodes between them as its body
(every node downstream of the start and upstream of the end). The graph stays a DAG: the zone wire and the body
wires point forwards, so content keys, loops checks and copy/paste work as for any nodes. Only the end cooks
differently: instead of reading the body once, it runs the body pass after pass, feeding the start a new value
each time (Blender's zones, Houdini's for-each blocks).

* **For-each** runs the body once per piece (an attribute's values, or connected parts), point, primitive,
  object, or a set number of copies, and merges what reaches the end. Passes do not depend on each other, so
  they run side by side on the evaluator's pool, and each pass's nodes are cached on their own (``ZoneCache``):
  changing a node near the end of the body recooks only that node and what follows, in every pass.
* **Repeat** runs the body N times, each pass on the result of the last.
* **Simulation** carries geometry and objects from frame to frame: the state at frame F is the body run on the
  state at F - 1 (``substeps`` steps a frame, ``Ctx.step`` seconds each). States are kept per frame by the
  zone's identity (everything upstream of it, keys and expressions included), so scrubbing back is instant and
  stepping forward runs one frame; an edit anywhere upstream starts it over, as Blender does.

Inside a zone, ``I`` in an expression is the pass number (0 outside zones), and a body node's ``Ctx.iteration``
says the same. A wire from a body node to a node outside the zone reads the body's first pass (Houdini's
"single pass"), and so does a display flag on a body node.

**Bake** keeps a range of frames of what is wired into it on disk (``bake_node``); once baked, it reads those
frames back and nothing upstream cooks at them. Files are the node cache format (geometry) plus JSON (objects),
under ``ORRUNFX_BAKE_DIR`` or the user's cache folder, or the node's own folder.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import nodegraph as G
from .geometry import Geometry, GeometryError
from .nodegraph import Bundle, GraphError, Socket, node
from .params import ParamSpec

ZONE = "zone"  # the wire type that pairs a zone's start with its end
# kind -> (start type, end type, what the editor calls it)
KINDS = {"foreach": ("foreach_begin", "foreach_end", "For-Each"), "repeat": ("repeat_begin", "repeat_end", "Repeat"),
         "simulation": ("sim_begin", "sim_end", "Simulation")}
BEGIN = {b: k for k, (b, _e, _l) in KINDS.items()}
END = {e: k for k, (_b, e, _l) in KINDS.items()}
MAX_PASSES = 100_000  # a for-each or repeat zone runs at most this many passes in one cook
MAX_BAKE_FRAMES = 100_000
MAX_SIM_FRAMES = 20_000  # frames one cook of a simulation zone may run to catch up
OVER = ("piece", "point", "primitive", "object", "copy")
_I_RE = re.compile(r"\bI\b")


@dataclass(frozen=True)
class ZoneMark:
    """What a zone wire carries: which kind of zone and its start."""

    kind: str
    begin: str


# -- pass cache --------------------------------------------------------------------------------------------
def _size(v: Any) -> int:
    if isinstance(v, Geometry):
        n = v.vertex_point.nbytes + v.prim_start.nbytes + v.prim_closed.nbytes
        for d in (*v.attribs.values(), *v.groups.values()):
            n += sum(a.nbytes for a in dict.values(d))
        return n + 256 + sum(_size(r) for r in v.refs)
    if isinstance(v, Bundle):
        return 256 + 256 * sum(len(getattr(v, f)) for f in G._BUNDLE_FIELDS)
    if isinstance(v, dict):
        return sum(_size(x) for x in v.values())
    return 64


class ZoneCache:
    """Values of zone passes (each pass's nodes, each simulation frame) by content key, least recently used
    first out past ``budget`` bytes. Thread safe; shared by every graph in the process (keys are content keys)."""

    def __init__(self, budget: int | None = None):
        mb = os.environ.get("ORRUNFX_ZONE_CACHE_MB", "").strip()
        self.budget = budget if budget is not None else (int(mb) if mb.isdigit() else 1024) << 20
        self._d: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            got = self._d.get(key)
            if got is None:
                return None
            self._d.move_to_end(key)
            return got[0]

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._d

    def put(self, key: str, value) -> None:
        n = _size(value)
        if n > self.budget:
            return
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._d[key] = (value, n)
            self._bytes += n
            while self._bytes > self.budget and self._d:
                _k, (_v, m) = self._d.popitem(last=False)
                self._bytes -= m

    def clear(self) -> int:
        with self._lock:
            n = len(self._d)
            self._d.clear()
            self._bytes = 0
            return n

    def info(self) -> dict:
        with self._lock:
            return {"entries": len(self._d), "bytes": self._bytes, "budget": self.budget}


CACHE = ZoneCache()
STATS: dict[str, dict] = {}  # end node content key -> {"passes", "seconds", "frames_run"} of its last cook
LAST: dict[str, dict] = {}  # end node id -> the same, whatever the frame (describe_zone)
_STATS_LOCK = threading.Lock()


def _salted(key: str, salt: str) -> str:
    return hashlib.sha1(f"{key}|{salt}".encode()).hexdigest()


# -- the zone's shape ---------------------------------------------------------------------------------------
def begin_of(run: G._Run, end: str) -> str | None:
    got = run.incoming(end, "zone")
    return got[0]["from"] if got else None


def pairs(data: dict) -> dict[str, str]:
    """end -> start of every zone in graph data (one wire from a start's zone output to an end's zone input)."""
    out = {}
    for e in data.get("links", []):
        t = data["nodes"].get(e["to"], {}).get("type")
        if e.get("in") == "zone" and t in END:
            out[e["to"]] = e["from"]
    return out


def _succ(run: G._Run) -> dict[str, list[str]]:
    got = run.memo.get("succ")
    if got is None:
        got = {}
        for es in run.by_input.values():
            for e in es:
                got.setdefault(e["from"], []).append(e["to"])
        run.memo["succ"] = got
    return got


def _all_ups(run: G._Run, k: str) -> list[str]:
    return [e["from"] for s in run.g.type_of(k).inputs for e in run.incoming(k, s.name)]


def body(run: G._Run, begin: str, end: str) -> set[str]:
    """The nodes between a zone's start and end: downstream of the start and upstream of the end."""
    key = ("body", begin, end)
    got = run.memo.get(key)
    if got is None:
        succ, down, stack = _succ(run), set(), [begin]
        while stack:
            for y in succ.get(stack.pop(), ()):
                if y not in down:
                    down.add(y)
                    stack.append(y)
        up, stack = set(), [end]
        while stack:
            for y in _all_ups(run, stack.pop()):
                if y not in up:
                    up.add(y)
                    stack.append(y)
        got = run.memo[key] = (down & up) - {begin, end}
    return got


def body_of(data: dict, end: str) -> set[str]:
    """The body of the zone that ends at ``end`` in graph data (for the editor and commands)."""
    run = G._Run(G.Graph(data), {}, G.Cooked())
    b = begin_of(run, end)
    return set() if b is None else body(run, b, end)


def _plan(run: G._Run, end: str) -> tuple[list[str], list[str]]:
    """(the body nodes one pass cooks, in order; the nodes outside the zone it reads, start's inputs first).
    A zone inside the body is cooked by its own end, so its body is not in this list."""
    key = ("plan", end)
    got = run.memo.get(key)
    if got is not None:
        return got
    b = begin_of(run, end)
    inner = body(run, b, end) if b is not None else set()
    steps: list[str] = []
    outer: dict[str, None] = {}
    if b is not None:
        for u in _all_ups(run, b):
            outer[u] = None
    state: dict[str, int] = {}
    roots = [e["from"] for s in run.g.type_of(end).inputs if s.type != ZONE for e in run.incoming(end, s.name)]
    stack: list[tuple[str, bool]] = [(r, False) for r in reversed(roots)]
    while stack:
        k, done = stack.pop()
        if done:
            steps.append(k)
            continue
        if k in state:
            continue
        state[k] = 1
        if k == b:
            continue
        if k not in inner:
            outer[k] = None
            continue
        stack.append((k, True))
        stack += [(u, False) for u in reversed(G.deps(run, k)) if u not in state]
    got = run.memo[key] = (steps, list(outer))
    return got


def _end_deps(run: G._Run, end: str) -> list[str]:
    if begin_of(run, end) is None:  # not paired: reads its wires, and its cook says what is missing
        return [e["from"] for s in run.g.type_of(end).inputs for e in run.incoming(end, s.name)]
    return _plan(run, end)[1]


def _uses_i(run: G._Run, steps: list[str]) -> bool:
    key = ("uses_i", tuple(steps))
    got = run.memo.get(key)
    if got is None:
        got = run.memo[key] = any(_I_RE.search(t) for k in steps for t in run.g.nodes[k].get("expr", {}).values())
    return got


def identity(run: G._Run, end: str) -> str:
    """A hash of everything upstream of ``end`` at every frame (types, settings, keys, expressions, wires) and
    the frame rate: a simulation zone's states stay valid while it is the same."""
    key = ("ident", end)
    got = run.memo.get(key)
    if got is not None:
        return got
    seen, stack = {end}, [end]
    while stack:
        for y in _all_ups(run, stack.pop()):
            if y not in seen:
                seen.add(y)
                stack.append(y)
    rows = []
    for k in sorted(seen):
        n = run.g.nodes[k]
        rows.append([k, n["type"], n.get("version", 1), n["params"], n.get("anim", {}), n.get("expr", {}), *([n["curves"]] if n.get("curves") else []),
                     bool(n.get("flags", {}).get("bypass")),
                     sorted([s.name, e["from"], e["out"]] for s in run.g.type_of(k).inputs for e in run.incoming(k, s.name))])
    got = run.memo[key] = hashlib.sha1(json.dumps([rows, run.fps], sort_keys=True).encode()).hexdigest()
    return got


# -- running a zone -------------------------------------------------------------------------------------------
def _wired(run: G._Run, k: str, socket: str, look) -> Any:
    es = run.incoming(k, socket)
    return look(es[0]["from"])[es[0]["out"]] if es else None


def _pass(run: G._Run, end: str, begin: str, steps: list[str], start_out: dict, look_outer, salt: str,
          cache: bool) -> dict:
    """One pass of a zone's body: the start gives ``start_out``; what reaches the end's inputs comes back."""
    local: dict[str, dict] = {begin: start_out}

    def look(x: str) -> dict:
        got = local.get(x)
        return got if got is not None else look_outer(x)

    for x in steps:
        out, key = None, None
        if cache:
            key = _salted(run.key(x), salt)
            out = CACHE.get(key)
        if out is None:
            if run.g.type_of(x).name in END and not run.g.nodes[x].get("flags", {}).get("bypass"):
                out = cook_end(run, x, look, salt)  # a zone inside this one
            else:
                out = run.cook_one(x, look)
            if key is not None:
                CACHE.put(key, out)
        local[x] = out
    return {s.name: _wired(run, end, s.name, look) for s in run.g.type_of(end).inputs if s.type != ZONE}


def _record(run: G._Run, end: str, last: bool = True, **stats) -> None:
    with _STATS_LOCK:
        STATS[run.key(end)] = stats
        if last:
            LAST[end] = stats
        while len(LAST) > 4096:
            LAST.pop(next(iter(LAST)))
        while len(STATS) > 4096:
            STATS.pop(next(iter(STATS)))


def cook_end(run: G._Run, end: str, value_of, salt: str = "") -> dict:
    kind = END[run.g.type_of(end).name]
    b = begin_of(run, end)
    label = KINDS[kind][2]
    if b is None:
        raise GraphError(f"node {end!r}: this {label} end has no start; wire a {label} start's zone output into it "
                         f"(Add menu > Loops and simulation makes both)")
    if run.g.type_of(b).name != KINDS[kind][0]:
        raise GraphError(f"node {end!r}: its zone wire comes from {b!r}, a {run.g.type_of(b).label}, "
                         f"not a {label} start")
    steps, _outer = _plan(run, end)
    start_in = {s.name: _wired(run, b, s.name, value_of) for s in run.g.type_of(b).inputs}
    bp = run.params_of(b)
    t0 = time.perf_counter()
    if kind == "foreach":
        out, n = _foreach(run, end, b, steps, start_in, bp, value_of, salt)
        _record(run, end, passes=n, seconds=time.perf_counter() - t0)
        return out
    if kind == "repeat":
        out, n = _repeat(run, end, b, steps, start_in, bp, value_of, salt)
        _record(run, end, passes=n, seconds=time.perf_counter() - t0)
        return out
    out, n = _simulate(run, end, b, steps, start_in, bp, value_of, salt)
    # a state kept from before ran nothing: describe_zone keeps the last real run
    _record(run, end, last=n > 0, passes=n, seconds=time.perf_counter() - t0, frames_run=n)
    return out


def _foreach(run, end, b, steps, start_in, bp, value_of, salt) -> tuple[dict, int]:
    mark = ZoneMark("foreach", b)
    pieces = split(start_in.get("geometry"), start_in.get("objects"), bp["over"], bp["attribute"], bp["copies"])
    n = len(pieces)
    if n > MAX_PASSES:
        raise GraphError(f"node {b!r}: a for-each over {n} {bp['over']}s would run {n} passes; the most is "
                         f"{MAX_PASSES}. Loop over pieces made of many elements instead")
    own = set(steps)

    def one(i: int) -> dict:
        r = run.fork(it=i, own=own)
        g, o = pieces[i]
        return _pass(r, end, b, steps, {"piece": g, "object": o, "zone": mark}, value_of, f"{salt}|{b}#{i}", True)

    from . import evaluator as E

    workers = E.default_workers()
    parallel = (n > 1 and workers > 1 and not getattr(E._local, "worker", False)
                and all(E.runs_in_parallel(run.g.type_of(k)) for k in steps))
    if parallel:
        pool = E._get_pool(workers)
        results = list(pool.map(one, range(n)))
    else:
        results = [one(i) for i in range(n)]
    geos = [r["piece"] for r in results if r.get("piece") is not None]
    objs = [r["object"] for r in results if r.get("object") is not None]
    return {"geometry": Geometry.merge(geos) if geos else Geometry(),
            "objects": Bundle.merge(objs) if objs else Bundle()}, n


def _repeat(run, end, b, steps, start_in, bp, value_of, salt) -> tuple[dict, int]:
    mark = ZoneMark("repeat", b)
    state = {"geometry": start_in.get("geometry") or Geometry(), "objects": start_in.get("objects") or Bundle()}
    n = int(bp["iterations"])
    own = set(steps)
    # pass i's input depends on the whole body (the last pass's result), so zones inside it are salted by this
    # zone's key and the pass; its own nodes are not kept per pass (any body edit changes every pass after it)
    zkey = run.key(end)
    for i in range(n):
        got = _pass(run.fork(it=i, own=own), end, b, steps, {**state, "zone": mark}, value_of, f"{salt}|{zkey}#{i}",
                    False)
        state = {k: got[k] if got.get(k) is not None else v for k, v in state.items()}
    return state, n


def _simulate(run, end, b, steps, start_in, bp, value_of, salt: str = "") -> tuple[dict, int]:
    mark = ZoneMark("simulation", b)
    start, sub = int(bp["start"]), max(1, int(bp["substeps"]))
    frame = run.frame

    def norm(s: dict) -> dict:
        return {"geometry": s.get("geometry") or Geometry(), "objects": s.get("objects") or Bundle()}

    if frame <= start:
        return norm(start_in), 0
    # inside another zone, each of its passes has a simulation of its own (salt), reading that pass's values
    ident = identity(run, end) + salt
    last = int(math.floor(frame))
    if last - start > MAX_SIM_FRAMES:
        raise GraphError(f"node {end!r}: frame {last} is {last - start} frames past the simulation's start; a "
                         f"cook runs at most {MAX_SIM_FRAMES}. Move the start frame closer or bake in parts")

    def skey(f: int) -> str:
        return f"sim|{ident}|{f}"

    got = CACHE.get(skey(last))
    if got is not None:
        return got, 0

    def outer_at(r: G._Run):
        if r.frame == run.frame or salt:  # nested: the enclosing pass's values (at this frame) are the inputs
            return value_of

        def look(x: str) -> dict:
            return value_of(x) if r.key(x) == run.key(x) else r.value(x)

        return look

    f0, state = start, None
    for f in range(last - 1, start, -1):
        state = CACHE.get(skey(f))
        if state is not None:
            f0 = f
            break
    if state is None:
        state = CACHE.get(skey(start))
    if state is None:
        r0 = run.fork(frame=float(start))
        look0 = outer_at(r0)
        state = norm({s.name: _wired(r0, b, s.name, look0) for s in run.g.type_of(b).inputs})
        CACHE.put(skey(start), state)
    own = set(steps)
    dt = 1.0 / (run.fps * sub)
    ran = 0
    for f in range(f0 + 1, last + 1):
        for j in range(sub):
            at = f - 1 + (j + 1) / sub
            r = run.fork(frame=at, it=(f - start - 1) * sub + j, dt=dt, own=own)
            got = _pass(r, end, b, steps, {**state, "zone": mark}, outer_at(r), f"sim|{ident}|{f}.{j}", False)
            state = norm({k: got[k] if got.get(k) is not None else v for k, v in state.items()})
        CACHE.put(skey(f), state)
        ran += 1
    return state, ran


# -- splitting into pieces --------------------------------------------------------------------------------------
def _groups(labels: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Distinct labels (sorted) and the indexes holding each, in order."""
    if not len(labels):
        return labels[:0], []
    order = np.argsort(labels, kind="stable")
    sl = labels[order]
    cut = np.flatnonzero(sl[1:] != sl[:-1]) + 1
    return sl[np.r_[0, cut]], np.split(order, cut)


def _take(g: Geometry, points: np.ndarray, prims: np.ndarray) -> Geometry:
    """A geometry of the given points (sorted) and prims (whose points must all be in ``points``)."""
    out = Geometry()
    sizes = np.diff(g.prim_start)[prims]
    starts = g.prim_start[prims]
    total = int(sizes.sum())
    first = np.repeat(np.cumsum(sizes) - sizes, sizes)
    verts = np.repeat(starts, sizes) + (np.arange(total, dtype=np.int64) - first)
    for c, idx in (("point", points), ("vertex", verts), ("prim", prims)):
        out.attribs[c] = {k: a[idx] for k, a in dict.items(g.attribs[c])}
        out.groups[c] = {k: m[idx] for k, m in dict.items(g.groups[c])}
    out.attribs["detail"] = {k: a.copy() for k, a in dict.items(g.attribs["detail"])}
    out.vertex_point = np.searchsorted(points, g.vertex_point[verts]).astype(np.int64)
    out.prim_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    out.prim_closed = g.prim_closed[prims]
    if g.refs:
        out.refs = g.refs
    return out


def _pieces_by_point(g: Geometry, labels: np.ndarray) -> list[Geometry]:
    """One geometry per point label, with the prims whose points all carry that label."""
    uniq, groups = _groups(labels)
    sizes = np.diff(g.prim_start)
    prim_piece = np.full(len(sizes), -1, dtype=np.int64)
    if len(sizes):
        vl = labels[g.vertex_point]
        has = sizes > 0
        first = np.zeros(len(sizes), dtype=vl.dtype) if vl.dtype != object else np.empty(len(sizes), dtype=object)
        first[has] = vl[g.prim_start[:-1][has]]
        same = vl == np.repeat(first, sizes)
        ok = has.copy()
        if len(same):
            bad = np.zeros(len(sizes), dtype=bool)
            np.logical_or.at(bad, np.repeat(np.arange(len(sizes)), sizes), ~same)
            ok &= ~bad
        prim_piece[ok] = np.searchsorted(uniq, first[ok])
    _pu, prim_groups = _groups(prim_piece)
    by_piece = {int(_pu[i]): prim_groups[i] for i in range(len(_pu)) if _pu[i] >= 0}
    empty = np.zeros(0, dtype=np.int64)
    return [_take(g, np.sort(pts), np.sort(by_piece.get(i, empty))) for i, pts in enumerate(groups)]


def _pieces_by_prim(g: Geometry, labels: np.ndarray) -> list[Geometry]:
    _uniq, groups = _groups(labels)
    out = []
    for prims in groups:
        prims = np.sort(prims)
        sizes = np.diff(g.prim_start)[prims]
        verts = np.repeat(g.prim_start[prims], sizes) + (np.arange(int(sizes.sum())) - np.repeat(np.cumsum(sizes) - sizes, sizes))
        out.append(_take(g, np.unique(g.vertex_point[verts]), prims))
    return out


def connected(g: Geometry) -> np.ndarray:
    """A label per point: points joined by primitives share one (loose points are a piece each)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = g.count("point")
    if not n:
        return np.zeros(0, dtype=np.int64)
    sizes = np.diff(g.prim_start)
    owner_first = np.repeat(g.vertex_point[g.prim_start[:-1][sizes > 0]], sizes[sizes > 0])
    m = coo_matrix((np.ones(len(owner_first)), (owner_first, g.vertex_point)), shape=(n, n))
    return connected_components(m, directed=False)[1].astype(np.int64)


def split(geo: Geometry | None, objs: Bundle | None, over: str, attribute: str, copies: int) -> list[tuple]:
    """The passes of a for-each: [(piece geometry, piece objects)]."""
    if over == "copy":
        return [(geo if geo is not None else Geometry(), objs if objs is not None else Bundle())] * int(copies)
    if over == "object":
        b = objs or Bundle()
        out = []
        for f in ("rigid_boxes", "breakables", "fluids", "tanks", "gas_domains", "gas_sources", "hair", "mpm_domains",
                  "mpm_bodies", "liquid_bodies", "weathers", "forces"):
            for x in getattr(b, f):
                makers = tuple(m for m in b.makers if m[0] == getattr(x, "name", None))
                out.append((Geometry(), replace(Bundle(), **{f: (x,), "makers": makers})))
        return out
    g = geo if geo is not None else Geometry()
    if over == "point":
        geos = _pieces_by_point(g, np.arange(g.count("point")))
    elif over == "primitive":
        geos = _pieces_by_prim(g, np.arange(g.count("prim")))
    elif attribute.strip():
        a = attribute.strip()
        if g.has_attrib("prim", a):
            lab = g.read("prim", a)
            geos = _pieces_by_prim(g, lab if lab.ndim == 1 else _rows(lab))
        elif g.has_attrib("point", a):
            lab = g.read("point", a)
            geos = _pieces_by_point(g, lab if lab.ndim == 1 else _rows(lab))
        else:
            raise GeometryError(f"no prim or point attribute {a!r} to split pieces by; leave it empty to split "
                                f"by connected parts")
    else:
        geos = _pieces_by_point(g, connected(g))
    return [(x, Bundle()) for x in geos]


def _rows(a: np.ndarray) -> np.ndarray:
    """One label per row of a vector attribute."""
    _u, inv = np.unique(a, axis=0, return_inverse=True)
    return inv.reshape(-1).astype(np.int64)


# -- the node types ------------------------------------------------------------------------------------------------
GEO_IN, OBJ_IN = Socket("geometry", "geometry"), Socket("objects", "objects")
GEO_OUT, OBJ_OUT = Socket("geometry", "geometry"), Socket("objects", "objects")
ZONE_IN, ZONE_OUT = Socket("zone", ZONE), Socket("zone", ZONE)


def _first_piece(inputs, p) -> dict:
    ps = split(inputs.get("geometry"), inputs.get("objects"), p["over"], p["attribute"], p["copies"])
    g, o = ps[0] if ps else (Geometry(), Bundle())
    return {"piece": g if g is not None else Geometry(), "object": o if o is not None else Bundle()}


@node("foreach_begin", "For Each", "zone", "zone", inputs=[GEO_IN, OBJ_IN],
      outputs=[Socket("piece", "geometry"), Socket("object", "objects"), ZONE_OUT],
      params={"over": ParamSpec("Over", choices=OVER, help="What one pass gets: a piece (by the attribute, or "
                                "connected parts when it is empty), a point, a primitive, an object, or a copy of "
                                "everything"),
              "attribute": ParamSpec("Piece attribute", text=True, max_len=64,
                                     help="Prim or point attribute whose values make the pieces; empty: parts "
                                          "joined by primitives"),
              "copies": ParamSpec("Copies", "", 1, MAX_PASSES, 1, 50, 1, 0, integer=True,
                                  help="Passes when Over is copy; each gets everything (use I in expressions)")},
      defaults={"over": "piece", "attribute": "", "copies": 4},
      summary="Runs the nodes inside once per {over}[, by {attribute}]")
def _foreach_begin(ctx, inputs, p):
    """Start of a for-each zone: the nodes between it and its end run once per piece, point, primitive, object
    or copy, side by side. Cooked on its own (a wire or the display flag) it gives the first pass."""
    return {**_first_piece(inputs, p), "zone": ZoneMark("foreach", ctx.node_id)}


@node("foreach_end", "For Each End", "zone", "zone", inputs=[ZONE_IN, Socket("piece", "geometry"),
                                                            Socket("object", "objects")],
      outputs=[GEO_OUT, OBJ_OUT], summary="Joins what every pass made back into one")
def _foreach_end(ctx, inputs, p):
    """End of a for-each zone: merges what every pass made. Its zone input pairs it with its start."""
    raise GraphError(f"node {ctx.node_id!r}: a For Each End cooks its zone; this should not run")


@node("repeat_begin", "Repeat", "zone", "zone", inputs=[GEO_IN, OBJ_IN], outputs=[GEO_OUT, OBJ_OUT, ZONE_OUT],
      params={"iterations": ParamSpec("Passes", "", 0, MAX_PASSES, 0, 20, 1, 0, integer=True,
                                      help="How many times the nodes inside run, each on the last pass's result")},
      defaults={"iterations": 3}, summary="Runs the nodes inside {iterations} times, each on the last result")
def _repeat_begin(ctx, inputs, p):
    """Start of a repeat zone: the nodes between it and its end run again and again, each pass on the result of
    the last. Cooked on its own it gives what came in (the first pass's input)."""
    return {"geometry": inputs.get("geometry") or Geometry(), "objects": inputs.get("objects") or Bundle(),
            "zone": ZoneMark("repeat", ctx.node_id)}


@node("repeat_end", "Repeat End", "zone", "zone", inputs=[ZONE_IN, GEO_IN, OBJ_IN], outputs=[GEO_OUT, OBJ_OUT],
      summary="Hands on the last pass's result")
def _repeat_end(ctx, inputs, p):
    """End of a repeat zone: gives the last pass's result (an unwired input keeps what came in)."""
    raise GraphError(f"node {ctx.node_id!r}: a Repeat End cooks its zone; this should not run")


@node("sim_begin", "Simulation", "zone", "zone", inputs=[GEO_IN, OBJ_IN], outputs=[GEO_OUT, OBJ_OUT, ZONE_OUT],
      params={"start": ParamSpec("Start frame", "", -100000, 100000, 0, 240, 1, 0, integer=True,
                                 help="Up to this frame the zone gives what is wired in; after it, the state "
                                      "moves on one frame at a time"),
              "substeps": ParamSpec("Steps a frame", "", 1, 64, 1, 8, 1, 0, integer=True,
                                    help="Passes per frame; each covers 1 / (frame rate × steps) seconds")},
      defaults={"start": 1, "substeps": 1}, time_dependent=True,
      summary="Carries the state frame to frame from frame {start}[, {substeps} steps a frame{?substeps!=1}]")
def _sim_begin(ctx, inputs, p):
    """Start of a simulation zone: the nodes between it and its end get the state of the last frame and make
    this frame's. Cooked on its own it gives what is wired in (the start state)."""
    return {"geometry": inputs.get("geometry") or Geometry(), "objects": inputs.get("objects") or Bundle(),
            "zone": ZoneMark("simulation", ctx.node_id)}


@node("sim_end", "Simulation End", "zone", "zone", inputs=[ZONE_IN, GEO_IN, OBJ_IN], outputs=[GEO_OUT, OBJ_OUT],
      time_dependent=True, summary="This frame's state, kept for the next")
def _sim_end(ctx, inputs, p):
    """End of a simulation zone: the state at this frame (states are kept, so scrubbing back is instant)."""
    raise GraphError(f"node {ctx.node_id!r}: a Simulation End cooks its zone; this should not run")


@node("particle_step", "Step Particles", "simulation", "geometry", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"gravity": ParamSpec("Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, vector=True,
                                   help="Acceleration added to every point's velocity"),
              "drag": ParamSpec("Drag", "1/s", 0.0, 100.0, 0.0, 5.0, 0.01, 3,
                                help="How fast velocity fades: 1 loses about 63 % a second")},
      defaults={"gravity": (0.0, 0.0, -9.81), "drag": 0.0},
      summary="Moves points by their velocity, gravity {gravity}[, drag {drag}]")
def _particle_step(ctx, inputs, p):
    """Moves each point by its velocity ``v`` over one step (``Ctx.step``: a simulation zone's step, else one
    frame), after adding gravity and drag to ``v``, and adds the step to ``age`` where points have one
    (Particle Source gives it). Points without ``v`` start at rest. Gas voxels (N5) stay where they are."""
    from .gas_nodes import gas_mask
    from .geo_nodes import _need

    g = _need(inputs, ctx).copy()
    dt = ctx.step
    n = g.count("point")
    v = np.array(g.read("point", "v"), dtype=np.float64) if g.has_attrib("point", "v") else np.zeros((n, 3))
    if v.shape != (n, 3):
        raise GeometryError(f"v must be a 3-vector point attribute; it is {v.shape}")
    move = ~gas_mask(g)
    v[move] = (v[move] + np.asarray(p["gravity"], dtype=np.float64) * dt) * math.exp(-float(p["drag"]) * dt)
    g.set_attrib("point", "v", v)
    P = np.array(g.P, dtype=np.float64)
    P[move] += v[move] * dt
    g.attribs["point"]["P"] = P
    if g.has_attrib("point", "age"):
        age = np.array(g.read("point", "age"), dtype=np.float64)
        if age.shape == (n,):
            age[move] += dt
            g.set_attrib("point", "age", age)
    return {"geometry": g}


def _bake_range(p: dict) -> tuple[str, int, int] | None:
    got = p.get("baked") or ""
    parts = got.split(":")
    if len(parts) != 3:
        return None
    try:
        return parts[0], int(parts[1]), int(parts[2])
    except ValueError:
        return None


@node("bake", "Bake", "simulation", "geometry", inputs=[GEO_IN, OBJ_IN], outputs=[GEO_OUT, OBJ_OUT],
      params={"start": ParamSpec("From frame", "", -100000, 100000, 0, 240, 1, 0, integer=True, help="First frame to bake"),
              "end": ParamSpec("To frame", "", -100000, 100000, 0, 240, 1, 0, integer=True, help="Last frame to bake"),
              "folder": ParamSpec("Folder", text=True, max_len=1024,
                                  help="Where the frames go; empty: the bake folder in your cache"),
              "baked": ParamSpec("Baked", text=True, max_len=128,
                                 help="Set by Bake Frames: which bake on disk this node reads (empty: live)")},
      defaults={"start": 1, "end": 240, "folder": "", "baked": ""},
      timed=lambda p: bool(p.get("baked")),
      summary="Keeps frames {start} to {end} on disk; when baked, nothing before it cooks there")
def _bake(ctx, inputs, p):
    """Keeps a range of frames of what is wired in on disk (Bake Frames, or bake_node). Once baked it reads
    those frames back and nothing upstream cooks at them; outside the range, and until baked, it passes its
    inputs through. Delete Bake goes back to live."""
    return {"geometry": inputs.get("geometry") or Geometry(), "objects": inputs.get("objects") or Bundle()}


def bake_dir(folder: str = "") -> Path:
    """The folder bakes go to: the node's own, else ``ORRUNFX_BAKE_DIR``, else ``<user cache>/orrun-fx/bakes``."""
    if folder:
        return Path(folder)
    env = os.environ.get("ORRUNFX_BAKE_DIR")
    if env:
        return Path(env)
    from .nodecache import default_dir

    return default_dir().parent / "bakes"


def frame_paths(folder: str, bake_id: str, frame: int) -> tuple[Path, Path]:
    d = bake_dir(folder) / bake_id
    return d / f"f{frame:+08d}.onc", d / f"f{frame:+08d}.json"


def _baked_now(run: G._Run, k: str) -> tuple[str, int] | None:
    r = _bake_range(run.params_of(k))
    if r is None:
        return None
    f = int(math.floor(run.frame))
    if not r[1] <= f <= r[2]:
        return None
    geo, js = frame_paths(run.params_of(k)["folder"], r[0], f)
    # frames gone from disk (deleted, or an undo back to a replaced bake): live again rather than broken
    return (r[0], f) if geo.is_file() and js.is_file() else None


def _bake_deps(run: G._Run, k: str) -> list[str]:
    if _baked_now(run, k) is not None:
        return []
    return [e["from"] for s in run.g.type_of(k).inputs for e in run.incoming(k, s.name)]


def _bake_cook(run: G._Run, k: str, value_of) -> dict:
    now = _baked_now(run, k)
    if now is None:
        return _bake(None, {s: _wired(run, k, s, value_of) for s in ("geometry", "objects")}, run.params_of(k))
    return read_frame(run.params_of(k)["folder"], now[0], now[1], k)


def write_frame(folder: str, bake_id: str, frame: int, out: dict) -> int:
    """One baked frame: the geometry in the node cache format, the objects as JSON. Returns bytes written."""
    from ..scene.scene import _plain, atomic_write_text
    from .nodecache import write_file

    geo, js = frame_paths(folder, bake_id, frame)
    geo.parent.mkdir(parents=True, exist_ok=True)
    n = write_file(geo, {"geometry": out.get("geometry") or Geometry()})
    b = out.get("objects") or Bundle()
    text = json.dumps({f: [_plain(x) for x in getattr(b, f)] for f in G._BUNDLE_FIELDS}, allow_nan=False)
    atomic_write_text(js, text)
    return n + len(text)


def read_frame(folder: str, bake_id: str, frame: int, node_id: str = "bake") -> dict:
    from ..scene.scene import GasDomain, GasSource, HairObject, RigidBox, Scene, Tank
    from .nodecache import BadFile, read_file

    geo, js = frame_paths(folder, bake_id, frame)
    try:
        g = read_file(geo)["geometry"]
        d = json.loads(js.read_text(encoding="utf-8"))
    except (OSError, BadFile, KeyError, ValueError) as e:
        raise GraphError(f"node {node_id!r}: frame {frame} of its bake is not on disk any more ({e}); "
                         f"bake again or delete the bake") from None
    s = Scene.from_dict({k: d.get(k, []) for k in ("rigid_boxes", "breakables", "fluids", "gas_domains",
                                                   "gas_sources", "hair", "mpm_domains", "mpm_bodies",
                                                   "liquid_bodies", "weathers", "forces")})
    tanks = tuple(Tank(**{k: tuple(v) if isinstance(v, list) else v for k, v in t.items()}) for t in d.get("tanks", []))
    _ = (GasDomain, GasSource, HairObject, RigidBox)
    b = Bundle(tuple(s.rigid_boxes), tuple(s.fluids), tanks, tuple(tuple(m) for m in d.get("makers", [])),
               tuple(s.breakables), tuple(s.gas_domains), tuple(s.gas_sources), tuple(s.hair), tuple(s.mpm_domains),
               tuple(s.mpm_bodies), tuple(s.liquid_bodies), tuple(s.weathers), tuple(s.forces))
    return {"geometry": g, "objects": b}


def delete_bake(folder: str, bake_id: str) -> bool:
    """Remove one bake's frames (only a folder named like a bake id, holding only frame files)."""
    if not re.fullmatch(r"[0-9a-f]{16}", bake_id or ""):
        return False
    d = bake_dir(folder) / bake_id
    if not d.is_dir() or any(not re.fullmatch(r"f[+-]\d{7}\.(onc|json)", p.name) for p in d.iterdir()):
        return False
    shutil.rmtree(d, ignore_errors=True)
    return True


for _end in END:
    G.RUN_COOKS[_end] = cook_end
    G.RUN_DEPS[_end] = _end_deps
# a simulation's state depends on every frame before this one, not only on the settings at this frame
G.KEY_EXTRA["sim_end"] = identity
G.RUN_COOKS["bake"] = _bake_cook
G.RUN_DEPS["bake"] = _bake_deps


def _register_parallel() -> None:
    from .evaluator import parallel_safe

    for k in ("particle_step", "foreach_begin", "repeat_begin", "sim_begin"):
        parallel_safe(k)


_register_parallel()
