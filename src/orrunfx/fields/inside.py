# SPDX-License-Identifier: GPL-3.0-or-later
"""Inner structure of field parts (docs/FIELD_MODELING.md, FS5).

Two kinds of inside:

* **patterns** (``rings``, ``layers``) live on the part's tag: a value that grows by one per ring or layer
  (``pattern_value``). Every face a break, cut or melt makes shows it (the ``inside`` point attribute on
  field meshes, the same value on broken pieces in the viewport and in USD), and wood rings guide its cracks
  (destruction/fracture.py ring seeds, build.bonds_for);
* **structure** (``ribs``, ``rebar``, ``core``) is real geometry in the recipe: a hollow hull with ribs, steel
  bars cast in concrete, a core in a cable. Cuts show it because it is there; rebar and cores are their own
  parts (own material), and Field to Physical joins each bar to the concrete with the bond strength of
  ribbed bars, so broken concrete hangs on its rebar.

Specs are kept in the frame of the Field Inside node's input (``at``): transforms wired after it move the
pattern with the part (``frame_of``).
"""

from __future__ import annotations

import json

import numpy as np

from .model import FieldError, FieldModel

PATTERNS = ("rings", "layers")
STRUCTURES = ("ribs", "rebar", "core")
KINDS = PATTERNS + STRUCTURES
MAX_BARS = 64
MAX_RIBS = 256


def bond_stress(compressive: float) -> float:
    """Peak bond stress of ribbed bars in concrete [Pa]: fib Model Code 2010 (6.1-5), good bond conditions,
    pull-out failure: 2.5 sqrt(f_ck) with f_ck in MPa (C30: 13.7 MPa)."""
    return 2.5 * np.sqrt(max(compressive, 0.0) / 1e6) * 1e6


# -- patterns -------------------------------------------------------------------------------------
def pattern_value(spec: dict, p: np.ndarray) -> np.ndarray:
    """Ring or layer number at each point (N, 3): a ring boundary sits at every whole number. Rings count out
    from the pith (``origin``, along ``axis``); layers count along ``axis`` (the bedding normal) from ``origin``."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    o = np.asarray(spec["origin"], np.float64)
    a = np.asarray(spec["axis"], np.float64)
    a = a / np.linalg.norm(a)
    w = float(spec["spacing"])
    d = p - o
    if spec["kind"] == "rings":
        return np.linalg.norm(d - np.outer(d @ a, a), axis=1) / w
    if spec["kind"] == "layers":
        return (d @ a) / w
    raise FieldError(f"no pattern {spec['kind']!r}; one of {list(PATTERNS)}")


def check_spec(spec: dict) -> dict:
    """A clean copy of a pattern spec, or FieldError with the reason."""
    try:
        out = {"kind": str(spec["kind"]), "origin": [float(x) for x in spec["origin"]],
               "axis": [float(x) for x in spec["axis"]], "spacing": float(spec["spacing"])}
    except (KeyError, TypeError, ValueError) as e:
        raise FieldError(f"inside spec needs kind, origin, axis and spacing ({e})") from None
    if out["kind"] not in PATTERNS:
        raise FieldError(f"inside kind must be one of {list(PATTERNS)}")
    if len(out["origin"]) != 3 or len(out["axis"]) != 3 or not np.all(np.isfinite(out["origin"] + out["axis"])):
        raise FieldError("inside origin and axis must be three numbers each")
    if np.linalg.norm(out["axis"]) < 1e-9:
        raise FieldError("inside axis must not be zero")
    if not (np.isfinite(out["spacing"]) and out["spacing"] > 0):
        raise FieldError("inside spacing must be above 0")
    return out


def parse(text: str) -> dict | None:
    """A Breakable's ``inside`` text (JSON in its own coordinates) as a spec, or None when empty."""
    if not text:
        return None
    try:
        return check_spec(json.loads(text))
    except json.JSONDecodeError as e:
        raise FieldError(f"inside is not JSON: {e}") from None


def moved(spec: dict, R: np.ndarray, t: np.ndarray, s: float = 1.0) -> dict:
    """The spec after x -> s R x + t."""
    o = s * (R @ np.asarray(spec["origin"], float)) + np.asarray(t, float)
    return {**spec, "origin": [float(x) for x in o], "axis": [float(x) for x in R @ np.asarray(spec["axis"], float)],
            "spacing": float(spec["spacing"] * s)}


# -- frames -----------------------------------------------------------------------------------------
def _path(nodes: dict, root: str, target: str) -> list[str] | None:
    """Recipe nodes from the root down to ``target`` (both included), or None if it is not under the root."""
    seen: set[str] = set()
    stack = [(root, [root])]
    while stack:
        k, path = stack.pop()
        if k == target:
            return path
        if k in seen or k not in nodes:
            continue
        seen.add(k)
        n = nodes[k]
        kids = list(n.get("children", ())) + ([n["child"]] if "child" in n else [])
        kids += [n["owner"]] if n.get("owner") else []  # a band's coat (ice) belongs to its owner shape
        for c in kids:
            stack.append((c, [*path, c]))
    return None


def frame_of(f: FieldModel, nid: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(R, t, s) taking points in ``nid``'s input frame to the field's world: the transforms of every
    operation above it (a Field Transform after it moves the pattern with the part). Copies (array, mirror,
    radial) carry the pattern of their first copy."""
    from splatchar.model import sdf

    nodes = f.nodes
    path = _path(nodes, f.root, nid)
    if path is None:
        raise FieldError(f"{nid!r} is not in the field")
    R, t, s = np.eye(3), np.zeros(3), 1.0
    for k in path[:-1]:  # outermost first; the node itself is already in its input frame
        tr = nodes[k].get("transform")
        if not tr:
            continue
        Rk = sdf.rotation_matrix(tr["rotate"]) if "rotate" in tr else np.eye(3)
        sk = float(tr.get("scale", 1.0))
        tk = np.asarray(tr.get("translate", (0.0, 0.0, 0.0)), np.float64)
        # what is above maps y -> s R y + t; this node maps x -> sk Rk x + tk
        R, t, s = R @ Rk, s * (R @ tk) + t, s * sk
    return R, t, s


def world_spec(f: FieldModel, part: str) -> dict | None:
    """The part's pattern in the field's world, or None if it has none."""
    tag = f.tags.get(part) or {}
    spec = tag.get("inside")
    if not spec:
        return None
    R, t, s = frame_of(f, spec["at"])
    return moved({k: v for k, v in spec.items() if k != "at"}, R, t, s)


def point_values(f: FieldModel, p: np.ndarray) -> np.ndarray | None:
    """The ring or layer number of the part each point lies in or on, or None when no part of the field has a
    pattern. A face a cut made belongs to the cutter's shape, but its points lie in the part it cut, so they
    show that part's rings. Points of parts without a pattern get 0."""
    tags = f.tags
    specs = {q: world_spec(f, q) for q in tags}
    specs = {q: s for q, s in specs.items() if s is not None}
    if not specs:
        return None
    p = np.asarray(p, np.float64).reshape(-1, 3)
    out = np.zeros(len(p))
    if not len(p):
        return out
    _, owner = f.evaluate(p)
    parts = np.array(f.shape_parts(), dtype=object)[owner]
    lo, hi = f.bounds()
    eps = 1e-3 * float(np.max(hi - lo))
    rec = f.recipe()
    best = np.full(len(p), np.inf)
    pick = np.full(len(p), "", dtype=object)
    for q in specs:  # the pattern part a point sits in, for points on faces its own shapes did not make
        R, t, s = frame_of(f, tags[q]["root"])
        d = s * rec.evaluate(((p - t) @ R) / s, tags[q]["root"])[0]
        better = (d <= eps) & (d < best)
        best[better], pick[better] = d[better], q
    for q, spec in specs.items():
        m = (parts == q) | ((parts == "") & (pick == q))
        if m.any():
            out[m] = pattern_value(spec, p[m])
    return out


# -- the node -------------------------------------------------------------------------------------
def _frame(axis: np.ndarray) -> np.ndarray:
    """Columns e1, e2, e3 with e3 = axis (a rotation matrix)."""
    a = axis / np.linalg.norm(axis)
    h = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(h, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return np.stack([e1, e2, a], axis=1)


def _euler(M: np.ndarray) -> list[float]:
    import warnings

    from scipy.spatial.transform import Rotation

    with warnings.catch_warnings():  # gimbal lock only picks one of the equal answers
        warnings.simplefilter("ignore", UserWarning)
        return [float(x) for x in Rotation.from_matrix(M).as_euler("xyz", degrees=True)]


def _span(lo, hi, d) -> tuple[float, float]:
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    v = corners @ d
    return float(v.min()), float(v.max())


def _run(f: FieldModel, c: np.ndarray, a: np.ndarray, a0: float, a1: float, cover: float):
    """Where the line c + t a runs at least ``cover`` inside the part: (t0, t1) of its longest stretch, ends
    found to a thousandth of the part's length, or None."""
    ts = np.linspace(a0, a1, 513)
    inside = f.distance(c[None] + ts[:, None] * a) <= -cover
    if not inside.any():
        return None
    # the longest run of inside samples
    edges = np.diff(np.concatenate([[0], inside.astype(np.int8), [0]]))
    starts, stops = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0] - 1
    k = int(np.argmax(stops - starts))
    i0, i1 = int(starts[k]), int(stops[k])

    def edge(t_in, t_out):
        for _ in range(30):
            tm = 0.5 * (t_in + t_out)
            if float(f.distance((c + tm * a)[None])[0]) <= -cover:
                t_in = tm
            else:
                t_out = tm
        return t_out if cover == 0 else t_in  # flush (a core): reach the face, so the core owns its cut end

    t0 = edge(ts[i0], ts[i0 - 1]) if i0 > 0 else ts[0]
    t1 = edge(ts[i1], ts[i1 + 1]) if i1 < len(ts) - 1 else ts[-1]
    return float(t0), float(t1)


def _tag(material: str, root: str, **extra) -> dict:
    return {"material": material, "form": "solid", "thickness": 0.0, "grain": [0.0, 0.0, 0.0], "root": root,
            **extra}


def apply(f: FieldModel, nid: str, kind: str, *, axis=(0.0, 0.0, 0.0), spacing: float, size: float = 0.0,
          wall: float = 0.0, origin=(0.0, 0.0, 0.0), material: str = "steel") -> FieldModel:
    """The field with ``kind`` inner structure on the parts wired in (see the module doc). ``axis`` 0 0 0 =
    the field's longest side; ``origin`` moves the pith, first layer or core off the middle."""
    if kind not in KINDS:
        raise FieldError(f"kind must be one of {list(KINDS)}")
    lo, hi = f.bounds()
    if not np.all(np.isfinite(hi - lo)) or float(np.max(hi - lo)) > 500:
        raise FieldError("the field is endless; intersect it with a bounded shape first")
    a = np.asarray(axis, np.float64)
    if not np.all(np.isfinite(a)):
        raise FieldError("axis must be three numbers")
    if np.linalg.norm(a) < 1e-9:
        a = np.eye(3)[int(np.argmax(hi - lo))]
    a = a / np.linalg.norm(a)
    centre = 0.5 * (lo + hi) + np.asarray(origin, np.float64)
    if not (np.isfinite(spacing) and spacing > 0) and kind != "ribs" and kind != "core":
        raise FieldError("spacing must be above 0")
    nodes = f.nodes
    tags = f.tags
    if kind in PATTERNS:
        mine = [q for q, t in tags.items() if t["root"] in f.subtree(f.root) and "bar" not in t]
        if not mine:
            raise FieldError("rings and layers belong to a part: wire a Field Material node in first")
        spec = check_spec({"kind": kind, "origin": list(centre), "axis": list(a), "spacing": spacing})
        for q in mine:
            if not tags[q].get("inside"):  # an inner Field Inside keeps its own
                tags[q]["inside"] = {**spec, "at": f.root}
        return FieldModel(nodes, f.root, tags)

    F = _frame(a)
    rot = _euler(F)
    a0, a1 = _span(lo, hi, a)
    # the part's own length along the axis through its middle (field bounds carry a margin)
    run = _run(f, centre - (centre @ a) * a, a, a0, a1, 0.0)
    if run is None:
        raise FieldError("the axis through the part's middle misses it; set an offset")
    a0, a1 = run
    length = a1 - a0
    if kind == "ribs":
        if wall <= 0:
            raise FieldError("ribs need a wall thickness above 0")
        if 2 * wall >= float(np.min(hi - lo)):
            raise FieldError("the wall is as thick as the part: nothing is left hollow")
        parts = {f"{nid}:inner": {"kind": "offset", "child": f.root, "amount": -float(wall)}}
        cavity = f"{nid}:inner"
        if spacing > 0 and size > 0:
            count = int(np.floor((length - 2 * wall) / spacing))
            if count > MAX_RIBS:
                raise FieldError(f"{count} ribs is too many (at most {MAX_RIBS}); widen the spacing")
            if count >= 1:
                width = 4.0 * float(np.max(hi - lo))
                first = a0 + 0.5 * (length - (count - 1) * spacing)  # centred along the part
                c0 = centre - (centre @ a) * a + first * a
                parts[f"{nid}:rib"] = {"kind": "box", "size": [width, width, float(size)],
                                       "transform": {"translate": list(c0), "rotate": rot}}
                parts[f"{nid}:ribs"] = {"kind": "array", "child": f"{nid}:rib", "count": count,
                                        "step": list(a * spacing)}
                parts[f"{nid}:cavity"] = {"kind": "subtract", "children": [f"{nid}:inner", f"{nid}:ribs"]}
                cavity = f"{nid}:cavity"
        root = {"kind": "subtract", "children": [f.root, cavity]}
        out = FieldModel.build(nid, root, [f], parts)
        # the parts that were the whole input now own the ribs too
        tags = {q: ({**t, "root": nid} if t["root"] == f.root else t) for q, t in tags.items()}
        return FieldModel(out.nodes, nid, tags)

    # rebar and cores: bars of their own material cast into the part
    if size <= 0:
        raise FieldError("the bar or core needs a diameter above 0")
    r = 0.5 * float(size)
    cover = 0.0 if kind == "core" else max(float(wall), 0.0)
    if kind == "core":
        centres = [centre - (centre @ a) * a]
    else:
        e1, e2 = F[:, 0], F[:, 1]
        grids = []
        mid = centre - (centre @ a) * a + 0.5 * (a0 + a1) * a
        for e in (e1, e2):
            # where bar centres keep their cover, across the middle of the part
            run = _run(f, mid - (mid @ e) * e, e, *_span(lo, hi, e), cover + r)
            if run is None:
                raise FieldError("the part is too thin for bars with this cover")
            b0, b1 = run
            n = max(2, int(np.floor((b1 - b0) / spacing)) + 1)
            grids.append(np.linspace(b0, b1, n))
        if len(grids[0]) * len(grids[1]) > MAX_BARS:
            raise FieldError(f"more than {MAX_BARS} bars; widen the spacing")
        centres = [u * e1 + v * e2 for u in grids[0] for v in grids[1]]
    parts, bars, bonds = {}, [], []
    for c in centres:
        span = _run(f, c, a, a0, a1, cover)
        if span is None:
            continue
        t0, t1 = span
        if kind == "rebar":
            # the whole bar under its cover (a round column drops its corner bars)
            ts = np.linspace(t0 + r, t1 - r, 9)
            if t1 - t0 <= 2 * r or float(np.max(f.distance(c[None] + ts[:, None] * a))) > -(cover + r) + 1e-6:
                continue
        k = f"{nid}:bar{len(bars)}"
        parts[k] = {"kind": "cylinder", "radius": r, "height": float(t1 - t0),
                    "transform": {"translate": [float(x) for x in c + 0.5 * (t0 + t1) * a], "rotate": rot}}
        bars.append(k)
        bonds.append({"diameter": 2 * r, "length": float(t1 - t0), "kind": kind})
    if not bars:
        raise FieldError("no bar fits inside with this cover; lower the cover or the bar size"
                         if kind == "rebar" else "the core misses the part; check the offset")
    parts[f"{nid}:bars"] = {"kind": "union", "children": bars}
    parts[f"{nid}:cast"] = {"kind": "subtract", "children": [f.root, f"{nid}:bars"]}
    # bars first: where a bar's end is flush with the part's face (a cable's cut end) the bar owns the face
    out = FieldModel.build(nid, {"kind": "union", "children": [f"{nid}:bars", f"{nid}:cast"]}, [f], parts)
    tags = f.tags
    hosts = sorted(q for q, t in tags.items() if t["root"] in f.subtree(f.root) and "bar" not in t)
    for i, k in enumerate(bars):
        name = f"{nid}" if len(bars) == 1 else f"{nid}.{i}"
        if name in tags:
            raise FieldError(f"two material nodes are called {name!r}")
        tags[name] = _tag(material, k, bar={**bonds[i], "hosts": hosts})
    return FieldModel(out.nodes, nid, tags)


def bar_mesh(f: FieldModel, part: str, sides: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """A rebar or core part as a closed prism mesh in the world (exact: thin bars need no fine meshing)."""
    from splatchar.model import sdf

    k = f.tags[part]["root"]
    n = f.nodes[k]
    r, h = float(n["radius"]), float(n["height"])
    tr = n.get("transform") or {}
    th = 2 * np.pi * np.arange(sides) / sides
    ring = np.stack([r * np.cos(th), r * np.sin(th)], 1)
    V = np.concatenate([np.c_[ring, np.full(sides, -0.5 * h)], np.c_[ring, np.full(sides, 0.5 * h)],
                        [[0.0, 0.0, -0.5 * h], [0.0, 0.0, 0.5 * h]]])
    i = np.arange(sides)
    j = (i + 1) % sides
    bot, top = 2 * sides, 2 * sides + 1
    T = np.concatenate([np.stack([i, j, j + sides], 1), np.stack([i, j + sides, i + sides], 1),
                        np.stack([np.full(sides, bot), j, i], 1), np.stack([np.full(sides, top), i + sides, j + sides], 1)])
    Rn = sdf.rotation_matrix(tr["rotate"]) if "rotate" in tr else np.eye(3)
    V = V @ Rn.T + np.asarray(tr.get("translate", (0.0, 0.0, 0.0)), float)
    R, t, s = frame_of(f, k)
    return s * V @ R.T + t, T.astype(np.int64)
