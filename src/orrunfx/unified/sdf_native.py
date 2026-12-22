# SPDX-License-Identifier: GPL-3.0-or-later
"""Field recipes as programs for the compiled core (native/orrunfx-core/src/sdf.rs).

``compile_model`` turns a field (``fields.model.FieldModel`` or a ``splatchar`` recipe) into a JSON program: one
node per recipe node, children before parents, transforms as the recipe's own rotation matrices, and the culling
margins and cutter boxes the recipe computes. The core evaluates it as the recipe's numpy code does, batch for
batch (the same culling), only without the temporaries. A cage is passed as its subdivided triangles (a "mesh" node:
mesh.rs, exact BVH distance with pseudonormal sign). Recipes with a node the core doesn't know (edge,
damage, band, scatter) give None, and callers use the recipe itself.

The program's distances agree with the recipe's to float rounding, not bit for bit: the recipe rotates points
with a BLAS matmul and sums with einsum, whose order depends on the CPU (docs/NATIVE_CORE.md "Twin tiers").
"""

from __future__ import annotations

import json
from contextvars import ContextVar

import numpy as np

from ..core import native

SUPPORTED = {"box", "sphere", "cylinder", "torus", "capsule", "cone", "halfspace", "profile", "polyline", "lattice",
             "union", "intersect", "subtract", "morph", "groove", "shell", "offset", "displace", "mirror", "array",
             "radial", "cage", "external", "deform", "sweep", "weld", "nurbs",
             "band"}
NEWER = {"deform", "sweep", "weld", "nurbs", "band"}  # kinds a compiled core from before FIELD_PROGRAM lacks
WARPS = {"deform", "sweep", "weld", "nurbs"}  # kinds whose numpy code is slow enough that every reader compiles them
MAX_TILES = 8192  # and a band with more tiles
MAX_IMAGE = 512 * 512  # an image deform with more pixels than this stays with the recipe (the program is text)


BAKE_CELL: ContextVar[float | None] = ContextVar("bake_cell", default=None)
"""The cell size a brick store is being baked at (set by ``BrickStore.from_field``): shapes whose look depends on
it read it (an open imported mesh is a shell some cells thick, so every bake sees it)."""


def _current() -> bool:
    """Whether the compiled core reads all of today's programs (an older wheel may lack parts)."""
    return native.has("SdfProgram") and native.has("FIELD_PROGRAM")


def _recipe(model):
    return model.recipe() if hasattr(model, "recipe") else model


def _xf(t: dict | None):
    if not t:
        return None
    from splatchar.model import sdf

    return {"t": [float(x) for x in t.get("translate", (0, 0, 0))],
            "r": sdf.rotation_matrix(t["rotate"]).tolist() if "rotate" in t else None,
            "s": float(t.get("scale", 1.0))}


def _external_meshes(n: dict) -> list | None:
    """The triangles behind an ``external`` shape (an import's part meshes), or None."""
    from splatchar.model.recipe import EXTERNALS

    return getattr(EXTERNALS.get(n["ref"]), "meshes", None) or None


def _external_halves(n: dict, count: int) -> list[float]:
    """Per part mesh of an ``external`` shape: the half thickness it is read as a shell of (open meshes, at the
    cell being baked: ``core/import_nodes.shell_half``), 0 for closed ones."""
    from splatchar.model.recipe import EXTERNALS

    fn = getattr(EXTERNALS.get(n["ref"]), "shell_halves", None)
    return list(fn()) if fn is not None else [0.0] * count


def _flat(a) -> list:
    return np.asarray(a, np.float64).ravel().tolist()


def _sweep_node(n: dict) -> dict:
    from splatchar.model.sweep import Sweep

    s = Sweep(n)
    e = {"kind": "sweep", "p": _flat(s.P), "r": _flat(s.R), "tilt": _flat(s.tilt), "l": _flat(s.L), "t": _flat(s.T),
         "n": _flat(s.N), "b": _flat(s.B), "mid": _flat(s.tree.data), "seg": s.piece_seg.tolist(), "k": int(s.k),
         "h": float(s.h), "reach": s.reach(), "lip": s.lip, "radius": s.radius, "profile": s.profile,
         "flat": s.caps == "flat" and not s.cyclic}  # fmt: skip
    if s.profile == "rect":
        e.update(half=_flat(s.size), round=s.round)
    elif s.profile == "custom":
        e["shape"] = _flat(s.shape)
    return e


def _nurbs_node(n: dict) -> dict:
    from splatchar.model.nurbs import Surface

    s = Surface(n)
    return {"kind": "nurbs", "h": _flat(s.H), "nu": s.nu, "nv": s.nv, "ku": s.k[0], "kv": s.k[1], "uu": _flat(s.U[0]),
            "uv": _flat(s.U[1]), "lo": _flat(s.lo), "hi": _flat(s.hi), "wrap": _flat(s.wrap), "step": _flat(s.step),
            "start_uv": _flat(s.uv), "starts": _flat(s.starts), "solid": s.solid, "out": s.out, "half": s.half}  # fmt: skip


def _weld_node(n: dict) -> dict:
    from splatchar.model import weld as W

    s = W.Seam(n)
    return {"s": _flat(s.S), "l": _flat(s.L), "t": _flat(s.T), "s0": _flat(s.s0), "leg": s.leg, "convexity": s.conv,
            "pitch": s.pitch, "ripple": s.ripple, "crater": s.crater, "ramp": s.ramp, "reach": s.reach,
            "slope": W._lift_slope(s)}  # fmt: skip


def _deform_node(n: dict) -> dict:
    """The deform's numbers as splatchar.model.deform works them out from the node."""
    from splatchar.model import deform as DF

    op, ax = n["op"], int(n.get("axis", 0 if n["op"] == "curve" else 2))
    e: dict = {"op": op, "axis": ax}
    if op == "bend":
        k = np.radians(float(n.get("angle", 0.0))) / float(n.get("length", 1.0))
        if abs(k) < 1e-12:
            return {"op": "same", "axis": ax}
        e.update(r=float(1.0 / k), toward=int(n.get("toward", (ax + 1) % 3)))
    elif op == "twist":
        e["rate"] = float(np.radians(float(n.get("angle", 0.0))))
    elif op == "taper":
        e["amount"] = float(n.get("amount", 0.0))
    elif op == "stretch":
        f = float(n.get("factor", 1.0))
        sc = np.full(3, 1.0 / np.sqrt(f) if n.get("volume", True) else 1.0)
        sc[ax] = f
        e["scale"] = _flat(sc)
    elif op == "wave":
        e.update(amplitude=float(n.get("amplitude", 0.0)), w=2 * np.pi / float(n.get("wavelength", 1.0)),
                 phase=float(np.radians(float(n.get("phase", 0.0)))), toward=int(n.get("toward", (ax + 1) % 3)))
    elif op == "lattice":
        c = [int(v) for v in n.get("counts", (2, 2, 2))]
        g = min(DF.lattice_slope(n), 0.9)
        e.update(counts=c, lo=_flat(n["lo"]), hi=_flat(n["hi"]), offsets=_flat(n["offsets"]),
                 steps=12 if g > 0.5 else 6, stretch=1.0 / (1.0 - g))
    elif op == "curve":
        P = np.asarray(n["points"], np.float64)
        T, N, B, s0 = DF.curve_frames(P)
        e.update(p=_flat(P), t=_flat(T), n=_flat(N), b=_flat(B), s0=_flat(s0),
                 l=_flat(np.linalg.norm(np.diff(P, axis=0), axis=1)), bend=DF.curve_curvature(P))
    elif op == "noise":
        e.update(amplitude=float(n.get("amplitude", 0.0)), scale=float(n.get("scale", 0.1)),
                 octaves=int(n.get("octaves", 3)), seed=int(n.get("seed", 0)))
    else:
        img = DF._pixels(n)
        size = float(n.get("extent", 1.0))
        e.update(amplitude=float(n.get("amplitude", 0.0)), w=int(img.shape[1]), h=int(img.shape[0]), px=_flat(img),
                 extent=size, slope=DF._height(n, np.zeros((1, 3)))[1])
    return e


def _plain_band(n: dict):
    """The BandStore a band node reads, if it is one the core can: not a sculpt layer's brick pages, nor too big."""
    from splatchar.model import band as BD

    st = BD.get(n["band"])
    return st if type(st) is BD.BandStore and len(st.tiles) <= MAX_TILES else None


def _band_node(n: dict) -> dict:
    st = _plain_band(n)
    assert st is not None

    def tiles(st):
        keys = list(st.tiles)
        return {"cell": st.cell, "keys": _flat(keys), "vals": _flat(np.stack([st.tiles[k] for k in keys])) if keys else []}

    ends = getattr(st, "ends", None)
    return {**tiles(st), "op": n.get("op", "add"), **({"ends": tiles(ends)} if ends is not None and ends.tiles else {})}


def _fits(n: dict) -> bool:
    if n["kind"] == "band":
        return _plain_band(n) is not None
    if n["kind"] != "deform" or n["op"] != "image":
        return True
    from splatchar.model.deform import _pixels

    return _pixels(n).size <= MAX_IMAGE


def compile_model(model, meshes: list | None = None) -> str | None:
    """The JSON program for a field, or None when it uses a node the core can't evaluate. Cages become "mesh"
    nodes whose (points, triangles) are appended to ``meshes``, to pass beside the program; without a list a
    field with a cage gives None."""
    from splatchar.model import sdf

    r = _recipe(model)
    nodes = r.nodes
    if r.root is None or any(n["kind"] not in SUPPORTED or not _fits(n) for n in nodes.values()):
        return None
    if any(n["kind"] in NEWER or n.get("flat") for n in nodes.values()) and not _current():
        return None  # an older compiled core, from before it knew them (it would read a flat bevel as a round one)
    if meshes is None and any(n["kind"] in ("cage", "external") for n in nodes.values()):
        return None
    if any(n["kind"] == "external" and not _external_meshes(n) for n in nodes.values()):
        return None  # an external shape without triangles (a sculpted body): only its own distance reads it
    out: list[dict] = []
    index: dict[str, int] = {}
    scales: dict[str, float] = {}  # each node's scale to world (its own transform's and its parents')

    def scale_down(nid: str, s: float) -> None:
        n = nodes[nid]
        s *= float((n.get("transform") or {}).get("scale", 1.0))
        scales.setdefault(nid, s)
        for c in ([n["child"]] if "child" in n else []) + list(n.get("children", ())):
            if c in nodes:
                scale_down(c, s)

    scale_down(r.root, 1.0)

    def emit(nid: str) -> int:
        if nid in index:  # a node shared by two parents is evaluated by each, as the recipe does
            return index[nid]
        n = nodes[nid]
        k = n["kind"]
        e: dict = {"kind": k}
        if k == "cage":
            from splatchar.model.cage import Cage

            V, T = Cage.from_dict(n["cage"]).subdivide(int(n.get("levels", 2))).triangles()
            ms: list = meshes if meshes is not None else []  # never empty-handed: checked above
            ms.append((np.ascontiguousarray(V, np.float64), np.ascontiguousarray(T, np.int64)))
            e = {"kind": "mesh", "mesh": len(ms) - 1, "xf": None}
            rnd = float(n.get("round", 0.0))
            if rnd:  # the recipe's cage is its surface's distance less the round
                out.append(e)
                e = {"kind": "offset", "child": len(out) - 1, "amount": rnd}
        elif k == "external":  # an imported prop: the union of its parts' triangles (core/import_nodes.py)
            ms = meshes if meshes is not None else []
            kids = []
            parts = _external_meshes(n) or []
            for (V, T), half in zip(parts, _external_halves(n, len(parts)), strict=True):
                ms.append((np.ascontiguousarray(V, np.float64), np.ascontiguousarray(T, np.int64)))
                out.append({"kind": "mesh", "mesh": len(ms) - 1, "xf": None})
                if half > 0:  # an open mesh has no inside: a thin shell around its triangles (half in world units)
                    out.append({"kind": "shell", "child": len(out) - 1, "half": float(half) / scales.get(nid, 1.0)})
                kids.append(len(out) - 1)
            if len(kids) == 1:
                e = out.pop()
            else:
                e = {"kind": "union", "children": kids, "blend": "sharp", "radius": 0.0, "margin": 1e-5}
        elif k == "box":
            half = 0.5 * np.asarray(n["size"], np.float64)
            e.update(half=half.tolist(), r=min(float(n.get("round", 0.0)), float(half.min())), flat=bool(n.get("flat")))
        elif k == "sphere":
            e["radius"] = float(n["radius"])
        elif k == "cylinder":
            rad, h = float(n["radius"]), float(n["height"])
            e.update(radius=rad, height=h, r=min(float(n.get("round", 0.0)), rad, 0.5 * h), flat=bool(n.get("flat")))
        elif k == "torus":
            e.update(major=float(n["major"]), minor=float(n["minor"]))
        elif k == "capsule":
            e.update(a=[float(x) for x in n["a"]], b=[float(x) for x in n["b"]], radius=float(n["radius"]))
        elif k == "cone":
            e.update(radius1=float(n["radius1"]), radius2=float(n["radius2"]), height=float(n["height"]))
        elif k == "halfspace":
            nn = np.asarray(n["normal"], np.float64)
            e.update(n=(nn / np.linalg.norm(nn)).tolist(), offset=float(n.get("offset", 0.0)))
        elif k == "profile":
            pts = [[float(a), float(b)] for a, b in n["points"]]
            if n.get("mode", "extrude") == "revolve":
                e = {"kind": "revolve", "points": pts}
            else:
                e = {"kind": "extrude", "points": pts, "depth": float(n["depth"]), "r": float(n.get("round", 0.0))}
        elif k == "polyline":
            e.update(points=[[float(x) for x in v] for v in n["points"]], radius=float(n["radius"]),
                     closed=bool(n.get("closed", False)))
        elif k == "lattice":
            e.update(pattern=n.get("pattern", "gyroid"), cell=float(n["cell"]), thickness=float(n["thickness"]))
        elif k == "sweep":
            e = _sweep_node(n)
        elif k == "nurbs":
            e = _nurbs_node(n)
        elif k == "weld":
            a, b = (emit(c) for c in n["children"])
            e.update(_weld_node(n), a=a, b=b)
        elif k == "band":
            e.update(_band_node(n), child=emit(n["child"]))
        elif k == "deform":
            e.update(_deform_node(n), child=emit(n["child"]))
        elif k in ("union", "intersect", "subtract"):
            ch = list(n["children"])
            kids = [emit(c) for c in ch]
            rad = float(n.get("radius", 0.0))
            blo, bhi = r._bounds_cached(ch[0])
            margin = 2.0 * rad + 0.005 * float(np.max(bhi - blo)) + 1e-5
            if n.get("blend", "sharp") in ("columns", "stairs", "pipe", "engrave", "groove", "tongue"):
                margin = 1e300  # these seams move the value far from both children: no culling
            e.update(children=kids, blend=n.get("blend", "sharp"), radius=rad, margin=margin)
            if "steps" in n:
                e["steps"] = int(n["steps"])
            if k == "subtract" and len(ch) > 2 and margin < 1e300:
                e["boxes"] = [[(np.asarray(lo) - margin).tolist(), (np.asarray(hi) + margin).tolist()]
                              for lo, hi in (r._bounds_cached(c) for c in ch[1:])]
        elif k in ("morph", "groove"):
            e["children"] = [emit(c) for c in n["children"]]
            if k == "morph":
                e.update(amount=float(n.get("amount", 0.5)), shift=float(n.get("shift", 0.0)))
            else:
                e.update(depth=float(n["depth"]), width=float(n["width"]))
        else:
            e["child"] = emit(n["child"])
            if k == "shell":
                e["half"] = 0.5 * float(n["thickness"])
            elif k == "offset":
                e["amount"] = float(n["amount"])
            elif k == "displace":
                e.update(amplitude=float(n["amplitude"]), scale=float(n["scale"]), pattern=n.get("pattern", "bumps"))
            elif k == "mirror":
                e["axis"] = int(n.get("axis", 0))
            elif k == "array":
                step = np.asarray(n["step"], np.float64)
                e["steps"] = [(i * step).tolist() for i in range(int(n["count"]))]
            elif k == "radial":
                cnt, ax = int(n["count"]), int(n.get("axis", 2))
                mats = []
                for i in range(cnt):
                    ang = [0.0, 0.0, 0.0]
                    ang[ax] = -360.0 * i / cnt
                    mats.append(sdf.rotation_matrix(ang).tolist())
                e["mats"] = mats
        e["xf"] = _xf(n.get("transform"))
        index[nid] = len(out)
        out.append(e)
        return index[nid]

    root = emit(r.root)
    return json.dumps({"nodes": out, "root": root})


COMPILE_FROM = 512  # points in one question: fewer are answered sooner by the recipe


def warped(model):
    """``distance(p)`` through the compiled program for a field with a deform, sweep, weld or NURBS surface in it, or
    None (nothing slow in it, no compiled core, or a node the core doesn't know). FieldModel.distance reads big
    batches with it, so picking, sculpting and the health check are as quick as the bake."""
    if not any(n["kind"] in WARPS for n in _recipe(model).nodes.values()) or not _current():
        return None
    return compiled(model)


def compiled(model):
    """``distance(p)`` through a program the core has parsed once, for passes that ask thousands of times (the edge
    and fillet filters); None when the core cannot run the field."""
    from splatchar.model.recipe import EXTERNALS

    if not _current():
        return None
    for n in _recipe(model).nodes.values():
        if n["kind"] == "external" and any(getattr(EXTERNALS.get(n["ref"]), "open", None) or ()):
            return None  # an open mesh is a shell as thick as the cell being baked: a kept program would fix that
    meshes: list = []
    program = compile_model(model, meshes)
    if program is None:
        return None
    core = native._core
    assert core is not None
    prog = core.SdfProgram(program, meshes or None)
    return lambda p: prog.eval(np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)))


def _under_band(model, use_native):
    """``distance(p)`` for a field that ends in a correction the core can't read (a Sculpt Layer): the field under it
    as a program where that compiles, the correction as ever. None for any other field."""
    from splatchar.model import band as BD
    from splatchar.model.recipe import Recipe

    r = _recipe(model)
    n = r.nodes.get(r.root) or {}
    if n.get("kind") != "band" or n.get("op", "add") != "add" or n.get("transform") or _plain_band(n) is not None:
        return None
    keep, todo = {}, [n["child"]]
    while todo:
        k = todo.pop()
        if k not in keep:
            c = keep[k] = r.nodes[k]
            todo += [*c.get("children", ()), *([c["child"]] if "child" in c else ())]
    under, st = Recipe(r.name, keep, n["child"]), BD.get(n["band"])
    if any(q["kind"] == "external" for q in keep.values()):
        return None
    child = distance(under, None, use_native, None)
    if getattr(st, "wants_child", False):
        return lambda p: (lambda d: d + st.sample(p, d))(np.asarray(child(p)))
    return lambda p: np.asarray(child(p)) + st.sample(p)


def distance(model, program: str | None = None, use_native: bool | None = None, meshes: list | None = None):
    """``distance(p) -> (m,)`` for a field: the compiled program when the core has ``sdf_eval`` and the field
    compiles, else the recipe (the twin, within rounding), with the field under a sculpted layer still compiled."""
    if program is None and native.wants("sdf_eval", use_native):
        meshes = []
        program = compile_model(model, meshes)
    if program is not None and native.wants("sdf_eval", use_native):
        core = native._core
        assert core is not None

        def run(p):
            return core.sdf_eval(program, np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)), meshes or None)

        return run
    layered = _under_band(model, use_native) if native.wants("sdf_eval", use_native) else None
    return layered or model.distance
