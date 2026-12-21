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
             "radial", "cage", "external"}


BAKE_CELL: ContextVar[float | None] = ContextVar("bake_cell", default=None)
"""The cell size a brick store is being baked at (set by ``BrickStore.from_field``): shapes whose look depends on
it read it (an open imported mesh is a shell some cells thick, so every bake sees it)."""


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


def compile_model(model, meshes: list | None = None) -> str | None:
    """The JSON program for a field, or None when it uses a node the core can't evaluate. Cages become "mesh"
    nodes whose (points, triangles) are appended to ``meshes``, to pass beside the program; without a list a
    field with a cage gives None."""
    from splatchar.model import sdf

    r = _recipe(model)
    nodes = r.nodes
    if r.root is None or any(n["kind"] not in SUPPORTED for n in nodes.values()):
        return None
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
            e.update(half=half.tolist(), r=min(float(n.get("round", 0.0)), float(half.min())))
        elif k == "sphere":
            e["radius"] = float(n["radius"])
        elif k == "cylinder":
            rad, h = float(n["radius"]), float(n["height"])
            e.update(radius=rad, height=h, r=min(float(n.get("round", 0.0)), rad, 0.5 * h))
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


def distance(model, program: str | None = None, use_native: bool | None = None, meshes: list | None = None):
    """``distance(p) -> (m,)`` for a field: the compiled program when the core has ``sdf_eval`` and the field
    compiles, else the recipe (the twin, within rounding)."""
    if program is None and native.wants("sdf_eval", use_native):
        meshes = []
        program = compile_model(model, meshes)
    if program is not None and native.wants("sdf_eval", use_native):
        core = native._core
        assert core is not None

        def run(p):
            return core.sdf_eval(program, np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)), meshes or None)

        return run
    return model.distance
