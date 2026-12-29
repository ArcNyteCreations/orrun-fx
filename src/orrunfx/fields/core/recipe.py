# SPDX-License-Identifier: GPL-3.0-or-later
"""A field model is a recipe: named nodes in a tree, saved as JSON with an edit history.

Node kinds
----------
Shapes (leaves), each with an optional ``transform`` {translate, rotate (degrees XYZ), scale}:
    box {size, round, flat}, sphere {radius}, cylinder {radius, height, round, flat} (flat: round is a bevel),
    torus {major, minor},
    capsule {a, b, radius}, cone {radius1, radius2, height},
    profile {points (2D), mode: extrude {depth} | revolve, round},
    cage {cage: Cage dict, levels, round}: Catmull-Clark of a poly cage; round (optional) grows it that much
    polyline {points (3D, two or more), radius, closed}: a tube along a polyline (panel lines, pipes, cables)
    lattice {pattern: gyroid|schwarz_p|cubic, cell, thickness}: an endless lattice; intersect it with a part
Operations:
    union / intersect {children, blend: sharp|smooth|round|chamfer, radius}
    morph {children: [a, b], amount, shift}: in-between of two fields, (1 - amount) a + amount b - shift; shift
            grows or shrinks the result (the volume-keeping morph sets it so the volume stays as asked)
    subtract {children: [base, cutter, ...], blend, radius}
    groove {children: [base, guide], depth, width}
    shell {child, thickness}  offset {child, amount}
    mirror {child, axis}  array {child, count, step}  radial {child, count, axis}
    displace {child, pattern: knurl|bumps|ripples, amplitude, scale}
    scatter {child, instances: [[x, y, z, scale, rx, ry, rz], ...]}: copies of the child (greebles, rivets)
    damage {child, cuts: [[ax, ay, az, bx, by, bz, radius], ...], dents: [[x, y, z, dx, dy, dz, radius, depth], ...],
            marks: [[x, y, z, radius, strength], ...]}: lasting damage. Cuts are round-ended tubes taken away
            (bullet holes, gouges, blade and chisel strokes), found through a sparse grid so thousands stay
            cheap; dents push the surface in along (dx, dy, dz) by depth with a small raised lip; marks
            (scorch, soot) change no shape and are read with ``marks()``

    external {ref: id}: a shape whose distance lives outside the recipe (``EXTERNALS``), such as a sculpted
            character body: any object with ``distance(p)``, ``bounds()`` and ``lipschitz()``; CPU only

    band {child, band: store id, reach, owner, op}: a free-form correction in thin sparse tiles (``band.BandStore``,
            melting, erosion, growth) added to the child's distance; reach is the most it moves the surface (bounds);
            owner (optional): a shape node, not in the tree, that the band's faces belong to (a coat of ice);
            op (optional) min, max or set: the store holds whole distances, joined with the child's (``band.join``)
    skin {child, skin: store id}: the child bent by weighted bones (``skin.SkinStore``, a rig's soft parts): the
            child's distance at each posed point's rest point. Approximate where weights blend; ``lipschitz``
            reports the bound

Evaluating returns the distance and, per point, the index of the shape that owns the
surface there, which is how "click the result" finds the cage or cutter behind a pixel.
"""

from __future__ import annotations

import copy
import json
import re
import threading
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import sdf
from .cage import Cage, MeshField

SHAPES = {
    "box",
    "sphere",
    "cylinder",
    "torus",
    "capsule",
    "cone",
    "profile",
    "cage",
    "halfspace",
    "edge",
    "polyline",
    "sweep",
    "nurbs",
    "lattice",
    "external",
}
BOOLEANS = {"union", "intersect", "subtract"}
BLENDS = {"morph"}
MODIFIERS = {
    "groove",
    "shell",
    "offset",
    "mirror",
    "array",
    "radial",
    "displace",
    "scatter",
    "damage",
    "band",
    "skin",
    "deform",
    "weld",
}
MAX_INSTANCES = 100_000
MAX_DAMAGE = 200_000  # cuts, dents or marks in one damage node
DENT_LIP = 0.15  # the raised lip around a dent, as a fraction of its depth
DENT_REACH = 1.6  # a dent (its lip included) reaches this many radii
LATTICES = ("gyroid", "schwarz_p", "cubic")
KINDS = SHAPES | BOOLEANS | BLENDS | MODIFIERS
UNCULLED = ("columns", "stairs", "pipe", "engrave", "groove", "tongue")  # boolean seams the value culling can't skip
FORMAT = "splatchar.model/0.1"  # written in saved recipes: keep the old name


class RecipeError(ValueError):
    pass


# objects an ``external`` shape names, under a content id (held weakly: whatever made the recipe keeps them alive)
EXTERNALS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def external(ref: str):
    try:
        return EXTERNALS[ref]
    except KeyError:
        raise RecipeError(f"external shape {ref!r} is not loaded") from None


class _NoOwners(dict):
    """In place of the shapes' numbers where only the distance is asked for: nobody reads who owns a point."""

    def __missing__(self, _key) -> int:
        return 0


@dataclass
class Recipe:
    name: str = "model"
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    root: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    material: dict[str, Any] = field(default_factory=dict)
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    # ---------------------------------------------------------------- io

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "name": self.name,
            "root": self.root,
            "nodes": self.nodes,
            "material": self.material,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Recipe:
        if d.get("format") != FORMAT:
            raise RecipeError(f"not a {FORMAT} file")
        return cls(d.get("name", "model"), d["nodes"], d.get("root"), d.get("history", []), d.get("material", {}))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---------------------------------------------------------------- editing (each edit is undoable)

    def _snapshot(self, verb: str, args: dict) -> None:
        self.history.append(
            {"verb": verb, "args": args, "before": {"nodes": copy.deepcopy(self.nodes), "root": self.root}}
        )
        self._cache.clear()

    def add(self, node_id: str, node: dict, make_root: bool | None = None) -> None:
        check_node(node_id, node, self.nodes)
        if node_id in self.nodes:
            raise RecipeError(f"node {node_id!r} already exists; use set")
        self._snapshot("add", {"id": node_id, "node": node})
        self.nodes[node_id] = copy.deepcopy(node)
        if make_root or (make_root is None and (self.root is None or self.root in children_of(node))):
            self.root = node_id
        self._trial()

    def set(self, node_id: str, changes: dict) -> None:
        if node_id not in self.nodes:
            raise RecipeError(f"no node {node_id!r}")
        new = {**self.nodes[node_id], **changes}
        check_node(node_id, new, {k: v for k, v in self.nodes.items() if k != node_id})
        self._snapshot("set", {"id": node_id, "changes": changes})
        self.nodes[node_id] = new
        self._trial()

    def _trial(self) -> None:
        """Evaluate the edited model once; on any error the edit is undone and reported."""
        try:
            if self.root is not None:
                self.evaluate(np.zeros((1, 3)))
                self.bounds()
            for k in self.nodes:
                self.evaluate(np.zeros((1, 3)), k)
        except Exception as e:  # noqa: BLE001 - any failure means the edit is invalid
            self.undo()
            raise RecipeError(f"edit rejected, model unchanged: {e}") from e

    def remove(self, node_id: str) -> None:
        if node_id not in self.nodes:
            raise RecipeError(f"no node {node_id!r}")
        users = [k for k, n in self.nodes.items() if node_id in children_of(n)]
        if users:
            raise RecipeError(f"node {node_id!r} is used by {users}")
        self._snapshot("remove", {"id": node_id})
        del self.nodes[node_id]
        if self.root == node_id:
            self.root = None

    def set_root(self, node_id: str) -> None:
        if node_id not in self.nodes:
            raise RecipeError(f"no node {node_id!r}")
        self._snapshot("set_root", {"id": node_id})
        self.root = node_id

    def undo(self) -> str | None:
        if not self.history:
            return None
        h = self.history.pop()
        self.nodes, self.root = h["before"]["nodes"], h["before"]["root"]
        self._cache.clear()
        return h["verb"]

    # ---------------------------------------------------------------- evaluation

    def shape_ids(self) -> list[str]:
        return [k for k, n in self.nodes.items() if n["kind"] in SHAPES]

    def evaluate(self, p: np.ndarray, node_id: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Distance (N,) and owning shape index (N,) into ``shape_ids()``."""
        node_id = node_id or self.root
        if node_id is None:
            raise RecipeError("empty model: add a shape first")
        ids = {k: i for i, k in enumerate(self.shape_ids())}
        return self._eval(node_id, np.asarray(p, np.float64).reshape(-1, 3), ids)

    def distance(self, p: np.ndarray) -> np.ndarray:
        if self.root is None:
            return self.evaluate(p)[0]
        return self._eval(self.root, np.asarray(p, np.float64).reshape(-1, 3), _NoOwners())[0]

    def gradient(self, p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Unit outward normals by central differences (tetrahedral, 4 evaluations)."""
        p = np.asarray(p, np.float64)
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
        # one evaluation of all four probes: copies, lattices and booleans pay their per-call setup once
        d = self.distance((p[None] + eps * k[:, None]).reshape(-1, 3)).reshape(4, len(p))
        g = np.einsum("kn,kj->nj", d, k)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-18)
        return self._smooth_cage_normals(p, g)

    def _smooth_cage_normals(self, p: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Where a cage owns the surface, shade with its interpolated vertex normals instead of the
        faceted finite-difference normal. Blend zones (where the two disagree by over 30 degrees) keep
        the finite-difference normal. Works through transforms, mirrors, radial copies and shells."""
        ids = self.shape_ids()
        cages = [i for i, k in enumerate(ids) if self.nodes[k]["kind"] == "cage"]
        if not cages or len(p) == 0:
            return g
        _, owner, q, M = self._eval(self.root, p, {k: i for i, k in enumerate(ids)}, track=True)
        for ci in cages:
            m = np.nonzero(owner == ci)[0]
            if len(m) == 0:
                continue
            nid = ids[ci]
            n = self.nodes[nid]
            self._shape(nid, n, q[m[:1]])  # make sure the cage field is built and cached
            mf = self._cache[("cage", nid, json.dumps(n["cage"], sort_keys=True), int(n.get("levels", 2)))]
            sn = np.einsum("nij,nj->ni", M[m], mf.smooth_normal(q[m]))
            dot = np.einsum("ij,ij->i", sn, g[m])
            ok = np.abs(dot) > np.cos(np.radians(30.0))
            sn[dot < 0] *= -1
            g[m[ok]] = sn[ok]
        return g

    def _eval(self, nid: str, p: np.ndarray, ids: dict[str, int], track: bool = False):
        n = self.nodes[nid]
        t = n.get("transform")
        if t and n["kind"] not in SHAPES:  # a transform on an operation moves its whole result
            q, s = _to_local(p, t)
            out = list(self._eval_node(nid, q, ids, track))
            out[0] = out[0] * s
            if track and "rotate" in t:
                out[3] = np.einsum("ij,njk->nik", sdf.rotation_matrix(t["rotate"]), out[3])
            return tuple(out)
        return self._eval_node(nid, p, ids, track)

    def _eval_node(self, nid: str, p: np.ndarray, ids: dict[str, int], track: bool = False):
        """Returns (distance, owner) or, with track, (distance, owner, owner-local point, normal matrix)
        where the normal matrix takes a normal in the owner's local frame to world."""
        n = self.nodes[nid]
        kind = n["kind"]
        N = len(p)
        if kind in SHAPES:
            q, s = _to_local(p, n.get("transform"))
            d = self._shape(nid, n, q) * s
            o = np.full(N, ids[nid], np.int64)
            if not track:
                return d, o
            R = sdf.rotation_matrix(n["transform"]["rotate"]) if "rotate" in (n.get("transform") or {}) else np.eye(3)
            return d, o, q, np.broadcast_to(R, (N, 3, 3)).copy()

        def pick(mask, a, b):
            # choose b where mask, else a, for every tracked array
            out = [np.where(mask, b[0], a[0]), np.where(mask, b[1], a[1])]
            if track:
                out += [np.where(mask[:, None], b[2], a[2]), np.where(mask[:, None, None], b[3], a[3])]
            return out

        if kind in BOOLEANS:
            ch = n["children"]
            cur = list(self._eval(ch[0], p, ids, track))
            blend, r = n.get("blend", "sharp"), float(n.get("radius", 0.0))
            steps = int(n.get("steps", 4))
            cull, bound, skip_margin = None, None, None
            if blend in UNCULLED:  # these seams can move the value far from both children: evaluate everywhere
                skip_margin = np.inf
            elif kind == "subtract" and len(ch) > 2 and len(p) >= 256:
                blo, bhi = self._bounds_cached(ch[0])
                # exact for 0.5% of the part's size below the surface too, so gradients there stay clean
                cull, bound = self._culler(ch[1:], p, 2.0 * r + 0.005 * float(np.max(bhi - blo)) + 1e-5, kind)
            for c in ch[1:]:
                if cull is not None:
                    # Bounding-box culling: a child's field is at least its box distance, so points outside
                    # its padded box keep the current result exactly near the surface; deep inside or far
                    # away they get a conservative bound (right sign, never overestimated).
                    near = cull(c)
                    if not near.all():
                        d = cur[0]
                        cur[0] = np.maximum(d, bound)
                        cur[0][near] = d[near]
                        if not near.any():
                            continue
                        sub = list(self._eval(c, p[near], ids, track))
                        part = [a[near] for a in cur]
                        d, d2 = part[0], sub[0]
                        if kind == "union":
                            nd, take = sdf.union(d, d2, blend, r, steps), d2 < d
                        else:
                            nd, take = sdf.subtract(d, d2, blend, r, steps), -d2 > d
                        res = pick(take, part, sub)
                        res[0] = nd
                        merged = []
                        for a, b in zip(cur, res, strict=True):
                            a = a.copy()  # arrays may alias the caller's points
                            a[near] = b
                            merged.append(a)
                        cur = merged
                        continue
                # Value culling: where the result so far is already deep inside a union (or far outside an
                # intersect or subtract), the next child cannot change the sign and the value so far is a bound
                # of the right sign that is never too large, so the child is evaluated only on the rest.
                if len(p) >= 256:
                    if skip_margin is None:
                        blo, bhi = self._bounds_cached(ch[0])
                        skip_margin = 2.0 * r + 0.005 * float(np.max(bhi - blo)) + 1e-5
                    live = cur[0] >= -skip_margin if kind == "union" else cur[0] <= skip_margin
                    if not live.all():
                        if not live.any():
                            continue
                        nxt = list(self._eval(c, p[live], ids, track))
                        part = [a[live] for a in cur]
                        d, d2 = part[0], nxt[0]
                        if kind == "union":
                            nd, take = sdf.union(d, d2, blend, r, steps), d2 < d
                        elif kind == "intersect":
                            nd, take = sdf.intersect(d, d2, blend, r, steps), d2 > d
                        else:
                            nd, take = sdf.subtract(d, d2, blend, r, steps), -d2 > d
                        res = pick(take, part, nxt)
                        res[0] = nd
                        merged = []
                        for a, b in zip(cur, res, strict=True):
                            a = a.copy()
                            a[live] = b
                            merged.append(a)
                        cur = merged
                        continue
                nxt = list(self._eval(c, p, ids, track))
                d, d2 = cur[0], nxt[0]
                if kind == "union":
                    nd, take = sdf.union(d, d2, blend, r, steps), d2 < d
                elif kind == "intersect":
                    nd, take = sdf.intersect(d, d2, blend, r, steps), d2 > d
                else:
                    nd, take = sdf.subtract(d, d2, blend, r, steps), -d2 > d
                cur = pick(take, cur, nxt)
                cur[0] = nd
            return tuple(cur)
        if kind == "morph":
            A = list(self._eval(n["children"][0], p, ids, track))
            B = list(self._eval(n["children"][1], p, ids, track))
            t = float(n.get("amount", 0.5))
            cur = pick(np.full(N, t > 0.5), A, B)  # faces belong to the side the morph is nearer
            cur[0] = (1.0 - t) * A[0] + t * B[0] - float(n.get("shift", 0.0))
            return tuple(cur)
        if kind == "groove":
            A = list(self._eval(n["children"][0], p, ids, track))
            B = list(self._eval(n["children"][1], p, ids, track))
            d = sdf.groove(A[0], B[0], float(n["depth"]), float(n["width"]))
            cur = pick(d > A[0] + 1e-12, A, B)
            cur[0] = d
            return tuple(cur)
        if kind == "weld":
            from . import weld as W

            key = ("weld", nid, json.dumps(n, sort_keys=True))
            if key not in self._cache:
                self._cache[key] = W.Seam(n)
            a_id, b_id = n["children"]
            cur = list(self._eval(a_id, p, ids, track))
            cur[0] = W.distance(
                self._cache[key], p, lambda q: self._eval(a_id, q, ids)[0], lambda q: self._eval(b_id, q, ids)[0]
            )
            return tuple(cur)
        child = n["child"]
        if kind == "damage":
            return self._damage(n, p, ids, track)
        if kind == "band":
            from . import band as B

            cur = list(self._eval(child, p, ids, track))
            st = B.get(n["band"])
            # a store that measured its own surface needs the distance under it (Orrastra's sculpt layers)
            if n.get("op", "add") != "add":
                cur[0] = B.join(n["op"], cur[0], st, p)
            else:
                cur[0] = cur[0] + (st.sample(p, cur[0]) if getattr(st, "wants_child", False) else st.sample(p))
            if n.get("owner"):  # a layer of its own (an ice coat): its faces belong to the owner shape
                cur[1] = np.full(N, ids[n["owner"]], np.int64)
                if track:  # in the owner's frame (a speck at its centre, unturned)
                    o = self.nodes[n["owner"]]
                    cur[2] = _to_local(p, o.get("transform"))[0]
                    cur[3] = np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
            return tuple(cur)
        if kind == "skin":
            return self._skin(n, child, p, ids, track)
        if kind == "deform":
            return self._deform(n, child, p, ids, track)
        if kind in ("shell", "offset", "displace"):
            cur = list(self._eval(child, p, ids, track))
            if kind == "shell":
                cur[0] = np.abs(cur[0]) - 0.5 * float(n["thickness"])
            elif kind == "offset":
                cur[0] = cur[0] - float(n["amount"])
            else:
                cur[0] = cur[0] - float(n["amplitude"]) * _pattern(n.get("pattern", "bumps"), p / float(n["scale"]))
            return tuple(cur)
        if kind == "mirror":
            ax = int(n.get("axis", 0))
            q = p.copy()
            neg = q[:, ax] < 0
            q[:, ax] = np.abs(q[:, ax])
            cur = list(self._eval(child, q, ids, track))
            if track:
                cur[3][neg, ax, :] *= -1  # reflect the normal back into the negative half
            return tuple(cur)
        if kind == "scatter":
            return self._scatter(n, p, ids, track)
        if kind in ("array", "radial"):
            count = int(n["count"])
            best = None
            for i in range(count):
                if kind == "array":
                    q = p - i * np.asarray(n["step"], np.float64)
                    Rt = None
                else:
                    ang = [0.0, 0.0, 0.0]
                    ang[int(n.get("axis", 2))] = -360.0 * i / count
                    Rm = sdf.rotation_matrix(ang)
                    q = p @ Rm.T
                    Rt = Rm.T
                cur = list(self._eval(child, q, ids, track))
                if track and Rt is not None:
                    cur[3] = np.einsum("ij,njk->nik", Rt, cur[3])
                best = cur if best is None else pick(cur[0] < best[0], best, cur)
            return tuple(best)
        raise RecipeError(f"unknown kind {kind!r}")

    def _deform(self, n: dict, child: str, p: np.ndarray, ids: dict[str, int], track: bool):
        """A domain warp (orrunfx.fields.core.deform): the child read at the inverse-mapped point, its distance
        divided by the warp's local stretch so it stays a distance bound."""
        from . import deform as DF

        cb = self._bounds_cached(child)
        q, stretch = DF.inverse(n, p, cb)
        cur = list(self._eval(child, q, ids, track))
        cur[0] = cur[0] / stretch
        if n["op"] in ("noise", "image"):
            cur[0] = DF.displace(n, p, cur[0])
        if track:  # normals follow the warp: n_world ~ J^T n_child, J = dq/dp by central differences
            h = 1e-5 * max(1.0, float(np.max(np.abs(p))) if len(p) else 1.0)
            J = np.empty((len(p), 3, 3))
            for a in range(3):
                e = np.zeros(3)
                e[a] = h
                J[:, :, a] = (DF.inverse(n, p + e, cb)[0] - DF.inverse(n, p - e, cb)[0]) / (2 * h)
            cur[3] = np.einsum("nji,njk->nik", J, cur[3])
        return tuple(cur)

    def _damage(self, n: dict, p: np.ndarray, ids: dict[str, int], track: bool):
        """The child with dents pressed in (the points are moved, so the child is read where the surface came
        from) and cuts taken away (a sharp subtraction of the nearest cut). A cut face keeps the child's owner,
        so a bullet hole in an oak part is oak."""
        dents = n.get("dents") or ()
        q = p
        if len(dents) and len(p):
            ck = ("dents", id(dents))
            if ck not in self._cache:
                self._cache[ck] = _dent_grid(np.asarray(dents, np.float64))
            q = p - _dent_offset(self._cache[ck], p)
        fast = self._compiled(n["child"]) if isinstance(ids, _NoOwners) and not track and len(q) >= 512 else None
        cur = list(self._eval(n["child"], q, ids, track)) if fast is None else [np.asarray(fast(q)), np.zeros(len(q), np.int64)]
        cuts = n.get("cuts") or ()
        if len(cuts) and len(p):
            ix = self._cut_index(n)
            # only points less than the thickest cut's radius outside can be changed by a cut
            live = np.flatnonzero(cur[0] < ix["rmax"])
            if len(live):
                dc = _cut_distance(ix, p[live])
                d = cur[0].copy()  # the child's arrays may be shared
                d[live] = np.maximum(d[live], -dc)
                cur[0] = d
        return tuple(cur)

    def _compiled(self, nid: str):
        """``distance(p)`` of the field under node ``nid`` through the compiled core, kept; None where it reads outside data.
        The core has no damage node, and a mark on a part must not make the whole part slow."""
        key = ("compiled", nid)
        if key not in self._cache:
            keep, todo = {}, [nid]
            while todo:
                k = todo.pop()
                if k not in keep:
                    c = keep[k] = self.nodes[k]
                    todo += [*c.get("children", ()), *([c["child"]] if "child" in c else ())]
            if any(c["kind"] == "external" for c in keep.values()):
                self._cache[key] = None
            else:
                from ...unified import sdf_native as SN

                self._cache[key] = SN.compiled(Recipe(self.name, keep, nid))
        return self._cache[key]

    def _cut_index(self, n: dict) -> dict:
        """Per damage node, made once: a sparse grid of cells one reach wide listing the cuts that reach each."""
        ck = ("cuts", id(n["cuts"]))
        g = self._cache.get(ck)
        if g is None:
            g = _cut_grid(np.asarray(n["cuts"], np.float64))
            self._cache[ck] = g
        return g

    def marks(self, p: np.ndarray, node_id: str | None = None) -> np.ndarray:
        """Scorch and soot strength (0 to 1) of the damage marks at each point. Moves and mirrors above a damage
        node are followed; arrays and copies are not (a mark is on one part)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.zeros(len(p))
        self._marks(node_id or self.root, p, out, set())
        return np.clip(out, 0.0, 1.0)

    def _marks(self, nid: str, p: np.ndarray, out: np.ndarray, seen: set) -> None:
        n = self.nodes[nid]
        if n["kind"] in SHAPES or not len(p):
            return
        t = n.get("transform")
        if t:
            p, _ = _to_local(p, t)
        if n["kind"] == "mirror":
            p = p.copy()
            ax = int(n.get("axis", 0))
            p[:, ax] = np.abs(p[:, ax])
        if n["kind"] == "damage" and n.get("marks") and nid not in seen:
            seen.add(nid)
            m = np.asarray(n["marks"], np.float64)
            for s in range(0, len(m), 256):
                mm = m[s : s + 256]
                r2 = ((p[:, None, :] - mm[None, :, :3]) ** 2).sum(-1) / mm[None, :, 3] ** 2
                out += (mm[None, :, 4] * np.exp(-3.0 * r2) * (r2 < 4.0)).sum(1)
        if n["kind"] in ("array", "radial", "scatter"):
            return
        for c in children_of(n):
            self._marks(c, p, out, seen)

    def _scatter(self, n: dict, p: np.ndarray, ids: dict[str, int], track: bool):
        """Copies of the child at each instance (position, uniform scale, rotation).

        Each copy is evaluated only on points within ``reach`` of it (its bounding sphere plus one radius). The
        (point, copy) pairs are found with a grid of cells one reach wide, then every pair is moved into its
        copy's frame and the child is evaluated once for all of them, so thousands of copies cost one evaluation
        of the child. A point no copy reaches gets a lower bound on the distance (never an overestimate)."""
        N = len(p)
        owner0 = ids[_first_shape(self, n["child"])]
        out = [np.full(N, np.inf), np.full(N, owner0, np.int64)]
        if track:
            out += [np.zeros((N, 3)), np.broadcast_to(np.eye(3), (N, 3, 3)).copy()]
        if N == 0:
            return tuple(out)
        g = self._scatter_grid(n)
        inst, cen, rad, reach, size, origin = g["inst"], g["cen"], g["rad"], g["reach"], g["size"], g["origin"]
        margin, cmin, span = g["margin"], g["cmin"], g["span"]
        c = np.floor((p - origin) / size).astype(np.int64) - cmin
        inr = np.all((c >= 0) & (c < span), axis=1)
        key = np.where(inr, (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2], 0)
        cnt = np.where(inr, g["count"][key], 0)
        pi = np.repeat(np.arange(N), cnt)
        if len(pi):
            start = np.repeat(g["start"][key] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
            ci = g["order"][start + np.arange(len(pi))]
            d = p[pi] - cen[ci]
            near = np.einsum("ij,ij->i", d, d) <= reach[ci] ** 2
            pi, ci, d = pi[near], ci[near], d[near]
        if len(pi):
            Rs, s = g["Rs"], inst[:, 3]
            q = np.einsum("nk,nkj->nj", d + (cen - inst[:, :3])[ci], Rs[ci]) / s[ci, None]  # R^T (p - t) / s
            sub = list(self._eval(n["child"], q, ids, track))
            sub[0] = sub[0] * s[ci]
            if track:
                sub[3] = np.einsum("nij,njk->nik", Rs[ci], sub[3])
            # nearest copy per point: pairs come grouped by point (pi never decreases), so a segmented minimum
            # finds it without sorting
            seg = np.flatnonzero(np.concatenate([[True], pi[1:] != pi[:-1]]))
            dmin = np.minimum.reduceat(sub[0], seg)
            idx = np.flatnonzero(sub[0] == np.repeat(dmin, np.diff(np.append(seg, len(pi)))))
            sel = idx[np.concatenate([[True], pi[idx][1:] != pi[idx][:-1]])]
            for arr, val in zip(out, sub, strict=True):
                arr[pi[sel]] = val[sel]
        far = ~np.isfinite(out[0])
        # a copy not evaluated at a point is more than ``margin`` from it, so capping at ``margin`` keeps the
        # value exact near the surface and never above the true distance
        np.minimum(out[0], margin, out=out[0], where=~far)
        if far.any():
            # outside every copy's reach: a lower bound kept per grid cell (distance from the cell to the nearest
            # centre minus the largest radius), so empty space stays large and the mesher and sphere tracing
            # skip it; points outside the grid ask the tree directly
            lb = np.empty(int(far.sum()))
            fin = inr[far]
            lb[fin] = g["lower"][key[far][fin]]
            if not fin.all():
                dist, _ = g["tree"].query(p[far][~fin])
                lb[~fin] = dist - float(rad.max())
            out[0][far] = np.maximum(lb, margin)
        return tuple(out)

    def _scatter_grid(self, n: dict) -> dict:
        """Per scatter node, made once: each copy's frame and bounding sphere, and a grid of cells one reach
        wide (over the copies, one cell of padding) listing the copies that reach each cell and a lower bound
        on the distance from the cell to any copy."""
        ck = ("scatter", id(n["instances"]), n["child"])
        g = self._cache.get(ck)
        if g is not None:
            return g
        from scipy.spatial import cKDTree

        inst = np.asarray(n["instances"], np.float64)
        clo, chi = self._bounds_cached(n["child"])
        cen, rad = _instance_spheres(clo, chi, n["instances"])
        margin = float(rad.max()) + 1e-6  # exact within one copy radius of each copy (the meshing band)
        reach = rad + margin
        # cells one reach wide: a point's candidates are the copies listed in its cell, so smaller cells
        # list fewer copies that are then rejected by the exact reach test (27 r^3 of candidates per point
        # instead of 64 r^3 with cells two reaches wide); a copy then spans at most 3 cells per axis
        size = float(reach.max())
        origin = cen.min(0) - 2.0 * size

        def _span_offsets(size):
            k = int(np.ceil(2.0 * float(reach.max()) / size)) + 1
            r = np.arange(k)
            return np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3).astype(np.int64)

        lo_c = np.floor((cen - reach[:, None] - origin) / size).astype(np.int64)
        hi_c = np.floor((cen + reach[:, None] - origin) / size).astype(np.int64)
        offs = _span_offsets(size)
        cells = lo_c[:, None, :] + offs[None]  # (m, 27, 3): every cell a copy's reach can touch
        valid = np.all(cells <= hi_c[:, None, :], axis=2)
        cmin = lo_c.min(0) - 1
        span = hi_c.max(0) + 2 - cmin
        ncell = int(np.prod(span))
        if ncell > 8_000_000:  # copies spread over a huge space: coarser cells keep the table small
            size *= (ncell / 8_000_000) ** (1 / 3) * 1.01
            origin = cen.min(0) - 2.0 * size
            lo_c = np.floor((cen - reach[:, None] - origin) / size).astype(np.int64)
            hi_c = np.floor((cen + reach[:, None] - origin) / size).astype(np.int64)
            cmin = lo_c.min(0) - 1
            span = hi_c.max(0) + 2 - cmin
            ncell = int(np.prod(span))
            offs = _span_offsets(size)  # cells grew, so a copy spans fewer of them
            cells = lo_c[:, None, :] + offs[None]
            valid = np.all(cells <= hi_c[:, None, :], axis=2)
        c = cells[valid] - cmin
        ckey = (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]
        cinst = np.broadcast_to(np.arange(len(inst))[:, None], valid.shape)[valid]
        order = np.argsort(ckey, kind="stable")
        count = np.bincount(ckey, minlength=ncell)
        start = np.concatenate([[0], np.cumsum(count)[:-1]])
        tree = cKDTree(cen)
        idx = np.stack(np.unravel_index(np.arange(ncell), tuple(span)), 1) + cmin
        dist, _ = tree.query(origin + (idx + 0.5) * size)
        lower = dist - 0.5 * np.sqrt(3.0) * size - float(rad.max())
        Rs = np.stack([sdf.rotation_matrix(r) for r in inst[:, 4:]])
        g = dict(
            inst=inst,
            cen=cen,
            rad=rad,
            reach=reach,
            size=size,
            origin=origin,
            margin=margin,
            cmin=cmin,
            span=span,
            order=cinst[order],
            count=count,
            start=start,
            lower=lower,
            tree=tree,
            Rs=Rs,
        )
        self._cache[ck] = g
        return g

    def _sweep(self, nid: str, n: dict):
        from .sweep import Sweep

        key = ("sweep", nid, json.dumps(n, sort_keys=True))
        if key not in self._cache:
            self._cache[key] = Sweep(n)
        return self._cache[key]

    def _nurbs(self, nid: str, n: dict):
        from .nurbs import Surface

        key = ("nurbs", nid, json.dumps(n, sort_keys=True))
        if key not in self._cache:
            self._cache[key] = Surface(n)
        return self._cache[key]

    def _shape(self, nid: str, n: dict, q: np.ndarray) -> np.ndarray:
        k = n["kind"]
        if k == "box":
            return sdf.box(q, n["size"], n.get("round", 0.0), bool(n.get("flat")))
        if k == "sphere":
            return sdf.sphere(q, n["radius"])
        if k == "cylinder":
            return sdf.cylinder(q, n["radius"], n["height"], n.get("round", 0.0), bool(n.get("flat")))
        if k == "torus":
            return sdf.torus(q, n["major"], n["minor"])
        if k == "capsule":
            return sdf.capsule(q, n["a"], n["b"], n["radius"])
        if k == "cone":
            return sdf.cone(q, n["radius1"], n["radius2"], n["height"])
        if k == "halfspace":
            nn = np.asarray(n["normal"], np.float64)
            return q @ (nn / np.linalg.norm(nn)) - float(n.get("offset", 0.0))
        if k == "edge":
            return self._edge_field(n, q)
        if k == "polyline":
            return sdf.polyline(q, n["points"], float(n["radius"]), bool(n.get("closed", False)))
        if k == "sweep":
            return self._sweep(nid, n).distance(q)
        if k == "nurbs":
            return self._nurbs(nid, n).distance(q)
        if k == "lattice":
            return sdf.lattice(q, n.get("pattern", "gyroid"), float(n["cell"]), float(n["thickness"]))
        if k == "profile":
            if n.get("mode", "extrude") == "revolve":
                return sdf.revolve(q, n["points"])
            return sdf.extrude(q, sdf.polygon2d(q[:, :2], n["points"]), n["depth"], n.get("round", 0.0))
        if k == "cage":
            key = ("cage", nid, json.dumps(n["cage"], sort_keys=True), int(n.get("levels", 2)))
            mf = self._cache.get(key)
            if mf is None:
                mf = _mesh_field(key[2], key[3])
                self._cache[key] = mf
            return mf(q) - float(n.get("round", 0.0))
        if k == "external":
            return np.asarray(external(n["ref"]).distance(q), np.float64)
        raise RecipeError(f"unknown shape {k!r}")

    # ------------------------------------------------------------ edges that follow their faces

    def face_plane(self, ref: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """A box face (or cylinder cap) named {shape, face: "+x" ... "-z"} as it is now: outward normal,
        a point on it, and its two in-plane half-extent vectors (rectangle; caps give a square)."""
        n = self.nodes[ref["shape"]]
        face = ref["face"]
        t = n.get("transform") or {}
        R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
        s = float(t.get("scale", 1.0))
        off = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + np.asarray(ref.get("offset", (0, 0, 0)))
        if n["kind"] == "profile" and n.get("mode", "extrude") == "extrude":
            nrm, pt, u, v = prism_face(n, face)
            if ref.get("inside"):
                nrm = -nrm
            return R @ nrm, off + s * (R @ pt), s * (R @ u), s * (R @ v)
        ax, sgn = "xyz".index(face[1]), (1.0 if face[0] == "+" else -1.0)
        if n["kind"] == "box":
            h = 0.5 * np.asarray(n["size"], np.float64)
        elif n["kind"] == "cylinder" and ax == 2:
            h = np.array([n["radius"], n["radius"], 0.5 * n["height"]], np.float64)
        else:
            raise RecipeError(f"edge: {ref['shape']} face {face} is not a flat box face or cylinder cap")
        e = np.zeros(3)
        e[ax] = sgn
        others = [i for i in range(3) if i != ax]
        u, v = np.zeros(3), np.zeros(3)
        u[others[0]], v[others[1]] = h[others[0]], h[others[1]]
        normal = -(R @ e) if ref.get("inside") else R @ e  # inside: the face of a cutter, seen from the cut
        return normal, off + s * (R @ (e * h)), s * (R @ u), s * (R @ v)

    def edge_geometry(self, n: dict):
        """Edge line between the two referenced faces, as they are now: point E, direction d, normals and
        the run [s0, s1] along d where both faces exist."""
        (n0, p0, u0, v0), (n1, p1, u1, v1) = (self.face_plane(f) for f in n["faces"])
        d = np.cross(n0, n1)
        if np.linalg.norm(d) < 1e-9:
            raise RecipeError("edge: the two faces are parallel")
        d /= np.linalg.norm(d)
        E = np.linalg.solve(np.stack([n0, n1, d]), np.array([n0 @ p0, n1 @ p1, d @ (0.5 * (p0 + p1))]))
        spans = []
        for p, u, v in ((p0, u0, v0), (p1, u1, v1)):
            c = np.array([(p + a * u + b * v - E) @ d for a in (-1, 1) for b in (-1, 1)])
            spans.append((c.min(), c.max()))
        s0, s1 = max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1])
        return E, d, n0, n1, s0, s1

    def rim_geometry(self, n: dict):
        """A circular edge where a flat face meets a cylinder's wall: (plane ref, wall ref, the
        cylinder's centre, axis, radius and scale), checking that the plane is square to the axis."""
        walls = [f for f in n["faces"] if f["face"] == "wall"]
        if len(walls) != 1:
            return None
        wall = walls[0]
        plane = next(f for f in n["faces"] if f is not wall)
        c = self.nodes[wall["shape"]]
        if c["kind"] != "cylinder":
            raise RecipeError("edge: a wall face must belong to a cylinder")
        t = c.get("transform") or {}
        R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
        s = float(t.get("scale", 1.0))
        centre = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + np.asarray(wall.get("offset", (0, 0, 0)))
        axis = R[:, 2]
        n0, p0, *_ = self.face_plane(plane)
        if abs(n0 @ axis) < 0.999:
            raise RecipeError("edge: the flat face must be square to the cylinder's axis")
        return plane, wall, centre, axis, float(c["radius"]) * s, n0, p0

    def _edge_field(self, n: dict, p: np.ndarray) -> np.ndarray:
        r, mode = float(n["radius"]), n.get("mode", "round")
        rim = self.rim_geometry(n)
        if rim is not None:  # circular rim: the same 2D profile, swept around the cylinder's axis
            plane, wall, centre, axis, rad, n0, p0 = rim
            h0 = (p - p0) @ n0
            q = p - centre
            rho = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)
            h1 = (rad - rho) if wall.get("inside") else (rho - rad)
            if n.get("convex", True):
                body = np.maximum(np.maximum(h0, h1), -sdf.intersect(h0, h1, mode, r))
            else:
                body = np.maximum(sdf.union(h0, h1, mode, r), -np.minimum(h0, h1))
            return np.maximum(body, np.sqrt(h0 * h0 + (rho - rad) ** 2) - 2.5 * r)
        E, d, n0, n1, s0, s1 = self.edge_geometry(n)
        h0, h1 = (p - E) @ n0, (p - E) @ n1
        if n.get("convex", True):
            body = np.maximum(np.maximum(h0, h1), -sdf.intersect(h0, h1, mode, r))
            inward = -(n0 + n1)
        else:
            body = np.maximum(sdf.union(h0, h1, mode, r), -np.minimum(h0, h1))
            inward = n0 + n1
        inward = inward / np.linalg.norm(inward)
        w = np.cross(d, inward)
        q = p - (E + 0.5 * (s0 + s1) * d)
        local = np.stack([q @ d, q @ inward, q @ w], 1)
        box = sdf.box(local, [max(s1 - s0, 1e-9), 4.0 * r, 4.0 * r])
        return np.maximum(body, box)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Conservative axis-aligned bounds, following the tree: cutters add nothing, intersections clip."""
        if self.root is None:
            raise RecipeError("empty model: add a shape first")
        lo, hi = self._node_bounds(self.root)
        pad = 0.01 * float(np.max(hi - lo))
        return lo - pad, hi + pad

    def lipschitz(self) -> float:
        """Upper bound on how much the field can overestimate distance (1 for exact fields)."""
        L = 1.0
        for n in self.nodes.values():
            k = n["kind"]
            if k in BOOLEANS and n.get("blend", "sharp") in ("round", "chamfer") and float(n.get("radius", 0)) > 0:
                L = max(L, np.sqrt(2.0) * 1.05)
            elif k == "groove":
                L = max(L, 1.5)
            elif k == "lattice" and n.get("pattern", "gyroid") != "cubic":
                L = max(L, 1.25)
            elif k == "displace":
                L = max(L, 1.0 + 2 * np.pi * 2 * abs(float(n["amplitude"])) / float(n["scale"]))
            elif k == "band":
                from . import band as B

                st = B.get(n["band"])
                L = max(L, 1.0 + st.slope() if n.get("op", "add") == "add" else st.steepest())
            elif k == "external":
                L = max(L, float(external(n["ref"]).lipschitz()))
            elif k == "skin":
                from . import skin as SK

                L = max(L, SK.get(n["skin"]).lip)
        warp = max(
            (
                _dent_lipschitz(np.asarray(n["dents"], np.float64))
                for n in self.nodes.values()
                if n["kind"] == "damage" and n.get("dents")
            ),
            default=1.0,
        )
        return float(L * warp)

    def _culler(self, kids: list[str], p: np.ndarray, margin: float, kind: str):
        """Bin points into a grid once; return (near(child) -> bool mask, bound). Cutters only see points
        inside their padded box. A culled point keeps max(d, bound): exact wherever d >= -margin (all of
        the surface), and deep inside the base a value of the right sign whose size is underestimated."""
        boxes = np.array([self._bounds_cached(c) for c in kids])  # (n, 2, 3)
        lo, hi = boxes[:, 0] - margin, boxes[:, 1] + margin
        size = float(np.median(np.max(hi - lo, axis=1)))
        plo = p.min(0)
        ncell = np.maximum(np.ceil((p.max(0) - plo) / size).astype(np.int64) + 1, 1)
        cell = np.clip(np.floor((p - plo) / size).astype(np.int64), 0, ncell - 1)
        key = (cell[:, 0] * ncell[1] + cell[:, 1]) * ncell[2] + cell[:, 2]
        order = np.argsort(key, kind="stable")
        skey = key[order]
        clo = np.clip(np.floor((lo - plo) / size).astype(np.int64), 0, ncell - 1)
        chi = np.clip(np.floor((hi - plo) / size).astype(np.int64), 0, ncell - 1)
        bound = np.full(len(p), -margin)
        index = {c: i for i, c in enumerate(kids)}

        def near(c: str) -> np.ndarray:
            i = index[c]
            mask = np.zeros(len(p), bool)
            for x in range(clo[i, 0], chi[i, 0] + 1):
                for y in range(clo[i, 1], chi[i, 1] + 1):
                    k0 = (x * ncell[1] + y) * ncell[2]
                    a = np.searchsorted(skey, k0 + clo[i, 2], "left")
                    b = np.searchsorted(skey, k0 + chi[i, 2], "right")
                    sel = order[a:b]
                    q = p[sel]
                    inside = np.all((q >= lo[i]) & (q <= hi[i]), axis=1)
                    mask[sel[inside]] = True
            return mask

        return near, bound

    def _skin(self, n: dict, child: str, p: np.ndarray, ids: dict[str, int], track: bool):
        """The child at each posed point's rest point (the nearest surface where a fold gives two). Points no
        bone reaches are outside: the distance to the posed bounds (at least half a weight cell); inside the
        bounds, where Newton stalls within half a cell (a tight crease), the child at its best rest point."""
        from . import skin as SK

        st = SK.get(n["skin"])
        N = len(p)
        ii, q = st.inverse(p)
        far = np.ones(N, bool)
        far[ii] = False
        cur = None
        if far.any():  # evaluated where they are only for the owner and frame; the distance is the bounds'
            fp = p[far]
            sub = list(self._eval(child, fp, ids, track))
            sub[0] = np.maximum(st.box_distance(fp), 0.5 * st.grid.cell)
            inb = np.nonzero(sub[0] <= 0.5 * st.grid.cell)[0]  # inside the posed bounds: Newton fell short
            if len(inb):  # (a tight crease): the best rest point is near, so read the child there
                qb, rb = st.closest(fp[inb])
                ok = rb <= 0.5 * st.grid.cell
                if ok.any():
                    sub[0][inb[ok]] = self._eval(child, qb[ok], ids, False)[0]
            cur = [np.zeros((N, *a.shape[1:]), a.dtype) for a in sub]
            for a, b in zip(cur, sub, strict=True):
                a[far] = b
        if len(ii):
            got = list(self._eval(child, q, ids, track))
            order = np.lexsort((got[0], ii))  # per posed point, the nearest surface first
            first = order[np.r_[True, ii[order][1:] != ii[order][:-1]]]
            at = ii[first]
            if track:
                A = st.blended(q[first])
                got[3][first] = np.einsum("nji,njk->nik", np.linalg.inv(A[:, :, :3]), got[3][first])
            if cur is None:
                cur = [np.zeros((N, *a.shape[1:]), a.dtype) for a in got]
            for a, b in zip(cur, got, strict=True):
                a[at] = b[first]
        return tuple(cur)

    def _bounds_cached(self, nid: str) -> tuple[np.ndarray, np.ndarray]:
        key = ("bounds", nid)
        if key not in self._cache:
            self._cache[key] = self._node_bounds(nid)
        return self._cache[key]

    def _node_bounds(self, nid: str) -> tuple[np.ndarray, np.ndarray]:
        n = self.nodes[nid]
        t = n.get("transform")
        if t and n["kind"] not in SHAPES:
            lo, hi = self._node_bounds_local(nid)
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            w = _to_world(c, t)
            return w.min(0), w.max(0)
        return self._node_bounds_local(nid)

    def _node_bounds_local(self, nid: str) -> tuple[np.ndarray, np.ndarray]:
        n = self.nodes[nid]
        k = n["kind"]
        if k == "edge" and self.rim_geometry(n) is not None:
            plane, wall, centre, axis, rad, n0, p0 = self.rim_geometry(n)
            c = centre + ((p0 - centre) @ axis) * axis
            ext = rad + 3.0 * float(n["radius"])
            return c - ext, c + ext
        if k == "edge":
            E, d, n0, n1, s0, s1 = self.edge_geometry(n)
            r = 2.0 * float(n["radius"])
            a, b = E + s0 * d, E + s1 * d
            return np.minimum(a, b) - 1.5 * r, np.maximum(a, b) + 1.5 * r
        if k in SHAPES:
            w = _to_world(_local_corners(n), n.get("transform"))
            return w.min(0), w.max(0)
        if k in ("union",):
            bs = [self._node_bounds(c) for c in n["children"]]
            # only a smooth union can bulge past its parts (by at most radius / 4); round and chamfer
            # blends add material inside the corner between them
            r = 0.25 * float(n.get("radius", 0.0)) if n.get("blend", "sharp") == "smooth" else 0.0
            return np.min([b[0] for b in bs], 0) - r, np.max([b[1] for b in bs], 0) + r
        if k == "intersect":
            bs = [self._node_bounds(c) for c in n["children"]]
            return np.max([b[0] for b in bs], 0), np.min([b[1] for b in bs], 0)
        if k in ("subtract", "groove"):
            return self._node_bounds(n["children"][0])
        if k == "weld":
            from . import weld as W

            return W.bounds(n)
        if k == "morph":  # outside both parts' boxes both are positive, so the in-between is too
            bs = [self._node_bounds(c) for c in n["children"]]
            a = max(float(n.get("shift", 0.0)), 0.0)
            return np.min([b[0] for b in bs], 0) - a, np.max([b[1] for b in bs], 0) + a
        if k == "skin":
            from . import skin as SK

            st = SK.get(n["skin"])
            return st.lo.copy(), st.hi.copy()
        lo, hi = self._node_bounds(n["child"])
        if k == "shell":
            t = 0.5 * float(n["thickness"])
            return lo - t, hi + t
        if k == "offset":
            a = max(float(n["amount"]), 0.0)
            return lo - a, hi + a
        if k == "displace":
            a = abs(float(n["amplitude"]))
            return lo - a, hi + a
        if k == "band":  # a correction can move the surface out by at most its reach
            a = max(float(n.get("reach", 0.0)), 0.0)
            lo, hi = lo - a, hi + a
            if n.get("box") is not None:  # and one built farther than its pages hold says where it is
                b = np.asarray(n["box"], np.float64)
                lo, hi = np.minimum(lo, b[0]), np.maximum(hi, b[1])
            return lo, hi
        if k == "deform":
            from . import deform as DF

            return DF.bounds(n, lo, hi)
        if k == "damage":
            # cuts only take away; a dent's lip can rise by DENT_LIP of its depth (and a thin wall dented
            # through bulges out the far side by the depth)
            a = max((float(d[7]) for d in n.get("dents") or ()), default=0.0)
            return lo - a, hi + a
        if k == "mirror":
            ax = int(n.get("axis", 0))
            lo2, hi2 = lo.copy(), hi.copy()
            lo2[ax], hi2[ax] = min(lo[ax], -hi[ax]), max(hi[ax], -lo[ax])
            return lo2, hi2
        if k == "array":
            step = np.asarray(n["step"], np.float64) * (int(n["count"]) - 1)
            return np.minimum(lo, lo + step), np.maximum(hi, hi + step)
        if k == "scatter":
            c, rad = _instance_spheres(lo, hi, n["instances"])
            return (c - rad[:, None]).min(0), (c + rad[:, None]).max(0)
        if k == "radial":
            ax = int(n.get("axis", 2))
            others = [i for i in range(3) if i != ax]
            c = np.array([[x, y] for x in (lo[others[0]], hi[others[0]]) for y in (lo[others[1]], hi[others[1]])])
            r = float(np.linalg.norm(c, axis=1).max())
            lo2, hi2 = lo.copy(), hi.copy()
            for i in others:
                lo2[i], hi2[i] = -r, r
            return lo2, hi2
        raise RecipeError(k)


def children_of(n: dict) -> list[str]:
    if "children" in n:
        return list(n["children"])
    if "child" in n:  # a band's owner shape is used by it too (it must not be removed under it)
        return [n["child"], *([n["owner"]] if n.get("owner") else [])]
    return []


def check_node(node_id: str, n: dict, existing: dict) -> None:
    if not isinstance(node_id, str) or not node_id:
        raise RecipeError("node id must be a non-empty string")
    kind = n.get("kind")
    if kind not in KINDS:
        raise RecipeError(f"{node_id}: unknown kind {kind!r}; one of {sorted(KINDS)}")
    for c in children_of(n):
        if c not in existing:
            raise RecipeError(f"{node_id}: child {c!r} does not exist")
    req = {
        "box": ["size"], "sphere": ["radius"], "cylinder": ["radius", "height"], "torus": ["major", "minor"],
        "capsule": ["a", "b", "radius"], "cone": ["radius1", "radius2", "height"], "profile": ["points"],
        "cage": ["cage"], "external": ["ref"], "union": ["children"], "intersect": ["children"],
        "subtract": ["children"],
        "groove": ["children", "depth", "width"], "shell": ["child", "thickness"], "offset": ["child", "amount"],
        "mirror": ["child"], "array": ["child", "count", "step"], "radial": ["child", "count"],
        "displace": ["child", "amplitude", "scale"], "halfspace": ["normal"], "edge": ["faces", "radius"],
        "polyline": ["points", "radius"], "lattice": ["cell", "thickness"], "scatter": ["child", "instances"],
        "damage": ["child"], "band": ["child", "band"], "morph": ["children"], "skin": ["child", "skin"],
        "deform": ["child", "op"], "sweep": ["points"], "nurbs": ["points", "nu", "nv"],
        "weld": ["children", "seam", "leg"],
    }[kind]  # fmt: skip
    missing = [r for r in req if r not in n]
    if missing:
        raise RecipeError(f"{node_id}: {kind} needs {missing}")
    if kind == "profile" and n.get("mode", "extrude") == "extrude" and "depth" not in n:
        raise RecipeError(f"{node_id}: extruded profile needs depth")
    if kind in BOOLEANS and n.get("blend", "sharp") not in sdf.BLENDS:
        raise RecipeError(f"{node_id}: blend must be one of {', '.join(sdf.BLENDS)}")
    if kind in BOOLEANS and "steps" in n and (not isinstance(n["steps"], int) or not 1 <= n["steps"] <= 64):
        raise RecipeError(f"{node_id}: steps must be a whole number from 1 to 64")
    if kind == "band" and n.get("owner") and (existing.get(n["owner"]) or {}).get("kind") not in SHAPES:
        raise RecipeError(f"{node_id}: owner must be a shape node")
    if kind == "band" and n.get("op", "add") not in ("add", "min", "max", "set"):
        raise RecipeError(f"{node_id}: a band's op must be add, min, max or set")
    if kind == "morph":
        if len(n["children"]) != 2:
            raise RecipeError(f"{node_id}: a morph goes between exactly two fields")
        if not 0.0 <= float(n.get("amount", 0.5)) <= 1.0:
            raise RecipeError(f"{node_id}: amount must be 0 to 1")
    _check_params(node_id, n)
    if kind == "edge":
        fs = n["faces"]
        if not (isinstance(fs, list) and len(fs) == 2 and all(isinstance(f, dict) for f in fs)):
            raise RecipeError(f"{node_id}: faces must be two {{shape, face}} references")
        for f in fs:
            if f.get("shape") not in existing:
                raise RecipeError(f"{node_id}: face shape {f.get('shape')!r} does not exist")
            side = existing[f["shape"]].get("kind") == "profile" and re.fullmatch(r"s\d+", str(f.get("face")))
            if f.get("face") not in ("+x", "-x", "+y", "-y", "+z", "-z", "wall") and not side:
                raise RecipeError(f"{node_id}: face must be one of +x -x +y -y +z -z, or wall (a cylinder's side)")
        try:
            probe = Recipe(nodes={**existing, node_id: n})
            if probe.rim_geometry(n) is None:
                probe.edge_geometry(n)
        except (RecipeError, KeyError, np.linalg.LinAlgError) as e:
            raise RecipeError(f"{node_id}: {e}") from e
        if n.get("mode", "round") not in ("round", "chamfer"):
            raise RecipeError(f"{node_id}: mode must be round or chamfer")
    if kind == "cage":
        c = Cage.from_dict(n["cage"])
        if c.open_edges():
            raise RecipeError(f"{node_id}: cage is not closed ({len(c.open_edges())} open edges)")


_POSITIVE = {"radius", "height", "major", "minor", "depth", "thickness", "scale", "width", "count", "cell"}
_NONNEG = {"round", "radius1", "radius2"}
_NUMBERS = _POSITIVE | _NONNEG | {"amount", "amplitude", "offset"}
_VEC3 = {"size", "a", "b", "step", "normal"}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def _check_params(node_id: str, n: dict) -> None:
    kind = n["kind"]
    for k, v in n.items():
        if k in (
            "kind",
            "children",
            "child",
            "points",
            "cage",
            "transform",
            "blend",
            "pattern",
            "mode",
            "axis",
            "instances",
            "closed",
            "cuts",
            "dents",
            "marks",
        ):
            continue
        if k == "scale" and kind != "displace":
            continue
        if k in _NUMBERS:
            if not _num(v):
                raise RecipeError(f"{node_id}: {k} must be a number in meters, got {v!r}")
            if k in _POSITIVE and v <= 0:
                raise RecipeError(f"{node_id}: {k} must be positive, got {v!r}")
            if k in _NONNEG and v < 0:
                raise RecipeError(f"{node_id}: {k} must not be negative, got {v!r}")
        elif k in _VEC3:
            if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v)):
                raise RecipeError(f"{node_id}: {k} must be [x, y, z] numbers, got {v!r}")
            if k == "normal" and not np.linalg.norm(np.asarray(v, np.float64)) > 0:
                raise RecipeError(f"{node_id}: normal must not be zero")
            if k == "size" and min(v) <= 0:
                raise RecipeError(f"{node_id}: size must be positive, got {v!r}")
    if "axis" in n and n["axis"] not in (0, 1, 2):
        raise RecipeError(f"{node_id}: axis must be 0 (x), 1 (y) or 2 (z), got {n['axis']!r}")
    if kind in ("array", "radial") and (not isinstance(n["count"], int) or isinstance(n["count"], bool)):
        raise RecipeError(f"{node_id}: count must be a whole number, got {n['count']!r}")
    if kind == "deform":
        from . import deform as DF

        DF.check(n)
    if kind == "sweep":
        from . import sweep as SW

        SW.check(n)
    if kind == "nurbs":
        from . import nurbs as NB

        NB.check(n)
    if kind == "weld":
        from . import weld as W

        W.check(n)
    if kind == "polyline":
        pts = n["points"]
        if not (
            isinstance(pts, list)
            and len(pts) >= 2
            and all(isinstance(q, (list, tuple)) and len(q) == 3 and all(_num(x) for x in q) for q in pts)
        ):
            raise RecipeError(f"{node_id}: points must be at least two [x, y, z] triples")
        if len(pts) > 100_000:
            raise RecipeError(f"{node_id}: at most 100000 points in a polyline")
    if kind == "lattice" and n.get("pattern", "gyroid") not in LATTICES:
        raise RecipeError(f"{node_id}: pattern must be one of {', '.join(LATTICES)}")
    if kind == "scatter":
        inst = n["instances"]
        if not (isinstance(inst, list) and 1 <= len(inst) <= MAX_INSTANCES):
            raise RecipeError(f"{node_id}: instances must be a list of 1 to {MAX_INSTANCES} entries")
        try:
            a = np.asarray(inst, np.float64)
        except (TypeError, ValueError):
            a = None
        if a is None or a.ndim != 2 or a.shape[1] != 7 or not np.all(np.isfinite(a)):
            raise RecipeError(f"{node_id}: each instance is [x, y, z, scale, rx, ry, rz] numbers")
        if np.any(a[:, 3] <= 0):
            raise RecipeError(f"{node_id}: instance scales must be positive")
    if kind == "damage":
        _check_damage(node_id, n)
    if kind == "displace" and n.get("pattern", "bumps") not in ("knurl", "ripples", "bumps"):
        raise RecipeError(f"{node_id}: pattern must be knurl, ripples or bumps")
    if kind == "profile":
        if n.get("mode", "extrude") not in ("extrude", "revolve"):
            raise RecipeError(f"{node_id}: mode must be extrude or revolve")
        pts = n["points"]
        if not (
            isinstance(pts, list)
            and len(pts) >= 3
            and all(isinstance(q, (list, tuple)) and len(q) == 2 and all(_num(x) for x in q) for q in pts)
        ):
            raise RecipeError(f"{node_id}: points must be at least three [x, y] pairs")
    t = n.get("transform")
    if t is not None:
        if not isinstance(t, dict) or set(t) - {"translate", "rotate", "scale"}:
            raise RecipeError(f"{node_id}: transform takes translate, rotate (degrees XYZ) and scale")
        for k in ("translate", "rotate"):
            if k in t and not (isinstance(t[k], (list, tuple)) and len(t[k]) == 3 and all(_num(x) for x in t[k])):
                raise RecipeError(f"{node_id}: transform.{k} must be [x, y, z] numbers")
        if "scale" in t and not (_num(t["scale"]) and t["scale"] > 0):
            raise RecipeError(f"{node_id}: transform.scale must be one positive number (uniform)")


_MESH_FIELDS: dict = {}  # cage text and levels -> MeshField, most recent last: replaying a Edit Shape op list
_MESH_FIELDS_TRIS = 3_000_000  # meets every intermediate cage again, so keep them all up to this many triangles
_MESH_LOCK = threading.Lock()


def _mesh_field(text: str, levels: int) -> MeshField:
    key = (text, levels)
    with _MESH_LOCK:
        mf = _MESH_FIELDS.pop(key, None)
        if mf is not None:
            _MESH_FIELDS[key] = mf
            return mf
    mf = MeshField(*Cage.from_dict(json.loads(text)).subdivide(levels).triangles())
    with _MESH_LOCK:
        _MESH_FIELDS[key] = mf
        total = sum(len(m.T) for m in _MESH_FIELDS.values())
        while total > _MESH_FIELDS_TRIS and len(_MESH_FIELDS) > 1:
            total -= len(_MESH_FIELDS.pop(next(iter(_MESH_FIELDS))).T)
    return mf


def _inside_point(v: np.ndarray) -> np.ndarray:
    """A point inside a simple polygon: its area centroid when that is inside, else the middle of the widest run
    of a horizontal line through it that lies inside."""
    x, y = v[:, 0], v[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * float(cr.sum())
    c = (
        np.array([float(((x + np.roll(x, -1)) * cr).sum()), float(((y + np.roll(y, -1)) * cr).sum())]) / (6 * a)
        if abs(a) > 1e-18
        else v.mean(0)
    )
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    ys = c[1] if np.all(np.abs(y - c[1]) > 1e-12) else c[1] + 1e-6 * float(np.ptp(y) or 1.0)
    span = (y > ys) != (y2 > ys)
    xs = np.sort(x[span] + (ys - y[span]) * (x2[span] - x[span]) / (y2[span] - y[span]))
    runs = [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)]
    if any(lo <= c[0] <= hi for lo, hi in runs) or not runs:
        return c
    lo, hi = max(runs, key=lambda r: r[1] - r[0])
    return np.array([0.5 * (lo + hi), ys])


def prism_face(n: dict, face: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A face of an extruded profile in its own frame: caps ``+z``/``-z`` and sides ``s0``... (side k runs from
    point k to point k+1). Outward normal, a point on it and two in-plane half-extent vectors (a cap gives the
    rectangle round its polygon)."""
    v = np.asarray(n["points"], np.float64)
    h = 0.5 * float(n["depth"])
    if face in ("+z", "-z"):
        sgn = 1.0 if face[0] == "+" else -1.0
        lo, hi = v.min(0), v.max(0)
        c = _inside_point(v)  # the face's point is on it, even for an L or U outline
        e = np.maximum(hi - c, c - lo)  # half extents round that point that still cover the whole outline
        return (np.array([0.0, 0.0, sgn]), np.array([c[0], c[1], sgn * h]), np.array([e[0], 0, 0]),
                np.array([0, e[1], 0.0]))  # fmt: skip
    m = re.fullmatch(r"s(\d+)", face)
    if m is None or int(m.group(1)) >= len(v):
        raise RecipeError(f"edge: profile has no face {face!r} (caps +z -z, sides s0..s{len(v) - 1})")
    k = int(m.group(1))
    a, b = v[k], v[(k + 1) % len(v)]
    x, y = v[:, 0], v[:, 1]
    ccw = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) > 0
    d = b - a
    out = np.array([d[1], -d[0]]) if ccw else np.array([-d[1], d[0]])
    out = out / max(float(np.linalg.norm(out)), 1e-18)
    mid = 0.5 * (a + b)
    return (np.array([out[0], out[1], 0.0]), np.array([mid[0], mid[1], 0.0]), np.array([0.5 * d[0], 0.5 * d[1], 0.0]),
            np.array([0.0, 0.0, h]))  # fmt: skip


def _to_local(p: np.ndarray, t: dict | None) -> tuple[np.ndarray, float]:
    if not t:
        return p, 1.0
    q = p - np.asarray(t.get("translate", (0, 0, 0)), np.float64)
    if "rotate" in t:
        q = q @ sdf.rotation_matrix(t["rotate"])  # inverse rotation: q @ R == R^T q
    s = float(t.get("scale", 1.0))
    return q / s, s


def _to_world(q: np.ndarray, t: dict | None) -> np.ndarray:
    if not t:
        return q
    p = q * float(t.get("scale", 1.0))
    if "rotate" in t:
        p = p @ sdf.rotation_matrix(t["rotate"]).T
    return p + np.asarray(t.get("translate", (0, 0, 0)), np.float64)


def _local_corners(n: dict) -> np.ndarray:
    k = n["kind"]
    if k == "box":
        h = 0.5 * np.asarray(n["size"], np.float64)
    elif k == "sphere":
        h = np.full(3, n["radius"])
    elif k == "cylinder":
        h = np.array([n["radius"], n["radius"], 0.5 * n["height"]])
    elif k == "torus":
        h = np.array([n["major"] + n["minor"]] * 2 + [n["minor"]])
    elif k == "cone":
        r = max(n["radius1"], n["radius2"])
        h = np.array([r, r, 0.5 * n["height"]])
    elif k == "capsule":
        a, b, r = np.asarray(n["a"]), np.asarray(n["b"]), n["radius"]
        lo, hi = np.minimum(a, b) - r, np.maximum(a, b) + r
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "profile":
        v = np.asarray(n["points"], np.float64)
        if n.get("mode", "extrude") == "revolve":
            r = np.abs(v[:, 0]).max()
            lo, hi = np.array([-r, -r, v[:, 1].min()]), np.array([r, r, v[:, 1].max()])
        else:
            lo = np.array([v[:, 0].min(), v[:, 1].min(), -0.5 * n["depth"]])
            hi = np.array([v[:, 0].max(), v[:, 1].max(), 0.5 * n["depth"]])
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "external":
        lo, hi = (np.asarray(v, np.float64) for v in external(n["ref"]).bounds())
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "halfspace" and np.count_nonzero(n["normal"]) == 1:  # square to an axis: it ends there
        lo, hi = np.full(3, -1.0e3), np.full(3, 1.0e3)
        ax = int(np.flatnonzero(n["normal"])[0])
        end = float(n.get("offset", 0.0))
        if n["normal"][ax] > 0:
            hi[ax] = min(end, 1.0e3)
        else:
            lo[ax] = max(-end, -1.0e3)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k in ("halfspace", "lattice"):  # unbounded: only meaningful under an intersect (or as a cutter)
        h = np.full(3, 1.0e3)
    elif k == "sweep":
        from .sweep import Sweep

        lo, hi = Sweep(n).bounds()
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "nurbs":
        P = np.asarray(n["points"], np.float64)[:, :3]
        h = 0.5 * float(n.get("thickness", 0.0))
        lo, hi = P.min(0) - h, P.max(0) + h
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "polyline":
        v, r = np.asarray(n["points"], np.float64), float(n["radius"])
        lo, hi = v.min(0) - r, v.max(0) + r
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "cage":
        v = np.asarray(n["cage"]["verts"], np.float64)
        rnd = float(n.get("round", 0.0))
        lo, hi = v.min(0) - rnd, v.max(0) + rnd
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    else:
        raise RecipeError(k)
    return np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])


def _pattern(name: str, q: np.ndarray) -> np.ndarray:
    """Procedural displacement patterns in units of the pattern scale, roughly in -1..1."""
    tau = 2 * np.pi
    if name == "knurl":  # diamond knurl: two crossed helical ridges
        a = np.abs(np.sin(tau * (q[:, 0] + q[:, 2]) * 0.5))
        b = np.abs(np.sin(tau * (q[:, 1] - q[:, 2]) * 0.5))
        return np.minimum(a, b) * 2 - 1
    if name == "ripples":
        return np.sin(tau * q[:, 2])
    if name == "bumps":
        return np.sin(tau * q[:, 0]) * np.sin(tau * q[:, 1]) * np.sin(tau * q[:, 2])
    raise RecipeError(f"unknown pattern {name!r}")


def _instance_spheres(lo, hi, instances) -> tuple[np.ndarray, np.ndarray]:
    """World centre and radius of the sphere around each scatter copy of a child with local bounds lo..hi."""
    inst = np.asarray(instances, np.float64)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c0, r0 = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    R = np.stack([sdf.rotation_matrix(a) for a in inst[:, 4:]])
    cen = inst[:, :3] + inst[:, 3:4] * np.einsum("nij,j->ni", R, c0)
    return cen, inst[:, 3] * r0


def _first_shape(r: Recipe, nid: str) -> str:
    """The first shape under a node (owner for points no copy reaches)."""
    n = r.nodes[nid]
    if n["kind"] in SHAPES:
        return nid
    return _first_shape(r, children_of(n)[0])


# -- lasting damage ----------------------------------------------------------------------------------------------
def _check_damage(node_id: str, n: dict) -> None:
    for key, width, what in (("cuts", 7, "[ax, ay, az, bx, by, bz, radius]"),
                             ("dents", 8, "[x, y, z, dx, dy, dz, radius, depth]"),
                             ("marks", 5, "[x, y, z, radius, strength]")):  # fmt: skip
        v = n.get(key)
        if v is None or (isinstance(v, list) and not v):
            continue
        if not isinstance(v, list) or len(v) > MAX_DAMAGE:
            raise RecipeError(f"{node_id}: {key} must be a list of at most {MAX_DAMAGE} entries")
        try:
            a = np.asarray(v, np.float64)
        except (TypeError, ValueError):
            a = None
        if a is None or a.ndim != 2 or a.shape[1] != width or not np.all(np.isfinite(a)):
            raise RecipeError(f"{node_id}: each of {key} is {what} numbers")
        if key == "cuts" and np.any(a[:, 6] <= 0):
            raise RecipeError(f"{node_id}: a cut's radius must be positive")
        if key == "dents":
            if np.any(a[:, 6] <= 0) or np.any(a[:, 7] < 0):
                raise RecipeError(f"{node_id}: a dent needs a positive radius and a depth of 0 or more")
            if np.any(np.linalg.norm(a[:, 3:6], axis=1) <= 0):
                raise RecipeError(f"{node_id}: a dent's direction must not be zero")
            if np.any(a[:, 7] > 0.5 * a[:, 6]):
                raise RecipeError(f"{node_id}: a dent can be at most half as deep as its radius (go wider)")
        if key == "marks" and (np.any(a[:, 3] <= 0) or np.any((a[:, 4] < 0) | (a[:, 4] > 1))):
            raise RecipeError(f"{node_id}: a mark needs a positive radius and a strength from 0 to 1")


def _dent_profile(s: np.ndarray) -> np.ndarray:
    """How far a dent pushes at s = distance / radius: 1 at the centre, 0 at the rim, then a small raised lip."""
    cap = np.where(s < 1.0, (1.0 - s * s) ** 2, 0.0)
    # the lip: a bump around s = 1.15, tapered smoothly to exactly 0 at s = 0.7 and s = DENT_REACH
    taper = np.clip(1.0 - ((s - 1.15) / (DENT_REACH - 1.15)) ** 2, 0.0, 1.0) ** 2
    return cap - DENT_LIP * np.exp(-(((s - 1.15) / 0.2) ** 2)) * taper


def _dent_grid(dents: np.ndarray) -> dict:
    d = dents[:, 3:6] / np.linalg.norm(dents[:, 3:6], axis=1, keepdims=True)
    # centred on where the dent's bottom ends up, so the point there is read exactly at the old surface: the
    # dent is exactly ``depth`` deep
    g = _sphere_grid(dents[:, :3] + d * dents[:, 7:8], DENT_REACH * dents[:, 6])
    g.update(push=d * dents[:, 7:8], R=dents[:, 6])
    return g


def _dent_offset(g: dict, p: np.ndarray) -> np.ndarray:
    """Sum of every dent's push at each point."""
    off = np.zeros_like(p)
    pi, ci, dd = _sphere_pairs(g, p)
    if len(pi):
        s = np.sqrt(dd) / g["R"][ci]
        np.add.at(off, pi, _dent_profile(s)[:, None] * g["push"][ci])
    return off


def _dent_lipschitz(dents: np.ndarray) -> float:
    """Bound on how much dents stretch the field: 1 + the largest stretch of the push (its Jacobian's norm),
    measured on a grid around every dent where overlapping dents add up, plus 10% for what the grid misses."""
    if not len(dents):
        return 1.0
    g = _dent_grid(dents)
    u = np.linspace(-DENT_REACH, DENT_REACH, 13)
    grid = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[np.linalg.norm(grid, axis=1) < DENT_REACH]
    h = 1e-4 * float(dents[:, 6].min())
    worst = 0.0
    for s in range(0, len(dents), 64):
        part = dents[s : s + 64]
        p = (g["cen"][s : s + 64, None] + part[:, None, 6:7] * grid[None]).reshape(-1, 3)
        J = np.stack([(_dent_offset(g, p + h * e) - _dent_offset(g, p - h * e)) / (2 * h) for e in np.eye(3)], axis=2)
        worst = max(worst, float(np.linalg.norm(J, ord=2, axis=(1, 2)).max()))
    return 1.0 + 1.1 * worst


def _sphere_grid(cen: np.ndarray, reach: np.ndarray) -> dict:
    """A sparse grid over spheres: cells half the largest reach wide (a point's cell lists fewer spheres that the
    exact reach test then rejects), keys sorted so a point finds its cell with one binary search. Memory follows
    the number of spheres, not the space they spread over."""
    size = 0.5 * float(reach.max())
    origin = cen.min(0) - 2.0 * size
    lo_c = np.floor((cen - reach[:, None] - origin) / size).astype(np.int64)
    hi_c = np.floor((cen + reach[:, None] - origin) / size).astype(np.int64)
    k = int(np.max(hi_c - lo_c)) + 1
    rng = np.arange(k)
    offs = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3)
    cells = lo_c[:, None, :] + offs[None]
    valid = np.all(cells <= hi_c[:, None, :], axis=2)
    span = hi_c.max(0) + 2
    c = cells[valid]
    ckey = (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]
    cinst = np.broadcast_to(np.arange(len(cen))[:, None], valid.shape)[valid]
    order = np.argsort(ckey, kind="stable")
    keys, start, count = np.unique(ckey[order], return_index=True, return_counts=True)
    return dict(cen=cen, reach=reach, size=size, origin=origin, span=span, keys=keys, start=start, count=count,
                order=cinst[order])  # fmt: skip


def _sphere_pairs(g: dict, p: np.ndarray):
    """(point index, sphere index, squared distance to the centre) for every point inside a sphere's reach,
    grouped by point."""
    N = len(p)
    c = np.floor((p - g["origin"]) / g["size"]).astype(np.int64)
    span = g["span"]
    np.clip(c, 0, span - 1, out=c)  # a point off the grid reads an edge cell; the reach test rejects its spheres
    key = (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]
    pos = np.minimum(np.searchsorted(g["keys"], key), len(g["keys"]) - 1)
    hit = g["keys"][pos] == key
    cnt = np.where(hit, g["count"][pos], 0)
    pi = np.repeat(np.arange(N), cnt)
    if not len(pi):
        return pi, pi, np.zeros(0)
    start = np.repeat(g["start"][pos] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
    ci = g["order"][start + np.arange(len(pi))]
    d = p[pi] - g["cen"][ci]
    dd = np.einsum("ij,ij->i", d, d)
    near = dd <= g["reach"][ci] ** 2
    return pi[near], ci[near], dd[near]


def _cut_grid(cuts: np.ndarray) -> dict:
    """The cuts split into pieces at most four radii long (so their bounding spheres stay tight) on a sparse
    grid. Distances are exact within ``margin`` (the thickest radius) of a cut: enough for meshing and
    sphere tracing, which only need exact values near the surface."""
    a, b, r = cuts[:, :3], cuts[:, 3:6], cuts[:, 6]
    n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / (4.0 * r)).astype(np.int64), 1)
    idx = np.repeat(np.arange(len(cuts)), n)
    k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    t0, t1 = (k / n[idx])[:, None], ((k + 1) / n[idx])[:, None]
    A, B, r = a[idx] + (b - a)[idx] * t0, a[idx] + (b - a)[idx] * t1, r[idx]
    cen = 0.5 * (A + B)
    rad = 0.5 * np.linalg.norm(B - A, axis=1) + r
    margin = float(r.max()) + 1e-6
    g = _sphere_grid(cen, rad + margin)
    g.update(a=A, ba=B - A, bb=np.maximum(((B - A) ** 2).sum(1), 1e-30), r=r, margin=margin, rmax=float(r.max()))
    return g


def _cut_distance(g: dict, p: np.ndarray) -> np.ndarray:
    """Distance to the nearest cut: exact under ``margin``, ``margin`` (a lower bound) elsewhere."""
    out = np.full(len(p), g["margin"])
    pi, ci, _ = _sphere_pairs(g, p)
    if not len(pi):
        return out
    pa = p[pi] - g["a"][ci]
    ba = g["ba"][ci]
    h = np.clip(np.einsum("ij,ij->i", pa, ba) / g["bb"][ci], 0.0, 1.0)
    dist = np.linalg.norm(pa - ba * h[:, None], axis=1) - g["r"][ci]
    np.minimum.at(out, pi, dist)
    np.minimum(out, g["margin"], out=out)
    return out
