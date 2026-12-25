# SPDX-License-Identifier: GPL-3.0-or-later
"""The posed field and what the rest field says about each body.

Posing moves the field itself (the design's call 2, A): every owner shape a body holds gets the body's transform
on top of its own, so a posed excavator is still an exact field that collides, fractures and renders as one. A
cutter rides the body it is bound to (a pin hole turns with its arm); a shape in no body stays put.

Soft parts (R2b) bend: each is wrapped in a ``skin`` recipe node that reads the rig's weights (rig/weights.py) and
the pose's bone transforms (linear blend or dual quaternion), so the posed model is still one field, exact on the
hard parts and *approximate distance* on the soft ones (``soft_info`` says how approximate).
"""

from __future__ import annotations

import copy

import numpy as np

from ..fields import features as F
from ..fields.model import FieldError, FieldModel
from . import solve as K
from . import spec as S


OPS = ("union", "subtract", "intersect")


def flat(f: FieldModel) -> FieldModel:
    """The same model with every turn or scale that stands over a group of shapes given to the shapes themselves, so that a
    part which was moved, turned or scaled as an object can be picked and carried by a body like any other. What can't be told
    that way (over a mirror, an array, a soft blend that is scaled, a shape used twice) stays as it is."""
    nodes = f._nodes
    if not any(n["kind"] in OPS and {"rotate", "scale"} & set(n.get("transform") or {}) for n in nodes.values()):
        return f
    from splatchar.model.recipe import SHAPES, children_of

    uses: dict[str, int] = {}
    for n in nodes.values():
        for c in children_of(n):
            uses[c] = uses.get(c, 0) + 1
    out: dict[str, dict] = {}

    def give(name: str, R: np.ndarray, t: np.ndarray, k: float, made: dict) -> bool:
        n = nodes[name]
        R1, t1, k1 = F.frame(n)
        R, t, k = R @ R1, t + k * (R @ t1), k * k1
        new = {key: v for key, v in n.items() if key != "transform"}
        if n["kind"] in SHAPES and n["kind"] not in ("edge", "halfspace"):
            new["transform"] = {"translate": [float(v) for v in t], "rotate": K.to_euler(R)}
            if abs(k - 1.0) > 1e-12:
                new["transform"]["scale"] = float(k)
        elif n["kind"] not in OPS or set(new) - {"kind", "children", "blend"} or (new.get("blend", "sharp") != "sharp" and abs(k - 1.0) > 1e-12):
            return False
        elif any(uses[c] > 1 or not give(c, R, t, k, made) for c in children_of(n)):
            return False
        made[name] = new
        return True

    def walk(name: str) -> None:
        n = nodes[name]
        if n["kind"] in OPS and {"rotate", "scale"} & set(n.get("transform") or {}):
            made: dict[str, dict] = {}
            if give(name, np.eye(3), np.zeros(3), 1.0, made):
                out.update(made)
                return
        for c in children_of(n):
            walk(c)

    walk(f.root)
    return FieldModel({**nodes, **out}, f.root, f.tags) if out else f


def check_parts(f: FieldModel, rig: dict) -> None:
    """Every part a body names (and every soft part) is a shape of ``f`` that a rig can move (not under a mirror,
    array or turn)."""
    from .weights import soft_parts

    r = f.recipe()
    named = [(b, s) for b, spec in rig["bodies"].items() for s in spec["parts"]]
    named += [("skin", s) for s in soft_parts(rig)]
    for b, s in named:
        what = "soft part" if b == "skin" else f"body {b}:"
        if s not in r.nodes:
            raise S.RigError(f"{what} there is no part {s!r} in the field (renamed or deleted upstream?)")
        try:
            F.placement(r, s)
        except F.FeatureError as e:
            raise S.RigError(f"{what} {e}") from None


def posed(f: FieldModel, rig: dict, pose: K.Pose, node_id: str, extra: dict | None = None) -> FieldModel:
    """``f`` with each bound shape moved by its body's transform (root ``node_id``). ``extra`` adds shapes on top
    (``{name: recipe node}``, e.g. falling rocks)."""
    nodes = f.nodes
    r = f.recipe()
    owner = S.owner_of(rig)
    soft = _soft(f, rig, pose, nodes)
    for s, b in owner.items():
        R_b, t_b = pose.transform(b)
        if np.allclose(R_b, np.eye(3)) and not np.any(t_b):
            continue
        n = copy.deepcopy(nodes[s])
        R, t, _ = F.frame(n)
        _, off = F.placement(r, s)
        c = off + t
        tr = n.setdefault("transform", {})
        tr["translate"] = [float(v) for v in R_b @ c + t_b - off]
        tr["rotate"] = K.to_euler(R_b @ R)
        nodes[s] = n
    kids = [f"{f.root}~skin" if f"{f.root}~skin" in nodes else f.root]  # a soft root is wrapped too
    for k, n in (extra or {}).items():
        nodes[k] = n
        kids.append(k)
    root = {"kind": "union", "children": kids}
    from splatchar.model.recipe import RecipeError, check_node

    try:
        check_node(node_id, root, nodes)
    except RecipeError as e:
        raise FieldError(str(e)) from None
    nodes[node_id] = root
    out = FieldModel(nodes, node_id, f.tags)
    del soft  # the field holds its skin stores now
    return out


def _soft(f: FieldModel, rig: dict, pose: K.Pose, nodes: dict) -> list:
    """Wrap each soft part of ``nodes`` (in place) in a skin node posed by ``pose``; answers the stores (held until
    the posed field holds them). Nothing changes at rest."""
    from splatchar.model.skin import SkinStore

    from . import weights as W

    parts = W.soft_parts(rig)
    if not parts:
        return []
    bones = list(S.bones(rig))
    M = np.zeros((len(bones), 3, 4))
    for i, b in enumerate(bones):
        R_b, t_b = pose.transform(b)
        M[i, :, :3], M[i, :, 3] = R_b, t_b
    if np.allclose(M, np.eye(3, 4)[None]):
        return []
    wt = W.weights(f, rig)
    if set(wt.bones) != set(bones):  # the cache key covers the bones; this is a guard
        raise S.RigError("the weights are out of date with the bones")
    M = M[[bones.index(b) for b in wt.bones]]  # in the weights' bone order
    r = f.recipe()
    mode = W.settings(rig)["deform"]
    held = []
    for s in parts:
        _, off = F.placement(r, s)
        st = SkinStore(wt.grid, M, mode, offset=off, part=wt.part_label(s))
        held.append(st)
        wid = f"{s}~skin"
        for n in nodes.values():
            if "children" in n:
                n["children"] = [wid if c == s else c for c in n["children"]]
            if n.get("child") == s:
                n["child"] = wid
        nodes[wid] = {"kind": "skin", "child": s, "skin": st.id}
    return held


def _skin_nodes(f: FieldModel) -> dict:
    from splatchar.model import skin as SK

    return {n["child"]: SK.get(n["skin"]) for n in f.recipe().nodes.values() if n["kind"] == "skin"}


def rest_point(f: FieldModel, part: str, p) -> np.ndarray | None:
    """The rest point of posed point ``p`` on soft part ``part`` of posed field ``f`` (``p`` itself at rest, or
    for a part that isn't bent); None when the inverse map finds none."""
    p = np.asarray(p, np.float64).reshape(3)
    st = _skin_nodes(f).get(part)
    if st is None:
        return p.copy()
    ii, q = st.inverse((p - st.offset)[None])
    if not len(ii):
        return None
    r = f.recipe()
    d = np.abs(r.evaluate(q, part)[0])  # in a fold, the rest point on the part's own surface
    return q[int(np.argmin(d))] + st.offset


def posed_points(f: FieldModel, wt, pts) -> np.ndarray:
    """Rest points of the soft parts (``wt``: their Weights) moved as the posed field ``f`` bends them."""
    stores = _skin_nodes(f)
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    if not stores:
        return pts.copy()
    st = next(iter(stores.values()))
    from splatchar.model.skin import SkinStore

    whole = SkinStore(wt.grid, st.M_grid, st.mode)  # no part mask: the whole map, in the grid's frame
    return whole.deform(pts)


def soft_info(f: FieldModel) -> dict:
    """How approximate a posed field's soft parts are: ``{"parts", "lipschitz", "folded"}`` ({} with none)."""
    from splatchar.model import skin as SK

    parts, lip, folded = [], 1.0, False
    for k, n in f.recipe().nodes.items():
        if n["kind"] == "skin":
            st = SK.get(n["skin"])
            parts.append(n["child"])
            lip, folded = max(lip, st.lip), folded or st.folded
    return {"parts": parts, "lipschitz": round(lip, 3), "folded": folded} if parts else {}


def radius_reader(f: FieldModel):
    """shape -> its radius (cylinders, cones, spheres, tori: a gear's pitch radius for a gear plug or a disc)."""
    r = f.recipe()

    def radius(shape: str) -> float:
        n = r.nodes.get(shape)
        if n is None:
            raise S.RigError(f"there is no shape {shape!r} to read a radius from")
        k = n["kind"]
        s = float((n.get("transform") or {}).get("scale", 1.0))
        if k in ("cylinder", "sphere", "capsule"):
            return s * float(n["radius"])
        if k == "cone":
            return s * 0.5 * (float(n["radius1"]) + float(n["radius2"]))
        if k == "torus":
            return s * float(n["major"])
        raise S.RigError(f"{shape} is a {k}: a gear reads its radius from a cylinder, cone, sphere or ring")

    return radius


# -- bodies on the rest field ---------------------------------------------------------------------------
class Bodies:
    """Each body's own distance (its adding shapes, in the rest frame), its mass, centre and inertia."""

    def __init__(self, f: FieldModel, rig: dict, cells: int = 18):
        self.f = f
        self.r = f.recipe()
        self.rig = rig
        self.shapes: dict[str, list[tuple[str, np.ndarray]]] = {}
        self.cuts: dict[str, list[tuple[str, np.ndarray]]] = {}
        for b, spec in rig["bodies"].items():
            out, cut = [], []
            for s in spec["parts"]:
                pol, off = F.placement(self.r, s)
                (out if pol > 0 else cut).append((s, off))
            self.shapes[b], self.cuts[b] = out, cut
        from .weights import soft_parts

        # the world's own solid: adding shapes no body holds (a base, the ground slab); soft parts move
        owned = {**S.owner_of(rig), **{s: "skin" for s in soft_parts(rig)}}
        world = []
        for s in self.r.shape_ids():
            n = self.r.nodes[s]
            if s in owned or s.endswith(":bounds") or "/" in s or n["kind"] in ("halfspace", "edge", "profile",
                                                                             "polyline", "lattice", "cage"):  # fmt: skip
                continue
            try:
                pol, off = F.placement(self.r, s)
            except F.FeatureError:
                continue
            if pol > 0:
                world.append((s, off))
        self.shapes[S.WORLD] = world
        self.mass: dict[str, float] = {}
        self.com: dict[str, np.ndarray] = {}
        self.inertia: dict[str, np.ndarray] = {}
        self.radius: dict[str, float] = {}
        self.surface: dict[str, np.ndarray] = {}
        for b in rig["bodies"]:
            self._props(b, cells)

    def distance(self, body: str, p: np.ndarray) -> np.ndarray:
        """Distance (rest frame) to the body's own solid, its own cutters taken out (a bucket's pocket is
        hollow); +inf for a body with no adding shape."""
        p = np.atleast_2d(np.asarray(p, np.float64))
        d = np.full(len(p), np.inf)
        for s, off in self.shapes[body]:
            d = np.minimum(d, self.r.evaluate(p - off, s)[0])
        for s, off in self.cuts.get(body, ()):
            d = np.maximum(d, -self.r.evaluate(p - off, s)[0])
        return d

    def normal(self, body: str, p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
        p = np.atleast_2d(p)
        out = np.zeros_like(p)
        for i in range(4):
            out += self.distance(body, p + eps * k[i])[:, None] * k[i]
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def bounds(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for s, off in self.shapes[body]:
            a, b = self.r._node_bounds(s)
            lo, hi = np.minimum(lo, np.asarray(a) + off), np.maximum(hi, np.asarray(b) + off)
        return lo, hi

    def _props(self, b: str, cells: int) -> None:
        dens = float(self.rig["bodies"][b].get("density", S.DENSITY))
        if not self.shapes[b]:
            self.mass[b], self.com[b] = 1.0, np.zeros(3)
            self.inertia[b], self.radius[b], self.surface[b] = np.eye(3) * 1e-3, 0.0, np.zeros((0, 3))
            return
        lo, hi = self.bounds(b)
        size = np.maximum(hi - lo, 1e-6)
        h = float(size.max()) / cells
        axes = [np.arange(lo[i] + h / 2, hi[i], h) if size[i] > h else np.array([0.5 * (lo[i] + hi[i])])
                for i in range(3)]  # fmt: skip
        g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        d = self.distance(b, g)
        whole = self.f.distance(g)
        inside = (d < 0) & (whole < 1e-9)
        cell = float(np.prod([h if len(a) > 1 else size[i] for i, a in enumerate(axes)]))
        pts = g[inside]
        if len(pts) == 0:  # thinner than a cell: its box's middle, a token mass
            pts = g[np.argmin(d)][None]
        m_each = dens * cell
        m = m_each * len(pts)
        c = np.mean(np.asarray(pts, np.float64), axis=0)
        q = pts - c
        I = m_each * (np.eye(3) * (q * q).sum() - q.T @ q) + np.eye(3) * m * h * h / 6.0
        self.mass[b], self.com[b], self.inertia[b] = float(m), c, I
        self.radius[b] = float(np.max(np.linalg.norm(g[d < h] - c, axis=1))) if np.any(d < h) else float(h)
        shell = g[(d > -h) & (d < h)]
        if len(shell) > 96:
            shell = shell[np.linspace(0, len(shell) - 1, 96).astype(int)]
        self.surface[b] = shell
