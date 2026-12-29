# SPDX-License-Identifier: GPL-3.0-or-later
"""What a ``field`` wire carries: an immutable field recipe built by graph nodes.

Each field node adds one recipe node named after itself and makes it the root. Upstream recipes are merged
by node name; a name can only mean one thing, because graph node names are unique. Nothing here is ever
changed after it is built: the cook cache shares values between nodes.
"""

from __future__ import annotations

import copy
import json

import numpy as np


class FieldError(ValueError):
    """A field that cannot be built or meshed; the message says what to change."""


def _recipe_mod():
    from .core import recipe

    return recipe


def _band_store(sid: str):
    from .core.band import STORES

    return STORES.get(sid)


def _external(ref: str):
    from .core.recipe import EXTERNALS

    return EXTERNALS.get(ref)


def _skin_store(sid: str):
    from .core.skin import STORES

    return STORES.get(sid)


NINE = np.stack(np.meshgrid(np.linspace(-1.0, 1.0, 9), np.linspace(-1.0, 1.0, 9), indexing="ij")).reshape(2, -1)  # a small net round a point


class FieldModel:
    """An immutable field: recipe nodes (``{name: node dict}``) and the root's name."""

    __slots__ = ("_cache", "_key", "_nodes", "_recipe", "_root", "_stores", "_tags")

    def __init__(self, nodes: dict, root: str, tags: dict | None = None):
        self._nodes = nodes
        self._root = root
        self._tags = tags or {}  # part name -> physical tags (material, form, thickness, grain, root)
        self._recipe = None
        self._key = None
        self._cache: dict = {}
        # the band and skin stores its nodes read (their STORES hold them only weakly)
        self._stores = [_band_store(n["band"]) for n in nodes.values() if n.get("kind") == "band"]
        self._stores += [_external(n["ref"]) for n in nodes.values() if n.get("kind") == "external"]
        self._stores += [_skin_store(n["skin"]) for n in nodes.values() if n.get("kind") == "skin"]

    @property
    def root(self) -> str:
        return self._root

    @property
    def nodes(self) -> dict:
        """A copy of the recipe nodes (the field itself never changes)."""
        return copy.deepcopy(self._nodes)

    def key(self) -> str:
        """Content key: two fields with the same key are the same shape."""
        if self._key is None:
            self._key = json.dumps({"root": self._root, "nodes": self._nodes, "tags": self._tags}, sort_keys=True,
                                   default=float)
        return self._key

    def recipe(self):
        if self._recipe is None:
            self._recipe = _recipe_mod().Recipe(name=self._root, nodes=copy.deepcopy(self._nodes), root=self._root)
        return self._recipe

    def shapes(self) -> list[str]:
        """Names of the shape nodes, in the order of the ``shape_id`` values a mesh carries."""
        return self.recipe().shape_ids()

    def shape_names(self) -> list[str]:
        """What a mesh face shows as ``shape``: the graph node that made it (``hull``), ``bounds`` for a face cut
        by Shape to Mesh's box."""
        return [("bounds" if k.endswith(":bounds") else k.split(":")[0]) for k in self.shapes()]

    # -- physical parts (F3) ------------------------------------------------------------------------
    @property
    def tags(self) -> dict:
        """Physical parts: ``{part: {"material", "form", "thickness", "grain", "root"}}`` (a copy)."""
        return copy.deepcopy(self._tags)

    def subtree(self, nid: str) -> set[str]:
        """Recipe node names under ``nid``, itself included."""
        out, todo = set(), [nid]
        while todo:
            k = todo.pop()
            if k in out or k not in self._nodes:
                continue
            out.add(k)
            n = self._nodes[k]
            todo += list(n.get("children", ())) + ([n["child"]] if "child" in n else [])
            todo += [n["owner"]] if n.get("owner") else []  # a band's own faces (an ice coat)
        return out

    def shape_parts(self) -> list[str]:
        """The physical part each shape (in ``shapes()`` order) belongs to, "" if untagged. A part tagged inside
        another keeps its own tag (the smaller subtree wins)."""
        shapes = self.shapes()
        owner: dict[str, str] = {}
        subs = {p: self.subtree(t["root"]) for p, t in self._tags.items()}
        for part in sorted(subs, key=lambda p: (len(subs[p]), p)):
            for k in subs[part]:
                owner.setdefault(k, part)
        return [owner.get(k, "") for k in shapes]

    def tagged(self, part: str, tag: dict) -> FieldModel:
        """The same field with every shape not yet tagged inside it made part ``part`` with ``tag``."""
        if part in self._tags:
            raise FieldError(f"two material nodes are called {part!r}")
        return FieldModel(self._nodes, self._root, {**self._tags, part: {**tag, "root": self._root}})

    def evaluate(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance (negative inside) and owning shape index per point."""
        return self.recipe().evaluate(np.asarray(p, np.float64).reshape(-1, 3))

    def distance(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        from ..unified import sdf_native as SN

        if len(p) >= SN.COMPILE_FROM:
            fast = self.cached("warped", lambda: SN.warped(self))
            if fast is not None:
                return fast(p)
        return self.recipe().distance(p)

    def gradient(self, p: np.ndarray) -> np.ndarray:
        return self.recipe().gradient(np.asarray(p, np.float64).reshape(-1, 3))

    def marks(self, p: np.ndarray) -> np.ndarray | None:
        """Scorch and soot strength (0 to 1) of Damage marks at each point, or None if it has none."""
        if not any(n["kind"] == "damage" and n.get("marks") for n in self._nodes.values()):
            return None
        return self.recipe().marks(np.asarray(p, np.float64).reshape(-1, 3))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.recipe().bounds()
        return np.asarray(lo, np.float64), np.asarray(hi, np.float64)

    def size_box(self, grid: int = 33) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`bounds` drawn in until they touch the shape, for the sizes a person reads: each side steps in by the least distance
        it still has, looked for on a ``grid`` x ``grid`` net of points and then closer round the nearest."""
        def draw_in() -> tuple[np.ndarray, np.ndarray]:
            box = list(self.bounds())
            size = box[1] - box[0]
            if not np.all(np.isfinite(size)) or not np.all(size > 0):
                return box[0], box[1]
            for _ in range(12):
                nets = []
                for axis in range(3):
                    u, v = (k for k in range(3) if k != axis)
                    net = np.stack(np.meshgrid(*(np.linspace(box[0][k], box[1][k], grid) for k in (u, v)), indexing="ij"), -1).reshape(-1, 2)
                    for side in (0, 1):
                        p = np.empty((len(net), 3))
                        p[:, axis], p[:, u], p[:, v] = box[side][axis], net[:, 0], net[:, 1]
                        nets.append(p)
                d = self.distance(np.concatenate(nets)).reshape(6, -1)
                near, gaps = np.stack([net[i] for net, i in zip(nets, d.argmin(1), strict=True)]), d.min(1)
                step = (box[1] - box[0]) / (grid - 1)
                for _zoom in range(6):  # a corner between the net's points: closer looks round the nearest one
                    spots = []
                    for i, at in enumerate(near):
                        u, v = (k for k in range(3) if k != i // 2)
                        p = np.tile(at, (81, 1))
                        p[:, u] += step[u] * NINE[0]
                        p[:, v] += step[v] * NINE[1]
                        spots.append(np.clip(p, box[0], box[1]))
                    d = self.distance(np.concatenate(spots)).reshape(6, -1)
                    near, gaps = np.stack([s[i] for s, i in zip(spots, d.argmin(1), strict=True)]), np.minimum(gaps, d.min(1))
                    step = step / 4.0
                gaps = np.where(gaps > 1e-7, gaps, 0.0)
                box = [box[0] + gaps[0::2], box[1] - gaps[1::2]]
                if gaps.max() < 1e-5 * size.max():
                    break
            return box[0], box[1]

        return self.cached("size_box", draw_in)

    def lipschitz(self) -> float:
        return float(self.recipe().lipschitz())

    def scanned_cell(self) -> float:
        """The finest cell of the scanned ground and rock in this field (fields/ground.py), inf when it has none. Bricks
        coarser than that see their stones as jumps, which are no sharp edges."""
        def finest(st) -> float:
            own = float(st.cell) if getattr(st, "ground", None) is not None else np.inf
            return min([own, *(finest(r) for r in getattr(st, "refs", ()))])

        stores = [getattr(_external(n["ref"]), "store", None) for n in self._nodes.values() if n.get("kind") == "external"]
        return min([finest(st) for st in stores if st is not None], default=np.inf)

    def cached(self, key, make):
        """A value derived from this field (a preview mesh), made once."""
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def __repr__(self) -> str:
        return f"FieldModel(root={self._root!r}, nodes={len(self._nodes)})"

    # -- building ---------------------------------------------------------------------------------
    @staticmethod
    def build(name: str, node: dict, inputs: list[FieldModel] = (), parts: dict | None = None) -> FieldModel:
        """A new field whose root is ``node`` (named ``name``), on top of the merged ``inputs``. ``parts`` are
        helper nodes the root refers to (``{"name:0": node, ...}``), added first; a mesh face they make is named
        after ``name`` (the text before the colon)."""
        rec = _recipe_mod()
        merged: dict = {}
        tags: dict = {}
        for f in inputs:
            for k, v in f._tags.items():
                if k in tags and tags[k] != v:
                    raise FieldError(f"two different material nodes are called {k!r}")
                tags[k] = v
            for k, v in f._nodes.items():
                if k in merged and merged[k] != v:
                    raise FieldError(f"two different field nodes are called {k!r}")
                merged[k] = v
        if name in merged:
            raise FieldError(f"field node {name!r} feeds into itself")
        for k, v in (parts or {}).items():
            v = copy.deepcopy(v)
            try:
                rec.check_node(k, v, merged)
            except rec.RecipeError as e:
                raise FieldError(str(e)) from None
            merged[k] = v
        node = copy.deepcopy(node)
        try:
            rec.check_node(name, node, merged)
        except rec.RecipeError as e:
            raise FieldError(str(e)) from None
        merged[name] = node
        f = FieldModel(merged, name, tags)
        try:
            r = f.recipe()
            r.evaluate(np.zeros((1, 3)))
            r.bounds()
        except Exception as e:  # noqa: BLE001 - any failure means the node's values cannot work
            raise FieldError(f"{name}: {e}") from None
        return f
