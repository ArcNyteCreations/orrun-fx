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
    try:
        from splatchar.model import recipe
    except ImportError as e:  # pragma: no cover - the app and CI always install it
        raise FieldError("field nodes need the character core: pip install ./packages/splatchar") from e
    return recipe


class FieldModel:
    """An immutable field: recipe nodes (``{name: node dict}``) and the root's name."""

    __slots__ = ("_cache", "_key", "_nodes", "_recipe", "_root")

    def __init__(self, nodes: dict, root: str):
        self._nodes = nodes
        self._root = root
        self._recipe = None
        self._key = None
        self._cache: dict = {}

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
            self._key = json.dumps({"root": self._root, "nodes": self._nodes}, sort_keys=True, default=float)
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
        by Field to Mesh's box."""
        return [("bounds" if k.endswith(":bounds") else k.split(":")[0]) for k in self.shapes()]

    def evaluate(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance (negative inside) and owning shape index per point."""
        return self.recipe().evaluate(np.asarray(p, np.float64).reshape(-1, 3))

    def distance(self, p: np.ndarray) -> np.ndarray:
        return self.recipe().distance(np.asarray(p, np.float64).reshape(-1, 3))

    def gradient(self, p: np.ndarray) -> np.ndarray:
        return self.recipe().gradient(np.asarray(p, np.float64).reshape(-1, 3))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.recipe().bounds()
        return np.asarray(lo, np.float64), np.asarray(hi, np.float64)

    def lipschitz(self) -> float:
        return float(self.recipe().lipschitz())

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
        for f in inputs:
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
        f = FieldModel(merged, name)
        try:
            r = f.recipe()
            r.evaluate(np.zeros((1, 3)))
            r.bounds()
        except Exception as e:  # noqa: BLE001 - any failure means the node's values cannot work
            raise FieldError(f"{name}: {e}") from None
        return f
