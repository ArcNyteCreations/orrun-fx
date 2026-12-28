# SPDX-License-Identifier: GPL-3.0-or-later
"""Settled fields: a turn or an even scale of a whole field written into its shapes.

An object's rotation and scale sit on an operation above its shapes. Feature names, picking and Edit mode's ops read a
shape's own transform, so ``settled`` hands them the same field with those steps carried down: every point keeps its
distance, every shape its name. Only through operations a turn and an even scale pass unchanged (union, intersect, subtract,
offset, shell, groove, morph); a mirror, an array, a displacement or a baked store keeps its transform on itself, and
the shapes under it stay unnameable as before."""

from __future__ import annotations

import numpy as np

# the operations a turn and an even scale can be carried through, and their settings that are lengths
THROUGH = {"union": ("radius",), "intersect": ("radius",), "subtract": ("radius",), "offset": ("amount",), "shell": ("thickness",),
           "groove": ("depth", "width"), "morph": ("shift",)}  # fmt: skip
_STILL = (np.eye(3), np.zeros(3), 1.0)


class _Shared(Exception):
    """One shape stands in two places, turned differently: it can't carry both."""


def frame_of(t: dict | None) -> tuple[np.ndarray, np.ndarray, float]:
    """(rotation, translation, scale) of a recipe transform."""
    from .core.sdf import rotation_matrix

    t = t or {}
    R = rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
    return R, np.asarray(t.get("translate", (0.0, 0.0, 0.0)), np.float64), float(t.get("scale", 1.0))


def _after(a, b):
    """``a`` done after ``b``."""
    return a[0] @ b[0], a[1] + a[2] * (a[0] @ b[1]), a[2] * b[2]


def _moves_only(f) -> bool:
    return bool(np.allclose(f[0], np.eye(3), atol=1e-12)) and abs(f[2] - 1.0) < 1e-12


def _written(f) -> dict:
    from .core.gesture import _euler_xyz

    out: dict = {"translate": [float(v) for v in f[1]]}
    if not np.allclose(f[0], np.eye(3), atol=1e-12):
        out["rotate"] = _euler_xyz(f[0])
    if abs(f[2] - 1.0) > 1e-12:
        out["scale"] = float(f[2])
    return out


def _kids(n: dict) -> list[str]:
    return [*n.get("children", ()), *([n["child"]] if "child" in n else [])]


def _turned_inside(nodes: dict, root: str) -> bool:
    from .core.recipe import SHAPES

    todo, seen = [root], set()
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        n = nodes[k]
        if n["kind"] not in SHAPES and n.get("transform") and not _moves_only(frame_of(n["transform"])):
            return True
        todo += _kids(n)
    return False


def settled(f):
    """Field ``f`` with every turn and even scale carried down to its shapes; ``f`` itself when there is none."""
    return f.cached("settled", lambda: _settle(f))


def _settle(f):
    from .core.recipe import SHAPES
    from .model import FieldModel

    nodes = f.nodes
    if not _turned_inside(nodes, f.root):
        return f
    out = dict(nodes)
    at: dict[str, tuple] = {}  # node -> what is carried into it
    edges: list[str] = []

    def carry(k: str, T) -> None:
        if k in at:
            if not all(np.allclose(a, b, atol=1e-12) for a, b in zip(at[k], T, strict=True)):
                raise _Shared(k)
            return
        at[k] = T
        n = nodes[k]
        if T is _STILL and (n["kind"] in SHAPES or _moves_only(frame_of(n.get("transform")))):
            for c in _kids(n):
                carry(c, _STILL)
            return
        whole = _after(T, frame_of(n.get("transform")))
        new = dict(n)
        if n["kind"] == "edge":
            if n.get("transform"):
                raise _Shared(k)
            new["radius"] = float(n["radius"]) * T[2]
            out[k] = new
            edges.append(k)
        elif n["kind"] in THROUGH:
            new.pop("transform", None)
            for key in THROUGH[n["kind"]]:
                if key in n:
                    new[key] = float(n[key]) * whole[2]
            out[k] = new
            for c in _kids(n):
                carry(c, whole)
        else:  # a shape, or an operation that has to be turned as one
            new["transform"] = _written(whole)
            out[k] = new
            for c in _kids(n):
                carry(c, _STILL)

    try:
        carry(f.root, _STILL)
        for k in edges:  # its faces are named with what stood above their shape; that is in the shape now
            Re, te, se = at[k]
            faces = []
            for ref in out[k]["faces"]:
                R, t, s = at.get(ref["shape"], _STILL)
                if not (np.allclose(R, Re, atol=1e-9) and abs(s - se) < 1e-9):
                    raise _Shared(k)
                off = te + se * (Re @ np.asarray(ref.get("offset", (0.0, 0.0, 0.0)), np.float64)) - t
                ref = {a: b for a, b in ref.items() if a != "offset"}
                if np.any(np.abs(off) > 1e-12):
                    ref["offset"] = [float(v) for v in off]
                faces.append(ref)
            out[k]["faces"] = faces
    except _Shared:
        return f
    return FieldModel(out, f.root, f.tags)
