# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint that follows edits and poses (P4, docs/plans/field-painter.md).

A stroke records its **anchor** when it is made: the recipe shape that owns the surface under most of its dabs
and that shape's frame then (the transforms from the shape up the recipe tree to the root, and the shape's half
size). Each cook the dabs move by ``frame now x frame then^-1``, so a part moved, turned, scaled or resized in Edit
mode (or by any node upstream) carries its paint; a radius scales with the transforms' uniform scale only, so a
box made longer stretches the paint's layout, not its brush size. A shape that is gone leaves the dabs where they
were. On a Character Body the layer's rest frames do the same job (``sculpt.body.Frames``, as Sculpt Layers).
"""

from __future__ import annotations

import numpy as np


def _parents(nodes: dict) -> dict[str, str]:
    up: dict[str, str] = {}
    for k, n in nodes.items():
        kids = list(n.get("children", ()) or ()) + ([n["child"]] if isinstance(n.get("child"), str) else [])
        for c in kids:
            if isinstance(c, str):
                up.setdefault(c, k)
    return up


def _affine(t: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """A recipe ``transform`` (translate, rotate, scale: orrunfx.fields.core.recipe._to_world) as (A, b)."""
    if not t:
        return np.eye(3), np.zeros(3)
    from ..fields.core import sdf

    A = np.eye(3) * float(t.get("scale", 1.0))
    if "rotate" in t:
        A = sdf.rotation_matrix(t["rotate"]) @ A
    return A, np.asarray(t.get("translate", (0.0, 0.0, 0.0)), np.float64)


def _half(n: dict) -> np.ndarray:
    try:
        from ..fields.core.recipe import _local_corners

        c = np.asarray(_local_corners(n), np.float64).reshape(-1, 3)
        h = 0.5 * (c.max(0) - c.min(0))
        return np.where(h > 1e-9, h, 1.0)
    except Exception:  # noqa: BLE001 - a shape with no box of its own (a mesh, a curve): no stretch
        return np.ones(3)


def shape_frame(field, shape: str) -> dict | None:
    """``{"m": 12 floats (3x4: unit local -> world), "s": uniform scale}`` of recipe shape ``shape``, or None."""
    rec = field.recipe()
    nodes = rec.nodes
    if shape not in nodes:
        return None
    up = _parents(nodes)
    A, b = np.eye(3), np.zeros(3)  # world <- current
    chain, k, seen = [], shape, set()
    while k is not None and k not in seen:
        seen.add(k)
        chain.append(k)
        k = up.get(k)
    s = 1.0
    for k in reversed(chain):  # root first: each node's transform maps its local space into its parent's
        Ak, bk = _affine(nodes[k].get("transform"))
        b = A @ bk + b
        A = A @ Ak
        s *= float((nodes[k].get("transform") or {}).get("scale", 1.0))
    A = A @ np.diag(_half(nodes[shape]))
    return {"m": [float(v) for v in np.concatenate([A, b[:, None]], 1).ravel()], "s": float(s)}


def anchor_for(field, points: np.ndarray) -> dict | None:
    """The anchor of a stroke whose dabs are at ``points`` (world): its most common owning shape and its frame."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(pts) or not hasattr(field, "recipe"):
        return None
    try:
        rec = field.recipe()
        own = rec.evaluate(pts[:: max(1, len(pts) // 64)])[1]
        ids = rec.shape_ids()
    except Exception:  # noqa: BLE001 - an external store (an import, a body): no recipe shapes to follow
        return None
    own = own[(own >= 0) & (own < len(ids))]
    if not len(own):
        return None
    shape = ids[int(np.argmax(np.bincount(own)))]
    fr = shape_frame(field, shape)
    return None if fr is None else {"shape": shape, **fr}


def follow(field, anchor: dict | None, dabs: np.ndarray) -> np.ndarray:
    """Dab rows moved from the anchor's frame then to the shape's frame now (unchanged when it is gone or still)."""
    if not anchor:
        return dabs
    try:
        now = shape_frame(field, anchor["shape"])
    except Exception:  # noqa: BLE001 - a field that has no recipe now
        now = None
    if now is None or np.allclose(now["m"], anchor["m"], atol=1e-12):
        return dabs
    M0 = np.asarray(anchor["m"], np.float64).reshape(3, 4)
    M1 = np.asarray(now["m"], np.float64).reshape(3, 4)
    try:
        inv = np.linalg.inv(M0[:, :3])
    except np.linalg.LinAlgError:
        return dabs
    out = np.array(dabs, np.float64, copy=True)
    q = (out[:, :3] - M0[:, 3]) @ inv.T
    out[:, :3] = q @ M1[:, :3].T + M1[:, 3]
    s0, s1 = float(anchor.get("s", 1.0)), float(now["s"])
    if s0 > 0:
        out[:, 3] *= s1 / s0
    return out
