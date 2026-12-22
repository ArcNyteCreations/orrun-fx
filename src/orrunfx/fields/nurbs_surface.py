# SPDX-License-Identifier: GPL-3.0-or-later
"""Edits of a NURBS surface's control net, as Curve mode makes them on a Field NURBS Surface. docs/CURVES.md.

A net is plain JSON: ``points`` [[x, y, z, weight], ...] (nu x nv, v fastest), ``nu``, ``nv``, ``order_u``,
``order_v``, ``knots_u``, ``knots_v`` (splatchar.model.nurbs). ``edit`` returns a new one."""

from __future__ import annotations

import numpy as np

SHAPES = ("sheet", "tube", "sphere", "torus", "custom")
NET = ("points", "nu", "nv", "order_u", "order_v", "knots_u", "knots_v")
OPS = ("move", "weight", "insert")


def preset(shape: str, width: float, depth: float, radius: float, minor: float, nu: int, nv: int) -> dict:
    from splatchar.model import nurbs as NB

    if shape == "sheet":
        s = NB.sheet(width, depth, nu, nv)
    elif shape == "tube":
        s = NB.tube(radius, depth)
    elif shape == "sphere":
        s = NB.sphere(radius)
    elif shape == "torus":
        s = NB.torus(radius, minor)
    else:
        raise ValueError(f"shape must be one of {', '.join(SHAPES[:-1])}")
    return {k: s[k] for k in NET}


def together(P: np.ndarray, sel: list[int]) -> np.ndarray:
    """``sel`` and every point lying on one of them: a seam's or a pole's points are one to the hand."""
    tol = 1e-9 * max(float(np.ptp(P[:, :3], axis=0).max()), 1e-9)
    d = np.linalg.norm(P[:, None, :3] - P[None, sel, :3], axis=2)
    return np.flatnonzero((d <= tol).any(1))


def edit(s: dict, op: str, sel: list[int], co=None, by=None, weight=None, along: str = "u", factor=None) -> dict:
    out = {k: s[k] for k in NET}
    P = np.array(s["points"], np.float64)
    if op not in OPS:
        raise ValueError(f"op must be one of {', '.join(OPS)}")
    if not sel or any(not 0 <= i < len(P) for i in sel):
        raise ValueError(f"indices must be 0..{len(P) - 1}")
    if op == "move":
        if co is None and by is None:
            raise ValueError("move needs co or by [x, y, z]")
        step = np.asarray(by if co is None else np.asarray(co, np.float64) - P[sel[0], :3], np.float64)
        if step.shape != (3,) or not np.all(np.isfinite(step)):
            raise ValueError("co and by are [x, y, z]")
        P[together(P, sel), :3] += step
    elif op == "weight":
        at = together(P, sel)
        if weight is not None:
            new = np.full(len(at), float(weight))
        elif factor is not None:
            new = P[at, 3] * float(factor)
        else:
            raise ValueError("weight needs a weight or a factor")
        if not np.all((new >= 1e-6) & (new <= 1e6)):
            raise ValueError("weight must be 0.000001 to 1000000")
        P[at, 3] = new
    else:
        P = _insert(out, P, sel[0], along)
    out["points"] = P.tolist()
    return out


def _insert(out: dict, P: np.ndarray, i: int, along: str) -> np.ndarray:
    from splatchar.model import nurbs as NB

    if along not in ("u", "v"):
        raise ValueError("along must be u or v")
    a = "uv".index(along)
    N = P.reshape(out["nu"], out["nv"], 4)
    G = N if a == 0 else N.transpose(1, 0, 2)
    n, m = G.shape[:2]
    if n >= NB.MAX_SIDE:
        raise ValueError(f"a NURBS surface has at most {NB.MAX_SIDE} points a side")
    row = min(divmod(i, out["nv"])[a], n - 2)
    k, U = out[f"order_{along}"], np.asarray(out[f"knots_{along}"], np.float64)
    g = NB.greville(U, n, k)
    t = 0.5 * (g[row] + g[row + 1])
    # all lines of points at once, in weighted coordinates: a line's weights change with the rest of it
    H = np.concatenate([G[..., :3] * G[..., 3:], G[..., 3:]], axis=2).reshape(n, -1)
    Q, _w, V = NB.insert_knot(H, np.ones(n), U, k, t)
    Q = Q.reshape(n + 1, m, 4)
    Q[..., :3] /= Q[..., 3:]
    out[f"n{along}"], out[f"knots_{along}"] = n + 1, V.tolist()
    return (Q if a == 0 else Q.transpose(1, 0, 2)).reshape(-1, 4)
