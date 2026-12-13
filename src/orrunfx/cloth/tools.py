# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D cloth tools (Marvelous Designer's 3D window jobs), as data, plus the pure geometry they share.

Each tool is defined once here; the shelf's Cloth tab, the keymap and (later) the Stage ring read the same
rows, so a tool never exists twice. A tool says how it is used (``kind``): one click, two clicks, a stroke or
a one-shot action, and which settings it has (only its own: a tool never borrows another's).

What a click on the cloth means is worked out here from the garment's mesh: the panel and the pattern point
(u, v) under the cursor, the nearest outline point as a "panel:edge:k" reference (what pins and tacks take
today), and the nearest sewn edge (what seam rip takes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Setting:
    key: str
    label: str
    default: float
    lo: float
    hi: float
    unit: str = ""  # shown after the number ("cm", "deg", "N/m")
    tip: str = ""


@dataclass(frozen=True)
class ClothTool:
    key: str
    label: str
    icon: str
    shortcut: str  # in the 3D view while a Cloth tool is active ("" = none)
    kind: str  # click | two_clicks | stroke | action
    tip: str
    settings: tuple[Setting, ...] = ()
    pinned: bool = False  # a favourite: first on the shelf (Stage: first tiles in the drawer)


CLOTH_TOOLS: tuple[ClothTool, ...] = (
    ClothTool("cloth_simulate", "Simulate", "play", "", "action",
              "Simulate the cloth: cook every frame to the end of the range", pinned=True),
    ClothTool("cloth_pin", "Pin", "pinned", "", "click",
              "Pin: click the cloth near an edge to hold that point where it is (Ctrl+Z lets it go)",
              (Setting("stiffness", "Stiffness", 0.0, 0.0, 1.0e5, "N/m", "0 = a hard pin; higher holds it on a spring"),),
              pinned=True),
    ClothTool("cloth_tack", "Tack", "snap_midpoint", "", "two_clicks",
              "Tack: click two points near the cloth's edges to stitch them together (a cuff turned back, a "
              "corner caught up)"),
    ClothTool("cloth_rip", "Seam Rip", "mod_mask", "", "click",
              "Seam rip: click a seam to unpick it; the two edges come apart (Ctrl+Z sews it again)",
              pinned=True),
    ClothTool("cloth_fold", "Fold Line", "mod_simpledeform", "", "two_clicks",
              "Fold line: click two points on one panel; the cloth folds along the line between them",
              (Setting("angle", "Fold angle", 180.0, 0.0, 360.0, "deg",
                       "180 = flat; less folds towards the outside, more towards the inside"),)),
)  # fmt: skip
TOOL_KEYS = tuple(t.key for t in CLOTH_TOOLS)


def tool(key: str) -> ClothTool:
    return next(t for t in CLOTH_TOOLS if t.key == key)


def defaults(key: str) -> dict[str, float]:
    return {s.key: s.default for s in tool(key).settings}


# -- what a click on the cloth points at ---------------------------------------------------------------
def ray_hit(points: np.ndarray, tris: np.ndarray, o, d) -> tuple[int, np.ndarray, float] | None:
    """First triangle a ray meets: (triangle, barycentric weights (3,), distance), or None."""
    pts = np.asarray(points, np.float64)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(t):
        return None
    o, d = np.asarray(o, np.float64), np.asarray(d, np.float64)
    a, b, c = pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    dist = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist > 1e-6)
    if not hit.any():
        return None
    i = int(np.flatnonzero(hit)[np.argmin(dist[hit])])
    return i, np.array([1 - u[i] - v[i], u[i], v[i]]), float(dist[i])


def locate(g, gm, tri: int, bary) -> dict:
    """What a hit on triangle ``tri`` (weights ``bary``) of garment ``g`` meshed as ``gm`` points at: the
    panel, the pattern point, the nearest outline point ("panel:edge:k") and the nearest sewn edge's seam."""
    tris = np.asarray(gm.triangles)
    corner = tris[tri]
    bary = np.asarray(bary, float)
    pi = int(np.asarray(gm.tri_panel)[tri])
    panel = g.panels[pi]
    uv = (np.asarray(gm.rest, float)[corner] * bary[:, None]).sum(0)
    rest = np.asarray(gm.rest, float)
    best = None  # (distance in the pattern, edge, k)
    for e, ids in enumerate(gm.panel_edges[pi]):
        ids = np.asarray(ids)
        if not len(ids):
            continue
        dd = np.linalg.norm(rest[ids] - uv, axis=1)
        k = int(np.argmin(dd))
        if best is None or dd[k] < best[0]:
            best = (float(dd[k]), e, k)
    out = {"panel": panel.name, "uv": [float(uv[0]), float(uv[1])]}
    if best is not None:
        out["edge"], out["k"], out["edge_distance"] = best[1], best[2], best[0]
        out["where"] = f"{panel.name}:{best[1]}:{best[2]}"
        for i, s in enumerate(g.seams):
            if (s.a, s.a_edge) == (panel.name, best[1]) or (s.b, s.b_edge) == (panel.name, best[1]):
                out["seam"] = i
                break
    return out
