# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D cloth tools (Marvelous Designer's 3D window jobs), as data, plus the pure geometry they share.

Each tool is defined once here; the shelf's Cloth tab, the keymap and (later) the Stage ring read the same
rows, so a tool never exists twice. A tool says how it is used (``kind``): one click, two clicks, a stroke or
a one-shot action, and which settings it has (only its own: a tool never borrows another's).

What a click on the cloth means is worked out here from the garment's mesh: the panel and the pattern point
(u, v) under the cursor, the nearest outline point as a "panel:edge:k" reference (what pins and tacks take
today), the point itself as "panel@u,v" (pins and tacks anywhere), and the nearest sewn edge (seam rip).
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
    shortcut: str  # in the 3D view in the Cloth workspace or while a Cloth tool is on ("" = none; app/keymap.py viewport.cloth)
    kind: str  # click | two_clicks | drag | stroke | action
    tip: str
    settings: tuple[Setting, ...] = ()
    pinned: bool = False  # a favourite: first on the shelf (Stage: first tiles in the drawer)
    # named choices shown as pickers in Properties beside the number settings: (key, label, source), where source
    # "field_nodes" is the scene's field models and anything else is a "|"-separated list (its first is the default)
    choices: tuple[tuple[str, str, str], ...] = ()


CLOTH_TOOLS: tuple[ClothTool, ...] = (
    ClothTool("cloth_simulate", "Simulate", "play", "", "action",
              "Simulate the cloth: cook every frame to the end of the range", pinned=True),
    ClothTool("cloth_drag", "Drag", "empty_arrows", "D", "drag",
              "Drag: grab the cloth and pull it; on release the run is simulated again with your pull in it",
              (Setting("stiffness", "Stiffness", 0.0, 0.0, 1.0e5, "N/m", "0 = it follows the mouse firmly; "
                       "lower lets the cloth lag on a spring"),
               Setting("release", "Let go after", 0.0, 0.0, 10.0, "s", "0 = it holds where you let go; else it "
                       "lets go this long after the pull ends")), pinned=True),
    ClothTool("cloth_pin", "Pin", "pinned", "P", "click",
              "Pin: click the cloth anywhere to hold that point where it is (Ctrl+Z lets it go)",
              (Setting("stiffness", "Stiffness", 0.0, 0.0, 1.0e5, "N/m", "0 = a hard pin; higher holds it on a spring"),),
              pinned=True),
    ClothTool("cloth_pinch", "Pinch", "brush_data", "C", "stroke",
              "Pinch: brush across the cloth to gather it into a tuck along the stroke (one stroke, one undo)",
              (Setting("spacing", "Spacing", 2.0, 0.5, 20.0, "cm", "how far apart the caught points are"),
               Setting("stiffness", "Stiffness", 0.0, 0.0, 1.0e5, "N/m", "0 = the usual tack strength"))),
    ClothTool("cloth_tack", "Tack", "snap_midpoint", "T", "two_clicks",
              "Tack: click two points on the cloth to stitch them together (a cuff turned back, a corner caught up)"),
    ClothTool("cloth_rip", "Seam Rip", "mod_mask", "U", "click",
              "Seam rip: click a seam to unpick it; the two edges come apart, frayed (Ctrl+Z sews it again)",
              (Setting("length", "Rip length", 0.0, 0.0, 200.0, "cm", "0 = the whole seam; else this much of it, "
                       "centered where you click"),
               Setting("fray", "Fray length", 0.6, 0.0, 5.0, "cm", "loose threads left on the ripped edges; 0 = none")),
              pinned=True),
    ClothTool("cloth_fold", "Fold Line", "mod_simpledeform", "K", "two_clicks",
              "Fold line: click two points on one panel; the cloth folds along the line between them",
              (Setting("angle", "Fold angle", 90.0, -180.0, 180.0, "deg",
                       "0 = a plain line; 180 folds it shut; negative folds the other way"),
               Setting("end_angle", "Angle at end", 90.0, -180.0, 180.0, "deg",
                       "the angle at the second point: different from the start for a fold that fades or opens"))),
    ClothTool("cloth_hardware", "Hardware", "outliner_ob_mesh", "", "click",
              "Hardware: click the cloth to put a piece modeled as a field there (a buckle, badge or clasp); it is "
              "pinned to the cloth and rides on it (Ctrl+Z takes it off)",
              (Setting("stiffness", "Stiffness", 0.0, 0.0, 1.0e5, "N/m", "0 = fixed hard to the cloth"),),
              choices=(("node", "Field model", "field_nodes"),
                       ("attach", "Side on cloth", "back|front|top|bottom|left|right|centre"))),
)  # fmt: skip
TOOL_KEYS = tuple(t.key for t in CLOTH_TOOLS)


def tool(key: str) -> ClothTool:
    return next(t for t in CLOTH_TOOLS if t.key == key)


def defaults(key: str) -> dict:
    t = tool(key)
    out: dict = {s.key: s.default for s in t.settings}
    out.update({k: src.split("|")[0] for k, _label, src in t.choices if src != "field_nodes"})
    return out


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
    out = {"panel": panel.name, "uv": [float(uv[0]), float(uv[1])],
           "point": f"{panel.name}@{float(uv[0]):.5g},{float(uv[1]):.5g}"}  # the point itself, "panel@u,v"
    if best is not None:
        out["edge"], out["k"], out["edge_distance"] = best[1], best[2], best[0]
        out["where"] = f"{panel.name}:{best[1]}:{best[2]}"
        for i, s in enumerate(g.seams):
            if (s.a, s.a_edge) == (panel.name, best[1]) or (s.b, s.b_edge) == (panel.name, best[1]):
                out["seam"] = i
                break
    return out


EDGE_SNAP = 0.01  # m in the pattern: a click this close to an outline edge takes that edge's point


def where(loc: dict) -> str:
    """The garment point a located click names: the outline point when the click is on the edge (it stays put
    when the panel's inside is re-meshed), else the point inside the panel ("panel@u,v")."""
    if "where" in loc and loc.get("edge_distance", 1.0) <= EDGE_SNAP:
        return loc["where"]
    return loc["point"]


def stroke_points(locs: list[dict], spacing: float) -> list[str]:
    """A Pinch stroke's located hits thinned to one every ``spacing`` m in the pattern, as "panel@u,v" refs."""
    out, last = [], None
    for loc in locs:
        uv = np.asarray(loc["uv"], float)
        if last is None or last[0] != loc["panel"] or np.linalg.norm(uv - last[1]) >= spacing:
            out.append(loc["point"])
            last = (loc["panel"], uv)
    if len(locs) > 1 and locs[-1]["point"] != out[-1]:
        out.append(locs[-1]["point"])
    return out


def drag_points(points: list, seconds: list, fps: float, most: int = 240) -> list[list[float]]:
    """Mouse positions of a drag resampled one frame apart (as the drag command takes them), at the pace the
    hand moved; at least two."""
    p = np.asarray(points, float)
    t = np.asarray(seconds, float)
    n = int(min(most, max(2, round(float(t[-1] - t[0]) * fps) + 1)))
    if t[-1] - t[0] <= 1e-9:
        t = np.linspace(0.0, 1.0, len(p))
    q = np.linspace(t[0], t[-1], n)
    return [[float(np.interp(x, t, p[:, k])) for k in range(3)] for x in q]


def rip_range(g, gm, loc: dict, length: float) -> tuple[float, float] | None:
    """The stretch of the seam under a click to unpick, as shares (start, end) along the seam's first edge:
    ``length`` m centred on the click (clipped to the seam); None for the whole seam (length 0)."""
    if length <= 0 or "seam" not in loc:
        return None
    from .pattern import edge_shares

    s = g.seams[loc["seam"]]
    names = [p.name for p in g.panels]
    rest = np.asarray(gm.rest, float)
    pi = names.index(loc["panel"])
    ids = np.asarray(gm.panel_edges[pi][loc["edge"]])
    share = float(edge_shares(rest[ids])[min(loc["k"], len(ids) - 1)])
    if (loc["panel"], loc["edge"]) != (s.a, s.a_edge):  # clicked on the second edge: its share on the first
        share = 1.0 - share if s.reverse else share
    ea = np.asarray(gm.panel_edges[names.index(s.a)][s.a_edge])
    full = float(np.linalg.norm(np.diff(rest[ea], axis=0), axis=1).sum())
    half = 0.5 * length / max(full, 1e-9)
    lo, hi = max(0.0, share - half), min(1.0, share + half)
    return (round(lo, 4), round(hi, 4)) if hi - lo > 1e-4 else None
