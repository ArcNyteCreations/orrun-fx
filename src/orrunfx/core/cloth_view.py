# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewports draw for cloth: each garment's mesh, panel by panel, in its fabric's colour.

Gathered on the worker thread into each frame's snapshot, so the viewports only draw arrays. Before the
cloth is simulated a garment shows where its panels start (the flat pattern placed around the body), so
every edit in the 2D pattern window shows in 3D at once; once simulated it shows the solver's cloth.
Straps show once simulated.

Each entry: {"points": (P, 3) f4, "triangles": (T, 3) i4, "panels": [(panel name, fabric, triangle ids)],
"kind": "garment" | "strap", "simulated": bool, "seams", "stitches": [(polyline, rgb, diameter)],
"fasteners": [(points, triangles, rgb)]}.
"""

from __future__ import annotations

import colorsys
import json
import zlib
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from .limits import index32


# hue and saturation that read as the fabric at a glance; other fabrics get a steady hue from their name
FABRIC_HUES = {"denim": (0.60, 0.42), "silk": (0.11, 0.30), "cotton": (0.36, 0.22), "linen": (0.13, 0.22),
               "wool": (0.02, 0.30), "canvas": (0.10, 0.30), "leather": (0.07, 0.45), "spandex": (0.83, 0.35),
               "rubber": (0.0, 0.0), "nylon_webbing": (0.58, 0.12), "cryosuit_shell": (0.52, 0.30)}  # fmt: skip


def fabric_rgb(material: str) -> tuple[float, float, float]:
    """A steady, muted colour per fabric (0..1 RGB), the same in the pattern window and the 3D view."""
    hue, sat = FABRIC_HUES.get(material, ((zlib.crc32(material.encode()) % 360) / 360.0, 0.28))
    return colorsys.hls_to_rgb(hue, 0.36, sat)


def shade_rgb(material: str) -> tuple[float, float, float]:
    """The fabric's colour lifted for lit 3D shading (the pattern window's fill is darker)."""
    hue, _light, sat = colorsys.rgb_to_hls(*fabric_rgb(material))
    return colorsys.hls_to_rgb(hue, 0.62, sat + 0.04)


@lru_cache(maxsize=16)
def _rest(key: str):
    from ..cloth.pattern import build_garment
    from ..scene.scene import garment_from_dict

    g = garment_from_dict(json.loads(key))
    return build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)


@lru_cache(maxsize=16)
def _trims(key: str):
    from ..cloth.stitching import garment_trims
    from ..scene.scene import garment_from_dict

    return garment_trims(garment_from_dict(json.loads(key)), _rest(key))


def _key(g) -> str:
    return json.dumps(asdict(g), sort_keys=True, default=list)


def trims(g, points) -> tuple[list, list]:
    """A garment's stitches [(polyline (n, 3), linear rgb, diameter m)] and fasteners [(points, triangles,
    linear rgb)] riding on cloth ``points`` (its mesh, start or simulated). ([], []) when it has none."""
    from ..cloth.stitching import has_trims

    if not has_trims(g):
        return [], []
    try:
        tr = _trims(_key(g))
        x = np.asarray(points, float)
        stitches = [(c.astype(np.float32), r.style.color, r.style.diameter) for c, r in zip(tr.curves(x), tr.runs, strict=True)]
        stitches += [(c.astype(np.float32), f.style.color, f.style.diameter)  # loose threads of ripped seams
                     for th, f in zip(tr.loose(x), tr.frays, strict=True) for c in th]  # fmt: skip
        fasteners = [(v.astype(np.float32), np.asarray(f, np.int32), fp.style.color)
                     for (v, f), fp in zip(tr.meshes(x), tr.fasteners, strict=True)]  # fmt: skip
        return stitches, fasteners
    except Exception:  # noqa: BLE001 - trims that cannot be placed (mesh out of step) are not drawn
        return [], []

SEAM_COLOURS = ("#ffb347", "#5fd4b4", "#f59ac8", "#7fb2ff", "#c9e265", "#ff7f6e", "#b78cff", "#4cd2e6",
                "#ffd94d", "#9be3a7", "#ff9fd0", "#9fb4ff")  # fmt: skip  # seam i, the same in 2D and 3D
SEAM_RUNGS = 7  # thread lines across each seam in 3D before simulating


def seam_lines(g, rest) -> list[dict]:
    """Each seam of an unsimulated garment in 3D: its two edges where the panels start, the thread lines
    (rungs) joining the points sewing brings together, and whether it looks twisted."""
    from ..cloth.edit import panel_index, seam_report, seam_rungs

    report = {r["index"]: r.get("status") for r in seam_report(g)}
    out = []
    for i, s in enumerate(g.seams):
        try:
            ia, ib = panel_index(g, s.a), panel_index(g, s.b)
            ea = rest.positions[rest.panel_edges[ia][s.a_edge]]
            eb = rest.positions[rest.panel_edges[ib][s.b_edge]]
        except Exception:  # noqa: BLE001 - a broken seam draws nothing (the 2D window shows it)
            continue
        out.append({"index": i, "a": ea.astype(np.float32), "b": eb.astype(np.float32),
                    "rungs": seam_rungs(ea, eb, s.reverse, SEAM_RUNGS).astype(np.float32),
                    "twisted": report.get(i) == "twisted?"})  # fmt: skip
    return out


def garment_mesh(g):
    """A garment's start mesh (cached by its pattern), or None if it does not mesh."""
    try:
        return _rest(_key(g))
    except Exception:  # noqa: BLE001 - a garment that fails to mesh draws nothing (its edit was refused)
        return None


def gather(engine) -> dict[str, dict]:
    """Cloth geometry at the engine's current time. Never raises."""
    scene, sim = engine.scene, engine.sim
    solver = sim.solvers.get("cloth") if sim is not None else None
    out: dict[str, dict] = {}
    for g in scene.garments:
        rest = garment_mesh(g)
        pts = tris = None
        simulated = False
        if solver is not None:
            try:
                pts = np.asarray(solver.positions(g.name), np.float32)
                tris = np.asarray(solver.triangles(g.name), np.int32)
                simulated = True
            except Exception:  # noqa: BLE001
                pts = None
        if pts is None and rest is not None:
            pts, tris = rest.positions.astype(np.float32), index32(rest.triangles, "cloth triangles")
        if pts is None or tris is None or not len(tris):
            continue
        panels = []
        if rest is not None and len(rest.triangles) == len(tris):
            for i, p in enumerate(g.panels):
                panels.append((p.name, p.material, np.flatnonzero(rest.tri_panel == i)))
        else:
            panels.append(("", g.panels[0].material if g.panels else "cotton", np.arange(len(tris))))
        seams = seam_lines(g, rest) if rest is not None and not simulated else []
        # cloth that can tear carries its spare points after its own (solid/tear.py)
        own = rest is not None and (len(pts) == len(rest.positions) or (g.tear > 0 or g.cut_by) and len(pts) == 2 * len(rest.positions))
        stitches, fasteners = trims(g, pts[:len(rest.positions)]) if own else ([], [])
        out[g.name] = {"points": pts, "triangles": tris, "panels": panels, "kind": "garment", "simulated": simulated,
                       "seams": seams, "stitches": stitches, "fasteners": fasteners}  # fmt: skip
    if solver is not None:
        for s in scene.straps:
            try:
                pts = np.asarray(solver.positions(s.name), np.float32)
                tris = np.asarray(solver.triangles(s.name), np.int32)
            except Exception:  # noqa: BLE001
                continue
            out[s.name] = {"points": pts, "triangles": tris, "panels": [("", s.material, np.arange(len(tris)))],
                           "kind": "strap", "simulated": True}  # fmt: skip
    return out


def bounds(cloth: dict[str, dict]):
    pts = [c["points"] for c in cloth.values() if len(c["points"])]
    if not pts:
        return None
    allp = np.concatenate(pts)
    return allp.min(0), allp.max(0)
