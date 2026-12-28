# SPDX-License-Identifier: GPL-3.0-or-later
"""What the simulations are told about an assembly (Field to Physical on a Field Parts node). Facts only: nothing here bends,
tears or breaks.

* a metal panel is a MetalSheet: its middle surface, its real thickness and material;
* a rib is a solid, held to the world: it stands for the structure the hull hides;
* each modelled bolt is one joint where it stands, as strong as a bolt of its size (class 8.8);
* a hinge is a joint about its line, with its limits counted from where the panel is now.

A hinge cannot hold a MetalSheet yet. Until then hinges are in ``waiting``: right, but not put in the scene."""

from __future__ import annotations

import numpy as np

from ..fields.model import FieldError
from ..fields.physical import PhysicalModel
from . import edit as E
from . import spec as S
from .build import Build, layers, normals, on_hull
from .fit import _rim

STRESS_AREA = {"M3": 5.03e-6, "M4": 8.78e-6, "M5": 14.2e-6, "M6": 20.1e-6, "M8": 36.6e-6, "M10": 58.0e-6, "M12": 84.3e-6}  # m2, ISO 898-1
STRONG = 8.0e8  # Pa, what a class 8.8 bolt is pulled apart at (ISO 898-1)
ACROSS = 10  # triangles over a panel's narrow side


def bolt_force(size: str) -> float:
    """N at which a bolt of this size breaks."""
    return STRONG * STRESS_AREA[size]


def _triple(x) -> tuple[float, float, float]:
    a, b, c = x
    return float(a), float(b), float(c)


def middle(b: Build, key: str, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """A panel's middle surface, shut: points and triangles, out to its true edges."""
    from scipy.spatial import Delaunay

    g, hull = b.regions[key], b.hull
    rim = _rim(b, key, (0.5 * sum(layers(b.panels[key])),), spacing)
    u, v = (np.arange(-h, h, spacing) + 0.5 * spacing for h in g.half[:2])
    q = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    x = E.drop(hull, g.centre + g.half[2] * g.axes[:, 2] + q @ g.axes[:, :2].T, g.axes[:, 2])
    x = x[g.depth(x) > 0.4 * spacing]
    x = x + 0.5 * sum(layers(b.panels[key])) * normals(hull, x)
    pts = np.concatenate([rim, x])
    flat = (pts - g.centre) @ g.axes[:, :2]
    tris = Delaunay(flat).simplices
    a, c, d = (pts[tris[:, i]] for i in range(3))
    size = np.linalg.norm(np.cross(c - a, d - a), axis=1)
    e, h = flat[tris[:, 1]] - flat[tris[:, 0]], flat[tris[:, 2]] - flat[tris[:, 0]]
    seen = np.abs(e[:, 0] * h[:, 1] - e[:, 1] * h[:, 0])  # a curved rim is straight seen from above: slivers there would cut across its curve
    tris = tris[(np.minimum(size, seen) > 0.02 * spacing**2) & (g.depth(on_hull(hull, (a + c + d) / 3)) > 0)]
    used, tris = np.unique(tris, return_inverse=True)
    return pts[used], tris.reshape(-1, 3)


def bar(b: Build, key: str, step: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """A rib as a closed mesh: its section carried along the hull. Its bolt holes are left out, as a stiff bar needs none."""
    r, g, hull = b.ribs[key], b.regions[key], b.hull
    ends = np.asarray(r["a"], float), np.asarray(r["b"], float)
    n = max(2, int(np.ceil(np.linalg.norm(ends[1] - ends[0]) / step)) + 1)
    line = ends[0] + np.linspace(0, 1, n)[:, None] * (ends[1] - ends[0])
    rows = []
    for side, down in ((-1, 0.0), (1, 0.0), (1, r["depth"]), (-1, r["depth"])):  # round the section
        x = on_hull(hull, line + side * 0.5 * r["w"] * g.m[0])
        rows.append(x + (b.tops[key] - down) * normals(hull, x))
    V = np.stack(rows, 1).reshape(-1, 3)
    T = [(0, 1, 2), (0, 2, 3), (4 * n - 4, 4 * n - 2, 4 * n - 3), (4 * n - 4, 4 * n - 1, 4 * n - 2)]
    for i in range(n - 1):
        for c in range(4):
            p, q = 4 * i + c, 4 * i + (c + 1) % 4
            T += [(p, p + 4, q + 4), (p, q + 4, q)]
    T = np.array(T)
    if np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() < 0:
        T = T[:, ::-1]
    return V, T


def to_physical(b: Build, prefix: str = "") -> PhysicalModel:
    from ..destruction.sheets import SHEETS
    from ..scene.scene import Breakable, Joint, MetalSheet

    out = PhysicalModel()

    def tup(x) -> tuple:
        return tuple(map(tuple, np.asarray(x).tolist()))

    for k, p in b.panels.items():
        if p["off"]:
            continue
        if p["material"] not in SHEETS:
            raise FieldError(f"{p['name'] or k}: only metal panels bend; {p['material']} is not one of {', '.join(sorted(SHEETS))}")
        spacing = float(np.clip(2.0 * min(b.regions[k].half[:2]) / ACROSS, 0.005, 0.1))
        pts, tris = middle(b, k, spacing)
        M = b.swing(k)
        pts = pts @ M[:3, :3].T + M[:3, 3]
        at = pts.mean(0)
        out.metal_sheets.append(MetalSheet(name=prefix + k, position=tuple(at.tolist()), material=p["material"], thickness=float(p["t"]),
                                           resolution=spacing, shape="mesh", points=tup(pts - at), triangles=tup(tris), welded="none"))
        out.meshes[prefix + k] = (pts, tris)
    for k, r in b.ribs.items():
        V, T = bar(b, k)
        at = V.mean(0)
        out.breakables.append(Breakable(name=prefix + k, position=tuple(at.tolist()), material=r["material"], shape="mesh", points=tup(V - at),
                                        triangles=tup(T), pieces=1))
        out.meshes[prefix + k] = (V, T)
        out.joints.append(Joint(name=f"{prefix}{k}+world", a=prefix + k, b="world", kind="fixed", point=tuple(at.tolist())))
    ribs = list(b.ribs)
    for i, k in enumerate(ribs):  # ribs run through each other at the corners of a frame
        for other in ribs[i + 1:]:
            V = out.meshes[prefix + k][0]
            d = b.solid(other).distance(V)
            j = int(np.argmin(d))
            if d[j] < 0.001:
                out.joints.append(Joint(name=f"{prefix}{k}+{other}", a=prefix + k, b=prefix + other, kind="fixed", point=tuple(V[j].tolist()),
                                        pass_through=True))
    for x in b.a["bolts"]:
        h = b.held[x["id"]]
        behind = [k for k in (*h["under"], *h["ribs"]) if k in b.ribs or not b.panels[k]["off"]]
        if not h["panel"] or not behind or b.panels[h["panel"]]["off"]:
            continue  # it holds nothing: the fit check says so
        for k in behind:
            out.joints.append(Joint(name=f"{prefix}{x['id']}+{k}", a=prefix + h["panel"], b=prefix + k, kind="bolt", fasteners=1,
                                    point=_triple(h["at"]), axis=_triple(h["n"]), break_force=bolt_force(x["size"]),
                                    diameter=0.001 * S.SIZES[x["size"]].d))
    for k, p in b.panels.items():
        if p["hinge"] is None or p["off"]:
            continue
        at, d, _, _ = b.axis(k)
        near = min(b.ribs, key=lambda r: -float(b.regions[r].depth(at[None])[0]), default="")
        held = near and b.regions[near].depth(on_hull(b.hull, at))[0] > 0
        out.waiting.append(Joint(name=f"{prefix}{k}+hinge", a=prefix + k, b=prefix + near if held else "world", kind="hinge",
                                 point=_triple(at), axis=_triple(d), limited=True, lower=-float(p["open"]),
                                 upper=float(p["hinge"]["limit"] - p["open"]), pass_through=True))
    if out.waiting:
        out.notes.append(f"{len(out.waiting)} hinges are ready but not in the scene yet: the metal solver cannot hold a panel by a hinge so far, "
                         "so only its bolts hold it")
    return out
