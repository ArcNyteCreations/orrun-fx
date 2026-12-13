# SPDX-License-Identifier: GPL-3.0-or-later
"""Field to Hardware: a modeled piece (a buckle, a clasp, a sword at a belt) as cloth hardware (docs/FIELD_MODELING.md, F3d).

The cloth solver carries rigid pieces on garments (``scene.Hardware``, shape "mesh"): a closed triangle mesh in
metres in the piece's own frame, placed at a position. A field gives that directly, watertight by construction:

* the mesh is the field's zero surface, outward triangles, with its origin moved to the piece's attach point
  (where it sits on the garment: by default the middle of its back face, +y, as Blender's front view sees it);
* each triangle carries the index of its part's look (``look.LIBRARY`` names, Principled v2), so renders keep
  steel, brass and wood apart on one piece;
* the piece's physical material is the cloth solver's rigid material nearest its parts' (by volume share);
* a light collision copy, the same field meshed again as coarsely as it takes to stay under the triangle
  budget (contact solvers such as ZOZO pay per triangle), still closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mesh import mesh_field, split_quads
from .model import FieldError, FieldModel
from .physical import part_field

# structural material (fields) -> cloth rigid material (cloth/materials.RIGIDS)
_RIGID = {"steel": "steel", "spring_steel": "steel", "sheet_steel": "steel", "cast_iron": "steel",
          "aluminium": "aluminium", "titanium": "titanium", "oak": "wood", "pine": "wood", "timber": "wood"}
ATTACH = ("back", "front", "bottom", "top", "left", "right", "centre")


@dataclass
class HardwareMesh:
    points: np.ndarray  # (n, 3) metres, origin at the attach point
    triangles: np.ndarray  # (m, 3) int, outward
    attach: np.ndarray  # the attach point in the field's (world) coordinates
    looks: list[str]  # look names; material_index points into it
    material_index: np.ndarray  # (m,) int per triangle
    material: str  # cloth rigid material of the whole piece
    collision_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    collision_triangles: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    notes: list[str] = field(default_factory=list)


def _mesh(f: FieldModel, lo, hi, resolution: int):
    pad = 2.0 * float(np.max(hi - lo)) / resolution
    V, Q, _cell, N = mesh_field(f.distance, f.gradient, lo - pad, hi + pad, resolution, lipschitz=f.lipschitz(),
                                normals=True)
    if not len(Q):
        return V, np.zeros((0, 3), np.int64), Q
    return V, np.asarray(split_quads(Q, V, normals=N), np.int64), Q


def attach_point(lo: np.ndarray, hi: np.ndarray, attach) -> np.ndarray:
    """A named point of the bounds (the middle of that face), or an explicit [x, y, z]."""
    c = 0.5 * (lo + hi)
    if not isinstance(attach, str):
        p = np.asarray(attach, float).reshape(-1)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise FieldError("attach must be a side name or a point [x, y, z]")
        return p
    axis = {"back": (1, 1), "front": (1, 0), "top": (2, 1), "bottom": (2, 0), "right": (0, 1), "left": (0, 0)}
    if attach == "centre":
        return c
    if attach not in axis:
        raise FieldError(f"attach must be one of {', '.join(ATTACH)} or a point")
    a, side = axis[attach]
    c[a] = (hi if side else lo)[a]
    return c


def to_hardware(f: FieldModel, *, resolution: int = 128, attach="back", collision_tris: int = 480) -> HardwareMesh:
    from ..destruction.materials import structural

    lo, hi = f.bounds()
    if not np.all(np.isfinite(hi - lo)) or float(np.max(hi - lo)) > 50:
        raise FieldError("the field is endless or larger than 50 m; intersect it with a bounded shape")
    V, T, Q = _mesh(f, lo, hi, resolution)
    if not len(T):
        raise FieldError("the field is empty")
    origin = attach_point(lo, hi, attach)
    notes: list[str] = []
    # looks per triangle, from the part owning each quad's centre (both its triangles)
    _, owner = f.evaluate(V[Q].mean(axis=1))
    owner = np.repeat(owner, 2)
    tags = f.tags
    parts = f.shape_parts()
    shape_look = [(structural(tags[part]["material"]).look or tags[part]["material"]) if part else ""
                  for part in parts]
    cell = float(np.max(hi - lo)) / resolution
    for part in sorted(tags):
        pf = part_field(f, part)
        plo, phi = pf.bounds()
        n = 40  # its deepest inside point on a coarse grid: half its thickness, or less if the grid misses it
        axes = [np.linspace(plo[a], phi[a], n) for a in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        if -float(pf.distance(grid).min()) < cell:
            notes.append(f"part {part!r} is thinner than two cells ({1000 * cell:.1f} mm) and may break up or "
                         "vanish; raise resolution")
    # physical material: the rigid material holding most of the surface's parts
    share: dict[str, float] = {}
    areas = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    for s, part in enumerate(parts):
        if not part:
            continue
        rigid = _RIGID.get(tags[part]["material"])
        if rigid is None:
            notes.append(f"part {part!r}: {tags[part]['material']} has no cloth hardware material; counted as plastic")
            rigid = "plastic"
        share[rigid] = share.get(rigid, 0.0) + float(areas[owner == s].sum())
    material = max(share, key=share.get) if share else "steel"
    if not share:
        notes.append("no Field Material on the piece: steel assumed")
    from ..cloth.materials import RIGIDS

    own = RIGIDS[material].look  # untagged shapes wear the piece's own material's look
    names = [n or own for n in shape_look]
    looks = list(dict.fromkeys(names[k] for k in np.unique(owner)))
    mat_index = np.array([looks.index(n) if n in looks else 0 for n in names], np.int64)[owner]
    # collision copy: coarser until it fits the budget
    cV, cT = V, T
    res = resolution
    while len(cT) > collision_tris and res > 8:
        res = max(8, int(res * 0.7))
        cV, cT, _ = _mesh(f, lo, hi, res)
    if len(cT) > collision_tris:
        notes.append(f"collision copy has {len(cT)} triangles even at {res} cells; the piece has many small features")
    if not len(cT):
        cV, cT = V, T
        notes.append("the collision copy came out empty at its coarse size; using the full mesh")
    return HardwareMesh(points=V - origin, triangles=T, attach=origin, looks=looks, material_index=mat_index,
                        material=material, collision_points=cV - origin, collision_triangles=cT, notes=notes)
