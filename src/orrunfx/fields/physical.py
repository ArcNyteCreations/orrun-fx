# SPDX-License-Identifier: GPL-3.0-or-later
"""Field models into simulation objects (docs/FIELD_MODELING.md, F3).

Every part tagged by a Field Material node becomes one breakable: its own closed mesh, its real material,
and for wood its grain direction in world space. Parts that overlap are settled by stiffness: the stiffer
material keeps the overlap (a steel tang carves its slot in an oak handle), so parts never interpenetrate.
Parts that touch are joined.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mesh import mesh_field, split_quads
from .model import FieldError, FieldModel


@dataclass
class PhysicalModel:
    breakables: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # world, per part


def _rotation(deg) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", deg, degrees=True).as_matrix()


def part_field(f: FieldModel, part: str) -> FieldModel:
    """The part alone: its own shapes as they are in the whole model (cuts made after it still cut it), minus
    any stiffer part that overlaps it."""
    from ..destruction.materials import structural

    tags = f.tags
    if part not in tags:
        raise FieldError(f"no part {part!r}; parts are {sorted(tags)}")
    nodes = f.nodes
    me = tags[part]
    stiff = structural(me["material"]).youngs
    mine = f.subtree(me["root"])
    cutters = []
    for q, t in sorted(tags.items()):
        if q == part or t["root"] in mine:
            continue
        sq = structural(t["material"]).youngs
        if (sq, q) > (stiff, part):
            cutters.append(t["root"])
    key = f"{part}::part"
    nodes[key] = {"kind": "intersect", "children": [f.root, me["root"]]} if me["root"] != f.root else {
        "kind": "union", "children": [f.root]}
    root = key
    if cutters:
        nodes[f"{part}::cut"] = {"kind": "subtract", "children": [key, *cutters]}
        root = f"{part}::cut"
    return FieldModel(nodes, root)


def _grain_world(f: FieldModel, part: str, V: np.ndarray) -> np.ndarray:
    """The tag's grain turned by the part's own rotation, or the mesh's longest axis when unset."""
    t = f.tags[part]
    g = np.asarray(t["grain"], float)
    if np.linalg.norm(g) < 1e-9:
        c = V - V.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        g = vt[0]
    else:
        rot = (f.nodes[t["root"]].get("transform") or {}).get("rotate")
        if rot is not None:
            g = _rotation(rot) @ g
    g = g / np.linalg.norm(g)
    return g * (1.0 if g[np.argmax(np.abs(g))] > 0 else -1.0)


def to_physical(f: FieldModel, *, prefix: str = "", resolution: int = 80, pieces: int = 24,
                joint: str = "fixed", joint_strength: float = 0.0) -> PhysicalModel:
    """Breakables (one per tagged part) and joints between parts that touch. ``pieces`` is for parts that break
    (brittle, splintering, crumbling materials); metal parts stay whole for now (they bend in a later phase).
    ``joint`` is the joint kind ("none" for none); ``joint_strength`` its break force in N (0 never breaks)."""
    from ..destruction.build import check
    from ..destruction.materials import structural
    from ..scene.scene import Breakable, Joint

    tags = f.tags
    if not tags:
        raise FieldError("the field has no parts: wire its pieces through Field Material nodes first")
    out = PhysicalModel()
    fields: dict[str, FieldModel] = {}
    cells: dict[str, float] = {}
    for part in sorted(tags):
        t = tags[part]
        name = f"{prefix}{part}"
        if t["form"] == "shell":
            out.skipped.append(name)
            out.notes.append(f"{name}: shell parts bend as metal shells in a later phase; skipped for now")
            continue
        pf = part_field(f, part)
        lo, hi = pf.bounds()
        if not np.all(np.isfinite(hi - lo)) or float(np.max(hi - lo)) > 500:
            raise FieldError(f"part {part!r} is endless; intersect it with a bounded shape")
        pad = 2.0 * float(np.max(hi - lo)) / resolution
        V, Q, cell, N = mesh_field(pf.distance, pf.gradient, lo - pad, hi + pad, resolution,
                                   lipschitz=pf.lipschitz(), normals=True)
        if not len(Q):
            out.skipped.append(name)
            out.notes.append(f"{name}: nothing left of the part (a stiffer part fills it)")
            continue
        T = split_quads(Q, V, normals=N)
        mat = structural(t["material"])
        centre = V.mean(0)
        breaks = mat.behaviour in ("brittle", "splinter", "crumble")
        b = Breakable(name=name, position=tuple(float(x) for x in centre), material=t["material"], shape="mesh",
                      points=tuple(map(tuple, (V - centre).tolist())), triangles=tuple(map(tuple, T.tolist())),
                      pieces=int(pieces) if breaks else 1,
                      grain=tuple(float(x) for x in _grain_world(f, part, V)) if mat.behaviour == "splinter"
                      else None)
        try:
            check(b)
        except ValueError as e:
            raise FieldError(f"part {part!r}: {e}; raise the resolution so thin walls are two cells wide") from None
        out.breakables.append(b)
        out.meshes[name] = (V, T)
        fields[name] = pf
        cells[name] = cell
    if joint != "none":
        names = sorted(fields)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                tol = 1.5 * max(cells[a], cells[b])
                Va = out.meshes[a][0]
                if np.min(np.abs(fields[b].distance(Va))) > tol:
                    continue
                j = Joint(name=f"{a}+{b.removeprefix(prefix)}", a=a, b=b, kind=joint, break_force=joint_strength)
                out.joints.append(j)
    return out
