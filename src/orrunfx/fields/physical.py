# SPDX-License-Identifier: GPL-3.0-or-later
"""Field models into simulation objects (docs/FIELD_MODELING.md, F3).

Every part tagged by a Physical Material node becomes one breakable: its own closed mesh, its real material,
and for wood its grain direction in world space. Parts that overlap are settled by stiffness: the stiffer
material keeps the overlap (a steel tang carves its slot in an oak handle), so parts never interpenetrate.
Parts that touch are joined.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .inside import bar_mesh, moved, world_spec
from .mesh import mesh_field, split_quads
from .model import FieldError, FieldModel

THIN = 0.25  # a metal part thinner than this share of its width bends as a shell


@dataclass
class PhysicalModel:
    breakables: list = field(default_factory=list)
    metal_sheets: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    waiting: list = field(default_factory=list)  # joints the solvers cannot hold yet (assembly/physical.py)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # world, per part


def _rotation(deg) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", deg, degrees=True).as_matrix()


def _alone(f: FieldModel, part: str) -> tuple[dict, str]:
    """Recipe nodes and root of the whole model with every union branch that holds none of ``part``'s shapes
    dropped: the part as it sits in the model, with every transform, mirror, array and cut above it."""
    nodes = f.nodes
    owner = dict(zip(f.shapes(), f.shape_parts(), strict=True))
    memo: dict[str, bool] = {}

    def has_mine(k: str) -> bool:
        if k not in memo:
            n = nodes[k]
            kids = list(n.get("children", ())) + ([n["child"]] if "child" in n else [])
            if n["kind"] == "subtract":  # what a cut leaves is the base's: a cutter's shapes hold no material there
                kids = kids[:1]
            if n["kind"] == "band" and n.get("owner"):  # a coat (ice) is its owner shape's, not the part under it
                kids = [n["owner"]]
            memo[k] = owner.get(k) == part if k in owner else any(has_mine(c) for c in kids)
        return memo[k]

    if not has_mine(f.root):
        raise FieldError(f"part {part!r} is not in the model")
    for k, n in nodes.items():
        if n["kind"] == "union" and has_mine(k):
            n["children"] = [c for c in n["children"] if has_mine(c)]
    return nodes, f.root


def part_field(f: FieldModel, part: str) -> FieldModel:
    """The part alone, as it sits in the whole model (cuts made after it still cut it), minus any stiffer part
    that overlaps it."""
    from ..destruction.materials import structural

    tags = f.tags
    if part not in tags:
        raise FieldError(f"no part {part!r}; parts are {sorted(tags)}")
    me = tags[part]
    stiff = structural(me["material"]).youngs
    nodes, root = _alone(f, part)
    cutters = []
    for q, t in sorted(tags.items()):
        if q == part:
            continue
        if (structural(t["material"]).youngs, q) <= (stiff, part):
            continue
        try:
            other, oroot = _alone(f, q)
        except FieldError:
            continue
        # the stiffer part's nodes under a prefix, so they do not clash with this part's pruned copies
        ren = {k: f"{q}::{k}" for k in other}
        for k, n in other.items():
            n = dict(n)
            if "children" in n:
                n["children"] = [ren[c] for c in n["children"]]
            if "child" in n:
                n["child"] = ren[n["child"]]
            nodes[ren[k]] = n
        cutters.append(ren[oroot])
    if cutters:
        nodes[f"{part}::cut"] = {"kind": "subtract", "children": [root, *cutters]}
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


def mid_surface(pf: FieldModel, V: np.ndarray, spacing: float):
    """The middle surface of a thin part and its thickness: a grid in the plane of the part's two longest axes,
    each grid point moved to the middle of the solid along the thin axis (the part must be one layer thick
    along it, as a blade or a plate is). Returns (points world, triangles, thickness median, frame)."""
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V - c, full_matrices=False)
    e1, e2, e3 = vt
    if np.dot(np.cross(e1, e2), e3) < 0:
        e3 = -e3
    loc = (V - c) @ vt.T
    lo, hi = loc.min(0), loc.max(0)
    nu = max(2, int(np.ceil((hi[0] - lo[0]) / spacing)) + 1)
    nv = max(2, int(np.ceil((hi[1] - lo[1]) / spacing)) + 1)
    us, vs = np.linspace(lo[0], hi[0], nu), np.linspace(lo[1], hi[1], nv)
    nw = 48
    ws = np.linspace(lo[2] - spacing, hi[2] + spacing, nw)
    U, W2 = np.meshgrid(us, vs, indexing="ij")
    base = c + U[..., None] * e1 + W2[..., None] * e2  # (nu, nv, 3)
    P = base[:, :, None, :] + ws[None, None, :, None] * e3  # (nu, nv, nw, 3)
    d = pf.distance(P.reshape(-1, 3)).reshape(nu, nv, nw)
    inside = d < 0
    has = inside.any(axis=2)
    # first entry and last exit along the thin axis, refined linearly between samples
    first = np.argmax(inside, axis=2)
    last = nw - 1 - np.argmax(inside[:, :, ::-1], axis=2)

    def cross(i0, i1):
        i0, i1 = np.clip(i0, 0, nw - 1), np.clip(i1, 0, nw - 1)
        d0 = np.take_along_axis(d, i0[..., None], 2)[..., 0]
        d1 = np.take_along_axis(d, i1[..., None], 2)[..., 0]
        t = np.where(np.abs(d1 - d0) > 1e-30, d0 / np.where(d1 == d0, 1, d0 - d1), 0.5)
        return ws[i0] + np.clip(t, 0, 1) * (ws[i1] - ws[i0])

    a = cross(first - 1, first)
    b = cross(last + 1, last)
    mid = 0.5 * (a + b)
    thick = b - a
    vid = -np.ones((nu, nv), np.int64)
    vid[has] = np.arange(int(has.sum()))
    pts = (base + mid[..., None] * e3)[has]
    q = has[:-1, :-1] & has[1:, :-1] & has[1:, 1:] & has[:-1, 1:]
    i, j = np.nonzero(q)
    a0, a1, a2, a3 = vid[i, j], vid[i + 1, j], vid[i + 1, j + 1], vid[i, j + 1]
    tris = np.concatenate([np.stack([a0, a1, a2], 1), np.stack([a0, a2, a3], 1)])
    used = np.unique(tris)
    remap = -np.ones(len(pts), np.int64)
    remap[used] = np.arange(len(used))
    return pts[used], remap[tris], float(np.median(thick[has])), vt


def _two_sided(V: np.ndarray, T: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """The surface with every edge between exactly two triangles. Where a sharp edge runs slantwise through the cells the mesh
    can touch itself along an edge that then has four: each pair with solid between them gets a middle corner of its own there."""
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    key, times = np.unique(e[:, 0] * len(V) + e[:, 1], return_counts=True)
    bad = key[times == 4]
    if not len(bad) or len(bad) > 4000 or (times % 2).any():
        return V, T
    P, F = [np.asarray(V, float)], np.array(T, np.int64)
    n = len(V)
    for a, b in zip((bad // len(V)).tolist(), (bad % len(V)).tolist(), strict=True):
        at = np.flatnonzero((F == a).any(1) & (F == b).any(1))
        along = P[0][b] - P[0][a]
        along = along / max(float(np.linalg.norm(along)), 1e-30)
        side = np.cross(along, np.eye(3)[int(np.argmin(np.abs(along)))])
        side /= np.linalg.norm(side)
        up = np.cross(along, side)
        ahead, back = [], []  # the triangles that run from a to b, and from b to a: (angle about the edge, row, third corner)
        for r in at.tolist():
            f = F[r].tolist()
            c = next(x for x in f if x not in (a, b))
            d = (P[0][c] if c < len(P[0]) else P[c - len(P[0]) + 1]) - P[0][a]
            (ahead if f[(f.index(a) + 1) % 3] == b else back).append((float(np.arctan2(d @ up, d @ side)), r, c))
        if len(ahead) != 2 or len(back) != 2:
            continue
        new = []
        for t0, r0, c0 in back:  # the solid lies from it, turning on, to the next one that runs the other way
            t1, r1, c1 = min(ahead, key=lambda x: (x[0] - t0) % (2 * np.pi))
            ahead.remove((t1, r1, c1))
            third = [P[0][c] if c < len(P[0]) else P[c - len(P[0]) + 1] for c in (c0, c1)]
            middle = 0.5 * (P[0][a] + P[0][b])
            P.append(middle + 1e-3 * (0.5 * (third[0] + third[1]) - middle))
            F[r0], F[r1] = (b, n, c0), (a, n, c1)
            new += [(n, a, c0), (n, b, c1)]
            n += 1
        F = np.concatenate([F, np.array(new, np.int64)])
    return np.concatenate([P[0], np.array(P[1:]).reshape(-1, 3)]), F


def _with_area(V: np.ndarray, T: np.ndarray, cell: float) -> np.ndarray:
    """``V`` with the corners of triangles that came out as a line or a point moved a hundred thousandth of a cell, which gives
    them an area: along the flat sides of a turned box a few always do, however fine the cells."""
    P = np.array(V, float)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    flat = np.linalg.norm(np.cross(b - a, c - a), axis=1) < (1e-6 * cell) * cell
    if flat.any():
        at = np.unique(T[flat])
        P[at] += np.random.default_rng(0).uniform(-1e-5, 1e-5, (len(at), 3)) * cell
    return P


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
        raise FieldError("the field has no parts: wire its pieces through Physical Material nodes first")
    out = PhysicalModel()
    fields: dict[str, FieldModel] = {}
    cells: dict[str, float] = {}
    for part in sorted(tags):
        t = tags[part]
        name = f"{prefix}{part}"
        pf = part_field(f, part)
        lo, hi = pf.bounds()
        if not np.all(np.isfinite(hi - lo)) or float(np.max(hi - lo)) > 500:
            raise FieldError(f"part {part!r} is endless; intersect it with a bounded shape")
        pad = 2.0 * float(np.max(hi - lo)) / resolution
        if "bar" in t:  # rebar or a core (FS5): an exact prism, however thin
            V, T = bar_mesh(f, part)
            Q, cell = T, 2.0 * float(np.max(hi - lo)) / resolution
        else:
            V, Q, cell, N = mesh_field(pf.distance, pf.gradient, lo - pad, hi + pad, resolution,
                                       lipschitz=pf.lipschitz(), normals=True)
        if not len(Q):
            out.skipped.append(name)
            out.notes.append(f"{name}: nothing left of the part (a stiffer part fills it)")
            continue
        if "bar" not in t:
            T = split_quads(Q, V, normals=N)
            V, T = _two_sided(V, T, cell)
            V = _with_area(V, T, cell)
        mat = structural(t["material"])
        centre = V.mean(0)
        ext = np.ptp((V - centre) @ np.linalg.svd(V - centre, full_matrices=False)[2].T, axis=0)
        thin = ext[2] < THIN * ext[1]
        if t["form"] == "shell" or (mat.behaviour == "ductile" and thin):
            sheet = _sheet(name, t, pf, V, cell, ext)
            if sheet is None and t["form"] == "shell":
                out.skipped.append(name)
                out.notes.append(f"{name}: only metals (steel, spring steel, sheet steel, aluminum, titanium) "
                                 "bend as shells so far; skipped")
                continue
            if sheet is not None:
                out.metal_sheets.append(sheet)
                out.notes.append(f"{name}: bends as a {sheet.thickness * 1000:.1f} mm metal shell; solid bodies that "
                                 "hit it can still bounce off too hard (two-way contact comes next)")
                out.meshes[name] = (V, T)
                fields[name] = pf
                cells[name] = cell
                continue
        breaks = mat.behaviour in ("brittle", "splinter", "crumble")
        spec = world_spec(f, part)
        if spec is not None:  # in the breakable's own coordinates (it sits at the centre, unturned)
            spec = moved(spec, np.eye(3), -centre)
        b = Breakable(name=name, position=tuple(float(x) for x in centre), material=t["material"], shape="mesh",
                      points=tuple(map(tuple, (V - centre).tolist())), triangles=tuple(map(tuple, T.tolist())),
                      pieces=int(pieces) if breaks else 1,
                      grain=tuple(float(x) for x in _grain_world(f, part, V)) if mat.behaviour == "splinter"
                      else None, inside=json.dumps(spec) if spec is not None else "")
        try:
            check(b)
        except ValueError as e:
            raise FieldError(f"part {part!r}: {e}; raise the resolution so thin walls are two cells wide") from None
        out.breakables.append(b)
        out.meshes[name] = (V, T)
        fields[name] = pf
        cells[name] = cell
    _weld_sheets(out, fields, cells)
    if joint != "none":
        names = sorted(b.name for b in out.breakables)  # sheets are held instead (see _weld_sheets)
        by_name = {b.name: b for b in out.breakables}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                tol = 1.5 * max(cells[a], cells[b])
                Va = out.meshes[a][0]
                if np.min(np.abs(fields[b].distance(Va))) > tol:
                    continue
                bar = _bar_joint(tags, prefix, by_name, a, b)
                if bar is not None:
                    out.joints.append(bar)
                    continue
                j = Joint(name=f"{a}+{b.removeprefix(prefix)}", a=a, b=b, kind=joint, break_force=joint_strength)
                out.joints.append(j)
    return out


def _bar_joint(tags: dict, prefix: str, by_name: dict, a: str, b: str):
    """A rebar or core and the part it is cast in: held along the whole bar by the bond of ribbed bars (fib
    Model Code 2010) over the bar's surface, with a bond point at least every half piece, so every broken piece
    the bar runs through hangs on it until its share of the bond lets go."""
    from ..destruction.materials import structural
    from ..scene.scene import Joint
    from .inside import bond_stress

    ta, tb = tags[a.removeprefix(prefix)], tags[b.removeprefix(prefix)]
    if ("bar" in ta) == ("bar" in tb):
        return None
    bar, host = (a, b) if "bar" in ta else (b, a)
    info = (ta if bar == a else tb)["bar"]
    if host.removeprefix(prefix) not in info.get("hosts", ()):  # touching a part it was not cast into
        return None
    hb = by_name[host]
    piece = (float(np.prod(np.ptp(np.asarray(hb.points), axis=0))) / max(hb.pieces, 1)) ** (1 / 3)
    strength = bond_stress(structural(hb.material).compressive) * np.pi * info["diameter"] * info["length"]
    return Joint(name=f"{bar}+{host.removeprefix(prefix)}", a=host, b=bar, kind="fixed", break_force=float(strength),
                 spacing=float(max(0.5 * piece, 1e-3)))


def _sheet(name: str, tag: dict, pf: FieldModel, V: np.ndarray, cell: float, ext: np.ndarray):
    """A metal shell from a thin part's mid-surface, or None if its material cannot bend as a sheet."""
    from ..destruction.sheets import SHEETS
    from ..scene.scene import MetalSheet

    if tag["material"] not in SHEETS:
        return None
    # about four points across a narrow part (a blade), up to 8 along a wide one; the solver's passes reach
    # across fewer rows, which keeps long parts as stiff as they are
    spacing = float(np.clip(ext[1] / 3.0, 0.005, max(ext[0] / 8.0, 0.005)))
    pts, tris, thick, _frame = mid_surface(pf, V, spacing)
    if tag["form"] == "shell" and tag["thickness"] > 0:
        thick = tag["thickness"]
    centre = pts.mean(0)
    return MetalSheet(name=name, position=tuple(float(x) for x in centre), material=tag["material"],
                      thickness=float(np.clip(thick, 1e-4, 0.05)), resolution=float(max(spacing, 0.005)),
                      shape="mesh", points=tuple(map(tuple, (pts - centre).tolist())),
                      triangles=tuple(map(tuple, tris.tolist())), welded="none")


def _weld_sheets(out: PhysicalModel, fields: dict, cells: dict) -> None:
    """Hold a sheet where it runs into another part (a tang inside its grip). Until joints reach across solvers,
    the held points stay where they are in the world."""
    from dataclasses import replace

    for k, sh in enumerate(out.metal_sheets):
        pts = np.asarray(sh.points) + np.asarray(sh.position)
        held = np.zeros(len(pts), bool)
        for other, pf in fields.items():
            if other == sh.name:
                continue
            held |= pf.distance(pts) < 1.5 * max(cells[other], cells[sh.name])
        if held.any():
            out.metal_sheets[k] = replace(sh, weld_points=tuple(int(i) for i in np.nonzero(held)[0]))
            out.notes.append(f"{sh.name}: held in place where it meets other parts ({int(held.sum())} points); "
                             "joints between a shell and solid parts come next")
