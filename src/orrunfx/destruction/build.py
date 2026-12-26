# SPDX-License-Identifier: GPL-3.0-or-later
"""Turns a scene's Breakable objects into rigid pieces and glue bonds for the rigid solver."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..scene.scene import Breakable
from . import cracks, fissure
from . import fracture as F
from .bonds import Bond, KIND_GLUE
from .materials import StructuralMaterial, structural

SHAPES = ("box", "mesh")


def _rotation(deg) -> np.ndarray:
    rx, ry, rz = np.radians(np.asarray(deg, dtype=float))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx  # XYZ Euler: x first


def local_mesh(br: Breakable) -> tuple[np.ndarray, np.ndarray]:
    """The solid in its own coordinates (metres)."""
    if br.shape == "box":
        return F.box_mesh(br.half_extents)
    if br.shape != "mesh":
        raise ValueError(f"breakable {br.name!r}: shape must be one of {SHAPES}")
    from ..cloth.hardware import closed_surface, read_mesh

    if br.source:
        v, f = read_mesh(br.source, br.prim)
    else:
        v, f = np.asarray(br.points, dtype=float), np.asarray(br.triangles, dtype=np.int64)
    if len(v) < 4 or len(f) < 4:
        raise ValueError(f"breakable {br.name!r}: a mesh needs a closed surface (points and triangles)")
    v, f = closed_surface(np.asarray(v, dtype=float) * br.scale, f, br.name)
    return np.asarray(v, dtype=float), np.asarray(f, dtype=np.int64)


def world_mesh(br: Breakable) -> tuple[np.ndarray, np.ndarray]:
    v, f = local_mesh(br)
    return v @ _rotation(br.rotation).T + np.asarray(br.position, dtype=float), f


def material_of(br: Breakable) -> StructuralMaterial:
    m = structural(br.material)
    return structural(br.material, density=br.density) if br.density else m


def inside_of(br: Breakable) -> dict | None:
    """The breakable's inner pattern (rings, layers) in the world, or None."""
    if not br.inside:
        return None
    from ..fields.inside import moved, parse

    return moved(parse(br.inside), _rotation(br.rotation), np.asarray(br.position, float))


def spots_of(br: Breakable) -> list[dict]:
    """The breakable's weak and strong places (``Breakable.spots``), checked."""
    if not br.spots:
        return []
    try:
        rows = json.loads(br.spots)
        out: list[dict[str, Any]] = [{"at": tuple(float(c) for c in r["at"]), "radius": float(r["radius"]), "strength": float(r.get("strength", 1.0)),
                "pieces": int(r.get("pieces", 0))} for r in rows]
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f'spots is a list like [{{"at": [x, y, z], "radius": 0.2, "strength": 0.3, "pieces": 10}}]: {e}') from None
    for r in out:
        if len(r["at"]) != 3 or not r["radius"] > 0 or not r["strength"] > 0 or not 0 <= r["pieces"] <= 2000:
            raise ValueError("spots: at is a point, radius and strength are above 0, pieces from 0 to 2000")
    return out


def _spot_seeds(br: Breakable) -> tuple | None:
    """Centres of the further pieces the spots ask for, crowded towards each one's middle."""
    rng = np.random.default_rng((int(br.seed), 0x5207))
    out = []
    for r in spots_of(br):
        d = rng.normal(size=(r["pieces"], 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        out += (np.array(r["at"]) + d * r["radius"] * rng.random((r["pieces"], 1)) ** 0.5).tolist()
    return tuple(map(tuple, out)) or None


def places_moved(br: Breakable, move, scale: float = 1.0) -> Breakable:
    """``br`` with its spots, its drawn cracks and its fissure's path, which are places in the world, scaled about the origin and moved. (What
    can't be read stays: whoever builds it says what is wrong.)"""
    def pt(p):
        return [round(float(c) * scale + float(m), 6) for c, m in zip(p, move, strict=True)]

    new: dict[str, Any] = {}
    try:
        if br.spots:
            new["spots"] = json.dumps([{**r, "at": pt(r["at"]), "radius": r["radius"] * scale} for r in json.loads(br.spots)])
        f = fissure.parse(br.fissure)
        if f is not None:
            sizes = {k: getattr(f, k) * scale for k in ("speed", "width", "reach", "depth", "lift", "burst")}
            new["fissure"] = fissure.text(replace(f, path=tuple(tuple(pt(p)) for p in f.path), **sizes))
        c = cracks.parse(br.cracks)
        if c is not None and scale != 1.0:  # these are in its own coordinates: they only grow with it
            own = tuple(tuple(tuple(x * scale for x in p) for p in q) for q in c.lines)
            new["cracks"] = cracks.text(replace(c, lines=own, size=c.size * scale))
    except (KeyError, TypeError, ValueError):
        return br
    return replace(br, **new) if new else br


def cracks_of(br: Breakable) -> cracks.Cracks | None:
    """The cracks drawn on the breakable, in the world."""
    c = cracks.parse(br.cracks)
    if c is None:
        return None
    r, at = _rotation(br.rotation), np.asarray(br.position, float)
    return replace(c, lines=tuple(tuple(map(tuple, (np.array(q) @ r.T + at).tolist())) for q in c.lines))


def spot_strength(spots: list, p) -> float:
    """What the spots make of the strength at ``p``: a spot's own number in its middle, fading to 1 at its radius."""
    k = 1.0
    for r in spots:
        d = float(np.linalg.norm(np.asarray(p) - r["at"])) / r["radius"]
        if d < 1.0:
            t = min(1.0, 2.0 * (1.0 - d))
            k *= r["strength"] ** (t * t * (3.0 - 2.0 * t))
    return k


def _path_seeds(br: Breakable) -> tuple | None:
    f = fissure.parse(br.fissure)
    if f is None:
        return None
    v, _ = world_mesh(br)
    return tuple(map(tuple, fissure.seeds(f, br.seed, v.min(0), v.max(0)).tolist()))


def settings_of(br: Breakable) -> F.FractureSettings:
    m = material_of(br)
    spec = inside_of(br)
    rings = tuple([*spec["origin"], *spec["axis"], spec["spacing"]]) if spec and spec["kind"] == "rings" else None
    drawn = cracks_of(br)
    return F.FractureSettings(rings=rings, lines=None if drawn is None else drawn.lines, line_size=None if drawn is None else drawn.size or None, seeds=_path_seeds(br), more=_spot_seeds(br), pieces=int(br.pieces), style=br.style, seed=int(br.seed),
                              anisotropy=m.fibre, fibre=m.fibre,
                              impact=None if br.impact is None else tuple(float(x) for x in br.impact),
                              impact_focus=float(br.impact_focus),
                              grain=None if br.grain is None else tuple(float(x) for x in br.grain),
                              detail=float(br.detail))


def check(br: Breakable) -> None:
    """Refuse a breakable that cannot be built, with the reason (before any simulation starts)."""
    material_of(br)
    if br.style not in F.STYLES:
        raise ValueError(f"breakable {br.name!r}: style must be one of {list(F.STYLES)}")
    if br.shape not in SHAPES:
        raise ValueError(f"breakable {br.name!r}: shape must be one of {list(SHAPES)}")
    if not 1 <= int(br.pieces) <= 50000:
        raise ValueError(f"breakable {br.name!r}: pieces must be from 1 to 50000")
    if br.shape == "box" and min(br.half_extents) <= 0:
        raise ValueError(f"breakable {br.name!r}: half_extents must be positive")
    if br.strength <= 0:
        raise ValueError(f"breakable {br.name!r}: strength must be positive")
    if not 0 <= br.detail <= 0.5:
        raise ValueError(f"breakable {br.name!r}: detail must be from 0 to 0.5")
    if br.shape == "mesh":
        local_mesh(br)
    try:
        spots_of(br)
        fissure.parse(br.fissure)
        cracks.parse(br.cracks)
    except ValueError as e:
        raise ValueError(f"breakable {br.name!r}: {e}") from None
    if br.inside:
        from ..fields.inside import parse
        from ..fields.model import FieldError

        try:
            parse(br.inside)
        except FieldError as e:
            raise ValueError(f"breakable {br.name!r}: {e}") from None


def break_up(br: Breakable) -> F.Fracture:
    v, f = world_mesh(br)
    return F.fracture_cached(v, f, material_of(br).style, settings_of(br))


@dataclass
class BuiltBreakable:
    name: str
    first_body: int
    fracture: F.Fracture
    material: StructuralMaterial
    bonds: range  # indices into the solver's bond list


# Rings guide wood cracks (FS5): a crack on a plane through the pith (a radial split, as logs check) and one
# along a ring boundary (a ring shake, through the weak earlywood) open before others across the grain. Look
# calibration, not measured: tension across the grain differs by direction by tens of percent in tables.
RADIAL_SPLIT = 0.8
RING_SHAKE = 0.6


def _ring_weakness(rings: dict, fc) -> float:
    o, a = np.asarray(rings["origin"], float), np.asarray(rings["axis"], float)
    a = a / np.linalg.norm(a)
    d = np.asarray(fc.centre, float) - o
    radial = d - (d @ a) * a
    rl = float(np.linalg.norm(radial))
    if rl < 1e-9:
        return 1.0
    rhat = radial / rl
    that = np.cross(a, rhat)
    n = np.asarray(fc.normal, float)
    k = 1.0
    if float(n @ that) ** 2 > 0.75:  # the crack plane holds the pith's axis and the ray to it
        k = RADIAL_SPLIT
    elif float(n @ rhat) ** 2 > 0.75:  # the crack runs round the pith: weak where it is on a ring boundary
        x = rl / float(rings["spacing"])
        if abs(x - round(x)) < 0.25:
            k = RING_SHAKE
    return k


def bonds_for(br: Breakable, fr: F.Fracture, first_body: int, floor_z: float | None) -> list[Bond]:
    """Glue between touching pieces, and between the ground and the pieces resting on it."""
    if not br.glue:
        return []
    m = material_of(br)
    k = float(br.strength)
    out = []
    size = (fr.volume / max(len(fr.pieces), 1)) ** (1 / 3)  # bond length: about a piece across
    grain = None
    if br.grain is not None and m.cross_grain < 1.0 and np.linalg.norm(br.grain) > 0:
        grain = np.asarray(br.grain, float) / np.linalg.norm(br.grain)
    spec = inside_of(br)
    rings = spec if spec is not None and spec["kind"] == "rings" and m.cross_grain < 1.0 else None
    spots = spots_of(br)
    drawn = cracks_of(br)
    weak = None
    if drawn is not None:
        v, f = world_mesh(br)
        weak = cracks.Weak(drawn, v, f, drawn.size or 0.5 * cracks.usual_size(v, f, fr.volume, int(br.pieces)))
    whole = k
    for fc in fr.facets:
        a = fc.area
        k = whole * spot_strength(spots, fc.centre) if spots else whole
        if weak is not None:
            k *= weak.at(fc.centre, fc.normal)
        pull, slide = 1.0, 1.0
        if rings is not None:
            pull = _ring_weakness(rings, fc)
        if grain is not None:
            # wood: a crack whose face runs along the fibres (normal across the grain) splits them apart at
            # cross_grain of the strength; one across the fibres snaps them, at full strength, and its faces
            # slide past each other only by tearing fibres (2.5 times the along-grain shear)
            c = float(np.dot(fc.normal, grain)) ** 2
            pull *= m.cross_grain + (1.0 - m.cross_grain) * c
            slide = 1.0 + 1.5 * c
        out.append(Bond(first_body + fc.a, first_body + fc.b, fc.centre, fc.normal,
                        tension=m.tensile * a * k * pull, compression=m.compressive * a * k,
                        shear=m.shear * a * k * slide, torque=m.tensile * a ** 1.5 / 6.0 * k * pull,
                        kind=KIND_GLUE, group=br.name, material_stiffness=m.youngs * a / size, area=a,
                        give=br.bend * size, lever=0.5 * a**0.5, softens=True))
    if br.anchored and floor_z is not None and not br.fissure:
        tol = 1e-3 + 1e-4 * fr.volume ** (1 / 3)
        for p in fr.pieces:
            v = p.vertices + p.centre
            f = p.faces
            nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            area2 = np.linalg.norm(nrm, axis=1)
            down = (nrm[:, 2] < -0.99 * area2) & (np.abs(v[f].mean(axis=1)[:, 2] - floor_z) < tol)
            if not down.any():
                continue
            a = float(0.5 * area2[down].sum())
            cen = (v[f[down]].mean(axis=1) * (0.5 * area2[down])[:, None]).sum(axis=0) / max(a, 1e-30)
            k = whole * spot_strength(spots, cen) if spots else whole
            out.append(Bond(first_body + p.index, -1, cen, np.array([0.0, 0.0, -1.0]),
                            tension=m.tensile * a * k, compression=m.compressive * a * k, shear=m.shear * a * k,
                            torque=m.tensile * a ** 1.5 / 6.0 * k, kind=KIND_GLUE, group=br.name,
                            material_stiffness=m.youngs * a / (0.5 * size), area=a, give=br.bend * size,
                            lever=0.5 * a**0.5, softens=True))
    return out


@dataclass
class Pit:
    """The hole in the floor under ground that a crack runs through: the outlines (N, 2) of what lies in it, seen from
    above, its bottom and the floor's height."""

    outlines: list[np.ndarray]
    bottom: float
    floor: float

    def rim(self, centre, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """The floor round it, ``reach`` each way from ``centre``: points (N, 2) and triangles (M, 3), facing up."""
        import manifold3d as m3

        c = np.asarray(centre, float)[:2]
        square = m3.CrossSection([c + reach * np.array(k, float) for k in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        left = square
        for o in self.outlines:
            left = left - m3.CrossSection([o])
        loops = left.to_polygons()
        return np.concatenate(loops), np.asarray(m3.triangulate(loops), np.int64).reshape(-1, 3)


def _outline(p: np.ndarray) -> np.ndarray:
    """The convex outline of points seen from above, counter-clockwise."""
    from scipy.spatial import ConvexHull

    return p[ConvexHull(p[:, :2]).vertices, :2]


def pit_of(scene) -> Pit | None:
    """The hole the scene's fissured ground lies in, or None."""
    if scene.tank is not None:
        return None
    floor = floor_height(scene)
    outlines, bottom = [], floor
    for br in scene.breakables:
        f = fissure.parse(br.fissure)
        if f is None or br.solver != "rigid":
            continue
        v, _ = world_mesh(br)
        low = float(v[:, 2].min()) - f.pit
        if low < floor:
            outlines.append(_outline(v))
            bottom = min(bottom, low)
    return Pit(outlines, bottom, floor) if outlines else None


def floor_height(scene) -> float:
    return float(scene.tank.lo[2]) if scene.tank is not None else scene.ground_height()
