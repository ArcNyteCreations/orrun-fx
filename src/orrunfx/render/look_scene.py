# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry with looks made of nodes, as things in an orrunrender Scene: which attributes a look needs on each mesh, what it
knows of the object, the camera and the lamps, and the plain material the other views show in its place."""

from __future__ import annotations

import math
import zlib

import numpy as np

from ..core import nodegraph as _G  # noqa: F401  (first: the node modules load through it)
from ..core import looks as L
from ..core import value_use as U
from ..core import values as V
from ..core.look_nodes import looks_on
from ..core.values import Value
from . import look_code

LOOK = L.ATTR
HOLE = "__hole__"  # the extra picture that says where Holdout cuts the alpha (orrun.extra_passes)
VOXELS = 96  # a filled shape is this many voxels long
MADE = ("sh_pointiness", "sh_island", "sh_tangent", "sh_tangent_sign")  # worked out here, from the mesh


def wanted(s: L.Shader) -> set[str]:
    vals = [x.weight for x in s.lobes] + [v for x in s.lobes for v in x.has.values()] + [v for v in (s.emit, s.through, s.hole) if v is not None]
    vals += list(s.outs.values())
    return {k[:-4] if k.endswith(("__du", "__dv")) else k for k in V.attrs_of(vals)}


def corner_triangles(g) -> tuple[np.ndarray, np.ndarray]:
    """Fan triangles as corner numbers, in the order of ``Geometry.triangles``, and the face of each."""
    tris, owner = [], []
    sizes = np.diff(g.prim_start)
    for k in np.unique(sizes[(sizes >= 3) & g.prim_closed]) if len(sizes) else ():
        prims = np.nonzero((sizes == k) & g.prim_closed)[0]
        first = g.prim_start[prims]
        for j in range(1, k - 1):
            tris.append(np.stack([first, first + j, first + j + 1], 1))
            owner.append(prims)
    if not tris:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    return np.concatenate(tris), np.concatenate(owner)


def pointiness(P: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """How pointed each vertex is, as Cycles has it (blender/mesh.cpp): 0.5 flat, more on edges, less in dents."""
    n = len(P)
    _, same = np.unique(P, axis=0, return_inverse=True)
    same = same.reshape(-1)
    m = int(np.max(same)) + 1 if n else 0
    first = np.zeros(m, np.int64)
    first[same] = np.arange(n)
    Q, t = P[first], same[tris]
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    fn = np.cross(Q[t[:, 1]] - Q[t[:, 0]], Q[t[:, 2]] - Q[t[:, 0]])
    N = U.unit(np.column_stack([np.bincount(t.ravel(), np.repeat(fn[:, k], 3), m) for k in range(3)]))
    d = U.unit(Q[e[:, 0]] - Q[e[:, 1]], (0.0, 0.0, 0.0))
    acc = np.column_stack([np.bincount(e[:, 0], d[:, k], m) - np.bincount(e[:, 1], d[:, k], m) for k in range(3)])
    count = np.bincount(e.ravel(), minlength=m)
    raw = np.where(count > 0, np.arccos(np.clip(np.einsum("ij,ij->i", N, acc / np.maximum(count, 1)[:, None]), -1.0, 1.0)) / math.pi, 0.0)
    both = np.bincount(e[:, 0], raw[e[:, 1]], m) + np.bincount(e[:, 1], raw[e[:, 0]], m)  # blurred by one ring
    return 1.0 - ((raw + both) / (count + 1))[same] if n else np.zeros(0)


def islands(n: int, tris: np.ndarray) -> np.ndarray:
    """A random number for each loose part."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    i = np.concatenate([tris[:, 0], tris[:, 1]])
    j = np.concatenate([tris[:, 1], tris[:, 2]])
    _, part = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), (n, n)), directed=False)
    return np.array([zlib.crc32(b"%d" % k) / 0xFFFFFFFF for k in range(int(part.max()) + 1 if n else 0)])[part] if n else np.zeros(0)


def uv_tangents(P: np.ndarray, uv: np.ndarray, tris: np.ndarray, N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The way u grows along the surface at each vertex, and whether the map is mirrored there (1 or -1)."""
    a, b, c = tris.T
    e1, e2 = P[b] - P[a], P[c] - P[a]
    u1, u2 = uv[b] - uv[a], uv[c] - uv[a]
    det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]
    sign = np.where(det < 0, -1.0, 1.0)
    t = (e1 * u2[:, 1:2] - e2 * u1[:, 1:2]) * sign[:, None]
    n = len(P)
    T = np.column_stack([np.bincount(tris.ravel(), np.repeat(t[:, k], 3), n) for k in range(3)])
    s = np.bincount(tris.ravel(), np.repeat(sign, 3), n)
    T -= N * np.einsum("ij,ij->i", T, N)[:, None]
    return U.unit(T, (1.0, 0.0, 0.0)), np.where(s < 0, -1.0, 1.0)


def _by_point(geo, need: set) -> bool:
    """Whether everything a look reads is the same at every corner of a point."""
    if need & set(MADE) or geo.has_attrib("vertex", "N"):
        return False
    for k in need:
        for c in ("vertex", "point", "prim"):  # in the order a corner looks for it
            if geo.has_attrib(c, k) or k in geo.groups.get(c, {}):
                if c != "point":
                    return False
                break
    return True


def meshes(name: str, geo) -> list:
    """The surfaces of ``geo`` as orrun.MeshItems, one for each material and look. Faces with no look of their own go
    through orrun._by_material: the scene's materials, or an imported file's."""
    from ..core.effects import effect_prims
    from .orrun import MeshItem, _by_material

    corners, prim = corner_triangles(geo)
    fx = effect_prims(geo)
    if len(corners) and fx.any():
        corners, prim = corners[~fx[prim]], prim[~fx[prim]]
    if not len(corners):
        return []
    text = looks_on(geo)
    n = geo.count("prim")
    (mats, a), (keys, b) = (named(geo.read("prim", k)) if geo.has_attrib("prim", k) else ([""], np.zeros(n, np.int64)) for k in ("material", LOOK))
    both, which = np.unique(a * len(keys) + b, return_inverse=True)
    pair = [(mats[i // len(keys)], keys[i % len(keys)]) for i in both]
    order = sorted(range(len(pair)), key=pair.__getitem__)  # (by name, whichever comes first in the geometry)
    pair, which = [pair[i] for i in order], np.argsort(order)[which.reshape(-1)]
    P, vp, out = np.asarray(geo.P, float), geo.vertex_point, []
    for k, (m, key) in enumerate(pair):
        c = corners[which.reshape(-1)[prim] == k]
        if not len(c):
            continue
        label = f"{name}.{m}" if m else name
        if key not in text:
            continue
        s, _more = L.load(text[key])
        attrs = {}
        need = wanted(s) - set(look_code.SEEN)
        welded = _by_point(geo, need)
        # each corner on its own where an attribute may differ across an edge; else its point, which a plant's thousands of
        # triangles share
        used, tris = np.unique(vp[c] if welded else c, return_inverse=True)
        cls = "point" if welded else "vertex"
        at = used if welded else vp[used]  # the point of each
        here = U.Here(geo, cls)
        for a in sorted(need - set(MADE)):
            v = here.find(a)
            if v is not None:
                v = np.asarray(v, float)[used]
                attrs[a] = np.clip(v, 0.0, None) ** 2.2 if a == "Cd" else v  # painted colours are as a screen shows them
        if geo.has_attrib("point", "N") or geo.has_attrib("vertex", "N"):
            attrs["N"] = U.normals(geo, cls)[used]
        tris = tris.reshape(-1, 3)
        if "sh_pointiness" in need:
            attrs["sh_pointiness"] = pointiness(P, vp[c])[at]
        if "sh_island" in need:
            attrs["sh_island"] = islands(len(P), vp[c])[at]
        uv = here.find("uv")
        if uv is not None and need & {"sh_tangent", "sh_tangent_sign"}:
            attrs["sh_tangent"], attrs["sh_tangent_sign"] = uv_tangents(P[at], np.asarray(uv, float)[used], tris, U.normals(geo, cls)[used])
        fast = np.asarray(geo.read("point", "velocity"), float)[at] if geo.has_attrib("point", "velocity") else None
        out.append(MeshItem(f"{label}.{key[:6]}", P[at], tris, m or "plastic", look=text[key], attrs=attrs, speed=fast))
    bare = np.array([key not in text for _m, key in pair])[which.reshape(-1)[prim]]
    if bare.any():
        out += _by_material(name, P, vp[corners[bare]], geo, prim[bare])
    return out


def named(names) -> tuple[list[str], np.ndarray]:
    """(the different names, which one each row has), quick for the long runs of one name that geometry comes in."""
    a = np.asarray(names, object).reshape(-1)
    if not len(a):
        return [], np.zeros(0, np.int64)
    cut = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1]
    seen: dict[str, int] = {}
    of = np.array([seen.setdefault(str(x), len(seen)) for x in a[cut]], np.int64)
    return list(seen), np.repeat(of, np.diff(np.r_[cut, len(a)]))


def shown_colours(geo, most: int = 256, given: dict | None = None) -> dict[str, tuple]:
    """{look: its display colour} for views that draw a surface in one colour: the mean over some of its corners.
    ``given``: {attribute: one value} for what the geometry does not say itself (a copy's own tone)."""
    rows = {k: np.asarray(v, float)[None] for k, v in (given or {}).items()}
    return {k: tuple(float(x) for x in c[0]) for k, c in copies_colours(geo, rows, 1, most).items()}


def copies_colours(geo, given: dict, count: int, most: int = 256) -> dict[str, np.ndarray]:
    """:func:`shown_colours` for ``count`` copies at once, a row each. ``given``: {attribute: a value a copy}."""
    out = {}
    names, which = named(geo.read("prim", LOOK))
    which = which[geo.vertex_prim()]
    here = U.Here(geo, "vertex")
    for key, text in looks_on(geo).items():
        at = np.flatnonzero(which == names.index(key)) if key in names else ()
        if not len(at):
            continue
        at = at[:: max(1, len(at) // most)]
        try:
            v = L.seen_colour(L.load(text)[0])
            env = {}
            for k in V.attrs_of([v]):
                if (a := here.find(k)) is not None:
                    env[k] = np.tile(a[at], (count,) + (1,) * (a.ndim - 1))
                elif k in given:
                    env[k] = np.repeat(given[k], len(at), axis=0)
            if "Cd" in env:
                env["Cd"] = np.clip(env["Cd"], 0.0, None) ** 2.2
            c = V.evaluate([v], count * len(at), env)[0]
        except (V.ValueError_, KeyError):  # a look from a newer version: the display colour
            continue
        c = np.nan_to_num(np.asarray(c, float)).reshape(count, len(at), -1).mean(1)
        out[key] = np.clip(c, 0.0, 1.0) ** (1.0 / 2.2)
    return out


# -- into a scene -----------------------------------------------------------------------------------------------------------------
def lamp_rows(scene) -> tuple[list, dict]:
    """The scene's lamps for matgraph.slang mg_lamp, and the values Lamp Info reads."""
    rows, given = [], {}
    for la in scene.lamps:
        c = np.asarray(la.color, float) * la.power
        way = np.asarray(la.direction, float)  # the way it shines
        if la.kind == "sun":
            row = [*(-way), 0.0, *(c / math.pi), 1.0, *way, -2.0]
        else:
            area = la.kind == "area"
            size = 0.5 * max(la.size) if area else la.radius
            cone = math.cos(0.5 * la.spot_size) if la.kind == "spot" else -2.0
            row = [*la.position, size, *(c / (math.pi**2 if area else 4.0 * math.pi**2)), 2.0 if area else 0.0, *way, cone]
        k = len(rows)
        rows.append([float(x) for x in row])
        given |= {f"lamp{k}_place": row[:3], f"lamp{k}_sun": float(la.kind == "sun"), f"lamp{k}_colour": tuple(c)}
    return rows, given


def camera_values(cam) -> dict:
    pos, right, up, fwd = cam.basis()
    t = math.tan(math.radians(cam.fov_deg) * 0.5)
    return {"cam_place": pos, "cam_right": right, "cam_up": up, "cam_forward": fwd, "cam_window": (t, t * cam.height / max(cam.width, 1))}


def object_values(name: str, lo, hi, index: int, matrix=None, colour=(1.0, 1.0, 1.0)) -> dict:
    m = np.eye(4) if matrix is None else np.vstack([np.asarray(matrix, float)[:3], [0, 0, 0, 1]])
    back = np.linalg.pinv(m)  # (an object scaled flat has no inverse)
    out = {"obj_low": lo, "obj_size": np.maximum(np.asarray(hi, float) - lo, 1e-9), "obj_index": float(index), "obj_colour": colour,
           "obj_random": zlib.crc32(name.encode()) / 0xFFFFFFFF, "obj_place": m[:3, 3]}  # fmt: skip
    for k, c in enumerate("xyz"):
        out[f"obj_{c}"], out[f"obj_back_{c}"] = back[k, :3], m[k, :3]
    return out


def plain_material(mat, s: L.Shader, given: dict) -> None:
    """What stands for the look where graphs aren't run (the live view, other renderers): its settings seen straight on."""
    from orrunrender.principled import Principled

    num = lambda v, d: float(np.ravel(look_code.plain(v, given, d))[0])  # noqa: E731
    big = max(s.lobes, key=lambda x: float(np.sum(look_code.plain(V.to(x.weight, 3), given, 0.0))), default=None)
    mat.albedo = tuple(float(x) for x in np.ravel(look_code.plain(L.seen_colour(L.Shader(s.lobes)), given, 0.0)))
    kw = {}
    if big is not None:
        for k, name in (("metallic", "metallic"), ("roughness", "roughness"), ("ior", "ior"), ("transmission", "transmission_weight"),
                        ("coat_w", "coat_weight"), ("coat_rough", "coat_roughness"), ("sheen_w", "sheen_weight")):  # fmt: skip
            if k in big.has:
                kw[name] = num(big.has[k], 0.0)
        kw["roughness"] = min(max(kw.get("roughness", 0.5), 0.0), 1.0)
        kw["ior"] = max(kw.get("ior", 1.5), 1.0)
        if "sss" in big.has:
            mat.subsurface = min(max(num(big.has["sss"], 0.0), 0.0), 1.0)
            mat.subsurface_radius = tuple(max(float(x), 1e-6) for x in np.ravel(look_code.plain(big.has["radius"], given, 0.01)))
    mat.bsdf = Principled(**kw)
    clear = 0.0 if s.through is None else float(np.mean(look_code.plain(V.to(s.through, 3), given, 0.0)))
    mat.opacity = min(max(1.0 - clear, 0.0), 1.0)


def even(v: Value | None, given: dict) -> tuple | None:
    """The numbers of a value that is the same everywhere."""
    if v is None:
        return None
    return V.constant(V.with_attrs([V.to(v, 3)], {k: V.const(x) for k, x in given.items()})[0])


GAS = {"density": 1, "temperature": 1, "flame": 1, "glow": 1, "Cd": 3}
_LEAVES = 1024  # leaves (512 voxels each) worked out at a time


def fill(vol, text: str, ambient: float, extra: dict | None = None, given: dict | None = None, inside: np.ndarray | None = None) -> None:
    """A look's filling (Filling node) on gas: ``vol`` (orrunrender.volume.Volume) takes its density, colours and glow from it,
    worked out at every voxel. ``extra``: more channels, {name: blocks} on the density's leaves. ``inside``: how much of each voxel
    is in the shape, blocks as well."""
    from orrunrender.volume import Grid

    s, _more = L.load(text)
    if s.volume is None:
        return
    d = vol.density
    outs = [V.to(s.volume["density"], 1), V.to(s.volume["colour"], 3), V.to(s.volume["glow"], 3), V.to(s.volume["absorb"], 3), V.to(s.volume["anisotropy"], 1)]
    outs = V.with_attrs(outs, {k: V.const(v) for k, v in (given or {}).items()})
    want = V.attrs_of(outs)
    grids = {"density": d.blocks, "temperature": getattr(vol.temperature_grid, "blocks", None), "flame": getattr(vol.flame, "blocks", None), **(extra or {})}
    v = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    n = len(d.tiles)
    rho, col, glow = np.zeros((n, 512), np.float32), np.zeros((n, 512, 3), np.float32), np.zeros((n, 512, 3), np.float32)
    rest = np.zeros(5)
    for a in range(0, n, _LEAVES):
        t = np.asarray(d.tiles[a:a + _LEAVES], float)
        m = len(t) * 512
        env = {}
        for k, size in want.items():
            if k == "P":
                env[k] = ((t[:, None] * 8.0 + v) * d.voxel_size + np.asarray(d.translation)).reshape(-1, 3)
            elif (blocks := grids.get(k)) is not None:
                x = np.asarray(blocks[a:a + _LEAVES], float).reshape(m, -1)
                env[k] = (x[:, 0] if size == 1 else x) + (ambient if k == "temperature" else 0.0)
            elif k in GAS or k not in look_code.SEEN:
                env[k] = np.full(m if size == 1 else (m, size), {"Cd": 1.0, "temperature": ambient}.get(k, 0.0))
            else:
                env[k] = np.zeros(m if size == 1 else (m, size))
        got = [np.nan_to_num(np.asarray(x, float)) for x in V.evaluate(outs, m, env)]
        part = np.ones(m) if inside is None else np.asarray(inside[a:a + _LEAVES], float).reshape(m)
        w = np.maximum(np.broadcast_to(got[0].reshape(-1), m), 0.0) * part
        rho[a:a + _LEAVES] = w.reshape(-1, 512)
        col[a:a + _LEAVES] = np.clip(np.broadcast_to(got[1], (m, 3)), 0.0, 1.0).reshape(-1, 512, 3)
        glow[a:a + _LEAVES] = (np.maximum(np.broadcast_to(got[2], (m, 3)), 0.0) * part[:, None]).reshape(-1, 512, 3)
        rest += [*(np.broadcast_to(got[3], (m, 3)) * w[:, None]).sum(0), float((np.broadcast_to(got[4].reshape(-1), m) * w).sum()), w.sum()]
    grid = lambda x, *more: Grid(d.tiles, x.reshape(n, 8, 8, 8, *more), d.voxel_size, d.translation, d.copies)  # noqa: E731
    vol.density, vol.density_scale, vol.look, vol.blackbody, vol.glow = grid(rho), 1.0, "nodes", 0.0, 0.0
    vol.color_grid, vol.glow_rgb, vol.soot = None, None, False  # (the nodes say what absorbs, too)
    vol.color = tuple(float(x) for x in col.reshape(-1, 3).mean(0)) if n else (0.5, 0.5, 0.5)
    if n and np.max(np.ptp(col.reshape(-1, 3), axis=0)) > 1e-4:
        vol.color_grid = grid(col, 3)
    if glow.any():
        vol.glow_rgb = grid(glow, 3)
    rest /= max(rest[4], 1e-30)  # (these two are the same everywhere: the mean where there is gas)
    vol.absorption_color, vol.anisotropy = tuple(np.clip(rest[:3], 0.0, 1.0)), float(np.clip(rest[3], -0.99, 0.99))


def closed(pts: np.ndarray, tris: np.ndarray) -> bool:
    """Whether every edge has a face on each side, with corners at one place taken as one."""
    _, same = np.unique(np.round(pts / max(float(np.ptp(pts, axis=0).max()), 1e-30), 7), axis=0, return_inverse=True)
    t = same.reshape(-1)[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    return len(e) > 0 and bool((np.unique(e, axis=0, return_counts=True)[1] % 2 == 0).all())


def fill_shape(text: str, name: str, pts: np.ndarray, tris: np.ndarray):
    """The filling of a closed shape as an orrunrender Volume, or None if the shape is open."""
    from orrunrender.volume import Grid, Volume

    from ..core.geometry import Geometry
    from ..core.volume_grid import shape_distance

    used, t = np.unique(tris, return_inverse=True)
    P, t = np.asarray(pts, float)[used], t.reshape(-1, 3)
    if not closed(P, t):
        return None
    lo, hi = P.min(0), P.max(0)
    dx = float((hi - lo).max()) / VOXELS
    ijk, d = shape_distance(Geometry.from_polys(P, t), dx, 0.5 * dx, 0.0, True)
    leaf = ijk >> 3
    tiles, at = np.unique(leaf, axis=0, return_inverse=True)
    part = np.zeros((len(tiles), 8, 8, 8), np.float32)
    part[(at.reshape(-1), *(ijk - leaf * 8).T)] = np.clip(0.5 - d / dx, 0.0, 1.0)
    vol = Volume(Grid(tiles, part, dx, (0.0, 0.0, 0.0)))
    fill(vol, text, 293.15, None, object_values(name, lo, hi, 0), inside=part)
    return vol


def pass_graphs(s: L.Shader, sizes: dict, rows: list, field: bool, given: dict) -> dict[str, tuple]:
    """{name: (graph that glows with the value, one that glows with what is below 0)} of a look's extra passes."""
    out = {}
    for name, v in s.outs.items():
        v = V.to(v, 3)
        out[name] = tuple(look_code.matgraph(L.Shader(emit=e, through=s.through), sizes, rows, field, given) for e in (v, -v))
    if s.hole is not None:
        out[HOLE] = (look_code.matgraph(L.Shader(emit=V.to(s.hole, 3), through=s.through), sizes, rows, field, given), None)
    return out


def line_style(d: dict, owner: str, height: int, groups: dict, gain: float = 1.0):
    """Drawn Lines' settings for the renderer; ``groups``: {what counts as one thing: its number}, added to here.
    ``gain`` undoes the shot's exposure."""
    from orrunrender.controls import LineStyle

    one = {"each object": ("object", owner), "same number": ("number", int(d["number"]))}.get(d["together"])
    group = -1 if one is None else groups.setdefault(one, len(groups))
    ink = tuple(float(c) * (gain if d.get("steady", True) else 1.0) for c in d["colour"])
    return LineStyle(ink, float(d["width"]) * height / 1080.0, bool(d["outline"]), float(d["crease"]), float(d["inner"]), group)


def finish(b) -> None:
    """Gives every material that waits for one its graph (``b``: orrun._Builder), once the camera and the lamps are known."""
    from orrunrender.principled import Principled

    rows, lamps = lamp_rows(b.sc)
    cam, film = b.shot.camera, b.sc.camera.film
    stops = float(getattr(b.shot.look, "exposure", 0.0) or 0.0) + float(((cam.lens if cam is not None else None) or {}).get("exposure", 0.0))
    given = {**camera_values(b.sc.camera), **lamps, "film_gain": 2.0**-stops}
    high = film.region[3] if film is not None and film.region else b.sc.camera.height  # of the whole picture
    for i, (text, sizes, field, own) in b.looks.items():
        s, _more = L.load(text)
        mat, g = b.sc.materials[i], {**given, **own}
        plain_material(mat, s, g)
        if i in b.cards:  # all or nothing where graphs aren't run: nothing, for a card is mostly holes
            mat.albedo, mat.opacity = (1.0, 1.0, 1.0), 0.0
            mat.bsdf = Principled(roughness=0.0, ior=1.0, transmission_weight=1.0, thin_walled=True)
        for name, pair in pass_graphs(s, sizes, rows, field, g).items():
            b.sc.look_passes.setdefault(name, {})[i] = pair
        glow = even(s.emit, g)
        mat.emission = (0.0, 0.0, 0.0)
        if glow is not None and not field:  # the same everywhere: a lamp like any other, found by light samples
            mat.emission, s.emit = tuple(max(float(x), 0.0) for x in glow), None
        elif s.emit is not None:
            mat.emission = (0.0, 0.0, 0.0)
        mat.graph = look_code.matgraph(s, sizes, rows, field, g)
        if s.seen:
            from .object_settings import both, seen

            mat.seen = both(mat.seen, seen(b, s.seen))
        if s.lines:
            mat.line = line_style(s.lines, b.owners.get(i, ""), high, b.line_groups, given["film_gain"])
    bring_beside(b, rows, given)
    colours: dict[int, tuple] = {}
    for me in b.sc.meshes:
        if me.material in b.looks and (me.attrs or me.copy_attrs):
            if me.material not in colours:
                text, _sizes, _field, own = b.looks[me.material]
                # (half of what goes through a sheet is on its far side)
                v = L.seen_colour(L.Shader([x.times(V.const(0.5)) if x.mode == "translucent" else x for x in L.load(text)[0].lobes]))
                colours[me.material] = V.with_attrs([v], {k: V.const(x) for k, x in {**given, **own}.items()})[0], V.attrs_of([v])
            me.seen = seen_on(me, *colours[me.material])


def bring_beside(b, rows, given: dict) -> None:
    """A scene with one of a building's materials gets the code of all the usual ones, so another building needs no new program."""
    from ..village.looks import FOLK, USUAL, look

    texts = {look(n): n for n in (*USUAL, *FOLK)}
    here = {texts[text]: i for i, (text, _s, field, _o) in b.looks.items() if not field and text in texts}
    if not here:
        return
    i = next(iter(here.values()))
    both = {**USUAL, **(FOLK if here.keys() & (FOLK.keys() - {"embers", "flame"}) else {})}
    g = {**given, **b.looks[i][3]}
    made = (look_code.matgraph(L.load(look(n))[0], sizes, rows, False, g) for n, sizes in both.items())
    b.sc.materials[i].graph.beside = [(m.code, m.lobes) for m in made]


def seen_on(me, colour: Value, asks, most: int = 256) -> tuple | None:
    """A mesh's own colour on the whole, where its look reads the colour from numbers that stand on the mesh or its copies."""
    n, k = len(me.vertices), 1 if me.copies is None else len(me.copies)
    each, some = np.linspace(0, n - 1, most).astype(int), np.arange(most) * 7919 % k
    env = {a: np.asarray(x)[each] for a, x in (me.attrs or {}).items() if a in asks}
    env |= {a: np.asarray(x)[some] for a, x in (me.copy_attrs or {}).items() if a in asks}
    if not env:
        return None
    try:
        c = np.nan_to_num(np.asarray(V.evaluate([colour], most, env)[0], float)).mean(0)
    except (V.ValueError_, KeyError):
        return None
    return tuple(float(x) for x in np.clip(np.broadcast_to(c, 3), 0.0, 1.0))
