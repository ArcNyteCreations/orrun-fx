# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry with looks made of nodes, as things in an orrunrender Scene: which attributes a look needs on each mesh, what it
knows of the object, the camera and the lamps, and the plain material the other views show in its place."""

from __future__ import annotations

import math
import zlib

import numpy as np

from ..core import looks as L
from ..core import value_use as U
from ..core import values as V
from ..core.look_nodes import looks_on
from ..core.values import Value
from . import look_code

LOOK = L.ATTR
MADE = ("sh_pointiness", "sh_island", "sh_tangent", "sh_tangent_sign")  # worked out here, from the mesh


def wanted(s: L.Shader) -> set[str]:
    vals = [x.weight for x in s.lobes] + [v for x in s.lobes for v in x.has.values()] + [v for v in (s.emit, s.through) if v is not None]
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
    m = int(same.max()) + 1 if n else 0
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


def meshes(name: str, geo, item) -> list:
    """The surfaces of ``geo`` as ``item``s (orrun.MeshItem), one for each material and look."""
    from ..core.effects import effect_prims

    corners, prim = corner_triangles(geo)
    fx = effect_prims(geo)
    if len(corners) and fx.any():
        corners, prim = corners[~fx[prim]], prim[~fx[prim]]
    if not len(corners):
        return []
    text = looks_on(geo)
    n = geo.count("prim")
    mats, keys = (np.asarray([str(x) for x in geo.read("prim", k)]) if geo.has_attrib("prim", k) else np.full(n, "") for k in ("material", LOOK))
    pair, which = np.unique(np.stack([mats, keys], 1), axis=0, return_inverse=True)
    P, vp, out = np.asarray(geo.P, float), geo.vertex_point, []
    for k, (m, key) in enumerate(pair):
        c = corners[which.reshape(-1)[prim] == k]
        if not len(c):
            continue
        label = f"{name}.{m}" if m else name
        if key not in text:
            out.append(item(label, P, vp[c], m or "plastic"))
            continue
        s, _more = L.load(text[key])
        used, tris = np.unique(c, return_inverse=True)  # each corner on its own: an attribute may differ across an edge
        attrs = {}
        need = wanted(s) - set(look_code.SEEN)
        here = U.Here(geo, "vertex")
        for a in sorted(need - set(MADE)):
            v = here.find(a)
            if v is not None:
                v = np.asarray(v, float)[used]
                attrs[a] = np.clip(v, 0.0, None) ** 2.2 if a == "Cd" else v  # painted colours are as a screen shows them
        if geo.has_attrib("point", "N") or geo.has_attrib("vertex", "N"):
            attrs["N"] = U.normals(geo, "vertex")[used]
        tris = tris.reshape(-1, 3)
        if "sh_pointiness" in need:
            attrs["sh_pointiness"] = pointiness(P, vp[c])[vp[used]]
        if "sh_island" in need:
            attrs["sh_island"] = islands(len(P), vp[c])[vp[used]]
        uv = here.find("uv")
        if uv is not None and need & {"sh_tangent", "sh_tangent_sign"}:
            attrs["sh_tangent"], attrs["sh_tangent_sign"] = uv_tangents(P[vp[used]], np.asarray(uv, float)[used], tris, U.normals(geo, "vertex")[used])
        out.append(item(f"{label}.{key[:6]}", P[vp[used]], tris, m or "plastic", look=text[key], attrs=attrs))
    return out


def shown_colours(geo, most: int = 256) -> dict[str, tuple]:
    """{look: its display colour} for views that draw a surface in one colour: the mean over some of its corners."""
    out = {}
    keys = np.asarray([str(x) for x in geo.read("prim", LOOK)])
    own = keys[geo.vertex_prim()]
    here = U.Here(geo, "vertex")
    for key, text in looks_on(geo).items():
        at = np.nonzero(own == key)[0]
        if not len(at):
            continue
        at = at[:: max(1, len(at) // most)]
        try:
            v = L.seen_colour(L.load(text)[0])
            env = {k: a[at] for k in V.attrs_of([v]) if (a := here.find(k)) is not None}
            if "Cd" in env:
                env["Cd"] = np.clip(env["Cd"], 0.0, None) ** 2.2
            c = V.evaluate([v], len(at), env)[0]
        except (V.ValueError_, KeyError):  # a look from a newer version: the display colour
            continue
        c = np.nan_to_num(np.asarray(c, float)).mean(0)
        out[key] = tuple(float(x) for x in np.clip(c, 0.0, 1.0) ** (1.0 / 2.2))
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
    back = np.linalg.inv(m)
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


def finish(b) -> None:
    """Gives every material that waits for one its graph (``b``: orrun._Builder), once the camera and the lamps are known."""
    rows, lamps = lamp_rows(b.sc)
    given = {**camera_values(b.sc.camera), **lamps}
    for i, (text, sizes, field, own) in b.looks.items():
        s, _more = L.load(text)
        mat, g = b.sc.materials[i], {**given, **own}
        plain_material(mat, s, g)
        glow = even(s.emit, g)
        mat.emission = (0.0, 0.0, 0.0)
        if glow is not None and not field:  # the same everywhere: a lamp like any other, found by light samples
            mat.emission, s.emit = tuple(max(float(x), 0.0) for x in glow), None
        elif s.emit is not None:
            mat.emission = (0.0, 0.0, 0.0)
        mat.graph = look_code.matgraph(s, sizes, rows, field, g)
