# SPDX-License-Identifier: GPL-3.0-or-later
"""Broken things in a film render: pieces with real broken faces, shards and dust points (destruction/looks.py makes the
shapes, render/orrun.py calls this)."""

from __future__ import annotations

import numpy as np

from ..destruction import looks
from ..destruction.build import inside_of, material_of
from ..look import LIBRARY

FACES = 1_000_000  # about the most triangles one breakable's broken faces are drawn in
FINEST = 0.004  # m, shortest edge worth drawing there
DUST_VOXEL = 0.03  # m, of the grid old scenes' dust points are drawn through
DUST_MASS = 0.02  # density times volume [m^3] a dust point carries when new, at its breakable's dust setting


def outer_look(b, br) -> str:
    """The material the outside is drawn in: what the scene or the library calls the material itself, else its look."""
    own = getattr(b.shot.look, "materials", None) or {}
    return br.material if br.material in own or br.material in LIBRARY else material_of(br).look or br.material


def _parts(b, br) -> list[int] | None:
    """Material numbers of the inside's parts; None: the inside is the outside's stuff (glass, ice, foam)."""
    inner = material_of(br).interior
    own = getattr(b.shot.look, "materials", None) or {}
    if inner in own:
        return [b.material(inner)] * len(looks.PARTS.get(inner, (0,)))
    if inner in looks.PARTS:
        return [b.material(inner, colour=c, roughness=r) for _, c, r in looks.PARTS[inner]]
    if not inner or inner in (br.material, material_of(br).look) or inner not in LIBRARY:
        return None
    return [b.material(inner)]


def pieces(br, fr, whole=None) -> list:
    """Every piece as drawn (``looks.RenderPiece``), kept with the fracture so a clip makes them once. ``whole``: the
    breakable's first fracture, when ``fr`` is one of its pieces broken again."""
    m = material_of(br)
    whole = whole or fr
    grain = tuple(br.grain) if br.grain else None
    if grain is None and fr.style == "wood":  # as the fracture has it: along the longest side
        lo = np.min([(p.vertices + p.centre).min(0) for p in whole.pieces], 0)
        hi = np.max([(p.vertices + p.centre).max(0) for p in whole.pieces], 0)
        grain = tuple(np.eye(3)[int(np.argmax(hi - lo))])
    key = (fr.style, m.interior, grain, br.seed, repr(br.inside))
    kept = fr.__dict__.setdefault("_drawn", {})
    if key not in kept:
        size = (whole.volume / max(len(whole.pieces), 1)) ** (1 / 3)
        area = 0.0
        for p in whole.pieces:
            v, f = p.vertices, p.faces[np.asarray(p.interior, bool)]
            area += 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
        edge = max(FINEST, size / 20, float(np.sqrt(8.0 * area / FACES)))
        if fr.style not in looks.RELIEF and m.interior not in looks.PARTS:
            edge = np.inf  # flat and of one colour: nothing to add
        spec = inside_of(br)
        kept[key] = [looks.render_piece(p, fr.style, m.interior, size, edge, grain, br.seed, spec) for p in fr.pieces]
    return kept[key]


def add(b, br, verts, tris, part) -> None:
    """A breakable's meshes: the outside under its own name, broken faces as ``<name>.inside``, one per part."""
    outer = b.material(outer_look(b, br))
    mats = _parts(b, br)
    if mats is None:
        b.mesh(br.name, verts, tris, outer)
        return
    b.mesh(br.name, *_only(verts, tris[part < 0]), outer)
    for k, mat in enumerate(mats):
        b.mesh(f"{br.name}.inside" + (f".{k}" if k else ""), *_only(verts, tris[part == k]), mat)


def _only(v, f):
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3)


def _turn(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Points (N, V, 3) turned by the quaternions (N, 4)."""
    u, w = q[:, None, :3], q[:, None, 3:]
    t = 2.0 * np.cross(np.broadcast_to(u, v.shape), v)
    return v + w * t + np.cross(np.broadcast_to(u, v.shape), t)


def bars(b) -> None:
    """Steel bars, bent as the pieces they are cast in lie."""
    from ..destruction.rebar import tube

    c = getattr(b.shot.snap, "bars", None)
    if not c or not len(c["n"]):
        return
    vs, fs, base, at = [], [], 0, 0
    for n, r in zip(c["n"], c["r"], strict=True):
        if n > 1:
            v, f = tube(c["x"][at:at + n], float(r))
            vs.append(v)
            fs.append(f + base)
            base += len(v)
        at += n
    if vs:
        b.mesh("rebar", np.concatenate(vs), np.concatenate(fs), b.material("rust", colour=(0.16, 0.09, 0.06), roughness=0.75))


def chunks(b, brk: list) -> None:
    """The shards of every breakable, as shapes of its material (``<name>.shards``), with their own motion."""
    c = getattr(b.shot.snap, "chunks", None)
    if not c or not len(c["x"]):
        return
    dt = 1.0 / float(b.shot.scene.settings.fps)
    if not hasattr(b.sc, "own_motion"):
        b.sc.own_motion = {}
    for i, br in enumerate(brk):
        mine = np.flatnonzero(c["kind"] == i)
        if not len(mine) or br.name in b.shot.hidden:
            continue
        style, mats = material_of(br).style, _parts(b, br)
        fine = len(mine) <= 20000
        shapes = looks.shard_shapes(style, fine)
        if mats is None:
            mats = [b.material(outer_look(b, br))]
        # the shape and colour a shard has stay with its number, so it keeps them through the clip
        pick = (c["id"][mine].astype(np.int64) * 2654435761 >> 7) % (len(shapes) * len(mats))
        for m, mat in enumerate(mats):
            vs, fs, move, base = [], [], [], 0
            for s, (v, f) in enumerate(shapes):
                k = mine[pick == m * len(shapes) + s]
                if not len(k):
                    continue
                w = _turn(c["q"][k].astype(float), v[None] * c["r"][k, None, None]) + c["x"][k, None]
                vs.append(w.reshape(-1, 3))
                move.append(np.repeat(c["v"][k] * dt, len(v), 0))
                fs.append((f[None] + (base + np.arange(len(k)) * len(v))[:, None, None]).reshape(-1, 3))
                base += len(k) * len(v)
            if not vs:
                continue
            v, d = np.concatenate(vs), np.concatenate(move)
            b.sc.own_motion[len(b.sc.meshes)] = {"prev": v - d, "next": v + d}
            b.mesh(f"{br.name}.shards" + (f".{m}" if m else ""), v, np.concatenate(fs), mat)


def dust(b, brk: list) -> tuple | None:
    """Dust points (scenes whose dust is not in the gas) as a thin cloud: each a soft blob that spreads and fades. Its
    grid: (tiles (T, 3), values (T, 8, 8, 8), voxel size, origin); None: nothing to draw."""
    x, age = getattr(b.shot.snap, "dust", None), getattr(b.shot.snap, "dust_age", None)
    if x is None or age is None or not len(x) or all(br.name in b.shot.hidden for br in brk):
        return None
    if b.sc.volumes or b.shot.gas_volume is not None or b.shot.gas_grids is not None or b.shot.gas_vdb:
        b.notes.append("dust points left out: the scene's one volume is taken (a dust cloud goes into the gas instead)")
        return None
    from scipy.ndimage import gaussian_filter

    lo, hi = np.percentile(x, 0.2, axis=0) - 0.3, np.percentile(x, 99.8, axis=0) + 0.3
    h = max(DUST_VOXEL, float(np.prod(hi - lo) / 6.0e6) ** (1 / 3))
    n = (np.ceil((hi - lo) / h / 8).astype(int)) * 8
    out = np.zeros(n, np.float32)
    for a0, a1, spread in ((0.0, 0.15, 0.05), (0.15, 0.5, 0.09), (0.5, 1.01, 0.14)):  # m, a blob's reach as it ages
        k = (age >= a0) & (age < a1)
        g = np.zeros(n, np.float32)
        i = np.floor((x[k] - lo) / h).astype(int)
        ok = ((i >= 0) & (i < n)).all(1)
        np.add.at(g, tuple(i[ok].T), (DUST_MASS * (1.0 - age[k][ok]) / h**3 * 1.0e-3).astype(np.float32))
        out += gaussian_filter(g, spread / h)
    t = np.argwhere(np.ones(n // 8, bool))
    blocks = out.reshape(n[0] // 8, 8, n[1] // 8, 8, n[2] // 8, 8).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8, 8, 8)
    keep = blocks.reshape(len(blocks), -1).max(1) > 1.0e-4
    return (t[keep].astype(np.int64), blocks[keep], h, tuple(map(float, lo))) if keep.any() else None


def solid_sheet(pts, tris, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """A sheet's middle surface given its thickness: both faces, and a wall along every open edge."""
    p, t = np.asarray(pts, float), np.asarray(tris, np.int64)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    n *= 0.5 * thickness / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    side = np.concatenate([t, t[:, [1, 2, 0]], t[:, [2, 0, 1]]])[:, :2]
    key = np.sort(side, 1) @ np.array([len(p), 1])
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    a, b = side[first[count == 1]].T
    m = len(p)
    # the walls have corners of their own, so the rim stays a sharp edge
    ends = np.stack([a, b, b + m, a + m], 1)
    v = np.concatenate([p + n, p - n])
    i = 2 * m + 4 * np.arange(len(a))
    walls = np.concatenate([np.stack([i + 1, i, i + 3], 1), np.stack([i + 1, i + 3, i + 2], 1)])
    return np.concatenate([v, v[ends.ravel()]]), np.concatenate([t, t[:, ::-1] + m, walls])


def rounded(pts, tris, rounds: int = 2) -> tuple[np.ndarray, np.ndarray, list]:
    """A bent sheet drawn finer than it was solved: every triangle in four, ``rounds`` times, the new corners on the curve
    the corners' normals describe (Boubekeur and Alexa, "Phong Tessellation", 2008), so metal bends without facets. A new
    corner depends on its edge's two ends alone: neighbours still meet. Returns the points, the triangles and, per
    round, the two corners each new one lies between."""
    p, t = np.asarray(pts, float), np.asarray(tris, np.int64)
    n = np.zeros_like(p)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    parents = []
    for _ in range(rounds):
        side = np.sort(np.concatenate([t, t[:, [1, 2, 0]], t[:, [2, 0, 1]]])[:, :2], 1)
        _, first, which = np.unique(side @ np.array([len(p), 1]), return_index=True, return_inverse=True)
        a, c = side[first].T
        d = p[c] - p[a]
        # halfway, plus 3/4 of the way to the mean of its places on the planes through both ends
        up = 0.25 * (np.einsum("ij,ij->i", d, n[c])[:, None] * n[c] - np.einsum("ij,ij->i", d, n[a])[:, None] * n[a])
        bent = np.einsum("ij,ij->i", n[a], n[c]) > 0.5  # a sharper fold than 60 degrees stays a fold
        m = len(p) + which.reshape(3, -1).T
        mid = n[a] + n[c]
        p = np.concatenate([p, 0.5 * (p[a] + p[c]) + 0.75 * up * bent[:, None]])
        n = np.concatenate([n, mid / np.maximum(np.linalg.norm(mid, axis=1), 1e-20)[:, None]])
        t = np.concatenate([np.stack([t[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], t[:, 1], m[:, 1]], 1),
                            np.stack([m[:, 2], m[:, 1], t[:, 2]], 1), m])
        parents.append(np.stack([a, c], 1))
    return p, t, parents


def torn_sheet(b, name: str, pts, tris, velocity, mat: int) -> None:
    sheet = next(s for s in b.shot.scene.metal_sheets if s.name == name)
    if not len(tris):
        return
    d = np.asarray(velocity, float) / b.shot.scene.settings.fps
    pts, tris, parents = rounded(pts, tris)
    for pair in parents:
        d = np.concatenate([d, 0.5 * d[pair].sum(1)])
    now, prev, nxt = (solid_sheet(pts + k * d, tris, sheet.thickness) for k in (0, -1, 1))
    if not hasattr(b.sc, "own_motion"):
        b.sc.own_motion = {}
    b.sc.own_motion[len(b.sc.meshes)] = {"prev": prev[0], "next": nxt[0]}
    b.mesh(name, *now, mat)
