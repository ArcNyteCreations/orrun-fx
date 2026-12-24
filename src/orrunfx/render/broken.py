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


def add(b, br, verts, tris, part, solid) -> None:
    """A breakable's meshes: the outside under its own name, broken faces as ``<name>.inside``, one per part. ``solid``: the piece each
    point belongs to."""
    outer = b.material(outer_look(b, br))
    mats = _parts(b, br)
    if mats is None:
        b.mesh(br.name, verts, tris, outer, parts=solid)
        return
    for k, mat in enumerate([outer, *mats], -1):
        mine = tris[part < 0 if k < 0 else part == k]
        used = np.zeros(len(verts), bool)
        used[mine] = True
        back = (np.cumsum(used) - 1)[mine]
        b.mesh(br.name + ("" if k < 0 else ".inside" + (f".{k}" if k else "")), verts[used], back, mat, parts=solid[used])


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
            vs, fs, move, own, base = [], [], [], [], 0
            for s, (v, f) in enumerate(shapes):
                k = mine[pick == m * len(shapes) + s]
                if not len(k):
                    continue
                w = _turn(c["q"][k].astype(float), v[None] * c["r"][k, None, None]) + c["x"][k, None]
                vs.append(w.reshape(-1, 3))
                move.append(np.repeat(c["v"][k] * dt, len(v), 0))
                own += [len(v)] * len(k)
                fs.append((f[None] + (base + np.arange(len(k)) * len(v))[:, None, None]).reshape(-1, 3))
                base += len(k) * len(v)
            if not vs:
                continue
            v, d = np.concatenate(vs), np.concatenate(move)
            solid = b.solids(len(own)) + np.repeat(np.arange(len(own)), own)
            b.sc.own_motion[len(b.sc.meshes)] = {"prev": v - d, "next": v + d}
            b.mesh(f"{br.name}.shards" + (f".{m}" if m else ""), v, np.concatenate(fs), mat, parts=solid)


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


def rounded(tris, count: int, rounds: int = 2) -> tuple:
    """A bent sheet drawn finer than it was solved: every triangle in four, ``rounds`` times, on the smooth surface of
    Loop's subdivision (1987), so metal bends without facets. Rims are curves of their own, so parts keep their outline.
    Returns the matrix that takes anything the ``count`` corners carry (places, speeds) to the new ones, and the triangles."""
    from scipy.sparse import coo_matrix, identity

    t, n = np.asarray(tris, np.int64), int(count)
    out = identity(n, format="csr")
    for _ in range(rounds):
        side = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        _, first, which, shared = np.unique(side @ np.array([n, 1]), return_index=True, return_inverse=True, return_counts=True)
        which = which.ravel()
        e, m = side[first], len(first)
        inner = shared == 2  # (more than two at one edge: held like a rim)
        # new corners: 3/8 of each end and 1/8 of the corners across, half and half on a rim
        k = np.arange(m)
        ends = np.where(inner, 0.375, 0.5)
        w = [(n + k, e[:, 0], ends), (n + k, e[:, 1], ends)]
        across = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        on = inner[which]
        w.append((n + which[on], across[on], np.full(on.sum(), 0.125)))
        # old corners move to the smooth surface; one where rims cross stays
        rim, val = np.bincount(e[~inner].ravel(), minlength=n), np.bincount(e.ravel(), minlength=n)
        share = np.where(rim > 0, 0.0, np.where(val == 3, 0.1875, 0.375 / np.maximum(val, 1)))
        to_rim = np.where(rim == 2, 0.125, 0.0)
        by = np.where(inner, 0, 1)
        for a, c in ((0, 1), (1, 0)):
            w.append((e[:, a], e[:, c], np.where(by, to_rim[e[:, a]], share[e[:, a]])))
        w.append((np.arange(n), np.arange(n), np.where(rim > 0, 1.0 - 2.0 * to_rim, 1.0 - share * val)))
        r, c, x = (np.concatenate(z) for z in zip(*w, strict=True))
        out = coo_matrix((x, (r, c)), shape=(n + m, n)).tocsr() @ out
        q = n + which.reshape(3, -1).T
        t = np.concatenate([np.stack([t[:, 0], q[:, 0], q[:, 2]], 1), np.stack([q[:, 0], t[:, 1], q[:, 1]], 1),
                            np.stack([q[:, 2], q[:, 1], t[:, 2]], 1), q])
        n += m
    return out, t


def torn_sheet(b, name: str, pts, tris, velocity, mat: int) -> None:
    sheet = next(s for s in b.shot.scene.metal_sheets if s.name == name)
    if not len(tris):
        return
    d = np.asarray(velocity, float) / b.shot.scene.settings.fps
    finer, tris = rounded(tris, len(d))
    pts, d = finer @ np.asarray(pts, float), finer @ d
    now, prev, nxt = (solid_sheet(pts + k * d, tris, sheet.thickness) for k in (0, -1, 1))
    if not hasattr(b.sc, "own_motion"):
        b.sc.own_motion = {}
    b.sc.own_motion[len(b.sc.meshes)] = {"prev": prev[0], "next": nxt[0]}
    b.mesh(name, *now, mat)
