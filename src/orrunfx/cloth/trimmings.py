# SPDX-License-Identifier: GPL-3.0-or-later
"""What a tailor adds to cloth, drawn on one frame of its finished sheet (cloth/finish.py): quilted channels, bound edges and
zippers. Each function takes the fine mesh and its points, so everything rides the cloth."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

PUFF_MOST = 0.006  # [m] a quilted channel stands up at most
STITCH, SPACE = 0.0035, 0.002  # [m] of a quilting stitch, and between two
THREAD = 0.0006
TOOTH, TOOTH_W, TOOTH_T = 0.0026, 0.0030, 0.0018  # [m] from one tooth of a side to the next, across, and thick
SHUT = 0.006  # [m] a zipper's sides closer than this are drawn meshed


def quilt_lines(spacing: float, u: np.ndarray) -> np.ndarray:
    """Where the channels' stitch lines run across a panel, from its middle out."""
    k = np.arange(np.ceil(u.min() / spacing - 0.5), np.floor(u.max() / spacing - 0.5) + 1)
    return (k + 0.5) * spacing


def puff(mesh, spacing: float, skip: Collection[int] = ()) -> np.ndarray:
    """How far each point's outer face stands up between the quilting: round channels, flat at stitch lines and edges."""
    from scipy.spatial import cKDTree

    uv, vp = np.asarray(mesh.rest, float), np.asarray(mesh.vertex_panel)
    out = np.zeros(len(uv))
    high = min(0.16 * spacing, PUFF_MOST)
    for i, edges in enumerate(mesh.panel_edges):
        sel = np.flatnonzero(vp == i)
        if i in skip or not len(sel):
            continue
        rim = np.unique(np.concatenate([np.asarray(e, int) for e in edges]))
        away = cKDTree(uv[rim]).query(uv[sel])[0]
        across = np.abs(np.sin(np.pi * (uv[sel, 0] / spacing - 0.5)))
        out[sel] = high * np.sqrt(across) * np.clip(away / 0.012, 0.0, 1.0)
    return out


def quilt_threads(mesh, spacing: float, skip: Collection[int] = ()) -> tuple[np.ndarray, np.ndarray]:
    """The quilting stitches, as points in the mesh: (corner ids (S, 2, 3), weights (S, 2, 3)), two ends a stitch."""
    uv, tris, tp = np.asarray(mesh.rest, float), np.asarray(mesh.triangles, int), np.asarray(mesh.tri_panel)
    ids, ws = [], []
    for i in np.unique(tp):
        if int(i) in skip:
            continue
        t = tris[tp == i]
        q = uv[np.unique(t)]
        v = np.arange(q[:, 1].min(), q[:, 1].max(), STITCH + SPACE)
        lines = quilt_lines(spacing, q[:, 0])
        if not len(lines):
            continue
        uu, vv = (a.ravel() for a in np.meshgrid(lines, v))
        ends = np.stack([np.column_stack([uu, vv]), np.column_stack([uu, vv + STITCH])], 1)
        k, w, on = _find(ends.reshape(-1, 2), uv, t)
        whole = on.reshape(-1, 2).all(1)
        ids.append(t[k].reshape(-1, 2, 3)[whole])
        ws.append(w.reshape(-1, 2, 3)[whole])
    if not ids:
        return np.zeros((0, 2, 3), int), np.zeros((0, 2, 3))
    return np.concatenate(ids), np.concatenate(ws)


def _find(p: np.ndarray, uv: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The triangle each pattern point is in, its weights there, and whether it is on the cloth at all."""
    from scipy.spatial import cKDTree

    a, b, c = (uv[t[:, k]] for k in range(3))
    near = cKDTree((a + b + c) / 3).query(p, k=min(16, len(t)))[1].reshape(len(p), -1)
    v0, v1, d = b[near] - a[near], c[near] - a[near], p[:, None] - a[near]
    den = v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0]
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    w1 = (d[..., 0] * v1[..., 1] - d[..., 1] * v1[..., 0]) / den
    w2 = (v0[..., 0] * d[..., 1] - v0[..., 1] * d[..., 0]) / den
    w = np.stack([1.0 - w1 - w2, w1, w2], -1)
    k = np.argmax(w.min(-1), axis=1)
    r = np.arange(len(p))
    return near[r, k], w[r, k], w[r, k].min(-1) > -1e-6


def _frames(x: np.ndarray, n: np.ndarray, inward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Along a line of points: the cloth's normal, and the way into the cloth square to the line."""
    t = np.gradient(x, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    d = np.cross(n, t)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    d *= np.where(np.einsum("ij,ij->i", d, inward) < 0, -1.0, 1.0)[:, None]
    return n, d


def _inward(mesh, x: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """From each edge point towards the middle of the cloth around it."""
    tris = np.asarray(mesh.triangles, int)
    pos = np.full(len(x), -1)
    pos[ids] = np.arange(len(ids))
    out = np.zeros((len(ids), 3))
    mid = x[tris].mean(1)
    for k in range(3):
        at = pos[tris[:, k]]
        sel = at >= 0
        np.add.at(out, at[sel], mid[sel] - x[tris[sel, k]])
    return out


def binding(mesh, x: np.ndarray, n: np.ndarray, panel: int, edge: int, width: float, half: float) -> tuple[np.ndarray, np.ndarray]:
    """A tape folded over an edge: down one face, round the rim and up the other. ``half``: half the cloth's thickness."""
    ids = np.asarray(mesh.panel_edges[panel][edge], int)
    c = x[ids]
    nn, d = _frames(c, n[ids], _inward(mesh, x, ids))
    h, ply = half + 0.0004, 0.0008
    a = np.pi * np.arange(5) / 4
    arc = [(-(h + ply) * np.sin(t), (h + ply) * np.cos(t)) for t in a]  # (into the cloth, up) round the rim
    section = [(width, h - 0.0006), (width - 0.0008, h + ply), (0.5 * width, h + ply), *arc, (0.5 * width, -h - ply),
               (width - 0.0008, -h - ply), (width, -h + 0.0006)]  # fmt: skip
    s = np.array(section)
    pts = c[:, None] + s[None, :, :1] * d[:, None] + s[None, :, 1:] * nn[:, None]
    return pts.reshape(-1, 3), _grid(len(ids), len(s), np.einsum("i,i->", np.cross(c[1] - c[0], d[0]), nn[0]) > 0)


def _grid(rows: int, cols: int, flip: bool) -> np.ndarray:
    i, j = (a.ravel() for a in np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij"))
    a = i * cols + j
    t = np.concatenate([np.column_stack([a, a + 1, a + cols + 1]), np.column_stack([a, a + cols + 1, a + cols])])
    return t[:, ::-1] if flip else t


_BOX = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
_BOX_T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def _boxes(c: np.ndarray, ax: np.ndarray, ay: np.ndarray, az: np.ndarray, size) -> tuple[np.ndarray, np.ndarray]:
    b = _BOX * np.asarray(size, float)
    p = c[:, None] + b[None, :, :1] * ax[:, None] + b[None, :, 1:2] * ay[:, None] + b[None, :, 2:] * az[:, None]
    hand = np.einsum("ij,ij->i", np.cross(ax, ay), az) < 0
    t = np.where(hand[:, None, None], _BOX_T[None, :, ::-1], _BOX_T[None]) + 8 * np.arange(len(c))[:, None, None]
    return p.reshape(-1, 3), t.reshape(-1, 3)


def zipper(mesh, x: np.ndarray, n: np.ndarray, a: tuple[int, int], b: tuple[int, int], lift: float) -> tuple[np.ndarray, np.ndarray]:
    """Teeth along both edges, and the slider where they part. ``a``, ``b``: (panel, edge) of the two sides."""
    rows = []
    for panel, edge in (a, b):
        ids = np.asarray(mesh.panel_edges[panel][edge], int)
        ids = ids[np.argsort(-np.asarray(mesh.rest)[ids, 1], kind="stable")]  # from the top down
        nn, d = _frames(x[ids], n[ids], _inward(mesh, x, ids))
        v = np.asarray(mesh.rest)[ids, 1]
        rows.append((v[0] - v, x[ids], nn, d))
    length = min(r[0][-1] for r in rows)
    parts = []
    s = np.arange(0.004, length - 0.002, TOOTH)

    def at(r, q):
        got = [np.column_stack([np.interp(q, r[0], c[:, k]) for k in range(3)]) for c in r[1:]]
        return got[0], *(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12) for g in got[1:])

    for k, r in enumerate(rows):
        q = s + 0.5 * k * TOOTH  # the two sides' teeth fall between each other
        p, nn, d = at(r, q)
        parts.append(_boxes(p + nn * lift - d * 0.0003, d, np.cross(nn, d), nn, (TOOTH_W, 0.62 * TOOTH, TOOTH_T)))
    pa, na, da = at(rows[0], s)
    pb, _, _ = at(rows[1], s)
    apart = np.linalg.norm(pa - pb, axis=1) > SHUT
    k = int(np.argmax(~apart)) if (~apart).any() else len(s) - 1  # the highest place where the sides meet
    mid = 0.5 * (pa[k] + pb[k]) + na[k] * lift
    down = np.cross(na[k], da[k])
    parts.append(_boxes(mid[None], da[k][None], down[None], na[k][None], (0.0085, 0.0095, TOOTH_T + 0.0022)))
    low = np.array([0.0, 0.0, -1.0])  # the pull hangs down over the cloth
    hang = low - na[k] * float(low @ na[k])
    hang = hang / max(np.linalg.norm(hang), 1e-9)
    parts.append(_boxes((mid + na[k] * 0.0028 + hang * 0.013)[None], np.cross(na[k], hang)[None], hang[None], na[k][None], (0.0050, 0.022, 0.0014)))
    pts, tris, base = [], [], 0
    for p, t in parts:
        pts.append(p)
        tris.append(t + base)
        base += len(p)
    return np.concatenate(pts), np.concatenate(tris)
