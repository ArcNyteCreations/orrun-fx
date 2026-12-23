# SPDX-License-Identifier: GPL-3.0-or-later
"""Move one region's shape from body B onto body A's own mesh, through the map (docs/plans/match-points.md).

Inside the region A's triangles are split to B's detail and every point takes B's surface at its partner, turned and
sized to A. That surface does not meet A at the region's edge, so a correction is added: the smoothest field (least
bending) that equals the mismatch on A's skin just outside. The edge then meets in position and in slope, and the
source's relief rides on top unchanged. Outside the region nothing moves,
but A's triangles round it are cut too, coarser and coarser outwards, so no fine edge meets a large triangle.

"nipples" is a small patch that sits in the middle of A's own skin, so a sharp end of B's fine relief would show as a
ring: there the relief fades to nothing over the patch's outer part, and ``size`` makes it smaller or larger.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import fold as FO
from . import surface as S
from .mesh import BodyMesh, smoother
from .wrap import BodyMap, Skin, similarity

FOLD = "fold"  # the found fold straight below that nipple
# the region goes out from each centre by these shares of the distance to the anchors round it: past the fold and the
# outer edge, short of the armpit, just over the midline
ROUND = {"chest": {side: (f"{side}_nipple", {FOLD: 1.4, f"{side}_side": 1.35, f"{side}_armpit": 0.85,
                                            f"{other}_nipple": 0.6})
                   for side, other in (("left", "right"), ("right", "left"))}}
NIPPLE = 0.040  # m of skin round the tip that goes with "nipples", at the size of the body that stays
PARTS = ("breasts", "nipples")
FADE = 0.6  # of the patch's radius: from here outwards the relief fades
SIZES = (0.4, 1.25)
FINEST = 0.0005  # m
SMOOTHEST = 3  # steps, each four times the triangles
GROW = 0.25  # how much longer an edge may be per metre away from the region: small triangles grow into A's own
# m: B's smooth skin under a nipple is drawn from the skin round the patch, averaged over this length at full size. Tied to
# every point of the patch's edge it took its slope from the last pore there, and the nipple came out up to half as high
SOFT = 0.0047
RINGS = 0.03  # m of A's skin outside the region that the correction is tied to


def region(skin, match: dict, guides: tuple, part: str = "breasts", size: float = 1.0) -> np.ndarray:
    """Which of the skin's vertices move: round each centre, as far as its anchors and the found fold (``guides``) say
    in each direction, measured along the skin (so an arm hanging beside the chest stays out). ``part`` "nipples" is a
    small patch round each tip, times ``size``."""
    if part not in PARTS:
        raise ValueError(f"part is one of {', '.join(PARTS)}, not {part!r}")
    sc, pts = match["a"]["scale"], match["points"]
    out = np.zeros(len(skin.V), bool)
    for side, (centre, spokes) in ROUND[match["list"]].items():
        need = [centre, *(n for n in spokes if n != FOLD)]
        missing = [n for n in need if "a" not in pts.get(n, {}) or "b" not in pts.get(n, {})]
        if missing:
            raise ValueError(f"these points are needed on both bodies first: {', '.join(missing)}")
        c = np.array(pts[centre]["a"], np.float64) * sc
        if part == "nipples":
            out |= _distance(skin, c[None], NIPPLE * size + 0.01) < NIPPLE * size
            continue
        ends = np.array([c if n == FOLD else np.array(pts[n]["a"], np.float64) * sc for n in spokes])
        k, low = list(spokes).index(FOLD), FO.lowest(guides[0], side)
        if low is None:  # a chest without a clear fold: as far down as the breast's outer edge is out
            up = np.eye(3)[skin.body.height_axis]
            edge = np.array(pts[f"{side}_side"]["a"], np.float64) * sc
            ends[k] = skin.query.closest((c - up * np.linalg.norm(edge - c))[None])[0][0]
        else:
            ends[k] = guides[1][low]
        share = np.array(list(spokes.values()))
        d = _distance(skin, c[None], 3.0 * float(np.linalg.norm(ends - c, axis=1).max()))
        far = d[skin.near(ends)] * share
        if not np.isfinite(far).all():
            raise ValueError(f"the skin does not run from {centre} to the points round it: one may sit on another part")
        # directions in the plane the anchors lie in
        _, _, axes = np.linalg.svd(ends - ends.mean(0))
        u, v = axes[0], axes[1]
        ang = np.arctan2((ends - c) @ v, (ends - c) @ u)
        o = np.argsort(ang)
        p = skin.V - c
        reach = np.interp(np.arctan2(p @ v, p @ u), np.r_[ang[o[-1]] - 2 * np.pi, ang[o], ang[o[0]] + 2 * np.pi],
                          np.r_[far[o[-1]], far[o], far[o[0]]])
        out |= d < reach
    return out


def transfer(a: BodyMesh, m: BodyMap, match: dict, detail: float | None = None, part: str = "breasts",
             size: float = 1.0, smooth: int = 0) -> tuple[BodyMesh, dict]:
    """(A's mesh with the region taken from B, report). ``detail``: edge length inside, metres; default B's own.
    ``part``: how much of it, one of PARTS. ``size``: nipples only, 0.8 makes them 80 % as large as B's.
    ``smooth``: A's own coarse triangles are first cut into four and rounded this many times, except on
    fingers, toes and other thin parts."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    if part != "nipples" and size != 1.0:
        raise ValueError("size is for nipples only")
    if not SIZES[0] <= size <= SIZES[1]:
        raise ValueError(f"size is {SIZES[0]:g} to {SIZES[1]:g}")
    if not 0 <= smooth <= SMOOTHEST:
        raise ValueError(f"smooth is 0 to {SMOOTHEST}")
    skin, sc = m.a, match["a"]["scale"]
    given = len(a.F)
    if smooth:
        a = smoother(a, smooth, 1 / sc)
        skin = Skin(a, sc, np.array([p["a"] for p in match["points"].values() if "a" in p]) * sc)
    patches = part == "nipples"
    hold = region(skin, match, m.guides, part, size)[skin.F]
    inside = hold.any(1) if patches else hold.all(1)  # a patch fades out inside whole triangles: no ragged edge
    if inside.sum() < 4:
        raise ValueError("the region holds no skin: the points are too close together for this mesh")
    pick = np.zeros(len(a.F), bool)
    pick[skin.faces[inside]] = True
    dots = _dots(skin.V, skin.F[inside])

    if detail is None:  # B's own spacing where the region lands
        hit = np.unique(m.b.query.closest(m(skin.V[skin.F[inside]].mean(1)))[1])
        detail = float(np.median(S.edge_lengths(m.b.V, m.b.F[hit]))) / m.scale * size
    detail = max(detail, FINEST)
    while True:  # a very dense source: the finest detail that fits, which the report names
        try:
            sizes = _sizes(dots, detail)
            wide = pick | _around(skin, sizes, len(a.F))
            P, W, F, new, VT, FT, tag = S.split_long(a.V * sc, skin.weld, a.F, wide, sizes, a.VT, a.FT,
                                                     2 * a.M + pick)
            break
        except S.TooFine:
            detail *= 1.1
    M, reg = tag // 2, tag % 2 == 1  # reg: the region itself, without the graded ring round it
    # one row per position from here on
    ids, first, inv = np.unique(W, return_index=True, return_inverse=True)
    X, G = P[first], inv.ravel()[F]
    tips = np.array([match["points"][ROUND[match["list"]][side][0]]["a"] for side in ROUND[match["list"]]]) * sc
    if patches:  # cut round on the fine triangles: whole coarse ones made the patch larger, and the nipple with it
        from scipy.spatial import KDTree

        use, H = np.unique(G[new], return_inverse=True)
        d = np.full(len(X), np.inf)
        d[use] = S.walk(X[use], H.reshape(-1, 3), KDTree(X[use]).query(tips)[1], NIPPLE * size)
        reg &= np.isfinite(d[G]).all(1)
    free = np.zeros(len(ids), bool)
    free[G[reg]] = True
    free[G[~reg]] = False  # the region's edge stays A's
    own = np.zeros(len(a.F), bool)
    own[skin.faces] = True
    order = np.concatenate([np.flatnonzero(~wide), np.full(int(new.sum()), -1)])  # split_long's row order
    patch = new | np.where(order >= 0, own[order], False)
    tie = np.zeros(len(ids), bool)
    edge = np.unique(G[reg])
    tie[edge[~free[edge]]] = True
    rim = X[tie]
    from scipy.spatial import KDTree

    band = KDTree(rim).query(X)[0] < RINGS
    patch &= (free | tie | band)[G].all(1)
    use, H = np.unique(G[patch], return_inverse=True)
    H = H.reshape(-1, 3)
    fr = free[use]
    x = X[use]
    if fr.all() or not fr.any():
        raise ValueError("the region has no surroundings to blend into")
    near = KDTree(tips).query(x)[1] if patches else np.zeros(len(x), int)
    look = x
    if size != 1.0:  # a patch at 80 % shows what B has at 1/0.8 of the distance from the tip
        look = skin.query.closest(tips[near] + (x - tips[near]) / size)[0]
    y = m(look)
    if patches:
        y = _round_tips(m, look, y, near, tips, match, fr)
    y = _settle(m, y, H, fr)
    q, turn = np.empty_like(x), np.empty((len(x), 3, 3))
    for k in np.unique(near):
        g = near == k
        s, R, t = similarity(x[g & ~fr], y[g & ~fr])  # B's pose (and with ``size``, its scale) at the region's surroundings
        q[g], turn[g] = (y[g] - t) @ R / s, R
    B = S.smoothness(x, H)
    solve, rest = splu(B[fr][:, fr].tocsc()).solve, B[fr][:, ~fr]
    c = np.empty_like(x)
    c[~fr] = (x - q)[~fr]
    c[fr] = solve(-(rest @ c[~fr]))
    x2 = x.copy()
    x2[fr] = q[fr] + c[fr]
    if patches:  # A's own skin drawn smoothly across the patch, and B's relief above its own smooth skin, fading out
        base = solve(-(rest @ x[~fr]))
        weight = np.where(fr, 0.0, S.laplacian(x, H)[1] / (SOFT * size) ** 4)
        under = splu((B + diags(weight)).tocsc()).solve(weight[:, None] * q)[fr]
        start = KDTree(x).query(tips)[1]
        far = np.clip((S.walk(x, H, start, NIPPLE * size)[fr] / (NIPPLE * size) - FADE) / (1 - FADE), 0, 1)
        x2[fr] = base + (1 - far * far * (3 - 2 * far))[:, None] * (q[fr] - under)
    X2 = X.copy()
    X2[use[fr]] = x2[fr]
    V = np.concatenate([a.V, P[len(a.V):] / sc])
    moved = free[inv.ravel()]
    V[moved] = X2[inv.ravel()[moved]] / sc
    poly = None if a.poly is None else np.where(order >= 0, a.poly[order], -1)
    out = replace(a, V=V, F=F, poly=poly, VT=a.VT if VT is None else VT, FT=a.FT if FT is None else FT, M=M)
    n0, n1 = S.face_normals(X, G), S.face_normals(X2, G)
    report = {"detail_mm": round(1e3 * detail, 2), "size": size,
              "triangles": [given, len(F)], "smooth": smooth, "points_in_region": int(free.sum()),
              "edge_turn_before_deg": _edge_turn(G, reg, n0), "edge_turn_after_deg": _edge_turn(G, reg, n1),
              "moved_max_mm": round(1e3 * float(np.linalg.norm(X2 - X, axis=1).max()), 2),
              "correction_max_mm": round(1e3 * float(np.linalg.norm(c[fr], axis=1).max()), 2),
              "turned_over": _turned_over(m, y, H, np.einsum("ij,ikj->ik", X2[use], turn), fr),
              "open_edges_added": _open_edges(G) - _open_edges(skin.weld[a.F])}
    return out, report


DOTS = 0.003  # m between the points that stand for the region when distances from it are asked


def _dots(V: np.ndarray, F: np.ndarray):
    """Points spread over a surface, to ask many distances from it: exact ones, to its triangles, are far slower."""
    from scipy.spatial import KDTree

    P, _, G, *_ = S.split_long(V, np.arange(len(V)), F, np.ones(len(F), bool), DOTS)
    return KDTree(P[np.unique(G)])


def _sizes(dots, detail: float):
    """The longest edge allowed at a place: B's detail in the region (``dots`` of it), growing with the distance from
    it. A fine patch joined straight to large triangles is a ring of long thin ones, which show as spikes when shaded
    smoothly. No place in the region is further than DOTS/sqrt(3) from a dot, so that much counts as inside."""
    return lambda p: detail + GROW * np.maximum(dots.query(p)[0] - DOTS / np.sqrt(3), 0.0)


def _around(skin, sizes, count: int) -> np.ndarray:
    """Mask of A's triangles (rows of its file) with an edge longer than ``_sizes`` allows. The others need no
    cut, so the graded ring ends where A's own triangles are small enough."""
    e, te = S.edges_of(skin.F)
    p, q = skin.V[e[:, 0]], skin.V[e[:, 1]]
    long = np.linalg.norm(p - q, axis=1) > sizes(0.5 * (p + q))
    out = np.zeros(count, bool)
    out[skin.faces[long[te].any(1)]] = True
    return out


def _distance(skin, centres: np.ndarray, reach: float) -> np.ndarray:
    """Distance along the skin from the nearest centre at each welded vertex. Walked on evenly split triangles:
    along a coarse mesh's own edges the region would come out ragged."""
    from scipy.spatial import KDTree

    near = KDTree(centres).query(skin.V)[0] < reach
    F = skin.F[near[skin.F].any(1)]
    P, _, F2, *_ = S.split_long(skin.V, np.arange(len(skin.V)), F, np.ones(len(F), bool), 0.003)
    used = np.unique(F2)
    start = used[KDTree(P[used]).query(centres)[1]]
    return S.walk(P, F2, start, reach)[:len(skin.V)]


def _pairs(G: np.ndarray):
    """(triangle, triangle) across every edge that two triangles share."""
    _, te = S.edges_of(G)
    e, tri = te.T.ravel(), np.tile(np.arange(len(G)), 3)
    o = np.argsort(e, kind="stable")
    e, tri = e[o], tri[o]
    start = np.flatnonzero(np.r_[True, np.diff(e) > 0])
    two = start[np.diff(np.r_[start, len(e)]) == 2]
    return tri[two], tri[two + 1]


def _edge_turn(G, reg, n) -> dict:
    """Angles between the triangles on either side of the region's edge."""
    i, j = _pairs(G)
    k = reg[i] != reg[j]
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n[i[k]], n[j[k]]), -1, 1)))
    return {"median": round(float(np.median(ang)), 2), "p95": round(float(np.percentile(ang, 95)), 2),
            "worst": round(float(ang.max()), 2)} if len(ang) else {}


def _round_tips(m: BodyMap, x: np.ndarray, y: np.ndarray, near: np.ndarray, tips: np.ndarray, match: dict,
                free: np.ndarray) -> np.ndarray:
    """B's skin laid evenly round each nipple: turned and sized as the map has it at the patch's edge, centred on B's
    own tip. The map itself follows the whole breast, so two breasts of a different shape stretch it to one side; the
    nipple then landed up to 11 mm beside the body's own, and its round areola came out oval."""
    out = np.empty_like(y)
    for k, side in enumerate(ROUND[match["list"]]):
        g, tip = near == k, np.array(match["points"][ROUND[match["list"]][side][0]]["b"], np.float64) * match["b"]["scale"]
        s, R, _ = similarity(x[g & ~free], y[g & ~free])
        out[g] = m.b.query.closest(tip + s * (x[g] - tips[k]) @ R.T)[0]
    return out


def _settle(m: BodyMap, y: np.ndarray, H: np.ndarray, free: np.ndarray, rounds: int = 12) -> np.ndarray:
    """Spread the points evenly along B's skin (each towards its neighbours' mean, then back onto the skin), so no
    triangle lies bunched or folded in a crease. The shape is untouched: every point stays on B."""
    from scipy.sparse import coo_matrix, diags

    e, _ = S.edges_of(H)
    n = len(y)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    A = diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    y = y.copy()
    for _ in range(rounds):
        nrm = S.vertex_normals(y, H)
        go = 0.5 * (A @ y - y)
        go -= np.einsum("ij,ij->i", go, nrm)[:, None] * nrm
        y[free] = m.b.query.closest(y[free] + go[free])[0]
    return y


def _turned_over(m: BodyMap, y: np.ndarray, H: np.ndarray, x2: np.ndarray, free: np.ndarray) -> int:
    """Moved triangles that face away from B's skin where they were taken from, or were turned by the correction."""
    H = H[free[H].any(1)]
    n, n2 = S.face_normals(y, H), S.face_normals(x2, H)
    skin = m.b.closest(y[H].mean(1), n)[1]
    return int(((np.einsum("ij,ij->i", n, skin) < 0) | (np.einsum("ij,ij->i", n, n2) < 0)).sum())


def _open_edges(G) -> int:
    _, te = S.edges_of(G)
    return int((np.bincount(te.ravel()) == 1).sum())
