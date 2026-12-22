# SPDX-License-Identifier: GPL-3.0-or-later
"""Poly cage editing (Edit mode M2): primitives as cages, fitting a cage to a field, and Blender's box-modelling
verbs on named faces.

Every verb takes a closed, outward-wound :class:`~splatchar.model.cage.Cage` and returns a new one; nothing is
changed in place. Faces keep their names (``Cage.names``): a face that is moved, extruded, inset or split keeps its
own name, and the faces a verb makes are named ``tag#k`` (``tag`` is the verb's caller's choice: Edit mode passes
the op id, so every new face says which op made it and ``tag`` alone names them all as a group). Creases follow
the edges they were on; a split edge passes its crease to both halves.

Fitting (:func:`fit`) is a least-squares solve with Catmull-Clark's subdivision matrix: the cage's points move so
the subdivided surface lies on a target field. Primitives promoted to cages (:func:`primitive`) use it for their
round parts, so a cylinder becomes a 16-sided cage whose subdivided wall sits on the exact cylinder.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np

from .cage import Cage, _ekey


class CageError(ValueError):
    """A verb that does not fit the cage: the message says why."""


# -- small helpers ----------------------------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-18 else v


def _names(c: Cage) -> list[str]:
    if c.names is None:
        c.names = [f"f#{i}" for i in range(len(c.faces))]
    return c.names


def _check_closed(c: Cage, what: str) -> Cage:
    bad = [e for e, fs in c.edges().items() if len(fs) != 2]
    if bad:
        raise CageError(f"{what} would leave the cage open ({len(bad)} edges with one face)")
    for f in c.faces:
        if len(f) < 3 or len(set(f)) != len(f):
            raise CageError(f"{what} would leave a face with fewer than three corners")
    return c


def _compact(c: Cage) -> Cage:
    """Drop vertices no face uses and renumber (creases, weights and vertex names follow)."""
    used = sorted({v for f in c.faces for v in f})
    if len(used) == len(c.verts):
        return c
    remap = {v: i for i, v in enumerate(used)}
    out = Cage(c.verts[used].copy(), [[remap[v] for v in f] for f in c.faces],
               {_ekey(remap[a], remap[b]) for a, b in c.creases if a in remap and b in remap},
               {_ekey(remap[a], remap[b]): w for (a, b), w in c.weights.items() if a in remap and b in remap},
               None if c.names is None else list(c.names),
               {remap[v]: n for v, n in c.vnames.items() if v in remap})  # fmt: skip
    return out


def _edge_tags(c: Cage) -> tuple[set, dict]:
    return set(c.creases), dict(c.weights)


def _split_edge_tags(c: Cage, a: int, b: int, chain: list[int]) -> None:
    """Edge a-b became the chain a, ..., b: its crease and weight go to every piece."""
    e = _ekey(a, b)
    sharp = e in c.creases
    w = c.weights.get(e)
    c.creases.discard(e)
    c.weights.pop(e, None)
    for u, v in zip(chain[:-1], chain[1:], strict=True):
        if sharp:
            c.creases.add(_ekey(u, v))
        elif w:
            c.weights[_ekey(u, v)] = w


def _drop_stale_tags(c: Cage) -> None:
    live = set(c.edges())
    c.creases = {e for e in c.creases if e in live}
    c.weights = {e: w for e, w in c.weights.items() if e in live}


# -- primitives as cages ------------------------------------------------------------------------------------------
BOX_ROLES = ("-z", "+z", "-y", "+y", "-x", "+x")  # Cage.cube's face order


def box(size) -> Cage:
    """A box cage in the shape's own frame: 8 corners, 6 named faces, every edge creased, so it is the box
    exactly; corners are named by their signs (+x+y+z)."""
    size = np.asarray(size, np.float64)
    c = Cage.cube(size)
    c.names = list(BOX_ROLES)
    c.creases = set(c.edges())
    for i, v in enumerate(c.verts):
        c.vnames[i] = "".join(("+" if v[k] > 0 else "-") + "xyz"[k] for k in range(3))
    return c


def _ring_cage(
    rings: list[np.ndarray],
    cap_lo: str | None,
    cap_hi: str | None,
    side: str,
    closed_ends: bool = True,
    sharp_rims: bool = True,
) -> Cage:
    """Stacked rings of n points (bottom to top) joined by quads named ``side#k``, closed by n-gon caps."""
    n = len(rings[0])
    pts = np.concatenate(rings)
    faces, names = [], []
    for j in range(len(rings) - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            faces.append([a, b, b + n, a + n])
            names.append(f"{side}#{j * n + i}")
    creases = set()
    if closed_ends:
        faces.append(list(range(n))[::-1])
        names.append(cap_lo or f"{side}#lo")
        top = (len(rings) - 1) * n
        faces.append([top + i for i in range(n)])
        names.append(cap_hi or f"{side}#hi")
        if sharp_rims:
            for i in range(n):
                creases.add(_ekey(i, (i + 1) % n))
                creases.add(_ekey(top + i, top + (i + 1) % n))
    return Cage(pts, faces, creases, names=names).oriented()


def _circle(radius: float, z: float, n: int) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(t), radius * np.sin(t), np.full(n, z)], 1)


def primitive(n: dict, segments: int = 16) -> tuple[Cage, float]:
    """The cage for a recipe shape node (its own frame, no transform) and the round it keeps: box, cylinder, cone,
    sphere, capsule or torus. Flat faces keep their role names (+z, -x ...); round ones are groups (``wall#k`` is
    part of ``wall``). A rounded box or cylinder is exact: a sharp cage that much smaller, with the round kept as
    the cage node's ``round`` (every point of the surface that far out). Round shapes are fitted so the subdivided
    cage lies on the exact shape (``levels`` 3)."""
    k = n["kind"]
    rnd = float(n.get("round", 0.0)) if k in ("box", "cylinder") else 0.0
    if rnd > 0 and n.get("flat"):
        raise CageError(f"that {k} has flat bevels, which a cage can only keep round: make them round, or take them "
                        "away, first")  # fmt: skip
    if k == "box":
        size = np.asarray(n["size"], np.float64) - 2.0 * rnd
        if np.any(size <= 0):
            raise CageError("that box is all round (its corner radius is half its size): it can't become a cage")
        return box(size), rnd
    if k in ("cylinder", "cone"):
        hh = 0.5 * float(n["height"]) - rnd
        r0, r1 = (float(n["radius"]) - rnd,) * 2 if k == "cylinder" else (float(n["radius1"]), float(n["radius2"]))
        if min(r0, r1) <= 0 or hh <= 0:
            raise CageError("a cone with a point (or a cylinder that is all round) can't become a cage in M2")
        side = "wall" if k == "cylinder" else "side"
        c = _ring_cage([_circle(r0, -hh, segments), _circle(r1, hh, segments)], "-z", "+z", side)
        core = dict(n, round=0.0) if k == "cylinder" else n
        if k == "cylinder":
            core = {"kind": "cylinder", "radius": r0, "height": 2.0 * hh}
        fit(c, _shape_sdf(core), levels=3, keep_z=_cap_vertices(c, hh))
        return c, rnd
    if k == "sphere":
        c = _quad_sphere(float(n["radius"]), 2)
        fit(c, _shape_sdf(n), levels=3)
        return c, 0.0
    if k == "capsule":
        a, b = np.asarray(n["a"], np.float64), np.asarray(n["b"], np.float64)
        rad = float(n["radius"])
        L = float(np.linalg.norm(b - a))
        m = max(8, segments // 2)
        lat = np.radians([70.0, 35.0, 0.0])
        rings = [_circle(rad * np.cos(p), -0.5 * L - rad * np.sin(p), m) for p in lat]
        rings += [_circle(rad * np.cos(p), 0.5 * L + rad * np.sin(p), m) for p in lat[::-1]]
        c = _ring_cage(rings, "surface#lo", "surface#hi", "surface", sharp_rims=False)
        z = _unit(b - a) if L > 0 else np.array([0.0, 0.0, 1.0])
        x = _unit(np.cross([0.0, 1.0, 0.0], z)) if abs(z[1]) < 0.9 else _unit(np.cross(z, [1.0, 0.0, 0.0]))
        y = np.cross(z, x)
        c.verts = 0.5 * (a + b) + c.verts @ np.stack([x, y, z])
        fit(c, _shape_sdf(n), levels=3)
        return c, 0.0
    if k == "torus":
        R, r = float(n["major"]), float(n["minor"])
        m = max(8, segments // 2)
        pts, faces, names = [], [], []
        for i in range(segments):
            t = 2 * np.pi * i / segments
            for j in range(m):
                s = 2 * np.pi * j / m
                pts.append([(R + r * np.cos(s)) * np.cos(t), (R + r * np.cos(s)) * np.sin(t), r * np.sin(s)])
        for i in range(segments):
            for j in range(m):
                a, b = i * m + j, i * m + (j + 1) % m
                c2, d = ((i + 1) % segments) * m + (j + 1) % m, ((i + 1) % segments) * m + j
                faces.append([a, d, c2, b])
                names.append(f"surface#{i * m + j}")
        c = Cage(np.asarray(pts, np.float64), faces, names=names).oriented()
        fit(c, _shape_sdf(n), levels=3)
        return c, 0.0
    raise CageError(f"a {k} can't become a cage in M2 (boxes, cylinders, cones, spheres, capsules and tori can)")


def _shape_sdf(n: dict) -> Callable[[np.ndarray], np.ndarray]:
    from .recipe import Recipe

    node = {kk: v for kk, v in n.items() if kk != "transform"}
    r = Recipe(name="probe", nodes={"s": node}, root="s")
    return r.distance


def _cap_vertices(c: Cage, hh: float) -> set[int]:
    return {i for i, v in enumerate(c.verts) if abs(abs(v[2]) - hh) < 1e-9}


def _quad_sphere(radius: float, k: int) -> Cage:
    """A cube split k x k on each side and pushed out to the sphere (names ``surface#i``)."""
    pts: dict[tuple, int] = {}
    P = []

    def vid(p):
        key = tuple(np.round(p, 9))
        if key not in pts:
            pts[key] = len(P)
            P.append(p)
        return pts[key]

    faces, names = [], []
    g = np.linspace(-1.0, 1.0, k + 1)
    for ax in range(3):
        for sgn in (-1.0, 1.0):
            u, v = [a for a in range(3) if a != ax]
            for i in range(k):
                for j in range(k):
                    quad = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[ax], p[u], p[v] = sgn, g[i + di], g[j + dj]
                        quad.append(vid(p))
                    faces.append(quad)
                    names.append(f"surface#{len(names)}")
    V = np.asarray(P, np.float64)
    V = radius * V / np.linalg.norm(V, axis=1, keepdims=True)
    return Cage(V, faces, names=names).oriented()


# -- fitting --------------------------------------------------------------------------------------------------------
def fit(
    c: Cage,
    distance: Callable[[np.ndarray], np.ndarray],
    levels: int = 3,
    iters: int = 8,
    smooth: float = 1e-3,
    keep: set[int] | None = None,
    keep_z: set[int] | None = None,
) -> Cage:
    """Move the cage's points (in place) so its subdivided surface lies on the zero set of ``distance``: each
    round projects the subdivided points onto the surface (Newton steps on the field) and solves the least squares
    ``min |M x - target|^2 + smooth |x - x_prev|^2`` with the subdivision matrix M. Creased corners stay put;
    ``keep`` holds more vertices fixed, ``keep_z`` fixes only their height (cylinder caps stay flat)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    oc = c.oriented()
    c.faces = oc.faces
    _, M = c.subdivision(levels)
    x = c.verts.copy()
    nv = len(x)
    fixed = set(keep or ())
    cnt = defaultdict(int)
    for e in c.creases:
        cnt[e[0]] += 1
        cnt[e[1]] += 1
    fixed |= {v for v, k in cnt.items() if k >= 3}
    lo, hi = x.min(0), x.max(0)
    size = float(np.max(hi - lo)) or 1.0
    eps = 1e-5 * size
    lam = smooth * float(M.multiply(M).sum()) / max(nv, 1)
    A = (M.T @ M + lam * sp.identity(nv)).tocsc()
    solve = splu(A)
    for _ in range(iters):
        P = M @ x
        y = P.copy()
        for _ in range(3):
            d = distance(y)
            g = np.stack([(distance(y + eps * e) - distance(y - eps * e)) / (2 * eps) for e in np.eye(3)], 1)
            gn = np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            y = y - (d[:, None] * g) / gn**2
        new = np.stack([solve.solve(M.T @ y[:, k] + lam * x[:, k]) for k in range(3)], 1)
        for v in fixed:
            new[v] = x[v]
        for v in keep_z or ():
            new[v, 2] = x[v, 2]
        if np.max(np.abs(new - x)) < 1e-9 * size:
            x = new
            break
        x = new
    c.verts = x
    return c


def fit_error(c: Cage, distance: Callable[[np.ndarray], np.ndarray], levels: int = 3) -> float:
    """The largest distance of the subdivided cage's points from the target surface."""
    sub, _ = c.subdivision(levels)
    return float(np.max(np.abs(distance(sub.verts))))


# -- moving -----------------------------------------------------------------------------------------------------------
FALLOFFS = ("smooth", "sphere", "root", "sharp", "linear", "constant")


def falloff_weights(c: Cage, verts: list[int], radius: float, curve: str = "smooth", connected: bool = False
                    ) -> np.ndarray:  # fmt: skip
    """Blender's proportional editing: 1 on the moved vertices, falling to 0 at ``radius`` (straight-line
    distance, or along the cage's edges when ``connected``)."""
    if curve not in FALLOFFS:
        raise CageError(f"falloff must be one of {', '.join(FALLOFFS)}")
    w = np.zeros(len(c.verts))
    sel = np.asarray(sorted(set(verts)), int)
    w[sel] = 1.0
    if radius <= 0:
        return w
    if connected:
        import heapq

        nb = defaultdict(list)
        for a, b in c.edges():
            L = float(np.linalg.norm(c.verts[a] - c.verts[b]))
            nb[a].append((b, L))
            nb[b].append((a, L))
        dist = np.full(len(c.verts), np.inf)
        dist[sel] = 0.0
        heap = [(0.0, int(v)) for v in sel]
        while heap:
            d, v = heapq.heappop(heap)
            if d > dist[v] or d > radius:
                continue
            for u, L in nb[v]:
                if d + L < dist[u]:
                    dist[u] = d + L
                    heapq.heappush(heap, (d + L, u))
    else:
        from scipy.spatial import cKDTree

        dist = cKDTree(c.verts[sel]).query(c.verts)[0]
    t = np.clip(1.0 - dist / radius, 0.0, 1.0)
    curve_w = {"smooth": 3 * t**2 - 2 * t**3, "sphere": np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1)), "root": np.sqrt(t),
               "sharp": t**2, "linear": t, "constant": (t > 0).astype(float)}[curve]  # fmt: skip
    return np.maximum(w, curve_w)


def transform(c: Cage, verts: list[int], matrix: np.ndarray, pivot, offset, weights: np.ndarray | None = None
              ) -> Cage:  # fmt: skip
    """Move vertices by ``x -> pivot + matrix (x - pivot) + offset``, blended by ``weights`` (proportional
    editing; the selected vertices have weight 1)."""
    out = c.copy()
    piv = np.asarray(pivot, np.float64)
    full = piv + (c.verts - piv) @ np.asarray(matrix, np.float64).T + np.asarray(offset, np.float64)
    w = np.zeros(len(c.verts))
    w[np.asarray(sorted(set(verts)), int)] = 1.0
    if weights is not None:
        w = np.maximum(w, weights)
    out.verts = c.verts + w[:, None] * (full - c.verts)
    return out


# -- growing ----------------------------------------------------------------------------------------------------------
def _boundary(c: Cage, sel: set[int]) -> list[tuple[int, int]]:
    """Directed boundary edges of a face region (as its faces wind them)."""
    seen: dict[tuple[int, int], int] = {}
    for fi in sorted(sel):
        f = c.faces[fi]
        for i in range(len(f)):
            e = (f[i], f[(i + 1) % len(f)])
            if (e[1], e[0]) in seen:
                del seen[(e[1], e[0])]
            else:
                seen[e] = fi
    return list(seen)


def _outer_name(c: Cage, sel: set[int], a: int, b: int) -> str:
    names = _names(c)
    for fi in c.edges()[_ekey(a, b)]:
        if fi not in sel:
            return names[fi]
    return ""


def extrude(c: Cage, faces: list[int], offset, tag: str) -> Cage:
    """Extrude a region of faces by ``offset`` (a number: along their mean normal; or a 3-vector). The region's
    faces keep their names on top; the walls are ``tag#k`` in order of the face each one stands on."""
    c = c.oriented()
    _names(c)
    sel = set(int(f) for f in faces)
    if not sel:
        raise CageError("extrude needs at least one face")
    if np.ndim(offset) == 0:
        nrm = _unit(np.mean([c.face_normal(f) for f in sel], axis=0))
        off = float(offset) * nrm
    else:
        off = np.asarray(offset, np.float64)
    bnd = _boundary(c, sel)
    if not bnd:
        raise CageError("those faces close a whole piece: there is no edge to extrude from")
    bnd.sort(key=lambda e: (_outer_name(c, sel, *e), e))
    region = sorted({v for fi in sel for v in c.faces[fi]})
    out = c.copy()
    newv = {v: len(c.verts) + i for i, v in enumerate(region)}
    out.verts = np.vstack([c.verts, c.verts[region] + off])
    for fi in sel:
        out.faces[fi] = [newv[v] for v in c.faces[fi]]
    walls = [[a, b, newv[b], newv[a]] for a, b in bnd]
    out.faces += walls
    out.names = list(c.names) + [f"{tag}#{k}" for k in range(len(walls))]
    # edges inside the region move up with it; a creased rim stays creased at the foot and on top, and a wall's
    # upright edge is creased where both rim edges at its foot are (an extruded box stays a box)
    inner = {_ekey(f[i], f[(i + 1) % len(f)]) for fi in sel for f in [c.faces[fi]] for i in range(len(f))}
    rim = {_ekey(a, b) for a, b in bnd}
    inner -= rim
    up = lambda e: _ekey(newv[e[0]], newv[e[1]])  # noqa: E731
    out.creases = {up(e) if e in inner else e for e in c.creases}
    out.creases |= {up(e) for e in c.creases if e in rim}
    out.weights = {up(e) if e in inner else e: w for e, w in c.weights.items()}
    out.weights.update({up(e): w for e, w in c.weights.items() if e in rim})
    sharp_rim = defaultdict(int)
    for e in rim & c.creases:
        sharp_rim[e[0]] += 1
        sharp_rim[e[1]] += 1
    out.creases |= {_ekey(v, newv[v]) for v, k in sharp_rim.items() if k >= 2}
    out.vnames = {(newv.get(v, v)): n for v, n in c.vnames.items()}
    return _check_closed(_compact(out), "that extrude")


def inset(c: Cage, faces: list[int], thickness: float, tag: str, depth: float = 0.0) -> Cage:
    """Inset each face by ``thickness`` metres (its edges move in, parallel), then push the inner face ``depth``
    along its normal. The inner face keeps the face's name; the rim faces are ``tag#k``."""
    c = c.oriented()
    _names(c)
    out = c.copy()
    k = 0
    for fi in sorted(set(int(f) for f in faces)):
        f = c.faces[fi]
        P = c.verts[f]
        n = c.face_normal(fi)
        m = len(f)
        inner = []
        for i in range(m):
            dp = _unit(P[i] - P[i - 1])
            dn = _unit(P[(i + 1) % m] - P[i])
            m1, m2 = np.cross(n, dp), np.cross(n, dn)
            denom = 1.0 + float(m1 @ m2)
            if denom < 1e-6:
                raise CageError("that face folds back on itself: inset can't offset it")
            inner.append(P[i] + thickness * (m1 + m2) / denom + depth * n)
        inner = np.asarray(inner)
        # the inner edges must keep their direction (a wider inset than the face turns them over)
        for i in range(m):
            if float((inner[(i + 1) % m] - inner[i]) @ (P[(i + 1) % m] - P[i])) <= 0:
                raise CageError(f"an inset of {thickness * 1000:g} mm is wider than the face")
        base = len(out.verts)
        out.verts = np.vstack([out.verts, inner])
        ids = list(range(base, base + m))
        for i in range(m):
            j = (i + 1) % m
            out.faces.append([f[i], f[j], ids[j], ids[i]])
            out.names.append(f"{tag}#{k}")
            k += 1
        out.faces[fi] = ids
    return _check_closed(out, "that inset")


def spin(c: Cage, face: int, axis, centre, degrees: float, steps: int, tag: str) -> Cage:
    """Sweep a face round ``axis`` through ``centre`` by ``degrees`` in ``steps`` (Blender's Spin on one face):
    the face ends turned, keeping its name; each step's walls are ``tag#k``."""
    if not 0 < abs(degrees) < 360:
        raise CageError("spin turns by more than 0 and less than 360 degrees (Bridge closes a full ring)")
    if not 1 <= steps <= 256:
        raise CageError("steps must be from 1 to 256")
    from .sdf import rotation_matrix

    ax = _unit(np.asarray(axis, np.float64))
    ctr = np.asarray(centre, np.float64)
    fv = c.verts[c.faces[face]]
    size = float(np.max(np.ptp(c.verts, axis=0))) or 1.0
    if np.any(np.linalg.norm(np.cross(fv - ctr, ax), axis=1) < 1e-6 * size):
        raise CageError("the spin axis runs through a corner of the face: move the pivot off the face")
    out = c.oriented()
    _names(out)
    walls = 0
    for s in range(steps):
        rot = _axis_angle(ax, np.radians(degrees) / steps)
        fi = face
        before = out
        out = extrude(out, [fi], np.zeros(3), f"{tag}~{s}")
        region = sorted(set(out.faces[fi]))
        out.verts[region] = ctr + (out.verts[region] - ctr) @ rot.T
        # rename this step's walls into one numbering
        for i in range(len(before.faces), len(out.faces)):
            out.names[i] = f"{tag}#{walls}"
            walls += 1
    del rotation_matrix
    return _check_closed(out, "that spin")


def _axis_angle(ax: np.ndarray, a: float) -> np.ndarray:
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


# -- cutting ------------------------------------------------------------------------------------------------------
def _insert_on_edge(c: Cage, a: int, b: int, ts: list[float]) -> list[int]:
    """Put new vertices on edge a-b at fractions ``ts`` (from a); every face with that edge gets them. Returns the
    chain a, new..., b."""
    pts = [c.verts[a] + t * (c.verts[b] - c.verts[a]) for t in ts]
    base = len(c.verts)
    c.verts = np.vstack([c.verts, np.asarray(pts).reshape(-1, 3)])
    new = list(range(base, base + len(ts)))
    for fi, f in enumerate(c.faces):
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            if (u, v) == (a, b):
                c.faces[fi] = f[: i + 1] + new + f[i + 1 :]
                break
            if (u, v) == (b, a):
                c.faces[fi] = f[: i + 1] + new[::-1] + f[i + 1 :]
                break
    chain = [a, *new, b]
    _split_edge_tags(c, a, b, chain)
    return chain


def _split_face(c: Cage, fi: int, u: int, v: int, name: str) -> int:
    """Cut face ``fi`` along the chord u-v (two of its corners, not neighbours). The part with the face's first
    corner keeps the face's name (so the same piece keeps it whatever sizes come in upstream); the other is
    ``name``. Returns the new face's index."""
    f = c.faces[fi]
    if u not in f or v not in f:
        raise CageError("the cut's ends are not on one face")
    i, j = f.index(u), f.index(v)
    m = len(f)
    if (j - i) % m in (0, 1) or (i - j) % m == 1:
        raise CageError("a cut between neighbouring corners would make no new face")
    a = [f[(i + k) % m] for k in range((j - i) % m + 1)]  # u ... v
    b = [f[(j + k) % m] for k in range((i - j) % m + 1)]  # v ... u
    if f[0] in b and f[0] not in a:
        a, b = b, a
    c.faces[fi] = a
    c.faces.append(b)
    _names(c).append(name)
    return len(c.faces) - 1


def knife(c: Cage, points: list, tag: str) -> Cage:
    """Cut along a path of points, each a vertex ``("v", i)`` or a point on an edge ``("e", a, b, t)`` (t from a).
    Every two points in a row must share a face, which is cut between them; the piece that does not follow the
    path's first corner in the face's winding becomes ``tag#k``."""
    if len(points) < 2:
        raise CageError("a knife cut needs at least two points")
    out = c.oriented()
    _names(out)
    ids = []
    # edge points on one edge go in together, in order along it
    by_edge: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
    for k, p in enumerate(points):
        if p[0] == "e":
            a, b, t = int(p[1]), int(p[2]), float(p[3])
            if not 0.0 < t < 1.0:
                raise CageError("a knife point on an edge sits strictly between its ends (0 < t < 1)")
            if _ekey(a, b) not in out.edges():
                raise CageError(f"{a}-{b} is not an edge of the cage")
            if a > b:
                a, b, t = b, a, 1.0 - t
            by_edge[(a, b)].append((t, k))
    where: dict[int, int] = {}
    for (a, b), lst in by_edge.items():
        lst.sort()
        chain = _insert_on_edge(out, a, b, [t for t, _ in lst])
        for (_, k), v in zip(lst, chain[1:-1], strict=True):
            where[k] = v
    for k, p in enumerate(points):
        ids.append(where[k] if p[0] == "e" else int(p[1]))
    cut = 0
    for u, v in zip(ids[:-1], ids[1:], strict=True):
        if u == v:
            continue
        if _ekey(u, v) in out.edges():
            continue  # along an existing edge: nothing to cut
        shared = [fi for fi, f in enumerate(out.faces) if u in f and v in f]
        if not shared:
            raise CageError("two points of the cut in a row must be on one face")
        _split_face(out, shared[0], u, v, f"{tag}#{cut}")
        cut += 1
    if cut == 0:
        raise CageError("that cut runs only along existing edges: nothing to cut")
    return _check_closed(out, "that cut")


def ring(c: Cage, a: int, b: int) -> list[tuple[int, int]]:
    """The edge ring through edge a-b, each edge directed so the ring's cuts run parallel (Blender's Ctrl+R): it
    crosses quads to their opposite edge and stops at a face that is not a quad, or comes back round."""
    emap = c.edges()
    if _ekey(a, b) not in emap:
        raise CageError(f"{a}-{b} is not an edge of the cage")
    out = [(a, b)]
    seen_f: set[int] = set()
    for start in emap[_ekey(a, b)]:
        e, fi = (a, b), start
        chain = []
        while fi not in seen_f:
            f = c.faces[fi]
            if len(f) != 4:
                break
            seen_f.add(fi)
            i = next(k for k in range(4) if {f[k], f[(k + 1) % 4]} == set(e))
            p0 = f[i]
            q1, q0 = f[(i + 2) % 4], f[(i + 3) % 4]  # opposite edge: p1-q1 and p0-q0 are the sides
            nxt = (q0, q1) if p0 == e[0] else (q1, q0)
            if _ekey(*nxt) == _ekey(a, b):
                break
            chain.append(nxt)
            others = [g for g in emap[_ekey(*nxt)] if g != fi]
            if not others:
                break
            e, fi = nxt, others[0]
        if start == emap[_ekey(a, b)][0]:
            out += chain
        else:
            out = chain[::-1] + out
    return out


def loopcut(c: Cage, a: int, b: int, count: int, slide: float, tag: str) -> tuple[Cage, list[list[int]]]:
    """Ctrl+R on a cage: ``count`` evenly spaced loops across the ring of edge a-b, shifted by ``slide``
    (-1..1 of a gap). Each ring face keeps its name on the part by its first corner; the others are ``tag#k``.
    Returns the cage and the new loops' vertices (one list per cut)."""
    if not 1 <= count <= 64:
        raise CageError("count must be from 1 to 64")
    if not -1.0 < slide < 1.0:
        raise CageError("slide must be between -1 and 1")
    out = c.oriented()
    _names(out)
    edges = ring(out, a, b)
    gap = 1.0 / (count + 1)
    ts = [(k + 1) * gap + slide * 0.5 * gap for k in range(count)]
    chains = {}
    for u, v in edges:
        chains[(u, v)] = _insert_on_edge(out, u, v, ts)
    loops = [[chains[e][k + 1] for e in edges] for k in range(count)]
    # cut each ring face between matching new points
    k = 0
    for (u, v), (u2, v2) in zip(edges, edges[1:] + edges[:1], strict=True):
        ch1, ch2 = chains[(u, v)], chains[(u2, v2)]
        for j in range(count):
            p, q = ch1[j + 1], ch2[j + 1]
            shared = [fi for fi, f in enumerate(out.faces) if p in f and q in f]
            if not shared or _ekey(p, q) in out.edges():
                continue
            _split_face(out, shared[0], p, q, f"{tag}#{k}")
            k += 1
    return _check_closed(out, "that loop cut"), loops


def bridge(c: Cage, fa: int, fb: int, tag: str) -> Cage:
    """Join two faces with a tunnel (Blender's Bridge Edge Loops on two faces' rims): both faces go, quads named
    ``tag#k`` link their rims, turned to the pairing with the shortest edges. The faces need the same number of
    corners and no corner in common."""
    c = c.oriented()
    _names(c)
    A, B = c.faces[fa], c.faces[fb]
    if fa == fb:
        raise CageError("bridge needs two different faces")
    if len(A) != len(B):
        raise CageError(f"bridge joins faces with the same number of corners ({len(A)} and {len(B)})")
    if set(A) & set(B):
        raise CageError("those faces share a corner: bridge needs two separate faces")
    m = len(A)
    Bv = B[::-1]  # opposite winding: the tunnel's walls face out
    best = None
    for s in range(m):
        d = sum(float(np.linalg.norm(c.verts[A[i]] - c.verts[Bv[(i + s) % m]])) for i in range(m))
        if best is None or d < best[0]:
            best = (d, s)
    s = best[1]
    out = c.copy()
    keep = [i for i in range(len(c.faces)) if i not in (fa, fb)]
    out.faces = [c.faces[i] for i in keep]
    out.names = [c.names[i] for i in keep]
    for i in range(m):
        a0, a1 = A[i], A[(i + 1) % m]
        b0, b1 = Bv[(i + s) % m], Bv[(i + 1 + s) % m]
        out.faces.append([a1, a0, b0, b1])
        out.names.append(f"{tag}#{i}")
    out = out.oriented()
    return _check_closed(out, "that bridge")


# -- sliding, merging, dissolving --------------------------------------------------------------------------------
def slide(c: Cage, verts: list[int], value: float) -> Cage:
    """Edge Slide: each vertex of an edge loop slides along the edge beside it that leaves the loop, towards one
    side (``value`` > 0) or the other (< 0), as a fraction of that edge."""
    if not -1.0 < value < 1.0:
        raise CageError("slide must be between -1 and 1")
    sel = list(dict.fromkeys(int(v) for v in verts))
    loop_edges = {_ekey(a, b) for a in sel for b in sel if a < b and _ekey(a, b) in c.edges()}
    if not loop_edges:
        raise CageError("edge slide needs the vertices of an edge loop (two or more joined)")
    # each loop edge, directed as some face winds it: that face's side is +
    side_of: dict[int, tuple[int | None, int | None]] = {}
    emap = c.edges()
    ref = sorted(loop_edges)[0]
    order = _chain(loop_edges, ref)
    plus: dict[int, int] = {}
    minus: dict[int, int] = {}
    for a, b in order:
        fs = emap[_ekey(a, b)]
        for fi in fs:
            f = c.faces[fi]
            m = len(f)
            i = f.index(a)
            fwd = f[(i + 1) % m] == b
            # in a face winding a->b, the corner after b and before a are on that face's side
            if fwd:
                nb_b, nb_a = f[(f.index(b) + 1) % m], f[(i - 1) % m]
                plus.setdefault(a, nb_a)
                plus.setdefault(b, nb_b)
            else:
                nb_a, nb_b = f[(i + 1) % m], f[(f.index(b) - 1) % m]
                minus.setdefault(a, nb_a)
                minus.setdefault(b, nb_b)
    del side_of
    out = c.copy()
    for v in sel:
        tgt = plus.get(v) if value > 0 else minus.get(v)
        if tgt is None or tgt in sel:
            continue
        out.verts[v] = c.verts[v] + abs(value) * (c.verts[tgt] - c.verts[v])
    return out


def _chain(edges: set, start: tuple[int, int]) -> list[tuple[int, int]]:
    """Order loop edges into a directed chain from ``start``."""
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    out = [start]
    used = {start}
    for fwd in (True, False):
        cur = start[1] if fwd else start[0]
        prev = start[0] if fwd else start[1]
        while True:
            nxt = [w for w in adj[cur] if w != prev and _ekey(cur, w) not in used]
            if not nxt:
                break
            w = nxt[0]
            used.add(_ekey(cur, w))
            e = (cur, w) if fwd else (w, cur)
            if fwd:
                out.append(e)
            else:
                out.insert(0, e)
            prev, cur = cur, w
    return out


def merge(c: Cage, verts: list[int], at) -> Cage:
    """Merge vertices into one at point ``at`` (Blender's M: at centre, first, last or the cursor). Faces that
    shrink below three corners go."""
    sel = sorted(set(int(v) for v in verts))
    if len(sel) < 2:
        raise CageError("merge needs two or more vertices")
    keep = sel[0]
    out = c.copy()
    out.verts[keep] = np.asarray(at, np.float64)
    remap = {v: keep for v in sel}
    return _collapse(out, remap, "that merge")


def merge_by_distance(c: Cage, distance: float) -> tuple[Cage, int]:
    """Weld vertices closer than ``distance`` (each cluster at its centre); returns the cage and how many went."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = np.asarray(sorted(cKDTree(c.verts).query_pairs(float(distance))), np.int64).reshape(-1, 2)
    if not len(pairs):
        return c.copy(), 0
    n = len(c.verts)
    g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    out = c.copy()
    remap = {}
    for comp in range(k):
        mem = np.nonzero(lab == comp)[0]
        if len(mem) > 1:
            out.verts[mem[0]] = c.verts[mem].mean(0)
            for v in mem:
                remap[int(v)] = int(mem[0])
    return _collapse(out, remap, "merge by distance"), n - k


def _collapse(c: Cage, remap: dict[int, int], what: str) -> Cage:
    faces, names = [], []
    nm = _names(c)
    for f, n in zip(c.faces, nm, strict=True):
        g = []
        for v in f:
            w = remap.get(v, v)
            if not g or g[-1] != w:
                g.append(w)
        if len(g) > 1 and g[0] == g[-1]:
            g.pop()
        if len(set(g)) >= 3 and len(set(g)) == len(g):
            faces.append(g)
            names.append(n)
    if len(faces) < 4:  # a closed cage needs at least a tetrahedron
        raise CageError(f"{what} would flatten the cage to nothing")
    c.faces, c.names = faces, names
    c.creases = {_ekey(remap.get(a, a), remap.get(b, b)) for a, b in c.creases if remap.get(a, a) != remap.get(b, b)}
    c.weights = {_ekey(remap.get(a, a), remap.get(b, b)): w for (a, b), w in c.weights.items()
                 if remap.get(a, a) != remap.get(b, b)}  # fmt: skip
    c.vnames = {v: n for v, n in c.vnames.items() if v not in remap or remap[v] == v}
    _drop_stale_tags(c)
    return _check_closed(_compact(c), what)


def _join(f: list[int], g: list[int], a: int, b: int) -> list[int]:
    """Two faces sharing edge a-b, as one polygon (f's winding)."""
    i = f.index(a)
    if f[(i + 1) % len(f)] != b:
        a, b = b, a
        i = f.index(a)
    # f: ... a b ... ; g has b a. Walk f from b round to a, then g from a round to b.
    m, k = len(f), len(g)
    fi = f.index(b)
    out = [f[(fi + s) % m] for s in range(m)]  # b ... a
    gi = g.index(a)
    out += [g[(gi + s) % k] for s in range(1, k - 1)]  # after a ... before b
    return out


def dissolve_edges(c: Cage, edges: list[tuple[int, int]]) -> tuple[Cage, dict[str, str]]:
    """Remove edges, joining the two faces of each into one (the first face's name stays; the table says which
    names went where). Corners left between just two edges go too, as in Blender."""
    out = c.oriented()
    nm = _names(out)
    renamed: dict[str, str] = {}
    touched = set()
    for a, b in edges:
        fs = out.edges().get(_ekey(a, b), [])
        if len(fs) != 2 or fs[0] == fs[1]:
            raise CageError("that edge does not sit between two different faces")
        f0, f1 = sorted(fs)
        joined = _join(out.faces[f0], out.faces[f1], a, b)
        if len(set(joined)) != len(joined):
            raise CageError("dissolving that edge would make a face touch itself (dissolve the faces instead)")
        renamed[nm[f1]] = nm[f0]
        out.faces[f0] = joined
        del out.faces[f1]
        del nm[f1]
        out.creases.discard(_ekey(a, b))
        out.weights.pop(_ekey(a, b), None)
        touched |= {a, b}
    out = _drop_two_edge_corners(out, touched)
    _drop_stale_tags(out)
    return _check_closed(_compact(out), "that dissolve"), _final(renamed)


def _final(renamed: dict[str, str]) -> dict[str, str]:
    """Each old name to the face that finally carries it (a face can be joined into one that is joined on)."""
    out = {}
    for old in renamed:
        new, seen = renamed[old], {old}
        while new in renamed and new not in seen:
            seen.add(new)
            new = renamed[new]
        out[old] = new
    return out


def _drop_two_edge_corners(c: Cage, cand: set[int]) -> Cage:
    """Remove corners that only two edges meet at (left by a dissolve); the joined edge keeps the softer of the
    two creases."""
    for v in sorted(cand):
        emap = c.edges()  # again after each removal: two such corners can be neighbours
        nb = sorted({x for e in emap if v in e for x in e if x != v})
        if len(nb) != 2:
            continue
        e0, e1 = _ekey(v, nb[0]), _ekey(v, nb[1])
        w0 = 1.0 if e0 in c.creases else c.weights.get(e0, 0.0)
        w1 = 1.0 if e1 in c.creases else c.weights.get(e1, 0.0)
        c.faces = [[x for x in f if x != v] for f in c.faces]
        for e in (e0, e1):
            c.creases.discard(e)
            c.weights.pop(e, None)
        w = min(w0, w1)
        if w >= 1.0:
            c.creases.add(_ekey(*nb))
        elif w > 0.0:
            c.weights[_ekey(*nb)] = w
    return c


def dissolve_verts(c: Cage, verts: list[int]) -> tuple[Cage, dict[str, str]]:
    """Remove corners: the faces round each one become one face (named after the first of them)."""
    out = c.oriented()
    nm = _names(out)
    renamed: dict[str, str] = {}
    for v in verts:
        fan = [fi for fi, f in enumerate(out.faces) if v in f]
        if len(fan) < 2:
            raise CageError("that corner is not shared by faces that can join")
        # join the fan's faces edge by edge round v
        base = fan[0]
        rest = set(fan[1:])
        while rest:
            f = out.faces[base]
            i = f.index(v)
            joined = False
            for nb in (f[(i + 1) % len(f)], f[i - 1]):
                for g in list(rest):
                    if v in out.faces[g] and nb in out.faces[g]:
                        out.faces[base] = _join(out.faces[base], out.faces[g], v, nb)
                        renamed[nm[g]] = nm[base]
                        rest.discard(g)
                        joined = True
                        break
                if joined:
                    break
            if not joined:
                raise CageError("the faces round that corner don't make one fan")
        keep = [i for i in range(len(out.faces)) if i not in set(fan[1:])]
        ring = set(out.faces[base]) - {v}  # the joined face's corners: some may be left on two edges
        out.faces = [[x for x in out.faces[i] if x != v] for i in keep]
        out.names = [nm[i] for i in keep]
        nm = out.names
        out = _drop_two_edge_corners(out, ring)
        nm = _names(out)
    _drop_stale_tags(out)
    return _check_closed(_compact(out), "that dissolve"), _final(renamed)


def dissolve_faces(c: Cage, faces: list[int]) -> tuple[Cage, dict[str, str]]:
    """Join a connected patch of faces into one face (the first face's name stays)."""
    out = c.oriented()
    nm = _names(out)
    sel = sorted(set(int(f) for f in faces))
    if len(sel) < 2:
        raise CageError("dissolve faces needs two or more faces next to each other")
    bnd = _boundary(out, set(sel))
    if not bnd:
        raise CageError("dissolving every face would leave nothing: keep at least one face out")
    nxt = {}
    for a, b in bnd:
        if a in nxt:
            raise CageError("those faces don't join into one face with one rim (a hole or a pinch)")
        nxt[a] = b
    start = bnd[0][0]
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
        if len(loop) > len(nxt):
            raise CageError("those faces don't join into one face with one rim")
    if len(loop) != len(nxt):
        raise CageError("those faces aren't one patch (or the patch has a hole)")
    renamed = {nm[f]: nm[sel[0]] for f in sel[1:]}
    out.faces[sel[0]] = loop
    keep = [i for i in range(len(out.faces)) if i not in set(sel[1:])]
    out.faces = [out.faces[i] for i in keep]
    out.names = [nm[i] for i in keep]
    out = _drop_two_edge_corners(out, set(loop))
    _drop_stale_tags(out)
    return _check_closed(_compact(out), "that dissolve"), renamed


def crease(c: Cage, edges: list[tuple[int, int]], weight: float) -> Cage:
    """Set the crease weight of edges: 1 sharp, 0 smooth, between: sharp for that share of the subdivision
    levels (Blender's Shift+E)."""
    if not 0.0 <= weight <= 1.0:
        raise CageError("crease weight goes from 0 (smooth) to 1 (sharp)")
    out = c.copy()
    live = out.edges()
    for a, b in edges:
        e = _ekey(int(a), int(b))
        if e not in live:
            raise CageError(f"{a}-{b} is not an edge of the cage")
        out.creases.discard(e)
        out.weights.pop(e, None)
        if weight >= 1.0:
            out.creases.add(e)
        elif weight > 0.0:
            out.weights[e] = float(weight)
    return out


# -- meshes in ----------------------------------------------------------------------------------------------------
def from_polygons(points, polys: list[list[int]], names: list[str] | None = None,
                  sharp: set[tuple[int, int]] | None = None) -> Cage:  # fmt: skip
    """A cage from a closed polygon mesh (any n-gons). Duplicate points are welded first (imported meshes are
    often split at UV seams)."""
    V = np.asarray(points, np.float64).reshape(-1, 3)
    if not len(polys):
        raise CageError("the mesh has no faces")
    c = Cage(V.copy(), [list(map(int, f)) for f in polys], set(sharp or ()),
             names=list(names) if names is not None else [f"f#{i}" for i in range(len(polys))])  # fmt: skip
    size = float(np.max(V.max(0) - V.min(0))) or 1.0
    c, _ = merge_by_distance(c, 1e-7 * size) if _open(c) else (c, 0)
    return _check_closed(c, "that mesh").oriented()


def _open(c: Cage) -> bool:
    return any(len(fs) != 2 for fs in c.edges().values())
