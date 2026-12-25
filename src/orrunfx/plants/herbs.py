# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants without branches of wood: palms, grasses, ferns and other rosettes, flowers on stems, vines, mushrooms and moss.

Each is a stem or two (a Skeleton) and organs on it, like the trees, so everything after growing treats them alike."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .bloom import _ball, flower_sheet, fruit_sheet
from .foliage import Foliage, Organs
from .leaf import Sheet, blade, joined, leaf_sheet, placed, worn_blade
from .skeleton import UP, Skeleton, across, carried, turned, unit
from .species import Species

GOLD = math.radians(137.507764)


def _organs(sheet: Sheet, P, X, Z, size, rng, on=None, sun=None) -> Organs:
    n = len(P)
    X = unit(X)
    Z = unit(Z - X * np.sum(Z * X, 1, keepdims=True), (0.0, 0.0, 1.0))
    bad = np.abs(np.sum(Z * X, 1)) > 0.5
    Z = np.where(bad[:, None], across(X), Z)
    return Organs(sheet, np.asarray(P, float), X, Z, np.broadcast_to(size, n).astype(float), rng.uniform(size=n),
                  np.ones(n) if sun is None else np.asarray(sun, float), np.zeros(n, np.int64) if on is None else np.asarray(on))  # fmt: skip


def _fan(lean, turn) -> tuple[np.ndarray, np.ndarray]:
    """Directions ``lean`` radians from straight up towards ``turn``, and the face that looks up."""
    e = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(len(turn))])
    s, c = np.sin(lean)[:, None], np.cos(lean)[:, None]
    return e * s + UP * c, UP * s - e * c


def _nod(d, degrees: float, rng) -> np.ndarray:
    """Flowers turned to one side, most of them the same way (towards the light)."""
    if not degrees:
        return d
    a = rng.uniform(0, 2 * np.pi) + rng.normal(0, 0.5, len(d))
    e = np.column_stack([np.cos(a), np.sin(a), 0 * a])
    w = np.radians(degrees) * rng.uniform(0.75, 1.15, len(d))
    return unit(d * np.cos(w)[:, None] + e * np.sin(w)[:, None])


def _stem(P, r0: float, r1: float, kind: int = 0) -> Skeleton:
    n = len(P)
    return Skeleton.of(P, np.arange(n) - 1, R=np.linspace(r0, r1, n), born=np.linspace(0, 1, n), order=np.full(n, kind))


def _young(s: Species, age: float) -> float:
    """Size against a grown one: herbs are done in a season or a few."""
    return s.young(age)


def palm(s: Species, age: float, rng, detail: int, vigour: float) -> tuple[Skeleton, Foliage]:
    h = s.tall(age) * vigour
    r = max(s.trunk(age) / 200.0, 0.02)
    m = max(8, int(h / 0.25))
    t = np.linspace(0, 1, m)
    a, w = rng.uniform(0, 2 * np.pi), math.radians(s.wood.lean) * rng.uniform(0.5, 1.5)
    x = np.sin(t * np.pi * 0.5) * h * math.tan(w) + 0.012 * h * np.sin(t * 7 + a)
    P = np.column_stack([x * np.cos(a), x * np.sin(a), t * h])
    sk = _stem(P, r, r * 0.8)
    sk.R *= 1.0 + (s.wood.flare - 1.0) * np.exp(-P[:, 2] / max(s.wood.flare_height * 0.4, 1e-3))
    H, n = s.herb, max(3, int(s.herb.count * min(1.0, 0.35 + age / max(s.age, 1.0))))
    k = np.arange(n)
    f = (k + 0.5) / n  # 0 the newest leaf
    lean = np.radians(6 + (H.lean + 95.0) * f**0.85) + rng.normal(0, 0.05, n)
    X, Z = _fan(lean, k * GOLD + rng.normal(0, 0.1, n))
    fol = Foliage()
    size = min(1.0, 0.4 + 0.8 * age / max(s.age, 1.0)) * (0.62 + 0.38 * np.sin(np.pi * np.clip(f * 0.9 + 0.12, 0, 1))) * np.exp(rng.normal(0, 0.05, n))
    top = P[-1] + np.column_stack([X[:, 0], X[:, 1], np.zeros(n)]) * r * 0.6 - UP * (f * 0.35)[:, None] * min(1.0, h / 4)
    fol.parts["leaf"] = _organs(leaf_sheet(s.leaf, detail), top, X, Z, size, rng, np.full(n, m - 1), 1 - 0.6 * f)
    F = s.flower
    if F.fruit != "none" and F.fruit_per_shoot > 0:
        c = rng.poisson(F.fruit_per_shoot * 8)
        a = rng.uniform(0, 2 * np.pi, c)
        p = P[-1] + np.column_stack([np.cos(a), np.sin(a), rng.uniform(-1.2, -0.2, c)]) * r * 1.5
        fol.parts["fruit"] = _organs(fruit_sheet(F, detail), p, np.tile(-UP, (c, 1)) + rng.normal(0, 0.2, (c, 3)), across(np.tile(UP, (c, 1))), 1.0, rng, np.full(c, m - 1))
    return sk, fol


# (share, bend over the species' own, twist, where it is snapped, how far over, where it ends): what a meadow's blades look like once
# wind, feet and mouths have been at them. The first five are whole.
WORN = ((0.0, 0.35, 25.0, 0.0, 0.0, 1.0), (0.0, 0.7, -60.0, 0.0, 0.0, 1.0), (0.0, 1.1, 90.0, 0.0, 0.0, 1.0), (0.0, 1.6, -30.0, 0.0, 0.0, 1.0), (0.0, 2.2, 140.0, 0.0, 0.0, 1.0),
        (0.10, 0.4, 20.0, 0.38, 125.0, 1.0), (0.09, 0.6, -45.0, 0.56, 95.0, 1.0), (0.07, 0.5, 60.0, 0.72, 150.0, 0.93),
        (0.09, 0.5, 15.0, 0.0, 0.0, 0.42), (0.10, 0.8, -35.0, 0.0, 0.0, 0.62), (0.11, 1.2, 50.0, 0.0, 0.0, 0.8))  # fmt: skip


def _worn(s: Species, P, X, Z, size, a, rng, detail: int) -> dict[str, Organs]:
    """The blades of a tuft that has stood a while: no two bends alike, some snapped, bitten off, trodden flat or dry."""
    H, L, n, w = s.herb, s.leaf, len(P), min(1.0, s.herb.worn)
    share = np.array([k[0] for k in WORN]) * w
    share[:5] = (1.0 - share.sum()) / 5
    kind = rng.choice(len(WORN), n, p=share)
    flat = rng.uniform(size=n) < 0.14 * w  # trodden or blown down
    Xf, Zf = _fan(np.radians(rng.uniform(58, 84, n)), a + rng.normal(0, 0.9, n))
    X, Z = np.where(flat[:, None], Xf, X), np.where(flat[:, None], Zf, Z)
    dry = np.where(rng.uniform(size=n) < 0.2 * w * (1.0 + 1.5 * (kind >= 5)), rng.uniform(0.45, 1.0, n), 0.0)
    size = size * np.exp(rng.normal(0, 0.22 * w, n))
    out = {}
    for k, (_, bend, twist, snap, over, cut) in enumerate(WORN):
        o = kind == k
        if o.any():
            b = worn_blade(L.outline, L.wide, L.fold if detail else 0.0, H.arch * bend, twist, snap, over, cut, detail)
            out["leaf" + (str(k) if k else "")] = replace(_organs(b, P[o], X[o], Z[o], size[o], rng, sun=np.full(int(o.sum()), 0.8)), dry=dry[o])
    return out


def grass(s: Species, age: float, rng, detail: int, vigour: float) -> tuple[Skeleton | None, Foliage]:
    """A tuft: blades that lean out and bend over, a few of them carrying an ear."""
    H, g = s.herb, _young(s, age) * vigour
    n = max(3, int(H.count * (0.4 + 0.6 * g)))
    q = np.sqrt(rng.uniform(size=n))
    a = rng.uniform(0, 2 * np.pi, n)
    lean = np.radians(H.lean) * (0.25 + q) * np.exp(rng.normal(0, 0.25, n))
    X, Z = _fan(lean, a + rng.normal(0, 0.5, n))
    P = np.column_stack([np.cos(a) * q, np.sin(a) * q, np.zeros(n)]) * H.spread
    size = H.height * g * np.exp(rng.normal(0, s.leaf.vary, n)) * (1.0 - 0.25 * q)
    fol, L = Foliage(), s.leaf
    # three bends, so no two blades by each other are alike
    kind = rng.integers(0, 3, n)
    for k, f in enumerate((0.55, 1.0, 1.5) if H.worn <= 0 else ()):
        b = blade(L.outline, L.wide, 0, 0.0, 0.0, L.fold if detail else 0.0, H.arch * f, 0.0, detail)
        o = kind == k
        if o.any():
            fol.parts["leaf" + ("" if k == 0 else str(k))] = _organs(b, P[o], X[o], Z[o], size[o], rng, sun=np.full(int(o.sum()), 0.8))
    if H.worn > 0:
        fol.parts.update(_worn(s, P, X, Z, size, a, rng, detail))
    sk = None
    if H.head != "none" and H.leaves > 0 and g > 0.5:
        m = max(1, int(H.leaves))
        a = rng.uniform(0, 2 * np.pi, m)
        X2, _ = _fan(np.radians(H.lean * 0.45) * rng.uniform(0.3, 1.4, m), a)
        sk, ends, dirs, last = _stalks(np.column_stack([np.cos(a), np.sin(a), 0 * a]) * H.spread * 0.5, X2, H.height * g * rng.uniform(1.15, 1.5, m), max(0.0006, H.height * 0.0022), H.arch * 0.25)
        F = replace(s.flower, kind="plume" if H.head in ("plume", "ear") else s.flower.kind if s.flower.kind != "none" else "open", size=H.head_size)
        fs = flower_sheet(F, detail)
        if H.head == "ear":
            fs = Sheet(fs.P * [1.0, 0.35, 0.35], fs.T, fs.at, fs.part)
        fol.parts["flower"] = _organs(fs, ends, dirs, across(dirs), rng.uniform(0.8, 1.15, m), rng, last)
    return sk, fol


def _stalks(P0, X, length, r: float, arch: float = 15.0, joints: int = 6):
    """Bare stems from ``P0``: (skeleton, end places, end directions, end joints)."""
    m = len(P0)
    d, at = unit(X), np.asarray(P0, float)
    pts = [at]
    for _ in range(joints):
        d = unit(d - UP * (math.radians(arch) / joints * np.sqrt(np.clip(1 - d[:, 2] ** 2, 0, 1)))[:, None])
        at = at + d * (np.asarray(length) / joints)[:, None]
        pts.append(at)
    P = np.stack(pts, 1)
    J = joints + 1
    par = np.arange(m * J) - 1
    par[::J] = -1
    sk = Skeleton.of(P.reshape(-1, 3), par, R=np.tile(np.linspace(r, r * 0.6, J), m), born=np.tile(np.linspace(0, 1, J), m))
    return sk, P[:, -1], d, np.arange(m) * J + J - 1


def rosette(s: Species, age: float, rng, detail: int, vigour: float) -> tuple[Skeleton | None, Foliage]:
    """Leaves or fronds from one point: ferns, plantains, agaves. The newest stand up, the oldest lie down."""
    H, g = s.herb, _young(s, age) * vigour
    n = max(3, int(round(H.count * (0.4 + 0.6 * g))))
    k = np.arange(n)
    f = (k + 0.5) / n
    lean = np.radians(H.lean * (0.35 + 0.95 * f)) + rng.normal(0, 0.09, n)
    X, Z = _fan(lean, k * GOLD + rng.normal(0, 0.15, n))
    L = replace(s.leaf, length=H.height, arch=H.arch) if s.leaf.compound != "single" else replace(s.leaf, length=H.height, curl=H.arch)
    size = g * (0.6 + 0.4 * f**0.4) * np.exp(rng.normal(0, 0.10, n))
    P = X * [1.0, 1.0, 0.0] * H.spread
    fol = Foliage()
    fol.parts["leaf"] = _organs(leaf_sheet(L, detail), P, X, Z, size, rng, sun=np.full(n, 0.7))
    sk = None
    if s.flower.kind != "none" and s.flower.per_shoot > 0 and g > 0.6:
        m = max(1, int(round(s.flower.per_shoot)))
        a = rng.uniform(0, 2 * np.pi, m)
        X2, _ = _fan(rng.uniform(0.02, 0.35, m), a)
        sk, e, d, last = _stalks(np.zeros((m, 3)), X2, H.height * rng.uniform(0.7, 1.15, m) * g, max(0.0008, s.flower.size * 0.045))
        fol.parts["flower"] = _organs(flower_sheet(s.flower, detail), e, _nod(unit(d + UP * 0.5), s.flower.nod, rng), across(d), rng.uniform(0.85, 1.12, m), rng, last)
    return sk, fol


def stem(s: Species, age: float, rng, detail: int, vigour: float) -> tuple[Skeleton, Foliage]:
    """Leafy stems with a flower on top, a clump of them."""
    H, g = s.herb, _young(s, age) * vigour
    m = max(1, int(round(H.count * (0.5 + 0.5 * g))))
    q, a = np.sqrt(rng.uniform(size=m)), rng.uniform(0, 2 * np.pi, m)
    P0 = np.column_stack([np.cos(a) * q, np.sin(a) * q, 0 * a]) * H.spread
    X, _ = _fan(np.radians(H.lean) * q * rng.uniform(0.4, 1.3, m), a)
    J = 8
    sk, ends, d, last = _stalks(P0, X, H.height * g * np.exp(rng.normal(0, 0.14, m)), max(0.0007, H.height * 0.0045), H.arch * 0.3, J)
    fol = Foliage()
    if H.leaves:
        L, n = s.leaf, int(H.leaves)
        two = L.order == "opposite"
        t = np.repeat(np.arange(m), n)
        i = np.tile(np.arange(n), m)
        u = ((i // 2 * 2 if two else i) + 0.7) / (n + 0.8)
        x = u * J
        j = np.minimum(x.astype(int), J - 1)
        p = sk.P.reshape(m, J + 1, 3)
        dirs = unit(p[t, j + 1] - p[t, j])
        base = p[t, j] + (p[t, j + 1] - p[t, j]) * (x - j)[:, None]
        phi = (i // 2 * (np.pi / 2) + i % 2 * np.pi if two else i * GOLD) + rng.uniform(0, 6.28, m)[t] + rng.normal(0, 0.15, len(t))
        o = turned(across(dirs), dirs, phi)
        ang = np.radians(L.angle * (1.15 - 0.4 * u))[:, None]
        Xl = unit(dirs * np.cos(ang) + o * np.sin(ang) - UP * L.hang * 0.5)
        fol.parts["leaf"] = _organs(leaf_sheet(L, detail), base, Xl, np.cross(Xl, np.cross(dirs, Xl)), g * (1.1 - 0.65 * u) * np.exp(rng.normal(0, L.vary * 0.6, len(t))), rng, t * (J + 1) + j + 1)
    F = s.flower
    if F.kind != "none" and g > 0.6:
        per = max(1, int(round(F.per_shoot)))
        t = np.repeat(np.arange(m), per)
        i = np.tile(np.arange(per), m)
        p = sk.P.reshape(m, J + 1, 3)
        if per == 1:
            base, dirs = ends, unit(d + UP * 0.3)
        else:  # a spike of flowers down one stem
            x = (1.0 - 0.45 * i / per) * J
            j = np.minimum(x.astype(int), J - 1)
            dd = unit(p[t, j + 1] - p[t, j])
            base = p[t, j] + (p[t, j + 1] - p[t, j]) * (x - j)[:, None]
            o = turned(across(dd), dd, i * GOLD)
            dirs = unit(o + dd * 0.35 - UP * (0.9 if F.kind == "bell" else 0.0))
        dirs = _nod(dirs, F.nod, rng)
        fol.parts["flower"] = _organs(flower_sheet(F, detail), base, dirs, across(dirs), np.exp(rng.normal(0, 0.1, len(t))) * (1 - 0.4 * i / per), rng, last[t])
    return sk, fol


def vine(s: Species, age: float, rng, detail: int, vigour: float, along: np.ndarray | None = None) -> tuple[Skeleton, Foliage]:
    """Creeping shoots with leaves. ``along``: a path to follow (a wall, a trunk, a rope); else they creep over the ground."""
    H, g = s.herb, _young(s, age) * vigour
    step, m = max(0.02, s.leaf.length * 0.55), max(1, int(H.count))
    long_ = H.height * g
    J = int(np.clip(long_ / step, 4, 600))
    if along is not None:
        A = np.asarray(along, float).reshape(-1, 3)
        cut = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))])
        u = np.linspace(0, min(cut[-1], long_ if long_ > 0 else cut[-1]), J + 1)
        core = np.column_stack([np.interp(u, cut, A[:, k]) for k in range(3)])
        d = unit(np.gradient(core, axis=0))
        side = across(d)
        a = np.arange(m) * 2 * np.pi / m + rng.uniform(0, 6.28)
        w = np.stack([a_ + np.cumsum(rng.normal(0, 0.16, J + 1)) for a_ in a])
        P = np.stack([core + turned(side, d, w[k]) * H.spread * (0.6 + 0.4 * np.sin(w[k] * 3))[:, None] for k in range(m)])
    else:
        a = np.arange(m) * 2 * np.pi / m + rng.normal(0, 0.4, m)
        head = a[:, None] + np.cumsum(rng.normal(0, 0.22, (m, J)), 1)
        xy = np.cumsum(np.stack([np.cos(head), np.sin(head)], -1) * long_ / J, 1)
        z = H.spread * 0.3 * (0.5 + 0.5 * np.sin(np.cumsum(rng.normal(0.25, 0.25, (m, J)), 1)))
        P = np.concatenate([np.zeros((m, 1, 3)), np.dstack([xy, z])], 1)
    n1 = J + 1
    par = np.arange(m * n1) - 1
    par[::n1] = -1
    r = max(s.wood.tip, s.trunk(age) / 200.0 if along is not None else 0.0)
    sk = Skeleton.of(P.reshape(-1, 3), par, R=np.tile(np.linspace(r, s.wood.tip * 0.5, n1), m), born=np.tile(np.linspace(0, 1, n1), m))
    on = np.flatnonzero(par >= 0)
    per = max(1, int(H.leaves))
    on = np.repeat(on, per)
    d = sk.dirs()[on]
    k = np.arange(len(on))
    o = turned(carried(sk.side[on], d), d, k * np.pi + rng.normal(0, 0.8, len(on)))
    o = unit(o * [1, 1, 0.3 if along is None else 1.0] + UP * (0.35 if along is None else 0.1))
    X = unit(o + d * 0.35 - UP * s.leaf.hang)
    f = np.tile(np.linspace(1.0, 0.45, n1), m)[on]
    fol = Foliage()
    face = (UP if along is None else 0.0) + o * (0.15 if along is None else 0.9) + UP * 0.25
    fol.parts["leaf"] = _organs(leaf_sheet(s.leaf, detail), sk.P[on], X, np.broadcast_to(face, X.shape), f * np.exp(rng.normal(0, s.leaf.vary, len(on))), rng, on, np.full(len(on), 0.7))
    F = s.flower
    if F.kind != "none" and F.per_shoot > 0:
        pick = np.flatnonzero(rng.uniform(size=len(on)) < F.per_shoot)
        if len(pick):
            q = on[pick]
            Xf = unit(o[pick] + UP * 0.4)
            fol.parts["flower"] = _organs(flower_sheet(F, detail), sk.P[q], Xf, across(Xf), np.exp(rng.normal(0, 0.1, len(q))), rng, q)
    return sk, fol


def mushroom_sheet(s: Species, detail: int, bend: float = 0.0) -> Sheet:
    """A cap turned on a lathe, its gills, and the stalk. Parts: 4 cap, 5 gills, 1 stalk."""
    H = s.herb
    n, m = {0: (7, 3), 1: (24, 9), 2: (56, 22)}[detail]
    R, tall = H.cap, H.height
    a = np.arange(n) * 2 * np.pi / n
    t = np.linspace(0, 1, m + 1)
    rr = R * np.sin(t * np.pi * 0.5) ** 0.9
    zz = tall + R * H.cap_tall * np.cos(t * np.pi * 0.5) ** 1.15
    lip_r, lip_z = R * 0.97, tall - R * 0.05
    rows = [(rr[i], zz[i], 4.0, t[i]) for i in range(m + 1)] + [(lip_r, lip_z, 4.0, 1.0)]
    under = [(lip_r, lip_z, 5.0, 1.0), (R * H.stalk * 0.9, tall + R * H.cap_tall * 0.30, 5.0, 0.0)]
    parts = [_lathe(rows, a), _lathe(under, a, flip=False)]
    if detail == 2:
        g = 64
        P = []
        for k in range(g):
            q = 2 * np.pi * k / g
            e = np.array([math.cos(q), math.sin(q), 0])
            P.append([e * lip_r * 0.98 + UP * (lip_z + 0.001), e * lip_r * 0.98 + UP * (lip_z - R * 0.02), e * R * H.stalk + UP * (tall - R * 0.02), e * R * H.stalk + UP * (tall + R * H.cap_tall * 0.28)])
        P = np.asarray(P).reshape(-1, 3)
        i = np.arange(g) * 4
        parts.append(Sheet(P, np.concatenate([np.column_stack([i, i + 1, i + 2]), np.column_stack([i, i + 2, i + 3])]), np.tile([0.5, 0, 0], (len(P), 1)), np.full(len(P), 5.0)))
    k = np.linspace(0, 1, 3 if detail == 0 else 7)
    r0 = R * H.stalk
    parts.append(_lathe([(r0 * (1.0 + 0.45 * (1 - v) ** 3 - 0.12 * math.sin(np.pi * v)), v * (tall + R * H.cap_tall * 0.25), 1.0, v) for v in k[::-1]], a))
    if H.warts and detail:  # torn bits of the skin it grew in, thicker towards the top
        rng = np.random.default_rng(int(H.warts))
        i = np.arange(int(H.warts))
        tt = np.sqrt((i + 0.6) / len(i)) * 0.94
        aa, big = i * GOLD + rng.uniform(-0.35, 0.35, len(i)), R * rng.uniform(0.045, 0.10, len(i)) * (1.15 - 0.6 * tt)
        r1, z1 = R * np.sin(tt * np.pi * 0.5) ** 0.9, tall + R * H.cap_tall * np.cos(tt * np.pi * 0.5) ** 1.15
        for q, r, z, b in zip(aa, r1, z1, big, strict=True):
            c = np.array([r * math.cos(q), r * math.sin(q), z])
            up = np.array([r * math.cos(q) * H.cap_tall, r * math.sin(q) * H.cap_tall, max(z - tall, 0.05 * R) / max(H.cap_tall, 0.05)])
            w = _ball(1.0, 0.45, 1 if detail == 2 else 0, 6.0)
            parts.append(placed(w, c - up / np.linalg.norm(up) * b * 0.3, up, [-math.sin(q), math.cos(q), 0.0], b))
    out = joined(parts)
    if bend:
        v = np.clip(out.P[:, 2] / max(tall, 1e-6), 0, 1.4)
        out.P[:, 0] += bend * tall * v * (1.0 - 0.45 * v)
    # stands along +x like every organ
    out.P = out.P[:, [2, 1, 0]] * [1.0, 1.0, -1.0]
    return out


def _lathe(rows, a, flip: bool = False) -> Sheet:
    n, m = len(a), len(rows)
    P = np.concatenate([np.column_stack([r * np.cos(a), r * np.sin(a), np.full(n, z)]) for r, z, _, _ in rows])
    at = np.concatenate([np.column_stack([np.full(n, v), a / np.pi - 1.0, np.ones(n)]) for _, _, _, v in rows])
    part = np.concatenate([np.full(n, p) for _, _, p, _ in rows])
    i = (np.arange(m - 1)[:, None] * n + np.arange(n)[None]).ravel()
    j = (np.arange(m - 1)[:, None] * n + (np.arange(n)[None] + 1) % n).ravel()
    T = np.concatenate([np.column_stack([i, i + n, j + n]), np.column_stack([i, j + n, j])])
    x, y, z = (P[T[:, k]] for k in range(3))
    return Sheet(P, T[np.linalg.norm(np.cross(y - x, z - x), axis=1) > 1e-14], at, part)


def mushroom(s: Species, age: float, rng, detail: int, vigour: float) -> tuple[None, Foliage]:
    H, g = s.herb, _young(s, age) * vigour
    n = max(1, int(H.count))
    q, a = np.sqrt(rng.uniform(size=n)) * (n > 1), rng.uniform(0, 2 * np.pi, n)
    P = np.column_stack([np.cos(a) * q, np.sin(a) * q, 0 * a]) * H.spread
    X, _ = _fan(np.radians(H.lean) * q * rng.uniform(0.3, 1.2, n) + 0.04, a)
    size = g * (1.0 - 0.45 * q) * np.exp(rng.normal(0, 0.28 if n > 1 else 0.06, n))
    fol = Foliage()
    kind = rng.integers(0, 2, n)
    for k, b in enumerate((0.05, 0.22)):
        o = kind == k
        if o.any():
            fol.parts["cap" + ("" if k == 0 else "1")] = _organs(mushroom_sheet(s, detail, b), P[o], X[o], across(X[o]), size[o], rng)
    return None, fol


def moss(s: Species, age: float, rng, detail: int, vigour: float) -> tuple[None, Foliage]:
    """A cushion: a dome packed with short leafy shoots."""
    H = s.herb
    g = _young(s, age) * vigour
    n = max(8, int(H.count * {0: 0.12, 1: 0.5, 2: 1.0}[detail]))
    k = np.arange(n) + 0.5
    q, a = np.sqrt(k / n), k * GOLD
    dome = H.height * g * np.sqrt(np.clip(1.0 - q**2, 0.0, 1.0)) * (1.0 + 0.25 * np.sin(a * 3 + rng.uniform(0, 6)) * q)
    P = np.column_stack([np.cos(a) * q * H.spread, np.sin(a) * q * H.spread, dome * 0.8])
    lean = np.radians(H.lean) * q + rng.normal(0, 0.15, n)
    X, Z = _fan(lean, a + rng.normal(0, 0.4, n))
    leaf, m = s.leaf, max(3, int(s.leaf.per_shoot)) if detail else 3
    one = blade(leaf.outline, leaf.wide, 0, 0.0, 0.0, 0.0, 25.0, 0.0, 0)
    parts = []
    for i in range(m):
        u = (i + 0.4) / m
        e = np.array([0.0, math.cos(i * GOLD), math.sin(i * GOLD)])
        w = math.radians(leaf.angle) * (1.0 - 0.6 * u)
        parts.append(placed(one, [leaf.shoot * u, 0, 0], np.array([math.cos(w), 0, 0]) + e * math.sin(w), [1.0, 0, 0] - e * 0.2, leaf.length * (1.0 if detail else 1.6)))
    fol = Foliage()
    fol.parts["leaf"] = _organs(joined(parts), P, X, Z, np.exp(rng.normal(0, 0.18, n)) * math.sqrt(max(g, 0.05)) * {0: 2.6, 1: 1.4, 2: 1.0}[detail], rng, sun=0.4 + 0.6 * (1 - q))
    return None, fol


FORMS = {"palm": palm, "grass": grass, "rosette": rosette, "stem": stem, "vine": vine, "mushroom": mushroom, "moss": moss}
