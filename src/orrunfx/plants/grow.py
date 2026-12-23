# SPDX-License-Identifier: GPL-3.0-or-later
"""Trees that grow (docs/PLANTS.md "How trees grow").

Every round, buds look for free space near them inside the crown the tree can have at that age. What light they get is summed
towards the root and shared out again at each fork, the main shoot taking more or less than its share (the extended
Borchert-Honda rule of Palubicki and others, 2009). Space is a cloud of points that shoots use up (Runions and others, 2007).
Branches that earn too little for their size die. Written from the papers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import KDTree

from .skeleton import UP, Skeleton, across, carried, groups, inward, outward, turned, unit
from .species import PlantError, Species

MOST_POINTS = 400_000


@dataclass
class Around:
    """What stands round a plant while it grows."""

    light: tuple = (0.0, 0.0, 1.0)  # where most light comes from
    shade: Any = None  # f(P) -> 0..1, how much of the light is gone there (neighbours, rocks)
    blocked: Any = None  # f(P) -> bool, where it can't grow
    ground: Any = None  # f(x, y) -> height, for hanging branches; None: flat at 0
    prune: Any = None  # f(P) -> bool, what is kept (a shape the tree is cut to)
    limbs: tuple = ()  # branches drawn by hand (drawn.py)
    instead: bool = False  # they are all the wood there is; the first is the trunk
    left: Any = None  # f(P, after) -> bool, what cuts made after a drawn branch leave of it
    eaten: float = 0.0  # animals took every twig lower than this, m; limbs too thick to bite stay


def crown_radius(profile, u: np.ndarray) -> np.ndarray:
    """Crown radius, 0..1, at the height share ``u`` of the crown, from its foot (0) to its top (1)."""
    x = np.linspace(0.0, 1.0, len(profile))
    return np.interp(np.clip(u, 0.0, 1.0), x, np.asarray(profile, float))


def inside(s: Species, P: np.ndarray, H: float, R: float, foot: float, lumps=None) -> np.ndarray:
    u = (P[:, 2] - foot) / max(H - foot, 1e-6)
    r = R * crown_radius(s.crown.profile, u)
    if lumps is not None:
        r = r * lumps(P)
    return (u >= 0.0) & (u <= 1.0) & (np.hypot(P[:, 0], P[:, 1]) <= r)


def _lumps(rng, amount: float):
    """An outline that swells and shrinks round the tree."""
    if amount <= 0.0:
        return None
    a = rng.normal(0.0, 1.0, (4, 3))
    ph = rng.uniform(0.0, 2 * np.pi, (4, 2))

    def f(P):
        t = np.arctan2(P[:, 1], P[:, 0])
        v = sum(a[k, 0] * np.cos((k + 1) * t + ph[k, 0] + a[k, 1] * P[:, 2] * 0.3) / (k + 1) for k in range(4))
        return np.clip(1.0 + amount * v * 0.7, 0.35, 1.6)

    return f


def buds_at(d: np.ndarray, side: np.ndarray, number: np.ndarray, br, angle: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Side buds of joints running along ``d``, the ``number``-th on their shoot: (which joint, direction, side)."""
    n = len(d)
    if br.order == "opposite":
        k, turn = 2, number * 90.0
    elif br.order == "two rows":
        k, turn = 1, number * 180.0
    elif br.order == "whorl":
        k, turn = max(1, br.ring), number * (180.0 / max(1, br.ring))
    else:
        k, turn = 1, number * br.turn
    which = np.repeat(np.arange(n), k)
    phi = np.radians(np.repeat(turn, k) + np.tile(np.arange(k) * 360.0 / k, n) + rng.normal(0.0, br.vary, n * k))
    out = turned(side[which], d[which], phi)
    a = np.radians(np.clip(np.repeat(angle, k) + rng.normal(0.0, br.vary, n * k), 5.0, 150.0))[:, None]
    v = unit(d[which] * np.cos(a) + out * np.sin(a))
    return which, v, carried(np.cross(d[which], out), v)


def grow(s: Species, age: float, seed: int = 0, vigour: float = 1.0, open_: float = 0.0,
         around: Around | None = None, detail: float = 1.0) -> Skeleton:
    """The wood of a tree of ``age`` years. ``vigour``: 1 as measured trees, less for poor ground. ``open_``: 0 in a wood,
    1 alone in a field, where trees are wider, lower and branched nearer the ground. ``detail`` above 1 makes finer joints."""
    around = around or Around()
    c, b = s.crown, s.branching
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 71])
    age = float(np.clip(age, 0.2, s.most_age))
    H, R = s.grown_size(age, vigour, open_)
    clear = c.clear * (1.0 - 0.6 * open_)
    share = min(1.0, H / max(s.tall(s.age), 1e-6))
    ripe = np.clip(age / max(s.age, 1e-6), 0.0, 1.0)
    cycles = max(4, int(round(b.cycles * (0.35 + 0.65 * min(1.0, share) ** 0.7))))
    step = float(np.clip(H / (cycles * 3.6), 0.02, max(b.segment, H / 260.0) * (0.45 + 0.55 * share))) / max(detail, 0.1)
    step = max(step, H / 420.0)
    lumps = _lumps(rng, c.uneven)
    foot_now = clear * H * ripe

    # free space: points spread over every crown it had
    space = step * 1.9
    reach = max(R * 1.6, step * 3)
    vol = (2 * reach) ** 2 * (H * 1.02)
    n = int(min(vol / space**3, 260_000))
    M = rng.uniform([-reach, -reach, 0.0], [reach, reach, H * 1.02], (n, 3))
    M = M[inside(s, M, H, R, foot_now * 0.55, lumps)]
    for f, keep in ((around.blocked, False), (around.prune, True)):
        if f is not None and len(M):
            M = M[np.asarray(f(M), bool) == keep]
    if around.shade is not None and len(M):
        M = M[rng.uniform(size=len(M)) >= np.asarray(around.shade(M), float)]
    lit = unit(np.asarray(around.light, float))
    free = np.ones(len(M), bool)

    stems = max(1, int(b.stems))
    ph = rng.uniform(0.0, 2 * np.pi) + np.arange(stems) * 2 * np.pi / stems
    lean = np.radians(s.wood.lean * abs(rng.normal(0.6, 0.4)) + (18.0 if stems > 1 else 0.0) * rng.uniform(0.6, 1.3, stems))
    d0 = unit(np.column_stack([np.sin(lean) * np.cos(ph), np.sin(lean) * np.sin(ph), np.cos(lean)]))
    foot = np.column_stack([np.cos(ph), np.sin(ph), np.zeros(stems)]) * (0.0 if stems == 1 else 0.02 * max(s.trunk(age), 1.0) * 0.5)
    P, par, main, order = foot, np.full(stems, -1), np.ones(stems, bool), np.zeros(stems, np.int64)
    born, side, num = np.zeros(stems), across(d0), np.zeros(stems, np.int64)
    # a bud: the joint it sits on, where it points, whether it goes on with the shoot, and how long it has waited
    B = {"on": np.arange(stems), "d": d0, "side": side.copy(), "end": np.ones(stems, bool), "wait": np.zeros(stems, np.int64)}

    for cyc in range(cycles):
        t = (cyc + 1) / cycles
        now = age * t**1.15
        h = max(s.tall(now) * vigour * (H / max(s.tall(age) * vigour, 1e-9)), step * 2)
        r = max(s.reach(now) * R / max(s.reach(age), 1e-9), step * 1.5)
        foot_t = clear * h * np.clip(now / max(s.age, 1e-6), 0.0, 1.0)
        can = free & inside(s, M, h, r, foot_t * 0.6, lumps) if len(M) else free
        at = np.flatnonzero(can)
        nb = len(B["on"])
        if not nb:
            break
        Q, V = np.zeros(nb), np.zeros((nb, 3))
        BP = P[B["on"]]
        if len(at):
            look = step * 5.2
            dist, near = KDTree(BP).query(M[at], k=min(6, nb), distance_upper_bound=look)
            dist, near = dist.reshape(len(at), -1), near.reshape(len(at), -1)
            hit = near < nb
            to = np.where(hit[..., None], M[at][:, None] - BP[np.minimum(near, nb - 1)], 0.0)
            cos = np.einsum("ijk,ijk->ij", to, B["d"][np.minimum(near, nb - 1)]) / np.maximum(dist, 1e-9)
            good = hit & (cos > 0.26)
            first = np.argmax(good, 1)
            ok = good[np.arange(len(at)), first]
            who, v = near[np.arange(len(at)), first][ok], unit(to[np.arange(len(at)), first][ok])
            for k in range(3):
                V[:, k] = np.bincount(who, v[:, k], nb)
            seen = np.bincount(who, minlength=nb)
            Q = np.minimum(seen / 3.0, 1.0)
            V = unit(V)
        # the leading shoot makes for its height even through crowded space
        top = B["end"] & (order[B["on"]] == 0) & ((BP[:, 2] < b.fork * H) | (b.fork >= 1.0))
        short = top & (BP[:, 2] < h - step * 0.5)
        V[short & (Q == 0)] = B["d"][short & (Q == 0)]
        Q = np.where(short, np.maximum(Q, 1.0), np.where(top, 0.0, Q))

        by = groups(par)
        own = np.bincount(B["on"], np.where(top, 0.0, Q), len(P))
        total = inward(par, own, by)
        has = par >= 0
        lam = np.where(order == 0, b.trunk_lead, b.lead)
        w = np.where(main, lam, 1.0 - lam[np.maximum(par, 0)]) * total
        bw = np.where(top, 0.0, np.where(B["end"], lam[B["on"]], 1.0 - lam[B["on"]]) * Q)
        s_all = np.bincount(par[has], w[has], len(P)) + np.bincount(B["on"], bw, len(P))
        ratio = np.where(has, w / np.maximum(s_all[np.maximum(par, 0)], 1e-12), 1.0)
        res = outward(par, np.where(has, ratio, total * 2.0), np.multiply, by)
        v = res[B["on"]] * bw / np.maximum(s_all[B["on"]], 1e-12)
        # a leader keeps pace with the height the tree has at this age
        need = np.ceil((h - BP[:, 2]) / np.maximum(step * np.maximum(B["d"][:, 2], 0.3), 1e-9))
        k = np.where(top, np.where(short, np.clip(need, 1, 7), 0), np.where(Q > 0, np.clip(np.floor(v + rng.uniform(0.0, 1.0, nb)), 0, 5), 0)).astype(np.int64)
        go = np.flatnonzero(k > 0)
        stay = np.flatnonzero((k == 0) & (B["wait"] < 5))
        keep = {x: a[stay] for x, a in B.items()}
        keep["wait"] = keep["wait"] + 1
        if not len(go):
            B = keep
            if not len(at):
                break
            continue

        d, on, sd, end = B["d"][go].copy(), B["on"][go].copy(), B["side"][go].copy(), B["end"][go]
        want, left = V[go], k[go].copy()
        o = np.where(end, order[on], order[on] + 1)
        count = np.where(end, num[on] + 1, 0)
        pos = P[on].copy()
        new_b = []
        ends = np.zeros((0,), np.int64)
        lvl = np.where(o > 0, b.level, 0.0)
        fresh = ~end
        while len(d):
            wob = rng.normal(0.0, b.gnarl * np.where(o == 0, 0.35, 1.0)[:, None], d.shape)
            pull = b.space * 0.55 * np.where(o == 0, 0.12, 1.0)
            d2 = d + want * pull[:, None] + UP * np.where(o == 0, 0.10, b.up)[:, None] + lit * 0.05 + wob
            d2[:, 2] *= 1.0 - np.minimum(lvl, 1.0) * 0.55
            d = unit(d2)
            sd = carried(sd, d)
            if b.twist:
                sd = turned(sd, d, np.full(len(d), np.radians(b.twist)))
            pos = pos + d * step * np.where(o == 0, 1.0, rng.uniform(0.75, 1.2, len(d)))[:, None]
            ids = len(P) + np.arange(len(d))
            P, par = np.concatenate([P, pos]), np.concatenate([par, on])
            main, order = np.concatenate([main, np.logical_not(fresh)]), np.concatenate([order, o])
            born, side = np.concatenate([born, np.full(len(d), t)]), np.concatenate([side, sd])
            num = np.concatenate([num, count])
            if len(P) > MOST_POINTS:
                raise PlantError(f"this plant would have more than {MOST_POINTS:,} joints; use a longer segment or less age")
            if b.most_orders:
                may = (o + 1 < b.most_orders) & ((b.order != "whorl") | (left == 1) | (o > 0))
                m = np.flatnonzero(may)
                if len(m):
                    u = np.clip(pos[m, 2] / max(H, 1e-6), 0.0, 1.0)
                    ang = b.angle + (b.angle_top - b.angle) * u
                    br = b
                    which, bd, bs = buds_at(d[m], sd[m], count[m], br, ang, rng)
                    if b.order == "whorl":  # whorls stand on the trunk; side shoots fork in two rows, flat like a spray
                        side_shoot = o[m][which] > 0
                        flat = unit(np.cross(UP, d[m][which]), (1.0, 0.0, 0.0)) * np.where(np.arange(len(which)) % 2, 1.0, -1.0)[:, None]
                        a = np.radians(ang[which])[:, None]
                        bd = np.where(side_shoot[:, None], unit(d[m][which] * np.cos(a) + flat * np.sin(a)), bd)
                        two = np.arange(len(which)) - np.searchsorted(which, which) < 2
                        ok = ~side_shoot | two
                        which, bd, bs = which[ok], bd[ok], carried(bs[ok], bd[ok])
                    new_b.append((ids[m][which], bd, bs))
            left = left - 1
            done = left <= 0
            ends = np.concatenate([ends, ids[done]])
            if done.any():
                new_b.append((ids[done], d[done], sd[done], True))
            on, fresh = ids, np.zeros(len(d), bool)
            keep_on = ~done
            d, sd, on, o, want, left, pos, count, fresh, lvl = (x[keep_on] for x in (d, sd, on, o, want, left, pos, count + 1, fresh, lvl))
        B = {"on": np.concatenate([keep["on"], *(x[0] for x in new_b)]), "d": np.concatenate([keep["d"], *(x[1] for x in new_b)]),
             "side": np.concatenate([keep["side"], *(x[2] for x in new_b)]),
             "end": np.concatenate([keep["end"], *(np.full(len(x[0]), len(x) > 3) for x in new_b)]),
             "wait": np.concatenate([keep["wait"], np.zeros(sum(len(x[0]) for x in new_b), np.int64)])}  # fmt: skip
        if len(at):  # new wood uses up the space round it
            gone, _ = KDTree(P[-max(1, int(k.sum())):]).query(M[at], distance_upper_bound=step * 2.1)
            free[at[np.isfinite(gone)]] = False

        # shed what earns too little, and what the crown has grown away from
        by = groups(par)
        size = inward(par, np.ones(len(P)), by)
        lively = np.arange(len(B["on"])) >= len(keep["on"])  # buds of this round
        got = inward(par, np.bincount(B["on"], lively, len(P)), by)
        limb = ~main & (order >= 1)
        old = (t - born) > 4.0 / cycles
        low = (order == 1) & limb & (P[:, 2] < min(foot_t, 0.85 * b.fork * h)) & (t > 0.35)  # (never the limbs its trunk forks into)
        starve = limb & old & (got / np.maximum(size, 1.0) < b.shed * 0.12)
        cut = low | starve
        if cut.any():
            kept = outward(par, ~cut, np.logical_and, by)
            new = np.cumsum(kept) - 1
            kb = kept[B["on"]]
            B = {x: a[kb] for x, a in B.items()}
            B["on"] = new[B["on"]]
            par = np.where(par[kept] >= 0, new[np.maximum(par[kept], 0)], -1)
            P, main, order, born, side, num = P[kept], main[kept], order[kept], born[kept], side[kept], num[kept]
    if len(P) == stems:
        P = np.concatenate([P, P + d0 * max(H, step)])
        par, main, order = np.concatenate([par, np.arange(stems)]), np.ones(2 * stems, bool), np.zeros(2 * stems, np.int64)
        born, side = np.concatenate([born, np.ones(stems)]), np.concatenate([side, side])
    if around.blocked is None and around.prune is None and around.shade is None:
        # crooked species end short of the size their trunk stands for: brought to it, as long as that's a small change
        a = np.arange(8) * np.pi / 4
        wide = float(np.mean([np.max(P[:, 0] * np.cos(k) + P[:, 1] * np.sin(k)) for k in a]))
        up, out = np.clip(H / max(float(np.max(P[:, 2])), 1e-6), 0.8, 2.0), np.clip(R / max(wide, 1e-6), 0.8, 2.0)
        P = P * [out, out, up]
    return Skeleton.of(P, par, main, order, born, side)
