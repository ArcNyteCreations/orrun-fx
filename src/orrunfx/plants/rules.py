# SPDX-License-Identifier: GPL-3.0-or-later
"""Trees by rule: Weber and Penn, "Creation and Rendering of Realistic Trees" (1995), written from the paper, with the further
settings artists know from tree makers that follow it. Each level of branch has its own length, bend, split and angle.

Lists have one number a level: trunk, limbs, branches, twigs. A deeper level uses the last one."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from .skeleton import UP, Skeleton, across, carried, turned, unit
from .species import PlantError, _num

SHAPES = ("conical", "spherical", "hemispherical", "cylindrical", "tapered cylindrical", "flame", "inverse conical", "tend flame", "custom")


@dataclass(frozen=True)
class Rules:
    levels: int = 3
    height: float = 13.0
    height_vary: float = 0.0
    shape: str = "tend flame"  # of the whole crown
    side_shape: str = "tapered cylindrical"  # of each branch's own side branches
    custom: tuple = (0.5, 1.0, 0.3, 0.5)  # custom shape: length at the foot, the longest, where that is, length at the top
    base: float = 0.25  # share of the trunk without branches
    side_base: float = 0.10  # the same on branches
    branches: tuple = (0, 40, 24, 10)
    spread: float = 1.0  # above 1 branches crowd to the top, below 1 to the foot
    rings: int = 0  # limbs stand in this many rings; 0: spread along the trunk
    between: float = 0.3  # share of the limbs that grow between the rings, as on real conifers
    hang_to: float = 0.0  # hanging branches end this share of the height above the ground
    length: tuple = (1.0, 0.35, 0.5, 0.4)
    length_vary: tuple = (0.0, 0.05, 0.08, 0.1)
    crown_taper: float = 0.0  # limbs near the top shorter still
    joints: tuple = (18, 9, 6, 3)
    bend: tuple = (0.0, -20.0, -20.0, 0.0)  # degrees over the whole branch
    bend_back: tuple = (0.0, 0.0, 0.0, 0.0)  # over the outer half, for an S
    bend_vary: tuple = (12.0, 30.0, 50.0, 0.0)
    trunk_splits: int = 0
    splits: tuple = (0.0, 0.0, 0.0, 0.0)  # forks a joint
    splits_by_length: bool = False  # short branches fork less
    split_angle: tuple = (0.0, 0.0, 0.0, 0.0)
    split_angle_vary: tuple = (0.0, 0.0, 0.0, 0.0)
    split_height: float = 0.2  # share of the trunk under which it doesn't fork
    split_bias: float = 0.0  # above 0 forks crowd to the end, below 0 to the start
    up: tuple = (0.0, 0.1, 0.1, 0.0)  # turning up, below 0 down
    out: tuple = (0.0, 0.0, 0.0, 0.0)  # side branches turned away from the trunk
    down: tuple = (0.0, 60.0, 45.0, 45.0)  # angle from the parent
    down_vary: tuple = (0.0, -30.0, 10.0, 10.0)  # below 0: that much less towards the top
    from_parent: bool = True  # angles from where the parent points; else from straight up
    turn: tuple = (137.5, 137.5, 137.5, 137.5)  # round the parent; below 0 changes side each time
    turn_vary: tuple = (0.0, 15.0, 15.0, 0.0)
    prune: float = 0.0  # 1: cut to the envelope below
    prune_width: float = 0.4
    prune_base: float = 0.15
    prune_peak: float = 0.5
    prune_low: float = 0.5
    prune_high: float = 0.5
    ratio: float = 0.0  # trunk radius over height; 0: thickness from the species
    ratio_power: float = 1.2
    taper: tuple = (1.0, 1.0, 1.0, 1.0)
    radius_scale: tuple = (1.0, 1.0, 1.0, 1.0)
    least_radius: float = 0.0
    close_tip: bool = True


def rules_from(d: dict) -> Rules:
    known = {f.name: f for f in fields(Rules)}
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k not in known:
            raise PlantError(f"the branching rules have no setting {k!r}")
        a = known[k].default
        if isinstance(a, tuple):
            v = (v,) * 4 if _num(v) else tuple(v)
            if not v or not all(_num(x) for x in v):
                raise PlantError(f"branching rule {k} takes numbers, one a level")
            v = (v + (v[-1],) * 4)[:4]
        elif isinstance(a, str) and v not in SHAPES:
            raise PlantError(f"{k} must be one of {', '.join(SHAPES)}; got {v!r}")
        elif not isinstance(a, (str, bool)) and not _num(v):
            raise PlantError(f"branching rule {k} can't be {v!r}")
        out[k] = v
    r = Rules(**out)
    if not 1 <= r.levels <= 6:
        raise PlantError("the branching rules take 1 to 6 levels")
    return r


def shape_ratio(shape: str, x: np.ndarray, custom=(0.5, 1.0, 0.3, 0.5)) -> np.ndarray:
    """The length of a branch at ``x``: 1 at the foot of the crown, 0 at its top (the paper's table)."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    if shape == "conical":
        return 0.2 + 0.8 * x
    if shape == "spherical":
        return 0.2 + 0.8 * np.sin(np.pi * x)
    if shape == "hemispherical":
        return 0.2 + 0.8 * np.sin(0.5 * np.pi * x)
    if shape == "cylindrical":
        return np.ones_like(x)
    if shape == "tapered cylindrical":
        return 0.5 + 0.5 * x
    if shape == "flame":
        return np.where(x <= 0.7, x / 0.7, (1.0 - x) / 0.3)
    if shape == "inverse conical":
        return 1.0 - 0.8 * x
    if shape == "tend flame":
        return np.where(x <= 0.7, 0.5 + 0.5 * x / 0.7, 0.5 + 0.5 * (1.0 - x) / 0.3)
    foot, most, at, top = custom
    h = 1.0 - x
    at = float(np.clip(at, 1e-3, 1 - 1e-3))
    return np.where(h < at, foot + (most - foot) * np.sin(0.5 * np.pi * h / at), most + (top - most) * (np.maximum(h - at, 0.0) / (1 - at)) ** 1.5)


def envelope(r: Rules, u: np.ndarray) -> np.ndarray:
    """The pruning envelope's radius at height share ``u``, over the height."""
    b, p = r.prune_base, 1.0 - r.prune_peak
    q = (1.0 - u) / max(1.0 - b, 1e-6)  # 0 at the top, 1 at the foot
    low = np.clip((1.0 - q) / max(1.0 - p, 1e-6), 0.0, 1.0) ** max(r.prune_low, 1e-3)
    high = np.clip(q / max(p, 1e-6), 0.0, 1.0) ** max(r.prune_high, 1e-3)
    return np.where((u < b) | (u > 1.0), 0.0, r.prune_width * np.where(q < p, high, low))


def by_rules(r: Rules, seed: int = 0) -> Skeleton:
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 72])
    H = r.height + rng.uniform(-1, 1) * r.height_vary
    lv = lambda t, n: t[min(n, 3)]  # noqa: E731
    P, par, main, order, side, rad = [np.zeros((1, 3))], [np.array([-1])], [np.array([True])], [np.array([0])], [np.array([[1.0, 0, 0]])], []
    total = 1
    base_r = max(r.ratio, 0.012) * H
    rad.append(np.array([base_r]))
    # the stems of one level, a row each
    k = 1 + max(0, int(r.trunk_splits))
    lean = np.zeros(k) if k == 1 else np.radians(lv(r.split_angle, 0) + 12.0) * np.ones(k)
    ph = np.arange(k) * 2 * np.pi / k + rng.uniform(0, 2 * np.pi)
    d = np.column_stack([np.sin(lean) * np.cos(ph), np.sin(lean) * np.sin(ph), np.cos(lean)])
    st = {"on": np.zeros(k, np.int64), "at": np.zeros((k, 3)), "d": d, "side": across(d), "L": np.full(k, H * r.length[0]) * (1 + rng.uniform(-1, 1, k) * r.length_vary[0]),
          "R": np.full(k, base_r), "go": np.zeros(k)}  # fmt: skip
    for n in range(r.levels):
        S = len(st["on"])
        if not S:
            break
        J = max(1, int(lv(r.joints, n)))
        path = []  # for the next level: joint ids, places and directions along each stem
        on, at, d, sd, L, R = (st[x].copy() for x in ("on", "at", "d", "side", "L", "R"))
        whose, err = np.arange(S), rng.uniform(-0.5, 0.5, S)
        rest = np.zeros(S)  # bend still to undo after a fork
        for j in range(J):
            half = lv(r.bend_back, n)
            bend = lv(r.bend, n) / J if half == 0 else (2 * lv(r.bend, n) / J if j < J / 2 else 2 * half / J)
            a = np.radians(bend + rng.normal(0, 0.5, len(d)) * lv(r.bend_vary, n) / J - rest / max(1, J - j) * 1.0)
            ax = unit(np.cross(d, UP), (1.0, 0.0, 0.0)) if n else sd
            d = unit(turned(d, ax, -a) if n else turned(d, ax, a))
            wob = np.radians(rng.normal(0, 0.5, len(d)) * lv(r.bend_vary, n) / J)
            d = unit(turned(d, np.cross(d, sd), wob))
            pull = lv(r.up, n)
            if pull:
                away = np.sqrt(np.clip(1.0 - d[:, 2] ** 2, 0, 1))
                d = unit(d + UP * (pull * away / J)[:, None])
            sd = carried(sd, d)
            at = at + d * (L / J)[:, None]
            ids = total + np.arange(len(d))
            z = (j + 1) / J
            tp = lv(r.taper, n)
            thick = np.maximum(R * (1.0 - tp * z * (1.0 if r.close_tip or j < J - 1 else 0.9)), r.least_radius)
            P.append(at.copy())
            par.append(on.copy())
            main.append(np.full(len(d), j > 0 or n == 0))
            order.append(np.full(len(d), n))
            side.append(sd.copy())
            rad.append(thick * lv(r.radius_scale, n))
            path.append((ids, whose.copy(), at - d * (L / J)[:, None], d.copy(), sd.copy(), L.copy(), R.copy(), np.full(len(d), j)))
            total += len(d)
            if total > 600_000:
                raise PlantError("these branching rules make more than 600,000 joints; use fewer branches or levels")
            on = ids
            f = lv(r.splits, n)
            if f > 0 and j < J - 1 and (n or z >= r.split_height):
                want = f * np.clip(1.0 + r.split_bias * (2 * z - 1.0), 0.0, None) * (np.clip(L / max(float(np.max(L)), 1e-9), 0, 1) if r.splits_by_length else 1.0)
                cnt = np.floor(want + err + 0.5).astype(np.int64)
                err = err + want - cnt
                cnt = np.maximum(cnt, 0)
                if cnt.any():
                    m = np.repeat(np.arange(len(d)), cnt)
                    ang = np.radians(np.maximum(lv(r.split_angle, n) + rng.uniform(-1, 1, len(m)) * lv(r.split_angle_vary, n), 0.0))
                    ax2 = turned(sd[m], d[m], rng.uniform(0, 2 * np.pi, len(m)))
                    nd = unit(turned(d[m], ax2, ang))
                    back = np.zeros(len(d))
                    np.add.at(back, m, 0.5)
                    d[m] = unit(turned(d[m], ax2, -ang * 0.5))
                    rest = np.concatenate([rest, np.zeros(len(m))])
                    keep = 0.9
                    d, sd = np.concatenate([d, nd]), np.concatenate([carried(sd, d), carried(sd[m], nd)])
                    at, on, whose = np.concatenate([at, at[m]]), np.concatenate([on, on[m]]), np.concatenate([whose, whose[m]])
                    L, R, err = np.concatenate([L, L[m] * keep]), np.concatenate([R, R[m] * keep]), np.concatenate([err, -np.abs(err[m])])
        if n + 1 >= r.levels:
            break
        # side branches: spread along each stem past its bare foot
        ids, whose, start, dd, ss, LL, RR, jj = (np.concatenate([p[i] for p in path]) for i in range(8))
        want = int(lv(r.branches, n + 1))
        bare = r.base if n == 0 else r.side_base
        per = np.full(S, want) if n == 0 else np.maximum(np.round(want * (0.2 + 0.8 * np.clip(st["L"] / max(float(st["L"].max()), 1e-9), 0, 1))), 1).astype(np.int64)
        w = np.repeat(np.arange(S), per)
        i = np.arange(len(w)) - np.repeat(np.cumsum(per) - per, per)
        u = (i + 0.5 + rng.uniform(-0.25, 0.25, len(w))) / np.repeat(per, per)
        u = np.clip(u, 0, 1) ** (1.0 / max(r.spread, 0.05) if n == 0 else 1.0)
        if n == 0 and r.rings > 0:
            ring = (np.floor(np.clip(u, 0, 0.9999) * r.rings) + 0.5 + rng.uniform(-0.12, 0.12, len(w))) / r.rings
            u = np.where(rng.uniform(size=len(w)) < r.between, u, ring)
        y = bare + (1.0 - bare) * u  # share of the stem's length
        seg = np.minimum((y * J).astype(np.int64), J - 1)
        # any fork of the stem that has this joint
        key = whose * J + jj
        by = np.argsort(key, kind="stable")
        lo, hi = np.searchsorted(key[by], w * J + seg), np.searchsorted(key[by], w * J + seg, side="right")
        ok = hi > lo
        w, i, u, y, seg, lo, hi = (x[ok] for x in (w, i, u, y, seg, lo, hi))
        q = by[lo + (rng.uniform(size=len(w)) * (hi - lo)).astype(np.int64)]
        frac = y * J - seg
        p0 = start[q] + dd[q] * (frac * LL[q] / J)[:, None]
        x = 1.0 - u  # 1 at the foot of the crown
        ln = lv(r.length, n + 1) * (1.0 + rng.uniform(-1, 1, len(w)) * lv(r.length_vary, n + 1))
        if n == 0:
            ln = ln * LL[q] * shape_ratio(r.shape, x, r.custom) * (1.0 - r.crown_taper * u**2)
        else:
            ln = ln * LL[q] * shape_ratio(r.side_shape, x, r.custom)
        dv, dn = lv(r.down_vary, n + 1), lv(r.down, n + 1)
        ang = dn + rng.uniform(-1, 1, len(w)) * dv if dv >= 0 else dn + dv * (1.0 - 2.0 * shape_ratio("conical", x))
        t = lv(r.turn, n + 1)
        tv = rng.uniform(-1, 1, len(w)) * lv(r.turn_vary, n + 1)
        phi = np.where(i % 2 == 0, 1.0, -1.0) * 90.0 + tv if t < 0 else i * t + tv
        base_d, base_s = (dd[q], ss[q])
        if not r.from_parent and n:
            base_d = np.tile(UP, (len(w), 1))
            base_s = across(base_d)
        if t < 0:  # two flat rows, level with the ground
            base_s = unit(np.cross(np.cross(base_d, UP), base_d), (1.0, 0.0, 0.0))
        o = turned(base_s, base_d, np.radians(phi))
        a = np.radians(ang)[:, None]
        nd = unit(base_d * np.cos(a) + o * np.sin(a))
        push = lv(r.out, n + 1)
        if push:
            nd = unit(nd * (1 - push) + unit(p0 * [1.0, 1.0, 0.0], (1.0, 0.0, 0.0)) * push)
        if r.prune > 0:
            fits = np.zeros(len(w))
            for f in np.linspace(1.0, 0.1, 10):
                e = p0 + nd * (ln * f)[:, None]
                good = np.hypot(e[:, 0], e[:, 1]) <= envelope(r, e[:, 2] / H) * H
                fits = np.where((fits == 0) & good, f, fits)
            ln = ln * (1.0 - r.prune + r.prune * fits)
        good = ln > 1e-4 * H
        rr = np.minimum(RR[q] * np.maximum(ln / np.maximum(LL[q], 1e-9), 0) ** r.ratio_power, RR[q] * (1.0 - lv(r.taper, n) * y) + 1e-4)
        # branches hang on the nearer end of the joint they start in
        st = {"on": ids[q][good], "at": p0[good], "d": nd[good], "side": carried(np.cross(base_d, o), nd)[good], "L": ln[good], "R": rr[good]}
        prev = np.concatenate(par)
        near = frac[good] < 0.5
        st["on"] = np.where(near & (prev[st["on"]] >= 0), prev[st["on"]], st["on"])
    sk = Skeleton.of(np.concatenate(P), np.concatenate(par), np.concatenate(main), np.concatenate(order), None, np.concatenate(side), np.concatenate(rad))
    path = sk.path_length()
    sk.born = path / max(float(path.max()), 1e-9)
    return sk


def sized(r: Rules, height: float, reach: float, seed: int = 0, tries: int = 5) -> Skeleton:
    """The tree of these rules, ``height`` m tall with a crown that reaches ``reach`` m. Bends and pruning shorten what the limb
    length alone says, so the tree is grown, measured and grown again."""
    longest = float(shape_ratio(r.shape, np.linspace(0, 1, 101), r.custom).max())
    a = np.radians(np.clip(r.down[1], 5.0, 175.0))
    limb = reach / max(longest * max(np.sin(a), 0.35) * height * r.length[0], 1e-6)
    r = replace(r, height=float(height))
    sk = by_rules(r, seed)
    for _ in range(max(1, tries)):
        r = replace(r, length=(r.length[0], float(limb), *r.length[2:]))
        sk = by_rules(r, seed)
        got = extent(sk)
        if r.levels < 2 or abs(got / reach - 1.0) < 0.04:
            break
        limb *= float(np.clip(reach / max(got, 1e-6), 0.3, 3.0))
    top = float(sk.P[:, 2].max())
    if top > 1e-6 and not 0.97 < top / height < 1.03:
        sk = sk.moved(sk.P * [1.0, 1.0, height / top])
    return sk


def extent(sk: Skeleton) -> float:
    """How far the crown reaches from the trunk's foot: the mean over eight directions of its farthest wood."""
    x, y = sk.P[:, 0], sk.P[:, 1]
    k = np.arange(8) * np.pi / 4
    return float(np.mean([np.max(x * np.cos(a) + y * np.sin(a)) for a in k]))
