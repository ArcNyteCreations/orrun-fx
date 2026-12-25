# SPDX-License-Identifier: GPL-3.0-or-later
"""What time, fire and attack do to a building (docs/VILLAGES.md "Age").

One number, from new to ruin. A wall stands to a height that changes along it; nothing above a gap stays; a gap opens over every door or
window whose lintel has gone. A rafter needs a wall under both its ends, a floor its beams, a slate its rafters. What has gone lies where it
fell, each piece on what is under it. So nothing in a ruin floats, whatever the numbers say."""

from __future__ import annotations

import math

import numpy as np

from . import parts as S
from . import roofs as R
from . import walls as W
from .build import Wear
from .design import Design
from .kit import GROUND, OAK_IN, Kit, named_rng, rot
from .walls import Wall

STAGES = {"new": 0.0, "lived in": 0.2, "worn": 0.42, "abandoned": 0.68, "ruin": 1.0}
CAUSES = ("time", "fire", "attack")
KEEP = ("front", "right", "back", "left", "walls", "roof", "floors", "chimney", "doors")
SOFT = ("frame", "plank", "panel")  # walls that go all at once
STEP = 0.56  # from rafter to rafter


def rise(a, b, x) -> float:
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def wear(d: Design, age: float | str, cause: str = "time", seed: int = 1, keep=()) -> Wear:
    """``age``: 0 new to 1 a ruin, or a stage's name. ``keep``: what was looked after (KEEP)."""
    a = STAGES[age] if isinstance(age, str) else float(age)
    if cause not in CAUSES:
        raise ValueError(f"the cause is one of {', '.join(CAUSES)}, not {cause!r}")
    bad = [x for x in keep if x not in KEEP]
    if bad:
        raise ValueError(f"can't keep {bad[0]!r}: {', '.join(KEEP)}")
    if a <= 0:
        return Wear()
    return Worn(d, min(a, 1.0), cause, seed, tuple(keep))


def _no_peaks(h, step: float, wide: float) -> np.ndarray:
    """A wall's edge without what stands up narrower than ``wide``."""
    n = max(1, round(wide / 2 / step))
    p = np.pad(h, n, mode="edge")
    low = np.array([p[i : i + 2 * n + 1].min() for i in range(len(h))])
    p = np.pad(low, n, mode="edge")
    return np.array([p[i : i + 2 * n + 1].max() for i in range(len(h))])


def _settled(h, step: float, foot: float) -> np.ndarray:
    """What is left of a broken wall's edge after years: no peak narrower than 0.9 m, no side steeper than masonry stands, and steps as
    high as its courses."""
    out = _no_peaks(h, step, 0.9)
    i = np.arange(len(h)) * step
    rise_ = 2.0
    up, down = np.minimum.accumulate(out - rise_ * i) + rise_ * i, (np.minimum.accumulate((out + rise_ * i)[::-1])[::-1]) - rise_ * i
    out = np.minimum(up, down)
    return np.where(out > foot, foot + np.floor((out - foot) / 0.14) * 0.14, out)


class Worn(Wear):
    def __init__(self, d: Design, age: float, cause: str, seed: int, keep: tuple):
        super().__init__(age, moss=rise(0.05, 0.8, age) * (0.6 if cause != "time" else 1.0), fades=rise(0.1, 0.7, age))
        self.d, self.cause, self.seed, self.keep = d, cause, seed, keep
        hurt = 1.0 if cause == "time" else 1.25
        self.walls_lost = rise(0.58, 1.0, age) * {"time": 0.80, "fire": 0.38, "attack": 0.45}[cause]
        self.roof_lost = min(1.0, rise(0.45 if cause == "time" else 0.25, 0.92 if cause == "time" else 0.60, age))
        self.floor_lost = min(1.0, rise(0.50, 0.90, age * hurt))
        self.small = min(1.0, rise(0.40, 0.75, age * hurt))  # doors, shutters, frames
        self.fallen: list = []  # stretches with nothing over them: (ax, ay, bx, by, height)
        self.lost: list = []  # (Wall, how high it was, how high it is): what the rubble is made of
        self.low: list = []  # broken stretches: (start, along, us, now, how much is gone)
        self.roofs: list = []
        rng = named_rng(seed, d.seed, "breach")
        self.breach = []
        if cause == "attack" and d.parts:
            p = d.parts[0]
            for _ in range(1 + int(age > 0.7)):
                side = int(rng.choice([0, 0, 1, 3]))
                c = p.corners(0)
                a, b = np.array(c[side]), np.array(c[(side + 1) % len(c)])
                self.breach.append((*(a + (b - a) * rng.uniform(0.25, 0.75)), rng.uniform(1.3, 2.4) * rise(0.2, 0.8, age) + 0.3))
        self.phase = rng.uniform(0, 50, 3)

    # ---- walls
    def height(self, x, y, base, top) -> np.ndarray:
        """How high a wall still stands at a place: the same for every storey over it."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        q = np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()]) + self.phase
        n = 0.5 + 0.5 * np.clip(S.noise(q, 0.30, 3, 0) * 1.25, -1, 1)
        rough = 0.10 * S.noise(q, 3.1, 2, 3)
        h = top - (top - base) * np.clip(self.walls_lost * (0.18 + 1.05 * n), 0, 0.95)
        near = np.full(x.size, np.inf)
        for p in self.d.parts:  # corners hold longest
            for c in p.corners(0):
                near = np.minimum(near, np.hypot(x.ravel() - c[0], y.ravel() - c[1]))
        h = h + (top - h) * 0.5 * np.exp(-((near / 1.9) ** 2)) + rough * (self.walls_lost > 0)
        for bx, by, r in self.breach:
            s = np.hypot(x.ravel() - bx, y.ravel() - by) / r
            h = np.where(s < 1.25, np.minimum(h, base + 0.25 + (top - base) * np.clip(s - 0.25, 0, 1) ** 1.5 + rough), h)
        for ax, ay, ex, ey, z in self.fallen:
            u = np.array([ex - ax, ey - ay])
            L = float(np.hypot(*u))
            u /= L
            s, o = (x.ravel() - ax) * u[0] + (y.ravel() - ay) * u[1], np.abs((x.ravel() - ax) * -u[1] + (y.ravel() - ay) * u[0])
            h = np.where((s > 0) & (s < L) & (o < 0.75), np.minimum(h, z), h)
        for a, u, us, now, gone in self.low:  # no wall stands higher than what is broken below it or beside it
            q = np.column_stack([x.ravel(), y.ravel()]) - a
            s, o = q @ u, np.abs(q @ np.array([-u[1], u[0]]))
            near_ = (s > -0.1) & (s < us[-1] + 0.1) & (o < 0.75) & (np.interp(s, us, gone) > 0.05)
            h = np.where(near_, np.minimum(h, np.interp(s, us, now)), h)
        return h.reshape(x.shape)

    def side_kept(self, w: Wall) -> bool:
        if "walls" in self.keep or "roof" in self.keep:
            return True
        o = w.out
        side = {0: "front", 1: "right", 2: "back", 3: "left"}[int(np.argmax([-o[1], o[0], o[1], -o[0]]))]
        return side in self.keep and not w.name.startswith("room")

    def top(self, name, w: Wall):
        if name.startswith("hearth"):
            if "chimney" in self.keep or self.walls_lost < 0.15:
                return None
            left = 1 - 0.8 * self.walls_lost * named_rng(self.seed, name).uniform(0.3, 1.2)
            high = max(0.6, w.z1 * left)
            return lambda u: np.full(np.shape(u), high, float)
        if self.walls_lost <= 0 and not self.breach or self.side_kept(w):
            return None
        full = max((p.eaves for p in self.d.parts), default=2.4)
        inner = name.startswith("room")
        whole = w.high
        n = max(20, int(w.length / 0.05))
        us = np.linspace(0, w.length, n)
        P = np.array([w.start])[:, :2] + us[:, None] * w.u[None, :2]
        base = min((p.storeys[0].z for p in self.d.parts), default=0.0)
        was = np.asarray(whole(us), float)
        h = self.height(P[:, 0], P[:, 1], base, max(full, float(was.max())))
        if w.kind in SOFT and (self.walls_lost > (0.30 if inner else 0.42) or h.min() < w.z0 + 0.3):
            h = np.full(n, w.z0 - 0.01) if self.walls_lost > 0.25 or inner else h
        now = np.minimum(was, h)
        if w.kind not in SOFT:
            now = np.minimum(now, _settled(now, us[1] - us[0], w.z0))
        for hole in w.holes:  # a lintel with a gap over it, or rotten: what it held is gone down to the sill, and its sides still stand
            on = (us > hole.a - 0.18) & (us < hole.b + 0.18)
            if hole.kind == "gap" and inner:
                continue
            if on.any() and (now[on].min() < hole.hi + 0.20 or named_rng(self.seed, name, hole.name).random() < 0.30 * self.walls_lost):
                z = hole.lo if hole.kind == "window" else w.z0
                beside = np.maximum(hole.a - 0.02 - us, us - hole.b - 0.02)
                now = np.where(beside < 0, np.minimum(now, z), np.minimum(now, hole.hi + np.floor(2.0 * beside.clip(0) / 0.14) * 0.14))
                a, b = w.at(hole.a - 0.02, 0), w.at(hole.b + 0.02, 0)
                if not inner:
                    self.fallen.append((a[0], a[1], b[0], b[1], z))
        if (was - now).max() < 0.03:
            return None
        if w.kind not in SOFT:  # a sliver left between two gaps falls too
            now = np.minimum(now, _no_peaks(now, us[1] - us[0], 0.7))
        if not inner:
            self.low.append((np.array(w.start[:2], float), w.u[:2], us, now, was - now))
        self.lost.append((w, was, now, us))
        return lambda u: np.interp(np.asarray(u, float), us, now)

    # ---- roofs, floors and the rest
    def _held(self, name, roof) -> dict:
        """{(slope, rafter): it stands}."""
        got = next((g for n, g in self.roofs if n == name), None)
        if got is not None:
            return got
        got = {}
        if "roof" not in self.keep:
            rng = named_rng(self.seed, self.d.seed, name, "rafters")
            full = max(p.eaves for p in self.d.parts)
            base = self.d.parts[0].storeys[0].z
            whole = roof.kind in ("hip", "pyramid", "cone")
            bad = 0
            for k, s in enumerate(roof.slopes):
                m = int(s.length / STEP) + 2
                x = 0.25 + STEP * np.arange(m)
                q = s.at(x, 0.05)
                stands = np.ones(m, bool)
                if self.walls_lost > 0 or self.breach:
                    stands &= self.height(q[:, 0], q[:, 1], base, full) > s.high - 0.12
                run = rng.random() * 9
                rot_ = 0.5 + 0.5 * S.noise(np.column_stack([x * 0.5 + run, 0 * x, 0 * x]), 1.0, 2, k)
                stands &= rot_ > 1.15 * self.roof_lost - 0.12
                for i in range(m):
                    got[(s.name, i)] = bool(stands[i])
                bad += int((~stands).sum())
            if whole:
                gone = bad > 0.30 * len(got) or self.roof_lost > 0.75
                got = dict.fromkeys(got, not gone)
            elif len(roof.slopes) == 2:  # a pair of rafters leans on itself: one can't stand alone
                a, b = roof.slopes
                na, nb = int(a.length / STEP) + 2, int(b.length / STEP) + 2
                for i in range(na):
                    j = round((a.length - (0.25 + STEP * i) - 0.25) / STEP)
                    both = got[(a.name, i)] and got.get((b.name, min(max(j, 0), nb - 1)), False)
                    got[(a.name, i)] = both
                for j in range(nb):
                    i = round((b.length - (0.25 + STEP * j) - 0.25) / STEP)
                    got[(b.name, j)] = got[(b.name, j)] and got[(a.name, min(max(i, 0), na - 1))]
        self.roofs.append((name, got))
        return got

    def there(self, name, roof):
        if "roof" in self.keep or self.roof_lost <= 0 and not self.breach:
            return None
        if roof.kind == "flat":
            gone = self.roof_lost > 0.7
            c = self.phase

            def flat(s, a, d, P):
                a, d = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(d, float))
                if gone:
                    return np.zeros(len(a), bool)
                return S.noise(np.column_stack([a, 0 * d, 0 * a]) + c, 0.35, 2, 7) > 1.6 * self.roof_lost - 0.95

            return flat
        held = self._held(name, roof)

        def f(s, a, d, P):
            a, d = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(d, float))
            last = int(s.length / STEP) + 1
            t = (a - 0.25) / STEP
            lo, hi = np.clip(np.floor(t), 0, last).astype(int), np.clip(np.ceil(t), 0, last).astype(int)
            ok = np.array([held.get((s.name, int(i)), True) and held.get((s.name, int(j)), True) for i, j in zip(lo, hi, strict=True)], bool)
            n = 0.5 + 0.5 * S.noise(np.column_stack([a, d, 0 * a]) + self.phase, 0.55, 3, 11)
            return ok & (n > 0.75 * self.roof_lost - 0.02)

        return f

    def rafter(self, name, roof):
        if "roof" in self.keep or self.roof_lost <= 0 and not self.breach:
            return None
        held = self._held(name, roof)

        def f(s, x, i, a, b):
            j = i if i >= 0 else int(np.clip(round((x - 0.25) / STEP), 0, int(s.length / STEP) + 1))
            ok = held.get((s.name, j), True)
            if i < 0:  # a batten lies over three of them
                ok = ok and held.get((s.name, max(j - 1, 0)), True) and held.get((s.name, j + 1), True)
            return (a, b) if ok else None

        return f

    def stands(self, name: str, kind: str, at) -> bool:
        if kind == "post":
            return "walls" in self.keep or self.age < 0.9
        if kind == "gable":
            return "walls" in self.keep or "roof" in self.keep or self.walls_lost < 0.12 and not (self.cause == "fire" and self.age > 0.5)
        if kind == "thing":
            return self.age < 0.62
        if kind == "stair":
            return "floors" in self.keep or self.floor_lost < 0.25
        if "doors" in self.keep:
            return True
        soon = {"shutter": 1.5, "door": 1.0, "window": 0.8}.get(kind, 1.0) * self.small * (1.6 if self.cause == "fire" else 1.0)
        return bool(named_rng(self.seed, self.d.seed, name).random() > soon)

    def floor(self, name, box=None, lines=(), long_x=True):
        if "floors" in self.keep or self.floor_lost < 0.12 and not self.breach:
            return None
        if box is None:
            return lambda x, y, beam=False: False
        x0, y0, x1, y1, z = box
        a0, a1 = (x0, x1) if long_x else (y0, y1)
        rng = named_rng(self.seed, self.d.seed, name)
        full = max(p.eaves for p in self.d.parts)
        base = self.d.parts[0].storeys[0].z

        def wall_at(c):  # both ends of a beam still have a wall to lie on
            e = np.array([[c, y0 - 0.2], [c, y1 + 0.2]]) if long_x else np.array([[x0 - 0.2, c], [x1 + 0.2, c]])
            return bool((self.height(e[:, 0], e[:, 1], base, full) > z + 0.05).all())

        def end(c):
            e = np.column_stack([np.full(9, c), np.linspace(y0, y1, 9)]) if long_x else np.column_stack([np.linspace(x0, x1, 9), np.full(9, c)])
            return bool((self.height(e[:, 0], e[:, 1], base, full) > z + 0.05).all())

        beams = [wall_at(c) and rng.random() > self.floor_lost for c in lines]
        ends = [end(a0 - 0.2), *beams, end(a1 + 0.2)]
        cuts = [a0 - 0.5, *lines, a1 + 0.5]
        bay = [ends[i] and ends[i + 1] and rng.random() > self.floor_lost for i in range(len(cuts) - 1)]

        def f(x, y, beam=False):
            c = x if long_x else y
            if beam:
                j = int(np.argmin(np.abs(np.asarray(lines) - c))) if len(lines) else 0
                return bool(len(beams) and beams[j])
            i = min(max(int(np.searchsorted(cuts, c)) - 1, 0), len(bay) - 1)
            return bay[i]

        return f

    # ---- what fell
    def finish(self, k: Kit, d: Design, m) -> None:
        if not self.lost and self.roof_lost < 0.3 or not d.parts:
            return
        Rubble(self, k, d, m).lay()


class Rubble:
    """Lays what has fallen, piece by piece, on the ground, the walls' stumps and what fell before it."""

    CELL = 0.09

    def __init__(self, w: Worn, k: Kit, d: Design, m):
        self.w, self.k, self.d, self.m = w, k, d, m
        b = d.box()
        g = 2.6
        self.x0, self.y0 = b[0] - g, b[1] - g
        self.nx, self.ny = int((b[2] - b[0] + 2 * g) / self.CELL) + 1, int((b[3] - b[1] + 2 * g) / self.CELL) + 1
        self.G = np.zeros((self.nx, self.ny))
        self.shut = np.zeros((self.nx, self.ny), bool)
        self.tall = np.full(self.shut.shape, np.inf)  # how high the wall stands in a shut cell
        self.X = self.x0 + (np.arange(self.nx) + 0.5) * self.CELL
        self.Y = self.y0 + (np.arange(self.ny) + 0.5) * self.CELL

    def cells(self, x, y, rx, ry):
        i0, i1 = int((x - rx - self.x0) / self.CELL), int((x + rx - self.x0) / self.CELL) + 1
        j0, j1 = int((y - ry - self.y0) / self.CELL), int((y + ry - self.y0) / self.CELL) + 1
        if i0 < 0 or j0 < 0 or i1 > self.nx or j1 > self.ny:
            return None
        return slice(i0, i1), slice(j0, j1)

    def walls(self) -> None:
        """Where walls still stand nothing can lie inside them; on a low stump it can lie on top."""
        for w in self.m.walls.values():
            n = max(2, int(w.length / (0.5 * self.CELL)))
            for u in np.linspace(0, w.length, n):
                h = float(w.high(np.array([u]))[0]) if w.z0 < 0.3 else 0.0
                if w.z0 > 0.3 or h < w.z0 + 0.05 or any(q.a < u < q.b and q.kind != "window" for q in w.holes):
                    continue
                for deep in np.arange(0.04, w.thick, 0.5 * self.CELL):
                    p = w.at(u, 0, deep)
                    i, j = int((p[0] - self.x0) / self.CELL), int((p[1] - self.y0) / self.CELL)
                    if 0 <= i < self.nx and 0 <= j < self.ny:
                        if h > 0.7:
                            self.tall[i, j] = h if not self.shut[i, j] else max(self.tall[i, j], h)
                            self.shut[i, j] = True
                        else:
                            self.G[i, j] = max(self.G[i, j], h)
        for h in self.d.hearths:
            if h.kind != "open":
                c = self.cells(h.x + h.way[0] * 0.4, h.y + h.way[1] * 0.4, 0.5 + 0.35 * h.wide * abs(h.way[1]), 0.5 + 0.35 * h.wide * abs(h.way[0]))
                if c:
                    self.shut[c], self.tall[c] = True, np.inf

    def brim(self, x, y, far) -> float:
        """The lowest of what stands round a place: a heap slides down to it, and in a tower it can't rise over the walls."""
        a = np.arange(12) * (math.pi / 6)
        i = np.clip(((x + far * np.cos(a) - self.x0) / self.CELL).astype(int), 0, self.nx - 1)
        j = np.clip(((y + far * np.sin(a) - self.y0) / self.CELL).astype(int), 0, self.ny - 1)
        return float(np.where(self.shut[i, j], self.tall[i, j], self.G[i, j]).min())

    def rest(self, places, rx, ry, high):
        """The lowest of a few places for a piece; how high it lies there. None where walls stand in the way."""
        best = None
        for x, y in places:
            c = self.cells(x, y, rx, ry)
            if c is None or self.shut[c].any():
                continue
            z = float(self.G[c].max())
            if (best is None or z < best[0]) and z < self.brim(x, y, 0.5 * (rx + ry) + 0.45) + 0.40:
                best = (z, x, y, c)
        if best is None:
            return None
        z, x, y, c = best
        self.G[c] = np.maximum(self.G[c], z + 0.85 * high)
        return x, y, z

    def lay(self) -> None:
        k, w, d = self.k, self.w, self.d
        rng = k.part("rubble")
        k.now = k.bear("rubble", "rubble", ((GROUND,),), (0, 0, 0.2), 0.0)
        self.walls()
        shell: list[tuple] = []  # (x, y, spread, share)
        volume = 0.0
        for wall, was, now, us in w.lost:
            if wall.kind in SOFT:
                continue
            gap = np.maximum(was - np.maximum(now, wall.z0), 0)
            v = gap * wall.thick * (us[1] - us[0])
            volume += float(v.sum())
            for u, q, h in zip(us[::4], v[::4], gap[::4], strict=True):
                if q > 0:
                    shell.append((*wall.at(u, 0, 0.5 * wall.thick)[:2], *wall.out[:2], 0.5 + 0.42 * h, q))
        self.wood(rng)
        stone = d.parts[0].storeys[0].kind
        if shell and volume > 0.2:
            shell_ = np.array(shell)
            share = shell_[:, 5] / shell_[:, 5].sum()
            left = 0.42 * volume * (0.8 if w.cause == "time" else 1.0)
            most = 2600 if k.rooms or k.cell < 0.3 else 120
            size = max(1.0, (left / (most * 0.011)) ** (1 / 3))
            mud = stone == "mud"
            n = 0
            fails = 0
            while left > 0 and n < most and fails < 1500:
                e = shell_[rng.choice(len(shell_), p=share)]
                out = 1.0 if rng.random() < 0.55 else -1.0
                q = float(np.clip(rng.lognormal(math.log(0.20), 0.42), 0.09, 0.42)) * size ** 0.7
                s = np.array([q * rng.uniform(1.1, 1.7), q * rng.uniform(0.8, 1.1), q * rng.uniform(0.55, 0.9)])
                if stone == "brick":
                    s = np.array([0.235, 0.112, 0.066]) * rng.uniform(0.9, 1.0) * np.array([rng.choice([1.0, 0.5, 0.75]), 1, 1])
                spots = []
                for _ in range(3):
                    f = out * abs(rng.normal(0.35, 0.55)) * e[4] + 0.35 * out
                    along = rng.normal(0, 0.45 + 0.2 * e[4])
                    spots.append((e[0] + e[2] * f - e[3] * along, e[1] + e[3] * f + e[2] * along))
                r = 0.36 * float(s[0] + s[1]) / 2 + 0.02
                got = self.rest(spots, r, r, float(s[2]))
                if got is None:
                    fails += 1
                    continue
                x, y, z = got
                turn = rot(2, rng.uniform(0, 6.28)) @ rot(0, rng.normal(0, 0.28)) @ rot(1, rng.normal(0, 0.28))
                place = np.array([x, y, z + 0.40 * s[2]])
                if mud:
                    k.block("mudbox", place, s * [1.0, 1.0, 1.0], turn, np.asarray(self.m.wash) * rng.uniform(0.75, 1.0))
                elif stone == "brick":
                    k.add(f"brick{rng.integers(4)}", place, turn, s / [0.235, 0.112, 0.066], W.brick_tone(rng), rng.random() * self.m.moss, tuple(s))
                elif stone == "ashlar" and rng.random() < 0.4:
                    k.add(f"block{rng.integers(3)}", place, turn, s * 1.25 / [0.60, 0.26, 0.30], W.stone_tone(rng) * np.asarray(d.style.stone), rng.random() * self.m.moss, tuple(s))
                else:
                    j = ("wide", "mid", "small")[rng.integers(3)]
                    sx, sy, sz, many = W.STONES[j]
                    k.add(f"stone_{j}{rng.integers(many)}", place, turn, s / [sx, sy, sz], W.stone_tone(rng) * np.asarray(d.style.stone), rng.random() * 1.2 * self.m.moss, tuple(s))
                left -= float(s.prod()) * 1.6
                n += 1
        self.mound()

    def wood(self, rng) -> None:
        """Fallen rafters and beams, and what lay on them."""
        k, w, d = self.k, self.w, self.d
        dark = 0.12 if w.cause == "fire" else 0.62 if w.age > 0.7 else 0.9
        for (name, held), p, roof in zip(w.roofs, [q for q in d.parts if any(n == f"{q.name} roof" for n, _ in w.roofs)], [self.m.roofs[i] for i, q in enumerate(d.parts) if any(n == f"{q.name} roof" for n, _ in w.roofs)], strict=False):
            gone = [key for key, ok in held.items() if not ok]
            left = 0.45 * (1 - 0.6 * rise(0.75, 1.0, w.age))
            for s_name, i in gone:
                if rng.random() > left:
                    continue
                s = next(q for q in roof.slopes if q.name == s_name)
                x = 0.25 + STEP * i
                L = s.reach * rng.uniform(0.35, 0.85)
                c = s.at(x, 0.45 * s.reach)[:2] + rng.normal(0, 0.35, 2)
                a = math.atan2(s.up[1], s.up[0]) + rng.normal(0, 0.5)
                self.pole(rng, c, a, L, 0.10, OAK_IN * dark)
            area = sum(1 for _ in gone) * STEP * (roof.slopes[0].reach if roof.slopes else 0)
            if p.cover in ("slate", "stone", "tile", "shingle") and area > 0:
                for _ in range(int(min(900 if k.cell < 0.3 else 0, area * 9 * (1 - 0.5 * w.age)))):
                    s = roof.slopes[rng.integers(len(roof.slopes))]
                    c = s.at(rng.uniform(0, s.length), rng.uniform(-0.2, 0.9) * s.reach)[:2] + rng.normal(0, 0.5, 2)
                    got = self.rest([c + rng.normal(0, 0.2, 2), c], 0.10, 0.10, 0.02)
                    if got:
                        t = rot(2, rng.uniform(0, 6.28)) @ rot(0, rng.normal(0, 0.25)) @ rot(1, rng.normal(0, 0.2))
                        if p.cover == "tile":
                            k.add(f"tile{rng.integers(3)}", (*got[:2], got[2] + 0.02), t, (1, rng.uniform(0.5, 1), 0.85), R.tile_tone(rng), 0.4 * self.m.moss)
                        elif p.cover == "shingle":
                            k.add(f"shingle{rng.integers(6)}", (*got[:2], got[2] + 0.02), t, (rng.uniform(0.6, 1), 1, 1), self.m.oak * dark, 0.4 * self.m.moss)
                        else:
                            k.add(f"slate{rng.integers(6)}", (*got[:2], got[2] + 0.02), t, (rng.uniform(0.6, 1), rng.uniform(0.5, 1), 1), R.SLATES[rng.integers(3)] * rng.uniform(0.8, 1.2), rng.random() * self.m.moss)
            elif p.cover == "thatch" and area > 2 and w.cause != "fire" and k.cell < 0.3:
                for _ in range(int(min(260, area * 1.6 * (1.25 - w.age)))):  # sodden straw
                    s = roof.slopes[rng.integers(len(roof.slopes))]
                    c = s.at(rng.uniform(0, s.length), rng.uniform(0.0, 0.9) * s.reach)[:2] + rng.normal(0, 0.4, 2)
                    got = self.rest([c, c + rng.normal(0, 0.3, 2)], 0.18, 0.18, 0.05)
                    if got:
                        k.add(f"thatch{rng.integers(6)}", (*got[:2], got[2] + 0.03), rot(2, rng.uniform(0, 6.28)) @ rot(0, rng.normal(0, 0.15)), rng.uniform(0.7, 1.1), R.straw_tone(rng, 0.62), 0.6)
        if w.floor_lost > 0.4 and k.rooms:
            for p in d.parts:
                for s in p.storeys[1:] if p.floors else ():
                    for _ in range(int(rng.integers(2, 7))):
                        x0, y0, x1, y1 = p.inside(0)
                        self.pole(rng, (rng.uniform(x0, x1), rng.uniform(y0, y1)), rng.uniform(0, 3.14), rng.uniform(1.2, 2.6), 0.12 + 0.0 * s.z, OAK_IN * dark)

    def pole(self, rng, c, a, L, wide, tone) -> None:
        """A beam leaning on the highest thing under one half of it and the highest under the other."""
        k = self.k
        for _ in range(6):
            u = np.array([math.cos(a), math.sin(a)])
            pts = np.array([np.asarray(c)[:2] + u * L * t for t in np.linspace(-0.5, 0.5, max(3, int(L / 0.08)))])
            i = ((pts[:, 0] - self.x0) / self.CELL).astype(int)
            j = ((pts[:, 1] - self.y0) / self.CELL).astype(int)
            if (i < 0).any() or (j < 0).any() or (i >= self.nx).any() or (j >= self.ny).any() or self.shut[i, j].any():
                a, L = a + 0.6, L * 0.85
                continue
            g = self.G[i, j]
            t = np.linspace(-0.5, 0.5, len(g)) * L
            lo, hi = t < 0, t >= 0
            p, q = int(np.argmax(np.where(lo, g, -1))), int(np.argmax(np.where(hi, g, -1)))
            slope = (g[q] - g[p]) / max(t[q] - t[p], 0.05)
            line = g[p] + slope * (t - t[p])
            line = line + max(0.0, float((g - line).max()))
            if abs(slope) > 1.2 or line.min() < 0:
                a, L = a + 0.4, L * 0.85
                continue
            A, B = np.array([*pts[0], line[0] + 0.45 * wide]), np.array([*pts[-1], line[-1] + 0.45 * wide])
            k.beam(A, B, wide, tone=tone, moss=0.3 * self.m.moss)
            self.G[i, j] = np.maximum(g, line + 0.8 * wide)
            return

    def mound(self) -> None:
        """The dust, lime and earth between the pieces, banked against the walls and grown over with time."""
        G = np.where(self.shut, 0.0, self.G)
        n = np.where(self.shut, 0.0, 1.0)
        for _ in range(14):
            G = _blur(G)
            n = _blur(n)
        H = 0.62 * G / np.maximum(n, 0.35)
        q = np.stack(np.broadcast_arrays(self.X[:, None], self.Y[None], H), -1).reshape(-1, 3)
        q[:, 2] += 0.02 * S.noise(q, 3.0, 3, 2) * np.clip(H.ravel() / 0.05, 0, 1) - 0.022
        T = S.grid_tris(self.nx, self.ny)
        T = T[(q[T][:, :, 2] > -0.012).any(1)]
        if len(T):
            grown = rise(0.5, 1.0, self.w.age) * (1.0 if self.w.cause == "time" else 0.5)
            inside = np.zeros(len(q))
            for p in self.d.parts:
                inside = np.maximum(inside, ((q[:, 0] > p.x0) & (q[:, 0] < p.x1) & (q[:, 1] > p.y0) & (q[:, 1] < p.y1)) * 1.0)
            self.k.sheet("street", q, T, worn=np.clip(0.85 + 0.15 * inside - 0.75 * grown + 0.25 * S.noise(q, 0.9, 2, 5), 0, 1), wet=0 * inside)


def _blur(a):
    p = np.pad(a, 1, mode="edge")
    return (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2 * p[1:-1, 1:-1]) / 6


__all__ = ["CAUSES", "KEEP", "STAGES", "Worn", "wear"]
