# SPDX-License-Identifier: GPL-3.0-or-later
"""A design made into a building: walls, floors, roofs, stairs, hearths, doors, windows and what stands about (docs/VILLAGES.md).

Three levels of detail come from the same design: ``far`` (soft shapes), ``village`` (all of the outside) and ``hero`` (rooms and furniture
too). Every part draws its chance numbers from its own name, so the outside is the same at the last two."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import openings as O
from . import roofs as R
from . import walls as W
from .design import Design, Hearth, Part, Stair
from .folk import FREE, cold
from .kit import GROUND, OAK_IN, Built, Kit, frame, rot, unit
from .walls import Hole, Wall

Z = np.array([0, 0, 1.0])
LEVELS = ("far", "village", "hero")
CELL = {"far": 0.6, "village": 0.07, "hero": 0.016}


@dataclass
class Wear:
    """What age has done to a building. This one has done nothing; :mod:`age` has the others."""

    age: float = 0.0
    moss: float = 0.0
    fades: float = 0.0  # how grey and stained it is

    def top(self, name, w: Wall):
        """How high a wall still is along its length, or None where all of it stands."""
        return None

    def there(self, name, roof):
        """Which places of a roof are still there: a function of (slope, along, up, P), or None."""
        return None

    def rafter(self, name, roof):
        return None

    def stands(self, name: str, kind: str, at) -> bool:
        """Whether a piece like a beam, a stair or a door is still in its place."""
        return True

    def floor(self, name, box=None, lines=(), long_x=True):
        """Which boards of a floor are left: a function of (x, y), or None. ``lines``: where the beams under it are."""
        return None

    def finish(self, k: Kit, d: Design, m) -> None:
        """What has fallen, once everything that stands is made."""


def build(d: Design, level: str = "village", wear: Wear | None = None, furnish: bool = True, fine: float = 1.0) -> Built:
    """The building. ``fine``: how fine its sheets are against the level's own."""
    if level not in LEVELS:
        raise ValueError(f"detail is one of {', '.join(LEVELS)}, not {level!r}")
    k = Kit((d.seed, d.kind), CELL[level] / max(fine, 0.05), level == "hero")
    m = _Maker(k, d, wear or Wear(), level != "far")
    m.make()
    m.wear.finish(k, d, m)
    if level == "hero" and furnish:
        from .furnish import furnish as fill

        fill(k, d, m)
    return k.built()


class _Maker:
    def __init__(self, k: Kit, d: Design, wear: Wear, skin: bool):
        self.k, self.d, self.wear, self.skin = k, d, wear, skin
        s = d.style
        fade = wear.fades
        grey = lambda c, g=0.35: tuple(np.asarray(c) * (1 - g * fade) + np.mean(c) * g * fade * 0.9)  # noqa: E731
        self.oak = np.array(grey(s.oak, 0.6))
        self.moss = min(1.4, s.moss * (0.5 + wear.moss * 1.6))
        self.wash, self.plaster, self.tint = grey(s.wash), grey(s.plaster), tuple(np.asarray(s.tint) * (1 - 0.15 * fade))
        damp = min(1.0, max(0.0, (fade - 0.3) / 0.6))  # rain comes in once the roof goes: lime inside stains to earth
        self.plaster = tuple(np.asarray(self.plaster) * (1 - damp * np.array([0.34, 0.40, 0.48])))
        self.roofs = [self._roof(p) for p in d.parts]
        self.walls: dict[tuple, Wall] = {}
        self.ids: dict = {}  # members by name

    # ---- shapes of the parts
    def _roof(self, p: Part) -> R.Roof:
        r = R.over(p.corners(len(p.storeys) - 1), p.eaves, p.roof, p.pitch, p.cover, p.eave, p.verge, p.along)
        if p.name == "wing" and p.roof == "gable":  # its ridge runs into the main roof
            for s in r.slopes:
                far = [0.0, 0.0]
                for e in (0, 1):
                    q = s.at(-s.verge[e] if e == 0 else s.length + s.verge[e], 0.0)
                    far[e] = p.verge if q[1] > 0.5 * (p.y0 + p.y1) else 0.62 * (self.d.parts[0].y1 - self.d.parts[0].y0)
                s.verge = tuple(far)
        return r

    def _inside_other(self, n: int, P: np.ndarray, slack=0.0) -> np.ndarray:
        """Which places are within another part, below its roof."""
        out = np.zeros(len(P), bool)
        for m, (p, r) in enumerate(zip(self.d.parts, self.roofs, strict=True)):
            if m == n or p.name == "shed" or (self.d.parts[n].name == "shed"):
                continue
            g = 0.06
            if p.round_:
                cx, cy, rad = 0.5 * (p.x0 + p.x1), 0.5 * (p.y0 + p.y1), 0.5 * (p.x1 - p.x0) - g
                q = np.hypot(P[:, 0] - cx, P[:, 1] - cy) < rad
            else:
                q = (P[:, 0] > p.x0 + g) & (P[:, 0] < p.x1 - g) & (P[:, 1] > p.y0 + (g if 0 not in p.joined else -0.3)) & (P[:, 1] < p.y1 - g)
            top = np.full(len(P), p.eaves) if r.kind == "flat" else r.under(P[:, 0], P[:, 1])
            out |= q & (P[:, 2] < top + slack)
        return out

    # ---- all of it
    def make(self) -> None:
        if self.d.kind == "well":
            _well(self.k, self.d.extras[0][1], self)
            return
        if self.d.kind in FREE:
            FREE[self.d.kind][0](self.k, self, self.d.people.scale, self.d.wealth)
            if self.wear.age >= 0.5:
                cold(self.k)
            return
        for n, p in enumerate(self.d.parts):
            self.part(n, p)
        for q in self.d.partitions if self.k.rooms else ():
            self.partition(q)
        for s in self.d.stairs if self.k.rooms else ():
            self.stair(s)
        for i, h in enumerate(self.d.hearths):
            self.hearth(i, h)
        for e in self.d.extras:
            self.extra(e)

    def part(self, n: int, p: Part) -> None:
        k, d, st = self.k, self.d, self.d.style
        below: list[tuple] = [((GROUND,),)] * 32
        for i, s in enumerate(p.storeys):
            c = p.corners(i)
            here = []
            for side in range(len(c)):
                if side in p.joined:
                    continue
                holds = below[side] if i else ((GROUND,),)
                if i == 0 and side in p.posts:
                    here.append(self.open_side(n, p, side, holds))
                    continue
                here.append(self.wall(n, p, i, side, holds))
            if not here:
                continue
            if i == 0:
                self.ground(n, p)
                self.bank(n, p)
            if i > 0 and p.floors:
                self.floor(n, p, i, self.ids.get((n, i - 1), here))
            self.ids[(n, i)] = here
            below = [((here[side] if side < len(here) else here[0],),) for side in range(32)]
        if p.attic and k.rooms:
            self.floor(n, p, len(p.storeys), self.ids[(n, len(p.storeys) - 1)])
        self.roof(n, p, self.roofs[n])
        del st, d

    def wall(self, n, p: Part, i: int, side: int, holds) -> int:
        k, st, s = self.k, self.d.style, p.storeys[i]
        c = p.corners(i)
        a, b = c[side], c[(side + 1) % len(c)]
        name = f"{p.name} {i} {side}"
        k.part("wall", name)
        square = not p.round_
        last = i == len(p.storeys) - 1
        roof = self.roofs[n]
        slope = next((q for q in roof.slopes if last and abs(float(np.dot(np.append(np.subtract(a, q.start[:2]), 0), [-q.u[1], q.u[0], 0]))) < 0.05 and abs(float(q.u @ unit((b[0] - a[0], b[1] - a[1], 0)))) > 0.99), None)
        up = 0.0
        top = s.z + s.high
        if last and slope is not None:
            up = math.tan(slope.pitch)
            top += 0.45 * R.COVERS[p.cover] / math.cos(slope.pitch)  # into the roof, so that no light comes over it
        elif last and roof.kind == "flat":
            top += 0.18 + (p.parapet if p.parapet else 0.0)
        elif not last:
            top += 0.02
        odd = side % 2
        holes = [Hole(**vars(h)) for h in p.holes.get((i, side), [])]
        w = Wall(name, a, b, s.z, top, s.kind, s.thick, holes, None, up, (odd, odd) if square else (0, 1), st.stone, self.plaster, self.moss, 0.12 if i == 0 else 0.0, 0.05 if square else 0.0)
        if up and roof.kind in ("hip", "pyramid", "cone"):
            w.bend = 2 * math.pi / len(c)
        if i == 0 and s.z > 0.05:
            w.foot = 0.0
        gable = last and slope is None and roof.kind in ("gable", "leanto")
        kind = st.gable if p.name == "main" or st.gable != "frame" else st.gable
        whole = gable and (kind == s.kind or s.kind not in ("rubble", "ashlar", "brick", "mud") or (p.along % 2 == 0 and self._stack_at(n, side)))
        if whole:
            w.z1 = s.z + s.high
            w.top = self._gable(p, roof, w)
            w.holes = holes + [Hole(**vars(h)) for h in p.gable_holes.get(side, [])]
        for h in self.d.hearths:
            if h.part == n and h.kind in ("stack", "hood", "forge", "oven") and i == 0:
                q = np.array([h.x, h.y]) - np.array(a)
                if abs(float(q @ w.out[:2]) + s.thick) < 0.1 and abs(float(np.dot(h.way, w.out[:2])) + 1) < 0.1:
                    w.soot = (float(q @ w.u[:2]), 0.35)
        broken = self.wear.top(name, w)
        if broken is not None:
            w.top, w.ragged, w.z1 = broken, True, float(np.max(broken(np.linspace(0, w.length, 200)), initial=s.z))
        w.member = k.bear(name, "wall", holds, w.at(0.5 * w.length, 0.5 * (s.z + top), 0.5 * s.thick), {"rubble": 0.35, "ashlar": 0.15, "brick": 0.35}.get(s.kind, 0.7))
        self.walls[(n, i, side)] = w
        self.skin_of(w, p, i)
        if gable and not whole:
            self.gable(n, p, side, w, kind)
        if i == 0 and s.z > 0.05:
            self.raised(p, side, w)
        if i > 0 and s.grow[side if side < 4 else 0] > p.storeys[i - 1].grow[side if side < 4 else 0]:
            self.jetty(p, i, side, w)
        if p.parapet > 0.8 and last and broken is None and self.skin and roof.kind == "flat":
            self.merlons(w)
        return w.member

    def _stack_at(self, n, side) -> bool:
        """Whether a chimney goes up this end wall."""
        way = {1: (-1.0, 0.0), 3: (1.0, 0.0)}.get(side)
        return any(h.part == n and h.kind in ("stack", "forge", "oven") and h.way == way for h in self.d.hearths) and self.d.style.gable != "frame"

    def _gable(self, p, roof, w: Wall):
        base = np.array([w.start[0], w.start[1]])
        T = 0.45 * R.COVERS[p.cover]

        def top(u):
            u = np.asarray(u, float)
            q = base + u[..., None] * w.u[:2] - 0.02 * w.out[:2]
            z = np.full(u.shape, np.inf)
            for s in roof.slopes:
                z = np.minimum(z, s.high + ((q[..., 0] - s.o[0]) * -s.u[1] + (q[..., 1] - s.o[1]) * s.u[0]) * math.tan(s.pitch) + T / math.cos(s.pitch))
            return z

        return top

    def skin_of(self, w: Wall, p: Part, i: int) -> None:
        k, st = self.k, self.d.style
        if w.ragged and w.z1 < w.z0 + 0.1:
            return
        bare = self.skin and w.ragged and w.kind in ("rubble", "ashlar") and not p.round_  # its plaster is long gone
        W.make(k, w, st.pattern if w.kind == "frame" else "upright", self.oak, self.wash, st.mortar, "mortar" if bare else "lime_in" if w.kind != "panel" else "paint", st.paint, self.skin)
        if not self.skin:
            return
        if bare:
            k.part("inside", w.name)
            W.rubble(k, W.behind(w), w.kind == "ashlar")
        for h in w.holes:
            mid = float(w.high(np.array([0.5 * (h.a + h.b)]))[0])
            if h.kind == "gap" or mid < h.hi + 0.1:  # its head has gone
                continue
            at = w.at(0.5 * (h.a + h.b), 0.5 * (h.lo + h.hi))
            k.part("hole", w.name, h.name)
            wall = w.member
            k.bear(f"lintel {w.name} {h.name}", "beam", ((wall,),), at, 0.5)
            O.lintel(k, w, h, self.oak)
            if h.kind == "window" and self.wear.stands(f"window {w.name} {h.name}", "window", at):
                metal = w.kind == "panel"
                kind = st.window if h.b - h.a > 0.34 and st.window != "slit" else "slit"
                O.window(k, w, h, kind, st.shutters if self.wear.stands(f"shutters {w.name} {h.name}", "shutter", at) and w.z0 < 12 else "none", self.oak, 1 if h.b - h.a < 0.62 else 2 if h.b - h.a < 1.1 else 3, metal=metal)
            elif h.kind == "door" and h.name not in ("through",):
                wide = h.b - h.a
                there = self.wear.stands(f"door {w.name} {h.name}", "door", at)
                O.door(k, w, h, "open" if not there else "half" if h.name == "byre" else st.door, self.oak, 2 if wide > 1.35 else 1, w.kind == "panel")
                if w.z0 < 0.3:
                    O.step_stone(k, w, h, 1)
                elif w.z0 > 0.3 and i == 0:
                    self.steps(w, h)
            k.now = wall

    def steps(self, w: Wall, h: Hole) -> None:
        """Wooden steps up to a raised floor."""
        k = self.k
        n = max(2, math.ceil(h.lo / (self.d.people.rise * 1.1)))
        g = 0.25
        for x in (h.a + 0.05, h.b - 0.05):
            k.beam(w.at(x, h.lo - 0.05, -0.12), w.at(x, 0.0, -0.12 - g * n), 0.07, 0.16, tone=self.oak)
        for j in range(n):
            k.plank(w.at(0.5 * (h.a + h.b), h.lo - h.lo * (j + 1) / (n + 1), -0.14 - g * (j + 0.6)), w.u, Z, (h.b - h.a + 0.06, 0.26, 0.04), self.oak)

    def gable(self, n, p: Part, side: int, below: Wall, kind: str) -> None:
        """The wall under the end of a roof, of its own kind."""
        k, st, roof = self.k, self.d.style, self.roofs[n]
        name = f"{p.name} gable {side}"
        k.part("gable", name)
        heavy = kind in ("rubble", "ashlar", "brick", "mud")
        a, b = np.array([*below.start, 0.0]), np.array([*below.end, 0.0])
        inset = 0.0 if heavy else 0.02
        a, b = a - below.out * inset, b - below.out * inset
        w = Wall(name, (a[0], a[1]), (b[0], b[1]), p.eaves, p.eaves + 0.01, kind, min(p.storeys[-1].thick, W.THICK[kind] * (0.8 + 0.2 * self.d.people.scale)), [Hole(**vars(h)) for h in p.gable_holes.get(side, [])], None, 0.0, (None, None),
                 st.stone, self.plaster, self.moss, 0.0, 0.05)
        w.top = self._gable(p, roof, w)
        if below.ragged or not self.wear.stands(name, "gable", w.at(0.5 * w.length, roof.top - 0.5)):
            return
        broken = self.wear.top(name, w)
        if broken is not None:
            w.top, w.ragged = broken, True
        w.z1 = float(np.max(w.high(np.linspace(0, w.length, 200))))
        w.member = k.bear(name, "wall", ((below.member,),), w.at(0.5 * w.length, p.eaves + 0.5), 0.75)
        if kind == "frame" and self.skin and not w.ragged:
            fine = k.cell
            W.core(k, w, 0.045, w.thick, ("lime_out", "lime_in", "lime_in"), ((*self.wash, 0.2), (*self.plaster, 0.0), (*self.plaster, 0.0)), 0.0, 0.0, (0.007, 0.007))
            self.gable_frame(w, roof, fine)
            for h in w.holes:
                k.part("hole", name, h.name)
                O.window(k, w, h, st.window if st.window != "slit" else "bars", "none", self.oak, 1)
        else:
            self.skin_of(w, p, len(p.storeys))
        self.walls[(n, len(p.storeys), side)] = w

    def gable_frame(self, w: Wall, roof, fine) -> None:
        """Tie beam, principals, collar, studs and curved braces of a gable."""
        k, oak = self.k, self.oak
        L, c = w.length, 0.085
        lo = w.z0 + 0.10
        H = lambda u: float(w.high(np.array([u]))[0])  # noqa: E731
        m = L / 2 if roof.kind == "gable" else L
        apex = H(m)
        k.beam(w.at(0.02, lo, c), w.at(L - 0.02, lo, c), 0.20, 0.25, tone=oak)
        for e in (0.0, L):
            if roof.kind == "gable" or e == 0.0:
                p, q = w.at(e + (0.06 if e == 0 else -0.06), H(e) - 0.14, c), w.at(m, apex - 0.16, c)
                x = unit(q - p)
                up = np.cross(x, w.out)
                k.beam(p, q, 0.18, 0.21, up if up[2] > 0 else -up, oak)
        rise = apex - lo
        collar = lo + 0.52 * rise if rise > 1.9 else None
        cuts = [(h.a - 0.02, h.b + 0.02, h.lo - 0.05, h.hi + 0.05) for h in w.holes]
        if collar is not None:
            us = np.linspace(0, L, 200)
            on = us[w.high(us) > collar + 0.16]
            for a, b in W.less([(on[0], on[-1])], [(q[0], q[1]) for q in cuts if q[2] < collar < q[3]]):
                k.beam(w.at(a, collar, c), w.at(b, collar, c), 0.16, 0.20, tone=oak)
        n = max(1, round(L / 1.15))
        for j in range(1, n):
            u = L * j / n
            top = H(u) - 0.20
            for a, b in W.less([(lo + 0.1, top)], [(q[2], q[3]) for q in cuts if q[0] < u < q[1]], 0.12):
                k.beam(w.at(u, a, c), w.at(u, b, c), 0.16, 0.16, w.out, oak)
            if k.cell < 0.3:
                k.pegs(w.at(u, lo, 0.0), w.u, w.out)
        for h in w.holes:
            for u in (h.a - 0.05, h.b + 0.05):
                k.beam(w.at(u, lo + 0.1, c), w.at(u, H(u) - 0.18, c), 0.11, 0.14, w.out, oak)
            for z in (h.lo - 0.06, h.hi + 0.06):
                k.beam(w.at(h.a - 0.05, z, c), w.at(h.b + 0.05, z, c), 0.13, 0.12, tone=oak)
        if collar is not None and not w.holes:
            for e in (-1, 1):
                a, b = w.at(m + e * 0.27 * L, lo + 0.45, c - 0.012), w.at(m + e * 0.05, collar - 0.10, c - 0.012)
                x = unit(b - a)
                up = unit(np.cross(np.cross(x, Z), x))
                s = float(np.linalg.norm(b - a))
                k.add(f"brace{(e + 1) // 2}", 0.5 * (a + b) - up * 0.03, frame(x, np.cross(up, x)), (s, 0.9, 0.95), oak * k.rng.uniform(0.85, 1.15), 0.02, (s, 1, 1))
        del fine

    def merlons(self, w: Wall) -> None:
        k = self.k
        n = max(2, round(w.length / 1.4))
        for j in range(n):
            u = w.length * (j + 0.5) / n
            k.block("cut", w.at(u, w.z1 + 0.28, 0.22), (0.72, 0.42, 0.60), np.column_stack([w.u, -w.out, Z]) @ rot(2, k.rng.normal(0, 0.01)), W.stone_tone(k.rng) * np.asarray(w.tone), 0.3 * self.moss)
            k.block("cut", w.at(u, w.z1 + 0.61, 0.22), (0.80, 0.50, 0.08), np.column_stack([w.u, -w.out, Z]), W.stone_tone(k.rng) * np.asarray(w.tone) * 0.9, 0.6 * self.moss)

    def jetty(self, p: Part, i: int, side: int, w: Wall) -> None:
        """The beam and joist ends under a storey that stands out over the street."""
        k = self.k
        out = p.storeys[i].grow[side] - p.storeys[i - 1].grow[side]
        k.beam(w.at(0.0, w.z0 - 0.02, 0.10), w.at(w.length, w.z0 - 0.02, 0.10), 0.22, 0.22, tone=self.oak)
        for u in np.arange(0.12, w.length, 0.42):
            k.beam(w.at(u, w.z0 - 0.17, -0.04), w.at(u, w.z0 - 0.17, out + 0.35), 0.12, 0.15, tone=self.oak)
        for u in np.linspace(0.12, w.length - 0.12, max(2, round(w.length / 2.6))):
            a, b = w.at(u, w.z0 - 0.75, out + 0.02), w.at(u, w.z0 - 0.24, 0.10)
            k.beam(a, b, 0.12, 0.13, tone=self.oak)

    def raised(self, p: Part, side: int, w: Wall) -> None:
        """Staddles: stones like mushrooms, that keep a store dry and mice out."""
        k = self.k
        k.beam(w.at(0, w.z0 - 0.02, 0.1), w.at(w.length, w.z0 - 0.02, 0.1), 0.2, 0.2, tone=self.oak)
        for u in np.linspace(0.25, w.length - 0.25, max(2, round(w.length / 1.7) + 1)):
            k.block("cut", w.at(u, 0.5 * (w.z0 - 0.2), 0.15), (0.30, 0.30, w.z0 - 0.18), rot(2, k.rng.uniform(0, 3)), W.stone_tone(k.rng), 0.7 * self.moss)
            k.add(f"flag{k.rng.integers(3)}", w.at(u, w.z0 - 0.17, 0.15), rot(2, k.rng.uniform(0, 3)), (0.85, 1.1, 1.0), W.stone_tone(k.rng) * 0.9, 0.7 * self.moss, (0.5, 0.5, 0.1))

    def open_side(self, n, p: Part, side: int, holds) -> int:
        """Posts and a beam where a wall would be, with braces between them."""
        k = self.k
        c = p.corners(0)
        s = p.storeys[0]
        w = Wall(f"{p.name} posts {side}", c[side], c[(side + 1) % 4], 0.0, s.z + s.high, "frame", 0.2)
        k.part("posts", w.name)
        if not self.wear.stands(w.name, "post", w.at(w.length / 2, 1.0)):
            return k.bear(w.name + " gone", "gone", holds, w.at(w.length / 2, 1.0))
        me = k.bear(w.name, "post", holds, w.at(w.length / 2, 1.0), 0.6)
        wide = 0.15 if p.name == "shed" else 0.26
        top = w.z1 - 0.10
        m = max(1, round(w.length / 2.9))
        k.beam(w.at(0, top, 0.5 * wide), w.at(w.length, top, 0.5 * wide), wide, wide + 0.02, tone=self.oak)
        for j in range(m + 1):
            u = 0.5 * wide + (w.length - wide) * j / m
            if j == m and p.name != "shed":  # the next side has this one
                continue
            k.beam(w.at(u, 0.05, 0.5 * wide), w.at(u, top - 0.5 * wide, 0.5 * wide), wide, up=w.out, tone=self.oak, moss=0.1)
            k.add("flag1", w.at(u, 0.02, 0.5 * wide), rot(2, k.rng.uniform(0, 3)), (wide * 3.6, wide * 4.4, 1.0), W.stone_tone(k.rng) * 0.9, 0.6, (0.34, 0.32, 0.1))
            for e in (-1, 1):
                v = u + e * 0.5
                if 0 < v < w.length:
                    a, b = w.at(u, top - 0.65, 0.5 * wide), w.at(v, top - 0.10, 0.5 * wide)
                    x = unit(b - a)
                    up = unit(np.cross(w.out, x))
                    up = up if up[2] > 0 else -up
                    k.add(f"brace{(e + 1) // 2}", 0.5 * (a + b) - up * 0.05, frame(x, np.cross(up, x)), (0.76, wide / 0.22, 0.75), self.oak * k.rng.uniform(0.9, 1.1), 0.02, (0.76, 0.7, 1))
        return me

    def bank(self, n: int, p: Part) -> None:
        """Earth and grass washed up against the foot of the walls, lower at the doors; its rim lies under the land."""
        k = self.k
        if p.posts:
            return
        k.part("bank", p.name)
        k.now = GROUND
        e = 0.12 if k.cell < 0.1 else 0.25 if k.cell < 0.3 else 0.8
        c = np.array(p.corners(0))[:, :2]
        mid = c.mean(0)
        half = np.abs(c - mid).max(0)
        if p.round_:
            t = np.linspace(0, 2 * np.pi, max(16, int(2 * np.pi * half[0] / e)) + 1)
            foot, out = mid + half[0] * np.column_stack([np.cos(t), np.sin(t)]), np.column_stack([np.cos(t), np.sin(t)])
        else:
            foot, out = [], []
            for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):  # a corner turns, then a side runs on
                a = np.array([sx, sy]) * half
                nx = np.array(((1, -1), (1, 1), (-1, 1), (-1, -1))[i]) * half
                for t in np.linspace(-0.75 + 0.5 * i, -0.75 + 0.5 * i + 0.25, 4) * np.pi:
                    foot.append(mid + a)
                    out.append([math.cos(t), math.sin(t)])
                away = [math.cos((-0.5 + 0.5 * i) * np.pi), math.sin((-0.5 + 0.5 * i) * np.pi)]
                for t in np.linspace(0, 1, max(3, int(np.linalg.norm(nx - a) / e)))[1:-1]:
                    foot.append(mid + a + (nx - a) * t)
                    out.append(away)
            foot, out = np.array([*foot, foot[0]]), np.array([*out, out[0]])
        doors = np.array([(*w.at(0.5 * (h.a + h.b), 0)[:2], 0.5 * (h.b - h.a) + 0.3) for key, w in self.walls.items() if key[:2] == (n, 0) for h in w.holes if h.lo < w.z0 + 0.3 and h.kind in ("door", "gap")] or [(1e6, 1e6, 1.0)])
        low = np.exp(-((np.linalg.norm(foot[:, None] - doors[None, :, :2], axis=2) / doors[None, :, 2]).min(1) ** 4))
        d = np.array([-0.12, 0.03, 0.10, 0.20, 0.34, 0.52])
        q = np.concatenate([np.column_stack([foot + out * x, 0 * low]) for x in d]).reshape(len(d), -1, 3).transpose(1, 0, 2)
        wob = W.S.noise(q.reshape(-1, 3), 2.2, 3, 3).reshape(q.shape[:2])
        high = (0.13 + 0.09 * wob) * (1 - 0.85 * low)[:, None]
        q[..., 2] = high * np.array([1.0, 0.9, 0.62, 0.36, 0.14, 0.0]) + np.array([0.0, 0.0, 0.0, 0.0, -0.01, -0.09])
        q[..., :2] += (0.10 * wob * np.clip(d, 0, 1) / 0.5)[..., None] * out[:, None]
        T = W.S.grid_tris(len(foot), len(d))[:, ::-1]
        flat = q.reshape(-1, 3)
        m = flat[T].mean(1)
        for o in self.d.parts:  # not into another room
            if o is not p and not o.posts:
                r = np.array(o.corners(0))[:, :2]
                T = T[~((m[:, :2] > r.min(0) - 0.02) & (m[:, :2] < r.max(0) + 0.02)).all(1)]
                m = flat[T].mean(1)
        k.sheet("street", flat, T, worn=np.clip(0.42 + 0.35 * wob.ravel() + 0.3 * np.repeat(low, len(d)), 0, 1), wet=0 * flat[:, 0])

    # ---- floors
    def ground(self, n, p: Part) -> None:
        k, st = self.k, self.d.style
        s = p.storeys[0]
        name = f"{p.name} ground"
        k.part("ground", name)
        k.now = GROUND
        c = np.array(p.corners(0))
        mid = c.mean(0)
        x0, y0, x1, y1 = p.x0 + 0.1, p.y0 + 0.1, p.x1 - 0.1, p.y1 - 0.1
        look, tone, z = ("ground", (0.115, 0.088, 0.058), s.z - 0.012) if s.z < 0.1 else ("board", tuple(self.oak), s.z - 0.02)
        e = max(k.cell * 1.6, 0.03)
        nu, nv = max(3, int((x1 - x0) / e)), max(3, int((y1 - y0) / e))
        U, V = np.meshgrid(np.linspace(x0, x1, nu), np.linspace(y0, y1, nv), indexing="ij")
        q = np.column_stack([U.ravel(), V.ravel(), 0 * U.ravel()])
        q[:, 2] = z + (W.S.noise(q, 5.0, 3, 1) * 0.006 if s.z < 0.1 else 0)
        T = W.S.grid_tris(nu, nv)
        if p.round_:
            T = T[(np.linalg.norm(q[T].mean(1)[:, :2] - mid, axis=1) < 0.5 * (p.x1 - p.x0) - 0.05)]
        k.sheet(look, q, T, tone)
        if not k.rooms:
            return
        uses = [r for r in self.d.rooms if r.part == n and r.storey == 0]
        for j, r in enumerate(uses):
            k.part("ground", name, j)
            b = (r.x0 - 0.1, r.y0 - 0.1, r.x1 + 0.1, r.y1 + 0.1)
            kind = "earth" if r.use in ("byre", "barn", "forge", "smokehouse", "market") else st.floor if s.z < 0.1 or st.floor in ("panels",) else "boards"
            if self.d.wealth < 0.15 and kind == "flags":
                kind = "earth"
            if kind in ("flags", "tiles"):
                _flags(k, b, kind == "tiles", s.z)
            elif kind == "boards":
                self.boards(b, s.z + 0.012, None)
            elif kind == "panels":
                for x in np.arange(b[0] + 0.5, b[2] + 0.4, 1.0):
                    for y in np.arange(b[1] + 0.5, b[3] + 0.4, 1.0):
                        k.block("panel", (min(x, b[2] - 0.5), min(y, b[3] - 0.5), s.z - 0.01), (0.99, 0.99, 0.04), None, (0.33, 0.34, 0.35))

    def boards(self, b, z, hole, along=0, keep=None, thick=0.032) -> None:
        """Floor boards over a room, round a hole."""
        k = self.k
        lo, hi, w0, w1 = (b[0], b[2], b[1], b[3]) if along == 0 else (b[1], b[3], b[0], b[2])
        y = w0
        while y < w1 - 0.02:
            w = min(k.rng.uniform(0.17, 0.27), w1 - y)
            spans = [(lo, hi)]
            if hole is not None:
                h = (hole[0], hole[2], hole[1], hole[3]) if along == 0 else (hole[1], hole[3], hole[0], hole[2])
                if min(y + w, h[3]) - max(y, h[2]) > 0.04:
                    spans = W.less(spans, [(h[0], h[1])])
            for s0, s1 in spans:
                n = max(1, math.ceil((s1 - s0) / 3.4))
                cut = np.linspace(s0, s1, n + 1)
                cut[1:-1] += k.rng.uniform(-0.4, 0.4, n - 1)
                for p, q in zip(cut[:-1], cut[1:], strict=True):
                    c = (0.5 * (p + q), y + w / 2, z)
                    c = c if along == 0 else (c[1], c[0], c[2])
                    if keep is None or keep(c[0], c[1]):
                        k.plank(c, (1, 0, 0) if along == 0 else (0, 1, 0), Z, (q - p - 0.002, w - 0.003, thick), OAK_IN * 1.35 if self.wear.age < 0.5 else self.oak * 0.8, 0.0)
            y += w

    def floor(self, n, p: Part, i: int, walls) -> None:
        """Joists from wall to wall on a great beam or two, boards on them, and a hole for the stairs."""
        k = self.k
        last = i == len(p.storeys)
        z = p.eaves if last else p.storeys[i].z
        j = min(i, len(p.storeys) - 1)
        x0, y0, x1, y1 = p.inside(j) if not p.round_ else (p.x0 + p.storeys[0].thick, p.y0 + p.storeys[0].thick, p.x1 - p.storeys[0].thick, p.y1 - p.storeys[0].thick)
        name = f"{p.name} floor {i}"
        k.part("floor", name)
        me = k.bear(name, "floor", tuple((w,) for w in walls[:4:2]) or ((GROUND,),), (0.5 * (x0 + x1), 0.5 * (y0 + y1), z), 0.65)
        s = next((q for q in self.d.stairs if q.part == n and q.storey == i - 1), None)
        hole = None
        if s is not None:
            head = 1.12 * self.d.people.height / (s.rise / s.going) if not s.ladder else 0.9
            hole = (max(s.x0 - 0.05, s.x1 - head - 0.25), s.y0 - 0.04, s.x1 - 0.02, s.y1 + 0.05)
        long_x = x1 - x0 >= y1 - y0
        bays = max(0, round((max(x1 - x0, y1 - y0)) / 3.4) - 1)
        lines = []
        for q in range(bays):  # the great beams, across the short way
            t = (q + 1) / (bays + 1)
            c = x0 + (x1 - x0) * t if long_x else y0 + (y1 - y0) * t
            if hole is not None and long_x and hole[0] - 0.12 < c < hole[2] + 0.12:
                c = hole[0] - 0.14 if c < 0.5 * (hole[0] + hole[2]) else hole[2] + 0.14
            lines.append(c)
        lines.sort()
        keep = self.wear.floor(name, (x0, y0, x1, y1, z), lines, long_x)
        inr = 0.5 * (p.x1 - p.x0) - p.storeys[0].thick + 0.05
        round_ = (lambda x, y: math.hypot(x - 0.5 * (p.x0 + p.x1), y - 0.5 * (p.y0 + p.y1)) < inr) if p.round_ else None
        if not k.rooms:  # dark behind the windows, and a floor under what stands out
            b = (x0 - 0.1, y0 - 0.1, x1 + 0.1, y1 + 0.1)
            if keep is None and not p.round_:
                P = np.array([[b[0], b[1], z - 0.03], [b[2], b[1], z - 0.03], [b[2], b[3], z - 0.03], [b[0], b[3], z - 0.03]])
                k.sheet("board", P, np.array([[0, 1, 2], [0, 2, 3]]), tuple(self.oak * 0.7))
            return
        ok = keep if round_ is None else (round_ if keep is None else (lambda x, y: keep(x, y) and round_(x, y)))
        for c in lines:
            a, b = ((c, y0 - 0.2, z - 0.29), (c, y1 + 0.2, z - 0.29)) if long_x else ((x0 - 0.2, c, z - 0.29), (x1 + 0.2, c, z - 0.29))
            if keep is None or keep(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), True):
                k.beam(a, b, 0.22, 0.24, tone=OAK_IN)
        # joists run the long way of the building, over the great beams
        a0, a1, b0, b1 = (x0, x1, y0, y1) if long_x else (y0, y1, x0, x1)
        for c in np.arange(b0 + 0.15, b1, 0.45):
            spans = [(a0 - 0.12, a1 + 0.12)]
            if hole is not None:
                h = (hole[0], hole[2], hole[1], hole[3]) if long_x else (hole[1], hole[3], hole[0], hole[2])
                if h[2] - 0.05 < c < h[3] + 0.05:
                    spans = W.less(spans, [(h[0], h[1])])
            for u, v in spans:
                cuts = [u, *[x for x in lines if u + 0.3 < x < v - 0.3], v]
                for g, f in zip(cuts[:-1], cuts[1:], strict=True):
                    P, Q = ((g, c, z - 0.10), (f, c, z - 0.10)) if long_x else ((c, g, z - 0.10), (c, f, z - 0.10))
                    if ok is None or (ok(0.5 * (P[0] + Q[0]), 0.5 * (P[1] + Q[1]))):
                        k.beam(P, Q, 0.10, 0.13, tone=OAK_IN)
        if hole is not None and keep is None:
            hx0, hy0, hx1, _ = hole
            for a, b in (((hx0, hy0 - 0.05, z - 0.10), (hx1, hy0 - 0.05, z - 0.10)), ((hx0 - 0.04, hy0, z - 0.1), (hx0 - 0.04, y1, z - 0.1))):
                k.beam(a, b, 0.09, 0.14, tone=OAK_IN)
            rail(k, [(hx0 - 0.02, y1 - 0.05), (hx0 - 0.02, hy0 - 0.03), (hx1 - 0.05, hy0 - 0.03)], z, 0.52 * self.d.people.height, OAK_IN)
        self.boards((x0 - 0.02, y0 - 0.02, x1 + 0.02, y1 + 0.02), z - 0.012, hole, 1 if long_x else 0, ok)
        self.ids[name] = me

    # ---- rooms
    def partition(self, q) -> None:
        k, st = self.k, self.d.style
        p = self.d.parts[q.part]
        loft = q.storey >= len(p.storeys)
        z0 = p.eaves if loft else p.storeys[q.storey].z
        z1 = z0 + (p.storeys[q.storey].high - 0.03 if not loft else 1.0)
        a, b = np.array(q.a), np.array(q.b)
        u = unit(np.append(b - a, 0))
        t = 0.13
        o = np.array([u[1], -u[0]]) * t / 2
        open_top = not loft and q.storey == len(p.storeys) - 1 and not p.attic and p.roof != "flat"
        w = Wall(f"room {q.part} {q.storey} {a[0]:.2f} {a[1]:.2f}", tuple(a + o), tuple(b + o), z0, z1, st.inner if st.inner != "frame" else "frame", t, [Hole(**vars(h)) for h in q.holes], None, 0.0, (None, None), st.stone, self.plaster, 0.0, 0.0, -0.03)
        if open_top:
            w.top = lambda s: np.minimum(self.roofs[q.part].under(w.start[0] + np.asarray(s) * w.u[0], w.start[1] + np.asarray(s) * w.u[1]) - 0.02, z1 + 1.2)
        k.part("partition", w.name)
        broken = self.wear.top(w.name, w)
        if broken is not None:
            w.top, w.ragged = broken, True
            w.z1 = float(np.max(broken(np.linspace(0, w.length, 100)), initial=z0))
            if w.z1 < z0 + 0.1:
                return
        k.bear(w.name, "wall", ((self.ids.get(f"{p.name} floor {q.storey}", GROUND),),), w.at(w.length / 2, z0 + 1), 0.8)
        if w.kind == "panel":
            W.core(k, w, 0.0, t, ("paint", "paint", "paint"), ((*self.plaster, 0.0),) * 3, 0.0, 0.0, (0, 0), cell=0.3)
        else:
            W.core(k, w, 0.02, t - 0.02, ("lime_in", "lime_in", "lime_in"), ((*self.plaster, 0.0),) * 3, 0.0, 0.0, (0.004, 0.004), cell=max(k.cell, 0.02))
            if w.kind in ("frame", "plank", "brick"):
                W.timber(k, w, "square", OAK_IN, True, 0.13)
        for h in w.holes:
            if float(w.high(np.array([0.5 * (h.a + h.b)]))[0]) > h.hi + 0.05:
                there = self.wear.stands(f"door {w.name} {h.name}", "door", w.at(h.a, h.lo + 1))
                O.door(k, w, h, "plank" if there else "open", OAK_IN * 1.2, 1, w.kind == "panel")

    def stair(self, s: Stair) -> None:
        k = self.k
        p = self.d.parts[s.part]
        z = p.storeys[s.storey].z
        name = f"stair {s.part} {s.storey}"
        k.part(name)
        mid = np.array([0.5 * (s.x0 + s.x1), 0.5 * (s.y0 + s.y1), z + 0.5 * s.steps * s.rise])
        if not self.wear.stands(name, "stair", mid):
            return
        k.bear(name, "stair", ((GROUND if s.storey == 0 else self.ids.get(f"{p.name} floor {s.storey}", GROUND),), (self.ids.get(f"{p.name} floor {s.storey + 1}", GROUND),)), mid, 0.7)
        x = s.x0 if s.up > 0 else s.x1
        g, r = s.going * s.up, s.rise
        top = np.array([x + g * s.steps, 0, z + r * s.steps])
        y0, y1 = s.y0 + 0.03, s.y1 - 0.02
        for y in (y0 + 0.02, y1 - 0.02):
            k.beam((x - 0.02, y, z + 0.02), (top[0], y, top[2] - 0.06), 0.055, 0.22 if not s.ladder else 0.13, tone=OAK_IN)
        for i in range(1, s.steps):
            k.plank((x + g * (i - 0.45), 0.5 * (y0 + y1), z + r * i - 0.018), (0, 1, 0), Z, (y1 - y0 - 0.03, max(0.10, abs(g) * 1.12), 0.036), OAK_IN * 1.4, 0.0)
            if not s.ladder:
                k.plank((x + g * (i - 0.98), 0.5 * (y0 + y1), z + r * (i - 0.5) - 0.02), (0, 1, 0), (-s.up, 0, 0), (y1 - y0 - 0.05, r - 0.01, 0.018), OAK_IN * 1.2, 0.0)
        if not s.ladder:  # a rail on the open side
            h = 0.50 * self.d.people.height
            for i in (0, s.steps // 2, s.steps - 1):
                q = np.array([x + g * i, y0, z + r * i])
                k.beam(q, q + Z * (h + r), 0.06, up=(0, 1, 0), tone=OAK_IN)
            k.beam((x, y0, z + h + r * 0.8), (x + g * (s.steps - 1), y0, z + r * (s.steps - 1) + h + r * 0.8), 0.06, 0.07, tone=OAK_IN)

    # ---- roofs
    def roof(self, n, p: Part, roof: R.Roof) -> None:
        k, st = self.k, self.d.style
        name = f"{p.name} roof"
        k.part(name)
        walls = self.ids.get((n, len(p.storeys) - 1), [GROUND])
        k.bear(name, "roof", tuple((w,) for w in walls[:4]), (0.5 * (p.x0 + p.x1), 0.5 * (p.y0 + p.y1), p.eaves), 0.8)
        there = self.wear.there(name, roof)
        if roof.kind == "flat":
            self.flat(n, p, there)
            return
        cut = len(self.d.parts) > 1 and p.name != "shed"
        T = R.COVERS[p.cover]

        def ok(s, a, d, P):
            m = np.ones(len(np.atleast_1d(a)), bool) if there is None else there(s, a, d, P)
            return m & ~self._inside_other(n, P, 0.4 * T) if cut else m

        rafter = self.wear.rafter(name, roof)

        def bar(s, x, i, a, b):
            got = (a, b) if rafter is None else rafter(s, x, i, a, b)
            if got and cut:
                P = s.at(np.full(3, x), np.linspace(got[0], got[1], 3), -0.05)
                m = self._inside_other(n, P, 0.0)
                if m[1:].all():
                    return None
                if m[2]:
                    return got[0], 0.5 * (got[0] + got[1])
                if m[0]:
                    return 0.5 * (got[0] + got[1]), got[1]
            return got

        R.make(k, roof, ok if cut or there is not None else None, bar, self.tint, self.moss, self.skin, not p.attic, st.paint, st.gutter)

    def flat(self, n, p: Part, there) -> None:
        """A flat roof: poles that show at the walls, brushwood, and earth trodden hard."""
        k, st = self.k, self.d.style
        s = p.storeys[-1]
        x0, y0, x1, y1 = p.inside(len(p.storeys) - 1) if not p.round_ else (p.x0 + s.thick, p.y0 + s.thick, p.x1 - s.thick, p.y1 - s.thick)
        z = p.eaves
        e = max(k.cell * 1.5, 0.03)
        g = 0.2
        nu, nv = max(4, int((x1 - x0) / e)), max(4, int((y1 - y0) / e))
        U, V = np.meshgrid(np.linspace(x0 - g, x1 + g, nu), np.linspace(y0 - g, y1 + g, nv), indexing="ij")
        q = np.column_stack([U.ravel(), V.ravel(), 0 * U.ravel()])
        wob = (W.S.noise(q, 1.6, 3, 4) * 0.02).reshape(U.shape) if self.skin else 0 * U
        top, bot = np.stack([U, V, z + 0.10 + wob], -1), np.stack([U, V, 0 * U + z - 0.05], -1)
        keep = np.ones((nu - 1, nv - 1), bool)
        if there is not None:
            keep = there(None, U.ravel(), V.ravel(), q + [0, 0, z]).reshape(U.shape)[:-1, :-1]
        from .kit import plate

        got = plate(top, bot, keep, 1)
        look = {"mud": "earth", "panel": "paint"}.get(s.kind, "flag" if s.kind in ("ashlar", "rubble") else "board")
        tone = {"mud": self.wash, "panel": st.paint}.get(s.kind, (0.30, 0.27, 0.21) if s.kind in ("ashlar", "rubble") else tuple(self.oak))
        if got is not None:
            for (P, T), lk, tn in zip(got, (look, "board", "board"), (tone, tuple(OAK_IN * 1.2), tuple(OAK_IN)), strict=True):
                k.sheet(lk, P, T, tn)
        if s.kind == "panel":
            return
        long_x = x1 - x0 >= y1 - y0
        out = 0.32 if s.kind == "mud" else 0.0
        a0, a1, b0, b1 = (x0, x1, y0 - s.thick, y1 + s.thick) if long_x else (y0, y1, x0 - s.thick, x1 + s.thick)
        for c in np.arange(a0 + 0.2, a1, 0.62):
            m = 0.5 * (b0 + b1)
            P = np.array([[c, m, z]]) if long_x else np.array([[m, c, z]])
            if there is not None and not there(None, P[:, 0], P[:, 1], P)[0]:
                continue
            j = k.rng.uniform(0, 0.12)
            lo, hi = (b0 - out - j, b1 + out + j) if out else (b0 + 0.25, b1 - 0.25)
            A, B = ((c, lo, z - 0.13), (c, hi, z - 0.13)) if long_x else ((lo, c, z - 0.13), (hi, c, z - 0.13))
            k.beam(A, B, 0.15, tone=self.oak)

    # ---- hearths
    def hearth(self, i: int, h: Hearth) -> None:
        k, st = self.k, self.d.style
        name = f"hearth {i}"
        k.part(name)
        p = self.d.parts[h.part]
        way = np.array([*h.way, 0.0])
        u = np.array([way[1], -way[0], 0.0])  # along its front, walking with the room on the left
        floor = p.storeys[0].z
        o = np.array([h.x, h.y, floor])
        f = self.d.people.scale
        roof = self.roofs[h.part]
        if h.kind == "open":
            k.now = GROUND
            if k.rooms:
                for a in np.arange(0, 2 * math.pi, 0.42):
                    c = o + np.array([math.cos(a), math.sin(a), 0]) * 0.52 * f
                    k.add(f"kerb{k.rng.integers(2)}", c + Z * 0.05, rot(2, a + math.pi / 2 + k.rng.normal(0, 0.1)), (0.98, 0.7, 0.95), np.array([0.26, 0.17, 0.11]) * k.rng.uniform(0.6, 1.1), 0, (0.2, 0.14, 0.12))
                _fire(k, o + Z * 0.02, 0.42 * f, h.lit and self.wear.age < 0.5)
            if roof.kind != "flat" and self.skin and self.wear.age < 0.55 and self.wear.there(f"{p.name} roof", roof) is None:  # a louvre on the ridge lets the smoke out
                z = roof.top + R.COVERS[p.cover] / math.cos(math.radians(p.pitch)) - 0.12
                c = np.array([h.x if p.along % 2 == 0 else 0.5 * (p.x0 + p.x1), 0.5 * (p.y0 + p.y1) if p.along % 2 == 0 else h.y, z])
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        k.beam(c + [0.34 * sx, 0.24 * sy, -0.2], c + [0.34 * sx, 0.24 * sy, 0.42], 0.07, up=(0, 1, 0), tone=self.oak)
                for sy in (-1, 1):
                    k.plank(c + [0, 0.20 * sy, 0.50], (1, 0, 0), (0, 0.6 * sy, 1), (1.0, 0.52, 0.03), self.oak)
            return
        half, deep = 0.5 * h.wide + 0.24, {"forge": 1.05, "oven": 1.25}.get(h.kind, 0.72) * (0.6 + 0.4 * f)
        stack = (0.42, 0.40)  # half its width and depth above
        brick = st.ground in ("brick", "mud") or h.kind == "oven" and st.ground != "ashlar"
        kind = "brick" if brick else "rubble"
        top = self._chimney_top(h, p, roof)
        fall = self.wear.top(name, Wall(name, (0, 0), (1.0, 0), 0.0, top, kind, 0.4))
        if fall is not None:
            top = min(top, float(np.max(fall(np.array([0.2, 0.5, 0.8])))))
        me = k.bear(name, "wall", ((GROUND,),), o + Z, 0.25)
        above = max(0.0, roof.under(o[0] + way[0] * 0.3, o[1] + way[1] * 0.3).item() if roof.slopes else p.eaves)
        breast = min(above + 0.25, top)
        open_hi = floor + {"forge": 0.80, "oven": 1.05}.get(h.kind, 0.62) * self.d.people.height * 0.92
        mouth = Hole(half - 0.5 * h.wide, half + 0.5 * h.wide, floor + {"forge": 0.62 * f, "oven": 0.75 * f}.get(h.kind, -0.01), open_hi if h.kind != "oven" else floor + 1.15 * f, "gap", 0.16 if h.kind == "oven" else 0.0, "mouth")
        if h.kind == "oven":
            mouth.a, mouth.b = half - 0.32, half + 0.32
        front = o + way * deep - u * half
        corners = [front + u * 2 * half - way * deep, front + u * 2 * half, front, front - way * deep]  # (a wall has its outside on the right)
        shoulder = max(open_hi + 0.5, floor + p.storeys[0].high - 0.1)  # above this it is only as wide as the flue
        if k.rooms:
            for j in range(3):
                a, b = corners[j], corners[j + 1]
                w = Wall(f"{name} {j}", tuple(a[:2]), tuple(b[:2]), floor, min(shoulder, top), kind, 0.2, [mouth] if j == 1 else [], None, 0.0, (None if j == 0 else 0, None if j == 2 else 0), np.asarray(st.stone) * 0.86, self.plaster, 0.0, 0.05, 0.0)
                k.part(name, j)
                W.make(k, w, mortar=st.mortar, inside="mortar")
            k.now = me
            if h.kind != "oven":
                c = o + way * (deep - 0.12)
                k.beam(c - u * (0.5 * h.wide + 0.16) + Z * (open_hi - floor + 0.10), c + u * (0.5 * h.wide + 0.16) + Z * (open_hi - floor + 0.10), 0.26, 0.24, tone=OAK_IN * 0.8)
            self._breast(o, u, way, half, deep, shoulder, breast)
            _hearth_floor(k, o, u, way, h, deep, f, self.wear.age < 0.5)
        # the stack
        c = o + way * stack[1]
        lo = min(breast - 0.7, top - 0.3) if roof.slopes else p.eaves - 0.2
        if not k.rooms and (fall is not None or self.wear.there(f"{p.name} roof", roof) is not None or self.wear.age > 0.4):
            lo = floor  # one sees in through the roof: it stands on the ground
        if top - lo > 0.2:
            q = [c + u * stack[0] + way * stack[1], c - u * stack[0] + way * stack[1], c - u * stack[0] - way * stack[1], c + u * stack[0] - way * stack[1]]
            for j in range(4):
                k.part(name, "stack", j)
                w = Wall(f"{name} stack {j}", tuple(q[j][:2]), tuple(q[(j + 1) % 4][:2]), lo, top, kind, 0.18, [], None, 0.0, (j % 2, j % 2), np.asarray(st.stone) * 0.85, self.plaster, self.moss, 0.0, 0.0)
                W.make(k, w, mortar=st.mortar, inside="mortar", skin=self.skin)
            if self.skin and fall is None:
                k.part(name, "cap")
                t = np.column_stack([u, way, Z])
                for s in (-1, 1):
                    k.add("flag0", c + u * s * 0.27 + Z * (top - c[2] + 0.04), t @ rot(2, math.pi / 2 + 0.02 * s), (1.0 / 0.62, 0.36 / 0.46, 1.0), np.array([0.30, 0.27, 0.21]) * np.asarray(st.stone), 0.8 * self.moss, (1.0, 0.36, 0.1))
                    k.add("flag2", c + way * s * 0.34 + Z * (top - c[2] + 0.04), t @ rot(2, 0.03 * s), (0.24 / 0.62, 0.32 / 0.46, 1.0), np.array([0.32, 0.29, 0.23]) * np.asarray(st.stone), 0.8 * self.moss, (0.3, 0.3, 0.1))
                for s in (-1, 1):
                    k.add("chimneypot", c + u * 0.16 * s * (h.wide > 1.4) + Z * (top - c[2] + 0.08), rot(2, 1.0 + s), (0.85, 0.85, 1.35), (0.30, 0.13, 0.07), 0.2, (1, 1, 1))
                    if h.wide <= 1.4:
                        break

    def _chimney_top(self, h, p, roof) -> float:
        if not roof.slopes:
            return p.eaves + p.parapet + 1.1
        return max(roof.top + R.COVERS[p.cover] / math.cos(math.radians(p.pitch)) + 0.55 * (0.6 + 0.4 * self.d.people.scale), p.eaves + 1.2)

    def _breast(self, o, u, way, half, deep, z0, z1) -> None:
        """The plastered chimney breast, drawing in from the hearth to the flue."""
        k = self.k
        if z1 - z0 < 0.1:
            return
        e = 0.05
        n = max(3, int((z1 - z0) / e))
        z = np.linspace(z0 - 0.02, z1, n)
        t = np.clip((z - z0) / 0.8, 0, 1)
        hw, dp = half - 0.01 + (0.44 - half) * t, deep - 0.01 + (0.82 - deep) * np.clip(t, 0, 1)
        ring = []
        for a in np.concatenate([np.linspace(0, 1, 12, endpoint=False), 1 + np.linspace(0, 1, 20, endpoint=False), 2 + np.linspace(0, 1, 12)]):
            x, y = (-1.0, a) if a < 1 else (2 * (a - 1) - 1, 1.0) if a < 2 else (1.0, 3 - a)
            ring.append((x, y))
        ring = np.array(ring)
        P = o[None, None] + (hw[:, None] * ring[None, :, 0])[..., None] * u + (dp[:, None] * ring[None, :, 1])[..., None] * way
        P[..., 2] = z[:, None]
        q = P.reshape(-1, 3)
        q = q + np.tile(np.column_stack([ring[:, :1] * u[None, :2] + ring[:, 1:] * way[None, :2], 0 * ring[:, 0]]), (n, 1)) * (0.008 * W.S.noise(q, 3.0, 3, 6))[:, None]
        T = W.S.grid_tris(n, len(ring))
        nrm = np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]])
        out = q[T].mean(1) - (o + way * 0.3)
        flip = (nrm * out * [1, 1, 0]).sum() < 0
        k.sheet("lime_in", q, T[:, ::-1] if flip else T, (*self.plaster, 0.0))

    # ---- the rest
    def extra(self, e: tuple) -> None:
        k, d, p = self.k, self.d, self.d.parts[0]
        what = e[0]
        k.part(what)
        k.now = GROUND
        if not self.skin and what not in ("sails",):
            return
        if not self.wear.stands(what, "thing", (0, 0, 2)):
            return
        if what == "firewood":
            _firewood(k, *e[1:])
        elif what == "sails":
            _sails(k, self, p)
        elif what == "bell":
            _bell(k, self, p, self.roofs[0])
        elif what == "sign":
            door = next((h for h in p.holes.get((0, 0), []) if h.name == "front"), None)
            if door is not None:
                w = self.walls[(0, 0, 0)]
                tone = np.array([0.26, 0.10, 0.05]) if d.kind != "smithy" else np.array([0.06, 0.07, 0.09])
                if any(o[0] == "awning" for o in d.extras) and not w.ragged:  # on the front of the awning, which is where the bracket would go
                    z = min(door.hi + 0.42, p.storeys[0].z + p.storeys[0].high - 0.1)
                    k.plank(w.at(0.5 * (door.a + door.b), z - 0.42, -1.86), w.u, w.out, (1.05, 0.36, 0.035), tone)
                    return
                x = door.b + 0.5 if door.b + 0.9 < w.length else door.a - 0.5
                z = door.hi + 0.45
                k.beam(w.at(x, z, 0.1), w.at(x, z, -0.95), 0.06, tone=self.oak)
                for s in (-0.35, -0.80):
                    k.add("bar", w.at(x, z - 0.10, s), frame(Z, w.u), (0.16, 0.8, 0.8), dims=(1, 1, 1))
                k.plank(w.at(x, z - 0.42, -0.575), w.out, w.u, (0.62, 0.46, 0.035), tone)
        elif what == "awning":
            w = self.walls.get((0, 0, 0))
            door = next((h for h in p.holes.get((0, 0), []) if h.name == "front"), None)
            if w is None or door is None or w.ragged:
                return
            z = min(door.hi + 0.42, p.storeys[0].z + p.storeys[0].high - 0.1)
            a, b = max(0.2, door.a - 1.6), min(w.length - 0.2, door.b + 1.6)
            for u in np.linspace(a, b, max(2, round((b - a) / 2.2) + 1)):
                k.beam(w.at(u, 0.0, -1.55), w.at(u, z - 0.50, -1.55), 0.12, up=w.out, tone=self.oak)
                k.beam(w.at(u, z - 0.02, 0.05), w.at(u, z - 0.50, -1.75), 0.09, 0.10, tone=self.oak)
            k.beam(w.at(a - 0.1, z - 0.47, -1.55), w.at(b + 0.1, z - 0.47, -1.55), 0.12, 0.13, tone=self.oak)
            n = unit(w.out * 0.26 + Z * 0.97)
            u = a - 0.2
            while u < b + 0.2:
                g = k.rng.uniform(0.17, 0.25)
                k.plank(w.at(u + g / 2, z - 0.21, -0.85), w.out * 0.97 - Z * 0.26, n, (1.95, g, 0.026), self.oak, 0.3 * self.moss)
                u += g


def rail(k: Kit, pts, z, high, tone) -> None:
    """A rail on posts along a line on a floor."""
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        a, b = np.array([*a, z]), np.array([*b, z])
        L = float(np.linalg.norm(b - a))
        if L < 0.1:
            continue
        k.beam(a + Z * high, b + Z * high, 0.06, 0.07, tone=tone)
        k.beam(a + Z * high * 0.5, b + Z * high * 0.5, 0.035, 0.07, tone=tone)
        for t in np.linspace(0, 1, max(2, math.ceil(L / 1.1) + 1)):
            q = a + (b - a) * t
            k.beam(q, q + Z * high, 0.06, up=(0, 1, 0), tone=tone)


def _flags(k: Kit, b, even, z=0.0) -> None:
    rng = k.rng
    y = b[1]
    while y < b[3]:
        h = min(rng.uniform(0.36, 0.62) if not even else 0.30, b[3] - y + 0.04)
        x = b[0] - (rng.uniform(0, 0.4) if not even else 0)
        while x < b[2]:
            w = rng.uniform(0.42, 0.95) if not even else 0.30
            lo, hi = max(x, b[0]), min(x + w, b[2])
            if hi - lo > 0.06:
                tn = np.array([0.30, 0.255, 0.19]) * rng.uniform(0.75, 1.15) * rng.uniform(0.95, 1.05, 3) if not even else np.array([0.30, 0.13, 0.08]) * rng.uniform(0.7, 1.2)
                k.add(f"flag{rng.integers(3)}", (0.5 * (lo + hi), y + h / 2, z - 0.035 + rng.normal(0, 0.003)), W.FLIPS[rng.integers(4)] @ rot(2, rng.normal(0, 0.006)), ((hi - lo - 0.004) / 0.62, (h - 0.004) / 0.46, 0.9), tn, 0, (hi - lo, h, 0.09))
            x += w
        y += h


def _fire(k: Kit, at, wide, lit) -> None:
    """Embers, charred logs and, when it is lit, a few tongues of flame. The app's own fire is a simulation; this one is for pictures."""
    at = np.asarray(at, float)
    n = 60
    U, V = np.meshgrid(np.linspace(-wide, wide, n), np.linspace(-wide, wide, n), indexing="ij")
    q = np.column_stack([U.ravel(), V.ravel(), 0 * U.ravel()])
    r = np.hypot(q[:, 0], q[:, 1]) / wide
    q[:, 2] = 0.05 * np.exp(-((r / 0.6) ** 2)) + 0.008 * W.S.noise(q, 40.0, 3, 1) * (r < 1)
    T = W.S.grid_tris(n, n)
    T = T[(r[T] < 1).all(1)]
    k.sheet("embers" if lit else "ground", q + at, T, (0.05, 0.047, 0.045))
    for i, (y, a, z) in enumerate(((-0.10, 0.35, 0.085), (0.09, -0.5, 0.095), (0.0, 1.35, 0.165), (0.12, 2.2, 0.15))):
        k.add(f"log{i}", at + [0.02, y * wide / 0.42, z], rot(2, a) @ rot(1, 0.10 * (-1) ** i), (0.95 * wide / 0.42, 0.62, 0.62), (0.045, 0.036, 0.030), 0, (1, 1, 1))
    if not lit:
        return
    for _ in range(9):
        h, w = k.rng.uniform(0.12, 0.30), k.rng.uniform(0.018, 0.034)
        v, u = np.linspace(0, 1, 26), np.linspace(-1, 1, 7)
        A, B = np.meshgrid(u, v, indexing="ij")
        prof = np.sin(np.pi * B**0.55) * (1 - B) ** 0.35
        c, ph, turn = k.rng.uniform(-0.35, 0.35, 2) * wide, k.rng.uniform(0, 6), k.rng.uniform(0, 3.14)
        x, y = 0.018 * np.sin(5 * B + ph) + 0.012 * A**2, A * w * prof + 0.020 * np.sin(4 * B + ph)
        P = np.column_stack([(c[0] + x * math.cos(turn) - y * math.sin(turn)).ravel(), (c[1] + x * math.sin(turn) + y * math.cos(turn)).ravel(), (0.08 + B * h).ravel()])
        P = P + at
        k.sheets.append(type(k.sheets[0])("flame", W.S.solid(P, W.S.grid_tris(7, 26), np.column_stack([1 - B.ravel(), A.ravel(), 0 * B.ravel()])), (1.0, 0.6, 0.3, 0.0), GROUND))


def _hearth_floor(k: Kit, o, u, way, h: Hearth, deep, f, live) -> None:
    rng = k.rng
    t = np.column_stack([u, -way, Z])
    lift = {"forge": 0.62 * f, "oven": 0.75 * f}.get(h.kind, 0.0)
    if lift:
        k.block("claybox" if h.kind == "oven" else "cut", o + way * 0.5 * deep + Z * 0.5 * lift, (h.wide + 0.1, deep - 0.25, lift), t, (0.24, 0.17, 0.12))
    n = max(3, round(h.wide / 0.21))
    if h.kind == "stack" or h.kind == "hood":
        for i in range(n):
            x = (i + 0.5) / n * h.wide - 0.5 * h.wide
            k.add(f"kerb{rng.integers(2)}", o + u * x + way * (deep + 0.08) + Z * 0.05, t @ rot(2, rng.normal(0, 0.05)), (0.95 * h.wide / n / 0.21, 0.7, 0.95), np.array([0.26, 0.155, 0.095]) * rng.uniform(0.6, 1.1), 0, (0.19, 0.12, 0.12))
    if h.kind != "oven":
        _fire(k, o + way * 0.5 * deep + Z * (0.03 + lift), min(0.40 * h.wide, 0.42 * deep, 0.42), h.lit and live)
    if h.kind == "stack" and live:
        c = o + way * 0.5 * deep
        k.add("pot", c + Z * 0.48, None, 1.0, dims=(1, 1, 1))
        k.add("bar", c + Z * 1.10, frame(Z, u), (0.70, 1, 1), dims=(1, 1, 1))
        for s in (-1, 1):
            k.add("bar", c + u * 0.1475 * s + Z * 0.73, frame(Z, u), (0.10, 0.8, 0.8), dims=(1, 1, 1))
        k.add("bar", c + Z * 0.775, frame(u, Z), (0.30, 0.8, 0.8), dims=(1, 1, 1))


def _firewood(k: Kit, x0, y0, x1, y1, high) -> None:
    rng = k.rng
    z, i = 0.07, 0
    while z < high:
        for x in np.arange(x0 + 0.065 * (i % 2), x1, 0.137):
            for y in np.arange(y0 + 0.22, y1, 0.47):
                s, a = rng.uniform(0.82, 1.06), rng.uniform(0, 6.28)
                k.add(f"log{rng.integers(6)}", (x + rng.normal(0, 0.006), y + rng.normal(0, 0.025), z + rng.normal(0, 0.005)), frame((0, 1, 0), (math.cos(a), 0, math.sin(a))), (1, s, s), np.array([0.36, 0.25, 0.145]) * rng.uniform(0.65, 1.2), 0, (1, 1, 1))
        z += 0.115
        i += 1


def _well(k: Kit, r, m) -> None:
    """A round of stones, a windlass on two posts and a small roof."""
    st = m.d.style
    n = 12
    k.part("well")
    high = 0.85
    if st.ground == "panel":
        k.add("pipe", (0, 0, 0), None, (2 * r, 2 * r, high), st.paint, 0, (1, 1, 1))
        k.block("panel", (0, 0, high + 0.05), (1.6 * r, 1.6 * r, 0.1), None, (0.2, 0.21, 0.22))
        k.beam((0, 0, high), (0, 0, high + 0.9), 0.09, tone=(0.2, 0.21, 0.22))
        return
    for i in range(6):
        z = 0.07 + 0.145 * i
        for j in range(n):
            a = 2 * math.pi * (j + 0.5 * (i % 2)) / n + k.rng.normal(0, 0.01)
            w = 2 * math.pi * r / n
            k.add(f"stone_mid{k.rng.integers(4)}", (r * math.cos(a), r * math.sin(a), z), rot(2, a + math.pi / 2), (w * 1.02 / 0.21, 1.25, 0.142 / 0.125), W.stone_tone(k.rng) * np.asarray(st.stone), k.rng.random() * m.moss, (w, 0.25, 0.14))
    a = np.linspace(0, 2 * math.pi, 49)
    c = np.column_stack([np.cos(a), np.sin(a)])
    P = np.concatenate([np.column_stack([c * (r - 0.02), 0 * a - 0.1]), np.column_stack([c * (r - 0.02), 0 * a + high])])
    k.sheet("mortar", P, W.S.grid_tris(2, 49)[:, ::-1], st.mortar)
    k.sheet("iron", np.concatenate([[[0, 0, 0.12]], np.column_stack([c * r, 0 * a + 0.12])]), np.array([[0, i, i + 1] for i in range(1, 49)]), (0.01, 0.012, 0.012))
    top = high + 1.15
    for s in (-1, 1):
        k.beam((s * (r + 0.02), 0, 0.0), (s * (r + 0.02), 0, top), 0.12, up=(0, 1, 0), tone=m.oak)
        k.plank((0, s * 0.42, top + 0.02), (1, 0, 0), (0, 0.62 * s, 1), (2 * r + 0.7, 0.99, 0.03), m.oak, 0.4)
    k.beam((-r - 0.15, 0, high + 0.42), (r + 0.25, 0, high + 0.42), 0.11, tone=m.oak * 1.2)
    k.add("bar", (0.0, 0.06, high + 0.12), frame(Z, (1, 0, 0)), (0.65, 0.8, 0.8), dims=(1, 1, 1))
    k.add("tub", (0.0, 0.06, high - 0.45), None, (0.42, 0.42, 0.34), OAK_IN * 1.4, 0, (1, 1, 1))


def _sails(k: Kit, m, p: Part) -> None:
    """Four sails on the windy side of a mill."""
    r = 0.5 * (p.x1 - p.x0)
    cy = 0.5 * (p.y0 + p.y1) - r - 0.55
    c = np.array([0.5 * (p.x0 + p.x1), cy, p.eaves + 0.15])
    long_ = min(c[2] - 0.9, 5.6)
    k.beam(c + [0, 1.6, 0.12], c + [0, -0.25, -0.02], 0.30, tone=m.oak)
    a0 = 0.35
    for i in range(4):
        a = a0 + i * math.pi / 2
        x = np.array([math.cos(a), 0, math.sin(a)])
        y = np.array([-math.sin(a), 0, math.cos(a)])
        k.beam(c - [0, 0.12, 0], c + x * long_ - [0, 0.12, 0], 0.15, 0.17, tone=m.oak)
        for t in np.arange(0.9, long_, 0.42 if m.skin else 2.0):
            k.beam(c + x * t - [0, 0.14, 0], c + x * t + y * 1.05 - [0, 0.24, 0], 0.045, tone=m.oak * 1.2)
        k.beam(c + x * 0.9 + y * 1.05 - [0, 0.24, 0], c + x * long_ + y * 1.05 - [0, 0.24, 0], 0.05, tone=m.oak * 1.2)
        L = long_ - 0.95
        k.add(f"cloth{i % 3}", c + x * (0.92 + L / 2) + y * 0.55 - [0, 0.24, 0], np.column_stack([y, x, np.cross(y, x)]), (0.98, L / 2.0, 0.6), (0.52, 0.48, 0.40), 0, (1, 1, 1))


def _bell(k: Kit, m, p: Part, roof) -> None:
    """A small bell under its own roof, on the front of the ridge."""
    y = p.y0 + 0.55 if p.along % 2 else 0.0
    x = 0.5 * (p.x0 + p.x1) if p.along % 2 else p.x0 + 0.6
    z = (roof.top if roof.slopes else p.eaves + 0.3) + 0.05
    c = np.array([x, y, z])
    for sx in (-1, 1):
        for sy in (-1, 1):
            k.beam(c + [0.32 * sx, 0.32 * sy, -0.4], c + [0.32 * sx, 0.32 * sy, 0.95], 0.09, up=(0, 1, 0), tone=m.oak)
    for i in range(4):
        a = i * math.pi / 2
        n = np.array([math.cos(a), math.sin(a), 0.0])
        k.beam(c + rot(2, a) @ np.array([0.32, -0.36, 0.93]), c + rot(2, a) @ np.array([0.32, 0.36, 0.93]), 0.09, tone=m.oak)
        for j in range(4):
            t = (j + 0.5) / 4
            k.plank(c + n * 0.55 * (1 - t) + Z * (1.0 + 0.72 * t), rot(2, a) @ np.array([0, 1.0, 0]), n * 0.72 + Z * 0.55, (1.12 * (1 - t) + 0.05, 0.26, 0.02), m.oak, 0.3)
    k.add("pot", c + Z * 0.78, rot(0, math.pi), (0.95, 0.95, 1.4), (0.2, 0.15, 0.06), 0, (1, 1, 1))
