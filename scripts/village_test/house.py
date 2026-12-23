# SPDX-License-Identifier: GPL-3.0-or-later
"""One small stone house with a timber-framed gable, put together from a few dozen shapes placed thousands of times. A test for the eye,
not the village builder: the sizes are typed here, and nothing reads who lives in it. Front = -y, hearth at +x, metres."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

import looks as K
import parts as S
from orrunfx.core import instances as I
from orrunfx.core.geometry import Geometry

X0, X1, Y0, Y1 = -3.6, 3.6, -2.4, 2.4  # outside of the walls
WALL, THICK, PITCH = 2.4, 0.5, np.radians(50)
RISE = Y1 * np.tan(PITCH)
APEX = WALL + RISE
COAT = 0.32  # thatch
CS, SN = np.cos(PITCH), np.sin(PITCH)
DOOR = (0.1, 1.1, 0.0, 1.88)
WINDOWS = ((-2.35, -1.35, 0.92, 1.62), (2.05, 2.75, 0.98, 1.58))
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)  # noqa: E731


class Kit:
    """Shapes by name, and every place each one stands."""

    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.shapes: dict[str, Geometry] = {}
        self.rows: dict[str, list] = {}
        self.alone: list[Geometry] = []

    def shape(self, name, g, look):
        self.shapes[name] = K.put(g, look)
        self.rows[name] = []

    def add(self, name, place, turn=np.eye(3), scale=(1, 1, 1), tone=(0.4, 0.4, 0.4), moss=0.0, dims=None):
        """``turn``: columns are where the part's own x, y and z point."""
        s = np.broadcast_to(np.asarray(scale, float), (3,))
        self.rows[name].append((np.asarray(turn, float) * s, np.asarray(place, float), (*tone, moss), (*(s if dims is None else dims), self.rng.random())))

    def sheet(self, look, *a, **k):
        g = S.sheet(*a, **k)
        if g is not None:
            self.alone.append(K.put(g, look))

    def geometry(self) -> Geometry:
        names = [n for n in self.shapes if self.rows[n]]
        P, A, tone, dims, which = [], [], [], [], []
        for k, n in enumerate(names):
            r = self.rows[n]
            A += [x[0] for x in r]
            P += [x[1] for x in r]
            tone += [x[2] for x in r]
            dims += [x[3] for x in r]
            which += [k] * len(r)
        A = np.array(A)
        g = Geometry.from_points(np.array(P))
        g.set_attrib("point", "tone", np.array(tone, float))
        g.set_attrib("point", "dims", np.array(dims, float))
        C = np.linalg.inv(A).transpose(0, 2, 1)
        C /= np.abs(C).max((1, 2), keepdims=True)
        for k in range(3):
            g.set_attrib("point", f"c{k}", np.column_stack([C[:, :, k], np.zeros(len(C))]))
        g = I.make(g, [self.shapes[n] for n in names], np.array(which), A)
        return Geometry.merge([*self.alone, g]) if self.alone else g

    def report(self) -> dict:
        """What is stored and what it would be without sharing shapes."""
        out = {}
        for n, r in self.rows.items():
            if r:
                g = self.shapes[n]
                kind = n.rstrip("0123456789")
                o = out.setdefault(kind, {"shapes": 0, "copies": 0, "triangles_stored": 0, "triangles_seen": 0})
                o["shapes"] += 1
                o["copies"] += len(r)
                own = g.count("prim")
                at = np.asarray(g.read("point", I.REF)) if g.refs else np.zeros(0, int)  # a tree is itself copies of its parts
                o["triangles_stored"] += own + sum(x.count("prim") for x in g.refs)
                o["triangles_seen"] += (own + sum(x.count("prim") * int((at == i).sum()) for i, x in enumerate(g.refs))) * len(r)
        return out


def frame(x, y):
    """Columns x, y, z from an x direction and a rough y."""
    x = unit(x)
    z = unit(np.cross(x, y))
    return np.column_stack([x, np.cross(z, x), z])


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


# -- the shapes ------------------------------------------------------------------------------------------------------------------
STONES = {"wide": (0.32, 0.20, 0.125, 4), "mid": (0.21, 0.20, 0.125, 4), "small": (0.135, 0.20, 0.12, 3), "thin": (0.27, 0.20, 0.062, 3), "quoin": (0.44, 0.24, 0.15, 3)}


def make_shapes(k: Kit, fine: float = 1.0) -> None:
    """``fine`` below 1: coarser, for quick looks."""
    cell = 0.0042 / fine
    wall, flag = K.stone(), K.stone("floor")
    for i, (n, (w, d, h, many)) in enumerate(STONES.items()):
        for j in range(many):
            k.shape(f"stone_{n}{j}", S.stone((w, d, h), 10 * i + j + 1, cell, rounding=0.008 if n in ("thin", "quoin") else 0.012), wall)
    for j in range(2):
        k.shape(f"kerb{j}", S.stone(STONES["mid"][:3], 60 + j, cell, rounding=0.012), flag)  # by the fire: no moss
    for j in range(3):
        k.shape(f"flag{j}", S.stone((0.62, 0.46, 0.10), 90 + j, cell * 1.6, rounding=0.007, rough=0.35, chips=4), flag)
    al, ar = int(260 * fine), int(184 * fine)
    for j in range(5):
        k.shape(f"beam{j}", S.beam(j + 1, along=al, around=ar), K.wood())
    for j in range(2):
        k.shape(f"brace{j}", S.beam(j + 21, length=1.0, thick=0.15, bow=0.14, along=al // 2, around=ar), K.wood())
    for j in range(5):
        k.shape(f"board{j}", S.board(j + 1, nx=int(200 * fine), ny=int(44 * fine)), K.wood("board"))
    for j in range(6):
        k.shape(f"slate{j}", S.slate(j + 1, nx=int(56 * fine), ny=int(88 * fine)), K.slate())
    roof = K.straw()
    n = max(fine, 0.5)
    for j in range(6):
        k.shape(f"thatch{j}", S.thatch(j + 1, n=int(3400 * n)), roof)
    for j in range(3):
        k.shape(f"eave{j}", S.eave(j + 1, n=int(8000 * n)), roof)
        k.shape(f"ridge{j}", S.ridge(j + 1, n=int(5200 * n)), roof)
    for j in range(3):
        k.shape(f"rod{j}", S.rod(j + 1), K.wood("rod"))
    for j in range(6):
        k.shape(f"log{j}", S.log(j + 1), K.bark())
    k.shape("strap", S.board(77, (0.6, 0.045, 0.007), 90, 14), K.iron())
    k.shape("nail", dome(0.011, 0.006), K.iron())


def lathe(profile, look=None, around=72):
    """A turned shape from (radius, height) points, from the inside bottom round to the outside bottom."""
    pr = np.asarray(profile, float)
    a = 2 * np.pi * np.arange(around) / around
    R, A = np.meshgrid(pr[:, 0], a, indexing="ij")
    P = np.column_stack([(R * np.cos(A)).ravel(), (R * np.sin(A)).ravel(), np.repeat(pr[:, 1], around)])
    T = S.grid_tris(len(pr), around, True)
    g = S.solid(P, T)
    return K.put(g, look) if look else g


def dome(r, h):
    t = np.linspace(0, np.pi / 2, 7)
    return lathe(np.column_stack([r * np.sin(t), h * np.cos(t)])[1:].tolist() + [[r, -0.004]], around=14)


# -- putting it together ---------------------------------------------------------------------------------------------------------
HONEY = np.array([[0.47, 0.365, 0.205], [0.43, 0.345, 0.225], [0.40, 0.345, 0.25], [0.52, 0.42, 0.265], [0.36, 0.30, 0.205], [0.42, 0.285, 0.15], [0.33, 0.30, 0.25]])
OAK_OUT, OAK_IN = np.array([0.150, 0.125, 0.096]), np.array([0.135, 0.084, 0.047])


def stone_tone(rng):
    c = HONEY[rng.choice(len(HONEY), p=[0.24, 0.22, 0.18, 0.12, 0.10, 0.06, 0.08])]
    return c * rng.uniform(0.80, 1.22) * rng.uniform(0.96, 1.04, 3)


def courses(rng, top, first=-0.12):
    z = [first]
    while z[-1] < top - 0.05:
        z.append(z[-1] + (rng.uniform(0.13, 0.19) if z[-1] < 0.25 else rng.uniform(0.085, 0.155)))
    z = np.array(z)
    return first + (z - first) * (top - first) / (z[-1] - first)


def build_wall(k: Kit, z, start, along, length, holes=(), corner=(None, None), lean=1.0, tint=1.0):
    """Rubble brought to rough courses. ``holes``: (from, to, low, high) along the wall. ``corner``: which courses' end stones are
    this wall's own (0 even, 1 odd, None: no corner there)."""
    rng = k.rng
    u = unit(along)
    out = np.array([u[1], -u[0], 0.0])  # the wall's outside is on the right as you walk
    turn = np.column_stack([u, -out, [0, 0, 1.0]])
    taken: list = []

    def put(a, b, lo, hi, quoin=False):
        gap = rng.uniform(0.003, 0.010)
        w, h = b - a - gap, hi - lo - gap
        if w < 0.03 or h < 0.02:
            return
        if quoin:
            n = "quoin"
        elif h < 0.075:
            n = "thin"
        else:
            r = w / h
            n = "wide" if r > 2.05 else "mid" if r > 1.35 else "small"
        sx, sy, sz, many = STONES[n]
        flip = [np.eye(3), rot(1, np.pi), rot(2, np.pi), rot(0, np.pi)][rng.integers(4)]
        tilt = rot(1, rng.normal(0, 0.012)) @ rot(2, rng.normal(0, 0.018)) @ rot(0, rng.normal(0, 0.03))
        deep = sy * (1.0 if quoin else rng.uniform(0.9, 1.05))
        c = start + u * (0.5 * (a + b)) + np.array([0, 0, 0.5 * (lo + hi)]) - out * (0.5 * deep - rng.normal(0.009, 0.004))
        k.add(f"stone_{n}{rng.integers(many)}", c, turn @ tilt @ flip, (w / sx, deep / sy, h / sz), stone_tone(rng) * tint * (1.05 if quoin else 1), rng.uniform(0, 0.55) ** 1.5 * lean,
              dims=(w, deep, h))

    for i in range(len(z) - 1):
        lo, hi = z[i], z[i + 1]
        spans = [(0.0, length)]
        block = [(h[0], h[1]) for h in holes if min(hi, h[3]) - max(lo, h[2]) > 0.35 * (hi - lo)] + [(a, b) for a, b, j in taken if j == i]
        ends = []
        for e, c in enumerate(corner):
            if c is None:
                continue
            w = rng.uniform(0.34, 0.50) if i % 2 == c else None
            if w:
                a, b = (0.0, w) if e == 0 else (length - w, length)
                put(a, b, lo, hi, True)
            else:
                a, b = (0.0, 0.235) if e == 0 else (length - 0.235, length)
            ends.append((a, b))
        for a, b in block + ends:
            spans = [s for x, y in spans for s in ((x, min(y, a)), (max(x, b), y)) if s[1] - s[0] > 0.045]
        for a, b in spans:
            while b - a > 1e-6:
                w = float(np.clip(rng.lognormal(np.log(1.85 * (hi - lo)), 0.42), 0.09, 0.46))
                if b - a - w < 0.10:
                    w = b - a if b - a < 0.48 else 0.5 * (b - a)
                r = rng.random()
                high = z[i + 2] if i + 2 < len(z) else None
                clear = high is not None and high - lo < 0.27 and w < 0.40 and not any(a - 0.02 < h[1] and a + w > h[0] - 0.02 and high > h[2] and lo < h[3] for h in holes)
                near = any(c is not None for c in corner) and (a < 0.52 or a + w > length - 0.52)
                if r < 0.09 and clear and not near:  # one tall stone through two courses
                    put(a, a + w, lo, high)
                    taken.append((a, a + w, i + 1))
                elif r < 0.30 and hi - lo > 0.105 and w > 0.15:  # two thin ones, one on the other
                    m = lo + (hi - lo) * rng.uniform(0.42, 0.58)
                    put(a, a + w, lo, m)
                    put(a, a + w, m, hi)
                else:
                    put(a, a + w, lo, hi)
                a += w


def beam(k: Kit, a, b, wide, high=None, up=(0, 0, 1), tone=OAK_OUT, moss=0.02, kind="beam", many=5):
    """A beam from a to b; ``high`` is its size along ``up``."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    high = wide if high is None else high
    L = np.linalg.norm(b - a)
    x = unit(b - a)
    side = np.cross(np.asarray(up, float), x)
    t = frame(x, side)  # its own y across, z up
    j = k.rng.integers(many)
    if k.rng.random() < 0.5:
        t = t @ rot(0, np.pi)
    if k.rng.random() < 0.5:
        t = t @ rot(2, np.pi)
    k.add(f"{kind}{j}", 0.5 * (a + b), t, (L / 2.0, wide / 0.2, high / 0.2), tone * k.rng.uniform(0.80, 1.22) * k.rng.uniform(0.96, 1.04, 3), moss, dims=(L / 2.0, 2 * (wide + high) / 0.8, 1))


def plank(k: Kit, centre, along, face, size, tone=OAK_OUT, moss=0.02):
    """A board of ``size`` (long, wide, thick) whose broad side looks along ``face``."""
    x, z = unit(along), unit(face)
    t = np.column_stack([x, np.cross(z, x), z])
    if k.rng.random() < 0.5:
        t = t @ rot(2, np.pi)
    if k.rng.random() < 0.5:
        t = t @ rot(0, np.pi)
    k.add(f"board{k.rng.integers(5)}", centre, t, (size[0], size[1] / 0.2, size[2] / 0.03), tone * k.rng.uniform(0.78, 1.25) * k.rng.uniform(0.96, 1.04, 3), moss, dims=(size[0], size[1] / 0.2, 1))


def peg(k: Kit, p, out, tone=OAK_OUT):
    k.add(f"rod{k.rng.integers(3)}", np.asarray(p, float), frame(out, (0.13, 0.2, 1.0)), (0.09, 1.9, 1.9), tone * 1.25, 0.0)


def pegs(k: Kit, p, across, out):
    for s in (-0.035, 0.035):
        peg(k, np.asarray(p, float) + np.asarray(across) * s + k.rng.normal(0, 0.004, 3), out)


def stones_and_walls(k: Kit, fine):
    rng = k.rng
    z = courses(rng, WALL)
    front = [(w[0] - X0, w[1] - X0, w[2], w[3]) for w in WINDOWS] + [(DOOR[0] - X0, DOOR[1] - X0, -1, DOOR[3])]
    over = [(a - 0.16, b + 0.16, d - 0.01, d + 0.17) for a, b, _c, d in front]  # lintels
    sills = [(a - 0.07, b + 0.07, c - 0.085, c) for a, b, c, _d in front[:2]]
    build_wall(k, z, np.array([X0, Y0, 0]), (1, 0, 0), X1 - X0, front + over + sills, (0, 0))
    build_wall(k, z, np.array([X1, Y0, 0]), (0, 1, 0), Y1 - Y0, (), (1, 1))
    build_wall(k, z, np.array([X1, Y1, 0]), (-1, 0, 0), X1 - X0, (), (0, 0))
    build_wall(k, z, np.array([X0, Y1, 0]), (0, -1, 0), Y1 - Y0, (), (1, 1))
    c = 0.011 / fine
    lime = K.mortar()
    rough = lambda P: S.noise(P, 6.0, 4, 5) * 0.006 + S.noise(P, 30.0, 2, 8) * 0.0015 - 0.0090  # noqa: E731
    for corner, u, holes in (((X0, Y0, -0.12), (X1 - X0, 0, 0), front), ((X1, Y0, -0.12), (0, Y1 - Y0, 0), ()), ((X1, Y1, -0.12), (X0 - X1, 0, 0), ()), ((X0, Y1, -0.12), (0, Y0 - Y1, 0), ())):
        L = np.linalg.norm(u)
        k.sheet(lime, corner, u, (0, 0, WALL + 0.12), int(L / c), int(WALL / c), rough, [(a, b, lo + 0.12, hi + 0.12) for a, b, lo, hi in holes])
    # window sills: one long flat stone each
    for a, b, lo, _hi in WINDOWS:
        k.add("stone_quoin0", (0.5 * (a + b), Y0 + 0.09, lo - 0.045), np.eye(3) @ rot(0, 0.06), ((b - a + 0.13) / 0.44, 0.30 / 0.24, 0.085 / 0.15), (0.42, 0.36, 0.25), 0.35, dims=(b - a + 0.13, 0.3, 0.085))
    k.add("flag1", (0.6, Y0 - 0.10, 0.0), rot(2, 0.02), (1.25 / 0.62, 0.62 / 0.46, 1.1), (0.34, 0.31, 0.25), 0.2, dims=(1.25, 0.62, 0.11))


def openings(k: Kit, fine):
    lime = K.limewash()
    yi = Y0 + THICK
    for a, b, lo, hi in (*WINDOWS, DOOR):
        door = lo == 0.0
        y = Y0 + 0.13
        for q in range(3):  # lintels, one behind another
            beam(k, (a - 0.17, y - 0.045 + 0.17 * q, hi + 0.078), (b + 0.17, y - 0.045 + 0.17 * q, hi + 0.078), 0.16, 0.155, tone=OAK_OUT if q == 0 else OAK_IN)
        t = 0.075 if not door else 0.10
        fy = y + 0.06
        for x in (a + t / 2, b - t / 2):
            beam(k, (x, fy, lo - 0.02), (x, fy, hi + 0.01), t, 0.10, up=(0, 1, 0))
        beam(k, (a, fy, hi - t / 2), (b, fy, hi - t / 2), 0.10, t)
        for x in (a + t / 2, b - t / 2):
            pegs(k, (x, fy - 0.055, hi - t / 2), (1, 0, 0), (0, -1, 0))
        if not door:
            beam(k, (a, fy, lo + t / 2), (b, fy, lo + t / 2), 0.10, t)
            m = 4 if b - a > 0.8 else 3
            for x in np.linspace(a + t, b - t, m + 2)[1:-1]:  # square bars set cornerwise
                c = unit((1, 1, 0))
                beam(k, (x, fy, lo + t - 0.01), (x, fy, hi - t + 0.01), 0.032, up=c)
        # the splay of the wall inside
        s = 0.10 if not door else 0.03
        e = 0.03 / fine
        rough = lambda P: S.noise(P, 5.0, 3, 2) * 0.006  # noqa: E731
        yo = fy + 0.05
        n = max(4, int((hi - lo) / e))
        k.sheet(lime, (a, yo, lo), (-s, yi - yo, 0), (0, 0, hi - lo), 16, n, rough)
        k.sheet(lime, (b, yo, hi), (s, yi - yo, 0), (0, 0, lo - hi), 16, n, rough)
        if not door:
            k.sheet(lime, (b, yo, lo), (0, yi - yo, -0.03), (a - b, 0, 0), 16, 30, rough)
    # shutters, folded back against the wall
    for a, b, lo, hi in WINDOWS:
        w = 0.5 * (b - a)
        for side, x in ((-1, a - 0.03), (1, b + 0.03)):
            ang = k.rng.uniform(0.10, 0.34)
            u = np.array([side * np.cos(ang), -np.sin(ang), 0])
            face = np.array([side * u[1], -side * u[0], 0]) * side
            face = np.array([-np.sin(ang) * side, -np.cos(ang), 0])
            o = np.array([x, Y0 - 0.025, 0.5 * (lo + hi)])
            for q in range(3):
                plank(k, o + u * (w * (q + 0.5) / 3), (0, 0, 1), face, (hi - lo + 0.02 * k.rng.random(), w / 3 - 0.005, 0.022))
            for zz in (-0.3, 0.3):
                plank(k, o + u * (w * 0.5) - face * 0.022 + [0, 0, zz * (hi - lo)], u, -face, (w * 0.92, 0.075, 0.02))
                k.add("strap", o + u * (w * 0.42) + face * 0.0145 + [0, 0, zz * (hi - lo)], np.column_stack([u, np.cross(face, u), face]), (w * 0.8 / 0.6, 0.8, 1), dims=(1, 1, 1))
                for q in (0.12, 0.42, 0.72):
                    k.add("nail", o + u * (w * q) + face * 0.018 + [0, 0, zz * (hi - lo)], frame(np.cross((0, 0, 1), face), (0, 0, 1)), dims=(1, 1, 1))
    # the door stands ajar, swung inwards about its left edge
    a, b, _lo, hi = DOOR
    ang = np.radians(38)
    u, face = np.array([np.cos(ang), np.sin(ang), 0]), np.array([np.sin(ang), -np.cos(ang), 0])
    o = np.array([a + 0.10, Y0 + 0.21, 0.045])
    wide = b - a - 0.21
    ww = wide * np.array([0.27, 0.22, 0.28, 0.23])
    x = 0.0
    for w in ww:
        plank(k, o + u * (x + w / 2) + [0, 0, 0.88], (0, 0, 1), face, (1.76, w - 0.004, 0.035), OAK_OUT * 0.9)
        x += w
    for zz in (0.25, 0.92, 1.55):
        plank(k, o + u * wide / 2 - face * 0.032 + [0, 0, zz], u, -face, (wide * 0.96, 0.13, 0.03), OAK_IN)
        if zz != 0.92:
            k.add("strap", o + u * wide * 0.43 + face * 0.021 + [0, 0, zz], np.column_stack([u, np.cross(face, u), face]), (wide * 0.86 / 0.6, 1.15, 1), dims=(1, 1, 1))
        for q in np.linspace(0.08, 0.92, 7):
            for dz in ((-0.035, 0.035) if zz == 0.92 else (0.0,)):
                k.add("nail", o + u * wide * q + face * (0.0195 if zz == 0.92 else 0.025) + [0, 0, zz + dz], frame(np.cross((0, 0, 1), face), (0, 0, 1)), (1.25, 1.25, 1.25), dims=(1, 1, 1))


def gable(k: Kit, x, out, fine):
    """The timber triangle on the end wall: tie beam, principals, studs, collar and curved braces, with clay and lime between."""
    o = np.array([out, 0, 0.0])
    f = x + out * 0.02  # the face of the timbers
    c = f - out * 0.085
    r = lambda y: APEX - 0.05 - abs(y) * np.tan(PITCH)  # noqa: E731
    lo = WALL + 0.12
    beam(k, (c, Y0 + 0.02, lo), (c, Y1 - 0.02, lo), 0.20, 0.25)
    for s in (-1, 1):
        beam(k, (c, s * (Y1 - 0.06), WALL + 0.08), (c, 0.0, APEX - 0.02), 0.18, 0.21, up=(0, s * SN, CS))
    collar = WALL + 1.42
    half = (APEX - 0.15 - collar) / np.tan(PITCH)
    beam(k, (c, -half, collar), (c, half, collar), 0.16, 0.20)
    beam(k, (c, 0, lo + 0.10), (c, 0, collar - 0.08), 0.18, 0.20, up=(0, 1, 0))
    beam(k, (c, 0, collar + 0.08), (c, 0, APEX - 0.25), 0.16, 0.16, up=(0, 1, 0))
    for y in (-1.22, 1.22):
        beam(k, (c, y, lo + 0.1), (c, y, r(y) - 0.12), 0.16, 0.17, up=(0, 1, 0))
    for y in (-0.62, 0.62):
        beam(k, (c, y, lo + 0.1), (c, y, collar - 0.08), 0.13, 0.13, up=(0, 1, 0))
    for s in (-1, 1):  # curved braces from the middle post down to the tie beam would hide the studs: they rise from the outer studs
        a, b = np.array([c + out * 0.012, s * 1.18, lo + 0.62]), np.array([c + out * 0.012, s * 0.10, collar - 0.10])
        x_ = unit(b - a)
        up = unit(np.cross(np.cross(x_, (0, 0, 1)), x_))
        k.add(f"brace{(s + 1) // 2}", 0.5 * (a + b) - up * 0.03, frame(x_, np.cross(up, x_)), (np.linalg.norm(b - a), 0.9, 0.95), OAK_OUT * k.rng.uniform(0.85, 1.15), 0.02, dims=(np.linalg.norm(b - a), 1, 1))
    for y, zz in ((0, lo + 0.07), (0, collar), (-1.22, lo + 0.07), (1.22, lo + 0.07), (-half + 0.16, collar), (half - 0.16, collar), (-0.62, lo + 0.07), (0.62, lo + 0.07), (Y0 + 0.28, lo + 0.03), (Y1 - 0.28, lo + 0.03)):
        pegs(k, (f + out * 0.004, y, zz), (0, 1, 0), o)
    e = 0.012 / fine
    W, H = Y1 - Y0, RISE
    rough = lambda P: S.noise(P, 3.0, 3, 3) * 0.010 + S.noise(P, 18.0, 2, 4) * 0.002 - 0.006  # noqa: E731
    below = lambda u, v: v < H - np.abs(u - W / 2) * np.tan(PITCH) + 0.02  # noqa: E731
    if out < 0:
        k.sheet(K.limewash("outside"), (f - out * 0.045, Y1, WALL), (0, -W, 0), (0, 0, H), int(W / e), int(H / e), rough, keep=below)
    else:
        k.sheet(K.limewash("outside"), (f - out * 0.045, Y0, WALL), (0, W, 0), (0, 0, H), int(W / e), int(H / e), rough, keep=below)
    xi = x - out * THICK
    if out < 0:
        k.sheet(K.limewash(), (xi, Y0, WALL - 0.1), (0, W, 0), (0, 0, H + 0.1), 160, 100, rough, keep=lambda u, v: below(u, v - 0.1))
    else:
        k.sheet(K.limewash(), (xi, Y1, WALL - 0.1), (0, -W, 0), (0, 0, H + 0.1), 160, 100, rough, keep=lambda u, v: below(u, v - 0.1))


def sag(x, d):
    """How the old roof rises and dips."""
    p = np.column_stack([np.ravel(x), np.ravel(d), 0 * np.ravel(x)])
    return 0.020 * S.noise(p, 0.8, 2, 4) + 0.006 * S.noise(p, 4.0, 2, 6)


def straw_tone(rng):
    return np.array([0.185, 0.155, 0.118]) * rng.uniform(0.78, 1.22) * rng.uniform(0.97, 1.03, 3)


def thatch(k: Kit, fine):
    rng = k.rng
    a, b = X0 - 0.32, X1 + 0.30
    ov = 0.54  # how far the eaves reach down the slope past the wall
    slope = (Y1 / CS) + ov
    bed = K.mass()
    for s in (-1, 1):
        up, n = np.array([0, -s * CS, SN]), np.array([0, s * SN, CS])
        low = np.array([0, s * Y1, WALL]) - up * ov
        turn = np.column_stack([np.cross(up, n), up, n])
        # the straw bed: top and underside
        o = low + n * (COAT - 0.045) + up * 0.09  # behind the trimmed edge
        lift = lambda P, low=low, up=up: sag(P[:, 0], (P - low) @ up)  # noqa: E731
        if s < 0:
            k.sheet(bed, (a + 0.04, *o[1:]), (b - a - 0.08, 0, 0), up * (slope - 0.09), 150, 90, lift)
            k.sheet(bed, (b, *(low + n * 0.01)[1:]), (a - b, 0, 0), up * slope, 150, 90)
        else:
            k.sheet(bed, (b - 0.04, *o[1:]), (a - b + 0.08, 0, 0), up * (slope - 0.09), 150, 90, lift)
            k.sheet(bed, (a, *(low + n * 0.01)[1:]), (b - a, 0, 0), up * slope, 150, 90)
        rows = np.arange(0.235, slope - 0.12, 0.115)
        for i, d in enumerate(rows):
            for x in np.arange(a + 0.16 + 0.15 * (i % 2), b - 0.10, 0.31):
                x_ = np.clip(x + rng.normal(0, 0.03), a + 0.2, b - 0.2)
                h = COAT + float(sag(x_, d)[0]) - 0.028 + rng.normal(0, 0.004)
                t = turn @ rot(2, rng.normal(0, 0.05)) @ rot(0, rng.normal(0.0, 0.015)) @ np.diag([rng.choice([-1, 1]), 1, 1])
                k.add(f"thatch{rng.integers(6)}", low + up * (d + rng.normal(0, 0.02)) + n * h + [x_, 0, 0], t, (1.02, rng.uniform(0.9, 1.1), 1), straw_tone(rng), rng.random())
        for x in np.arange(a + 0.13, b, 0.25):
            h = float(sag(x, 0.0)[0])
            k.add(f"eave{rng.integers(3)}", low + [min(x, b - 0.12), 0, 0] + up * rng.normal(0, 0.004), turn @ np.diag([rng.choice([-1, 1]), 1, 1]), (1.0, 1, (COAT + h - 0.018) / 0.30), straw_tone(rng), 0.0)
        # the gable edges: straw laid along the slope, turned over the corner
        for e, out in ((a, -1), (b, 1)):
            for d in np.arange(0.19, slope - 0.05, 0.12):
                for depth, roll in ((0.29, 0.45), (0.21, 1.2), (0.10, 1.57), (0.02, 1.75)):
                    nn = np.cos(roll) * n + np.sin(roll) * np.array([out, 0, 0.0])
                    t = np.column_stack([np.cross(up, nn), up, nn])
                    k.add(f"thatch{rng.integers(6)}", low + up * (d + rng.normal(0, 0.03)) + n * (depth - 0.012) + [e - out * (0.10 if roll < 1 else 0.03), 0, 0], t @ rot(2, rng.normal(0, 0.06)), (0.42, 1, 0.8), straw_tone(rng) * 0.95, 0.2)
        # rafters and battens, seen from the room
        for x in np.arange(X0 + 0.25, X1 - 0.1, 0.56):
            beam(k, low + up * 0.5 - n * 0.055 + [x, 0, 0], low + up * (slope + 0.02) - n * 0.055 + [x, 0, 0], 0.085, 0.10, up=n, tone=OAK_IN * 0.8)
        for d in np.arange(0.7, slope, 0.27):
            for x in np.arange(X0 + 0.6, X1, 1.1):
                k.add(f"rod{rng.integers(3)}", low + up * d + n * 0.004 + [x, 0, 0], frame((1, 0, 0), up), (1.2, 2.2, 2.2), OAK_IN)
    # the ridge: a second coat folded over, held by split hazel
    top = APEX + COAT / CS - 0.085
    for i, x in enumerate(np.arange(a + 0.18, b - 0.1, 0.28)):
        k.add(f"ridge{i % 3}", (min(x, b - 0.19), 0, top + float(sag(x, slope)[0]) + 0.055), np.diag([1, rng.choice([-1, 1]), 1]) if rng.random() < 0.5 else rot(2, np.pi), (1, 1, 1), straw_tone(rng) * 1.12, 0.1)
    for s in (-1, 1):
        up, n = np.array([0, -s * CS, SN]), np.array([0, s * SN, CS])
        head = np.array([0, s * Y1, WALL]) + up * (Y1 / CS)
        lines = (0.20, 0.50)
        lift = COAT + 0.072
        for d in lines:
            for x in np.arange(a + 0.4, b, 0.74):
                k.add(f"rod{rng.integers(3)}", head - up * d + n * lift + [min(x, b - 0.38), 0, 0], frame((1, 0, 0), up), (0.82, 1, 1), OAK_OUT * 1.5, 0.1)
        for i, x in enumerate(np.arange(a + 0.12, b - 0.25, 0.25)):
            p, q = head - up * lines[0] + [x, 0, 0], head - up * lines[1] + [x + 0.25, 0, 0]
            for u0, u1 in ((p, q), (p + [0.25, 0, 0], q - [0.25, 0, 0])):
                k.add(f"rod{rng.integers(3)}", 0.5 * (u0 + u1) + n * (lift + 0.006), frame(u1 - u0, n), (np.linalg.norm(u1 - u0) * 1.03, 0.8, 0.8), OAK_OUT * 1.5, 0.1)


def chimney(k: Kit, fine):
    x, w, d = 2.95, 0.80, 0.72
    z = courses(k.rng, 6.55, 3.9)
    c = [(x - w / 2, -d / 2), (x + w / 2, -d / 2), (x + w / 2, d / 2), (x - w / 2, d / 2)]
    lime = K.mortar()
    rough = lambda P: S.noise(P, 6.0, 4, 5) * 0.006 - 0.0125  # noqa: E731
    for i in range(4):
        p, q = np.array([*c[i], 0.0]), np.array([*c[(i + 1) % 4], 0.0])
        build_wall(k, z, p, q - p, np.linalg.norm(q - p), (), (i % 2, i % 2), 1.4, 0.82)
        k.sheet(lime, p + [0, 0, 3.9], q - p, (0, 0, 2.65), int(70 * fine), int(210 * fine), rough)
    for sx in (-1, 1):  # capping slabs round the flue
        k.add("flag0", (x + sx * 0.30, 0, 6.60), rot(2, np.pi / 2 + 0.02 * sx), (0.92 / 0.62, 0.34 / 0.46, 1.0), (0.30, 0.27, 0.21), 0.8, dims=(0.92, 0.34, 0.1))
    for sy in (-1, 1):
        k.add("flag2", (x, sy * 0.33, 6.60), rot(2, 0.03 * sy), (0.36 / 0.62, 0.27 / 0.46, 1.0), (0.32, 0.29, 0.23), 0.8, dims=(0.36, 0.27, 0.1))


def shed(k: Kit, fine):
    """A lean-to for wood against the right end, roofed in slate, open at the front."""
    rng = k.rng
    x0, x1, y0, y1, low = X1 + 0.02, 5.75, -1.75, 1.15, 1.95
    t = np.radians(33)
    up, n = np.array([0, np.cos(t), np.sin(t)]), np.array([0, -np.sin(t), np.cos(t)])
    zat = lambda y: low + (y - y0) * np.tan(t)  # noqa: E731
    beam(k, (x0, y0, low - 0.09), (x1 + 0.10, y0, low - 0.09), 0.15, 0.17)
    beam(k, (x0, y1, zat(y1) - 0.09), (x1 + 0.10, y1, zat(y1) - 0.09), 0.14, 0.16)
    for x in (x0 + 0.08, x1):
        beam(k, (x, y0, 0.05), (x, y0, low - 0.16), 0.15, up=(0, 1, 0), moss=0.10)
        beam(k, (x, y1, 0.05), (x, y1, zat(y1) - 0.16), 0.15, up=(0, 1, 0), moss=0.10)
        k.add("flag1", (x, y0, 0.02), rot(2, rng.uniform(0, 3)), (0.55, 0.7, 1.0), (0.33, 0.30, 0.24), 0.6, dims=(0.34, 0.32, 0.1))
        pegs(k, (x, y0 - 0.078, low - 0.10), (1, 0, 0), (0, -1, 0))
    for sx, x in ((1, x0 + 0.12), (-1, x1 - 0.04)):  # knee braces
        a, b = np.array([x, y0, low - 0.62]), np.array([x + sx * 0.47, y0, low - 0.15])
        u = unit(b - a)
        upp = unit(np.cross((0, 1, 0), u)) * -sx
        k.add(f"brace{(sx + 1) // 2}", 0.5 * (a + b) - upp * 0.05, frame(u, np.cross(upp, u)), (0.70, 0.62, 0.72), OAK_OUT * rng.uniform(0.9, 1.1), 0.02, dims=(0.7, 0.7, 1))
    for x in np.linspace(x0 + 0.08, x1 + 0.12, 6):
        beam(k, np.array([x, y0, low]) - up * 0.22 + n * 0.045, np.array([x, y1, zat(y1)]) + up * 0.12 + n * 0.045, 0.07, 0.09, up=n, tone=OAK_IN * 1.3)
    show = 0.165
    base = np.array([0, y0, low]) - up * 0.27 + n * 0.105
    total = (y1 - y0) / np.cos(t) + 0.42
    for i, d in enumerate(np.arange(0, total - 0.15, show)):
        plank(k, base + up * (d + 0.27) + [0.5 * (x0 + x1), 0, 0] - n * 0.012, (1, 0, 0), n, (x1 - x0 + 0.2, 0.05, 0.02), OAK_IN)
        x = x0 - 0.02 - 0.12 * (i % 2)
        while x < x1 + 0.16:
            w = rng.uniform(0.17, 0.31)
            c = base + up * (d + 0.21 + rng.normal(0, 0.006)) + n * (0.016 + rng.normal(0, 0.0015)) + [x + w / 2, 0, 0]
            g = rng.uniform(0.75, 1.25)
            tn = np.array([[0.105, 0.110, 0.118], [0.125, 0.118, 0.105], [0.095, 0.105, 0.100]][rng.integers(3)]) * g
            k.add(f"slate{rng.integers(6)}", c, np.column_stack([(1, 0, 0), up, n]) @ rot(0, -0.056) @ rot(2, rng.normal(0, 0.012)) @ np.diag([rng.choice([-1, 1]), 1, 1]), ((w - 0.004) / 0.26, 1.0, 1), tn, rng.uniform(0.0, 1.0) ** 2, dims=((w - 0.004) / 0.26, 1, 1))
            x += w
    # boards on the far side and the back
    for y in np.arange(y0 + 0.16, y1, 0.205):
        h = zat(y) - 0.1
        plank(k, (x1 + 0.085, y, 0.08 + h / 2), (0, 0, 1), (1, 0, 0), (h - 0.06, 0.198, 0.026), moss=0.12)
    for x in np.arange(x0 + 0.1, x1 + 0.05, 0.205):
        h = zat(y1) - 0.1
        plank(k, (x, y1 + 0.085, 0.08 + h / 2), (0, 0, 1), (0, 1, 0), (h - 0.06, 0.198, 0.026), moss=0.12)
    # firewood, stacked with the ends to the front
    for row in range(2):
        z, i = 0.07, 0
        while z < 1.28:
            for x in np.arange(x0 + 0.27 + 0.065 * (i % 2), x1 - 0.12, 0.137):
                s = rng.uniform(0.82, 1.06)
                tn = np.array([0.36, 0.25, 0.145]) * rng.uniform(0.65, 1.2)
                k.add(f"log{rng.integers(6)}", (x + rng.normal(0, 0.006), y1 - 0.42 - 0.5 * row + rng.normal(0, 0.025), z + rng.normal(0, 0.005)), frame((0, 1, 0), (np.cos(a := rng.uniform(0, 6.28)), 0, np.sin(a))), (1, s, s), tn, 0, dims=(1, 1, 1))
            z += 0.115
            i += 1


def inside(k: Kit, fine):
    rng = k.rng
    xi0, xi1, yi0, yi1 = X0 + THICK, X1 - THICK, Y0 + THICK, Y1 - THICK
    lime = K.limewash()
    e = 0.016 / fine
    rough = lambda P: S.noise(P, 2.2, 3, 3) * 0.016 + S.noise(P, 11.0, 3, 4) * 0.0035  # noqa: E731
    holes = [(xi1 - b - 0.10, xi1 - a + 0.10, lo - 0.03, hi) for a, b, lo, hi in WINDOWS] + [(xi1 - DOOR[1] - 0.03, xi1 - DOOR[0] + 0.03, -0.1, DOOR[3])]
    top = WALL + 0.5
    k.sheet(lime, (xi1, yi0, 0), (xi0 - xi1, 0, 0), (0, 0, WALL + 0.1), int((xi1 - xi0) / e), int(WALL / e), lambda P: rough(P), holes)
    k.sheet(lime, (xi0, yi1, 0), (xi1 - xi0, 0, 0), (0, 0, WALL + 0.1), int((xi1 - xi0) / e), int(WALL / e), rough)
    k.sheet(lime, (xi1, yi1 + 0.06, 0), (0, yi0 - yi1 - 0.12, 0), (0, 0, top), int((yi1 - yi0) / e), int(top / e), rough)
    k.sheet(lime, (xi0, yi0 - 0.06, 0), (0, yi1 - yi0 + 0.12, 0), (0, 0, top), int((yi1 - yi0) / e), int(top / e), rough)
    # flagstones over trodden earth
    k.sheet(K.ground(), (X0 + 0.1, Y0 + 0.1, -0.012), (X1 - X0 - 0.2, 0, 0), (0, Y1 - Y0 - 0.2, 0), 260, 180, lambda P: S.noise(P, 7.0, 3, 1) * 0.005)
    y = yi0 - 0.05
    while y < yi1:
        h = rng.uniform(0.36, 0.62)
        x = xi0 - rng.uniform(0, 0.4)
        while x < xi1:
            w = rng.uniform(0.42, 0.95)
            tn = np.array([0.30, 0.255, 0.19]) * rng.uniform(0.75, 1.15) * rng.uniform(0.95, 1.05, 3)
            t = rot(2, rng.normal(0, 0.008)) @ rot(0, rng.normal(0, 0.004)) @ [np.eye(3), rot(2, np.pi), rot(0, np.pi), rot(1, np.pi)][rng.integers(4)]
            k.add(f"flag{rng.integers(3)}", (x + w / 2, y + h / 2, -0.035 + rng.normal(0, 0.003)), t, ((w - 0.004) / 0.62, (h - 0.004) / 0.46, 0.9), tn, 0, dims=(w, h, 0.09))
            x += w
        y += h
    # beams across the room
    for x in (-1.45, 1.55):
        beam(k, (x, Y0 + 0.25, WALL - 0.02), (x, Y1 - 0.25, WALL - 0.02), 0.20, 0.24, tone=OAK_IN)
    # the hearth: a low kerb, a great beam in front, a smoke hood above it
    bx, bz = 1.95, 1.78
    beam(k, (bx, yi0 - 0.1, bz), (bx, yi1 + 0.1, bz), 0.24, 0.30, tone=OAK_IN * 0.85)
    for y in np.arange(yi0 + 0.22, yi1, 0.52):
        beam(k, (bx + 0.05, y, bz + 0.12), (2.62, y, 3.75), 0.09, 0.10, up=(-1, 0, 0.3), tone=OAK_IN * 0.7)
    for i, zz in enumerate(np.arange(bz + 0.22, 3.7, 0.19)):
        x = bx + 0.02 + (zz - bz) * 0.335
        for y in (-0.98, 0.98):
            plank(k, (x + 0.075, y, zz), (0, 1, 0), (-1, 0, 0.32), (1.94, 0.196, 0.022), OAK_IN * 0.8)
    for s in (-1, 1):  # a post each side carries it
        beam(k, (bx, s * 1.62, 0.02), (bx, s * 1.62, bz - 0.15), 0.19, up=(0, 1, 0), tone=OAK_IN)
        pegs(k, (bx - 0.125, s * 1.62, bz - 0.04), (0, 1, 0), (-1, 0, 0), )
    hx = 2.72
    kerb = [((hx - 0.36, -0.50 + 0.2 * i), 0.0) for i in range(6)] + [((hx - 0.24 + 0.2 * i, s * 0.60), np.pi / 2) for i in range(3) for s in (-1, 1)]
    for (x, y), a in kerb:
        k.add(f"kerb{rng.integers(2)}", (x, y, 0.055), rot(2, np.pi / 2 + a + rng.normal(0, 0.05)) @ rot(0, rng.normal(0, 0.05)), (0.92, 0.62, 0.95), np.array([0.26, 0.155, 0.095]) * rng.uniform(0.6, 1.1), 0, dims=(0.19, 0.12, 0.12))
    k.sheet(K.embers(), (hx - 0.27, -0.42, 0.03), (0.52, 0, 0), (0, 0.84, 0), 90, 130, lambda P: 0.05 * np.exp(-((P[:, 1] / 0.25) ** 2) - ((P[:, 0] - hx) / 0.18) ** 2) + 0.010 * S.noise(P, 40.0, 3, 1))
    for i, (y, a, zz) in enumerate(((-0.10, 0.35, 0.115), (0.09, -0.5, 0.125), (0.0, 1.35, 0.195), (0.16, 2.2, 0.18))):
        k.add(f"log{i % 6}", (hx + 0.02, y, zz), rot(2, a + np.pi / 2) @ rot(1, 0.10 * (-1) ** i), (0.95, 0.62, 0.62), (0.045, 0.036, 0.030), 0, dims=(1, 1, 1))
    fire(k, (hx + 0.02, 0.0, 0.15))
    # pot crane: a chain rod and a hanging pot
    pot = lathe([(0.0, 0.012), (0.09, 0.016), (0.135, 0.06), (0.150, 0.12), (0.140, 0.19), (0.146, 0.215), (0.160, 0.218), (0.158, 0.205), (0.150, 0.188), (0.162, 0.12), (0.146, 0.05), (0.10, 0.004), (0.0, 0.0)][::-1], K.iron())
    k.shapes["pot"], k.rows["pot"] = pot, []
    k.add("pot", (hx, 0.02, 0.50), dims=(1, 1, 1))
    k.shape("bar", S.rod(9, 1.0, 0.007, 0.0), K.iron())
    k.add("bar", (hx, 0.02, 1.58), frame((0, 0, 1), (1, 0, 0)), (1.55, 1, 1), dims=(1, 1, 1))
    k.add("bar", (hx, 0.02, 0.795), frame((0, 1, 0), (1, 0, 0)), (0.30, 0.8, 0.8), dims=(1, 1, 1))
    for s in (-1, 1):
        k.add("bar", (hx, 0.02 + 0.1475 * s, 0.75), frame((0, 0, 1), (1, 0, 0)), (0.10, 0.8, 0.8), dims=(1, 1, 1))
    # a table under the window, and a bench
    tx, ty, tz = -1.85, yi0 + 0.42, 0.74
    for i, y in enumerate((-0.24, 0.0, 0.24)):
        plank(k, (tx, ty + y, tz), (1, 0, 0), (0, 0, 1), (1.55, 0.236, 0.045), OAK_IN * 2.0, 0)
    for x in (-0.60, 0.60):
        beam(k, (tx + x, ty - 0.28, tz - 0.06), (tx + x, ty + 0.28, tz - 0.06), 0.08, 0.07, tone=OAK_IN * 1.6, moss=0)
        for s in (-1, 1):
            beam(k, (tx + x, ty + s * 0.29, 0.0), (tx + x, ty + s * 0.20, tz - 0.08), 0.065, up=(1, 0, 0), tone=OAK_IN * 1.6, moss=0)
    plank(k, (tx, ty + 0.62, 0.44), (1, 0, 0), (0, 0, 1), (1.35, 0.26, 0.045), OAK_IN * 1.8, 0)
    for x in (-0.5, 0.5):
        for s in (-1, 1):
            beam(k, (tx + x, ty + 0.62 + s * 0.11, 0), (tx + x, ty + 0.62 + s * 0.07, 0.42), 0.05, up=(1, 0, 0), tone=OAK_IN * 1.6, moss=0)
    # a shelf on the back wall
    plank(k, (0.35, yi1 - 0.12, 1.42), (1, 0, 0), (0, 0, 1), (1.7, 0.23, 0.032), OAK_IN * 1.4, 0)
    for x in (-0.35, 1.05):
        beam(k, (x, yi1 - 0.21, 1.375), (x, yi1 + 0.02, 1.375), 0.05, 0.05, tone=OAK_IN, moss=0)
        beam(k, (x, yi1 - 0.19, 1.37), (x, yi1 + 0.01, 1.16), 0.04, 0.045, tone=OAK_IN, moss=0)
    clay = K.pottery()
    k.shapes["bowl"], k.rows["bowl"] = lathe([(0.0, 0.0), (0.045, 0.0), (0.05, 0.006), (0.095, 0.045), (0.108, 0.072), (0.103, 0.073), (0.088, 0.047), (0.045, 0.012), (0.0, 0.010)], clay), []
    k.shapes["plate"], k.rows["plate"] = lathe([(0.0, 0.0), (0.06, 0.0), (0.115, 0.012), (0.117, 0.017), (0.06, 0.008), (0.0, 0.007)], clay), []
    for p, c in (((tx - 0.35, ty + 0.05, tz + 0.023), (0.30, 0.15, 0.07)), ((tx + 0.12, ty + 0.16, tz + 0.023), (0.22, 0.12, 0.06)), ((0.80, yi1 - 0.12, 1.437), (0.33, 0.21, 0.11)), ((0.80, yi1 - 0.12, 1.462), (0.27, 0.14, 0.07))):
        k.add("bowl", p, rot(2, rng.uniform(0, 6)), 1.0, c, 0, dims=(1, 1, 1))
    k.add("plate", (tx + 0.42, ty - 0.02, tz + 0.023), np.eye(3), 1.0, (0.28, 0.16, 0.08), 0, dims=(1, 1, 1))


def fire(k: Kit, at):
    """A small fire as a few curled tongues of light. A stand-in: the app's own fire is a simulation and was left out of this test."""
    rng = np.random.default_rng(5)
    x, y, z = at
    look = K.flame()
    for i in range(9):
        h, w = rng.uniform(0.10, 0.27), rng.uniform(0.018, 0.034)
        v, u = np.linspace(0, 1, 26), np.linspace(-1, 1, 7)
        U, W = np.meshgrid(u, v, indexing="ij")
        prof = np.sin(np.pi * np.clip(W, 0, 1) ** 0.55) * (1 - W) ** 0.35
        cx, cy = x + rng.uniform(-0.09, 0.07), y + rng.uniform(-0.17, 0.17)
        ph = rng.uniform(0, 6)
        P = np.column_stack([(cx + 0.018 * np.sin(5 * W + ph) + 0.012 * U**2).ravel(), (cy + U * w * prof + 0.020 * np.sin(4 * W + ph)).ravel(), (z + W * h).ravel()])
        T = S.grid_tris(7, 26)
        g = S.solid(P, T, np.column_stack([1 - W.ravel(), U.ravel(), 0 * W.ravel()]))
        k.alone.append(K.put(g, look))


# -- the trial props ---------------------------------------------------------------------------------------------------------------
def glb(path: Path, name: str) -> Geometry:
    """The mesh of a .glb with its baked colour, its foot at 0 and z up."""
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    d, b = json.loads(raw[20:20 + n]), raw[28 + n:]
    kinds = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read(i):
        a = d["accessors"][i]
        v = d["bufferViews"][a["bufferView"]]
        w, t = wide[a["type"]], np.dtype(kinds[a["componentType"]])
        at, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", 0) or w * t.itemsize
        rows = np.lib.stride_tricks.as_strided(np.frombuffer(b, np.uint8, count=step * (a["count"] - 1) + w * t.itemsize, offset=at), (a["count"], w * t.itemsize), (step, 1))
        return np.ascontiguousarray(rows).view(t).reshape(a["count"], w)

    Ps, Ts, UV, base = [], [], [], 0
    pic = None
    for m in d["meshes"]:
        for p in m["primitives"]:
            q = read(p["attributes"]["POSITION"]).astype(float)
            Ps.append(q)
            uv = read(p["attributes"]["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in p["attributes"] else np.zeros((len(q), 2))
            UV.append(np.column_stack([uv[:, 0], 1 - uv[:, 1], 0 * uv[:, 0]]))
            Ts.append((read(p["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in p else np.arange(len(q)).reshape(-1, 3)) + base)
            base += len(q)
            mat = d.get("materials", [{}])[p.get("material", 0)].get("pbrMetallicRoughness", {})
            if pic is None and "baseColorTexture" in mat:
                t = d["textures"][mat["baseColorTexture"]["index"]]
                im = d["images"][t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source", 0))]
                v = d["bufferViews"][im["bufferView"]]
                pic = b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
    P, T = np.concatenate(Ps), np.concatenate(Ts)
    P = np.column_stack([P[:, 0], -P[:, 2], P[:, 1]])
    lo, hi = P.min(0), P.max(0)
    P -= [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]]
    # smooth facing across the seams of the picture
    _, one = np.unique(np.round(P, 6), axis=0, return_inverse=True)
    one = one.reshape(-1)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    acc = np.column_stack([np.bincount(one[T].ravel(), np.repeat(fn[:, c], 3), one.max() + 1) for c in range(3)])[one]
    nr = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    g = S.solid(P, T, P, nr, uv=np.concatenate(UV))
    look = None
    if pic is not None:
        import io

        from PIL import Image

        K.CACHE.mkdir(parents=True, exist_ok=True)
        f = K.CACHE / f"prop_{name}.png"
        im = Image.open(io.BytesIO(pic)).convert("RGB")
        im.resize((min(im.width, 2048), min(im.height, 2048)), Image.LANCZOS).save(f)
        look = K.printed(name, f)
    return K.put(g, look or K.pottery())


def stand_in(kind: str) -> Geometry:
    """Plain shapes of the props' sizes, for looks without the files."""
    clay = K.pottery()
    if kind.startswith("barrel"):
        return lathe([(0, 0), (0.27, 0), (0.33, 0.4), (0.27, 0.85), (0.24, 0.85), (0.24, 0.80), (0, 0.80)], clay)
    if kind.startswith("jar"):
        return lathe([(0, 0), (0.07, 0), (0.12, 0.12), (0.10, 0.22), (0.07, 0.27), (0.075, 0.30), (0, 0.30)], clay)
    if kind.startswith("lantern"):
        return lathe([(0, 0), (0.08, 0), (0.08, 0.2), (0.02, 0.28), (0, 0.30)], clay)
    if kind.startswith("chair"):
        g = [S.sheet(c, u, v, 6, 6) for c, u, v in (((-0.22, -0.22, 0.45), (0.44, 0, 0), (0, 0.44, 0)), ((-0.22, 0.2, 0.45), (0.44, 0, 0), (0, 0, 0.5)), ((-0.22, -0.2, 0), (0, 0, 0.45), (0, 0.4, 0)), ((0.22, -0.2, 0), (0, 0, 0.45), (0, 0.4, 0)))]
        return K.put(Geometry.merge(g), clay)
    return K.put(S.stone((0.5, 0.4, 0.35), 5, 0.02, 0.05), clay)


def props(k: Kit, folder: str | None) -> dict:
    """The trial props, where people would leave them. ``folder``: the cleaned .glb files; without it, plain stand-ins."""
    files = sorted(Path(folder).glob("*.glb")) if folder else []
    print("PROP FILES", [f.name for f in files], flush=True)
    tall = {"barrel": 0.86, "chair": 0.96, "jar": 0.27, "lantern": 0.36, "stone1": 0.34, "stone2": 0.30, "stone3": 0.28}
    stones = [f for f in files if "stone" in f.name.lower()]
    got = {}
    for n, h in tall.items():
        pick = stones[int(n[-1]) - 1:int(n[-1])] if n.startswith("stone") else sorted((f for f in files if n in f.name.lower()), key=lambda f: "noglass" in f.name.lower())[-1:]
        g = glb(pick[0], n) if pick else stand_in(n)
        s = h / float(np.ptp(np.asarray(g.P)[:, 2]))
        k.shapes[f"prop_{n}"], k.rows[f"prop_{n}"] = g, []
        got[n] = {"file": pick[0].name if pick else None, "scale": s, "size": [round(float(v) * s, 2) for v in np.ptp(np.asarray(g.P), axis=0)], "triangles": g.count("prim")}
    rng = k.rng

    def put(n, p, yaw, size=1.0, shade=(1, 1, 1), tilt=0.0):
        s = got[n]["scale"] * size
        k.add(f"prop_{n}", p, rot(2, np.radians(yaw)) @ rot(0, tilt), s, np.asarray(shade, float), 0.0, dims=(s, s, s))

    put("barrel", (-2.95 + 0.05, Y0 - 0.42, 0.0), 20, 1.0, (0.82, 0.80, 0.80))
    put("barrel", (3.95, -2.02, 0.0), 140, 0.94, (0.55, 0.52, 0.50))
    put("barrel", (-2.62, 1.45, 0.0), 250, 0.9, (0.9, 0.75, 0.6))
    put("chair", (1.42, 0.95, 0.0), -125, 1.0, (1, 1, 1))
    put("chair", (2.45, 1.30, 0.0), -60, 1.0, (0.6, 0.55, 0.5))
    ty = Y0 + THICK + 0.42
    put("jar", (-2.32, ty - 0.10, 0.763), 30, 0.9, (1, 1, 1))
    put("jar", (2.86, -1.30, 0.0), 200, 1.5, (0.75, 0.62, 0.5))
    for i, x in enumerate((-0.22, 0.08, 0.36)):
        put("jar", (x, Y1 - THICK - 0.13, 1.437), 70 * i, (0.92, 0.75, 1.0)[i], ((1, 1, 1), (0.7, 0.55, 0.42), (0.85, 0.9, 0.95))[i])
    put("lantern", (-1.55, ty + 0.02, 0.763), 15, 1.0)
    put("lantern", (DOOR[1] + 0.33, Y0 - 0.30, 0.02), 40, 1.0)
    for i in range(15):  # field stones gathered along the wall foot and the path
        x = rng.uniform(-5.4, -3.9) if i < 6 else rng.uniform(1.6, 3.4)
        y = rng.uniform(-3.4, 1.5) if i < 6 else rng.uniform(-3.6, -2.75)
        n = f"stone{rng.integers(3) + 1}"
        s = rng.uniform(0.35, 1.0)
        put(n, (x, y, -0.07 * s), rng.uniform(0, 360), s, np.array([1.0, 0.97, 0.9]) * rng.uniform(0.6, 1.05))
    return got


def path(k: Kit):
    """Flat stones from the door to the gate, and the ground they lie in."""
    rng = k.rng
    y, i = Y0 - 0.72, 0
    while y > -11:
        w, h = rng.uniform(0.55, 0.95), rng.uniform(0.38, 0.60)
        x = 0.6 + 0.35 * np.sin((y + 2.4) * 0.35) + rng.normal(0, 0.06)
        k.add(f"flag{rng.integers(3)}", (x, y - h / 2, float(hill(np.array([[x, y, 0]]))[0]) - 0.028), rot(2, rng.normal(0, 0.10)) @ rot(0, rng.normal(0, 0.015)), (w / 0.62, h / 0.46, 1), np.array([0.33, 0.295, 0.225]) * rng.uniform(0.75, 1.15), 0.4, dims=(w, h, 0.1))
        y -= h + rng.uniform(0.05, 0.13)
        i += 1


def hill(P):
    """The lie of the land, level under the house."""
    P = np.asarray(P, float)
    r = np.maximum(0, np.maximum(np.abs(P[:, 0] - 0.9) - 5.6, np.abs(P[:, 1]) - 3.2))
    k = np.clip(r / 7.0, 0, 1) ** 1.5
    return k * (S.noise(P * [1, 1, 0], 0.055, 3, 2) * 0.55 + 0.010 * P[:, 1]) + 0.012 * S.noise(P * [1, 1, 0], 1.7, 3, 7) * np.clip(r / 0.6, 0, 1) - 0.01


def land(k: Kit, fine):
    k.sheet(K.ground(), (-9, -14, 0), (20, 0, 0), (0, 24, 0), int(420 * fine), int(480 * fine), hill)
    k.sheet(K.ground(), (-120, -90, -0.05), (240, 0, 0), (0, 240, 0), 240, 240, hill)


def growth(k: Kit, fine, far=True):
    """The app's own plants: short grass, longer grass at the walls, hawthorns and oaks behind."""
    from orrunfx.plants.plant import plant
    from orrunfx.plants.presets import preset
    from orrunfx.plants.shape import geometry

    rng = k.rng

    def patch(name, species, count, wide, many, level="near", scale=(0.8, 1.2)):
        """A square of plants as one shape, because one blade is too small a thing to place by itself."""
        for j in range(many):
            one = [geometry(plant(preset(species), seed=17 * j + i, detail=1), level) for i in range(5)]
            q = rng.uniform(-wide / 2, wide / 2, (count, 2))
            g = Geometry.from_points(np.column_stack([q, 0 * q[:, 0]]))
            a, s = rng.uniform(0, 2 * np.pi, count), rng.uniform(*scale, count)
            A = np.stack([rot(2, t) * u for t, u in zip(a, s)])
            k.shapes[f"{name}{j}"], k.rows[f"{name}{j}"] = I.realize(I.make(g, one, rng.integers(0, 5, count), A)), []

    def clear(x, y, room):
        if X0 - room < x < 5.9 + room and Y0 - room < y < Y1 + room:
            return False
        return not (y < Y0 and abs(x - 0.6 - 0.35 * np.sin((y + 2.4) * 0.35)) < 0.50 + room * 0.6)

    patch("lawn", "lawn grass", int(80 * fine), 0.5, 4)
    patch("rough", "meadow grass", int(26 * fine), 0.45, 3)
    step = 0.36
    for x in np.arange(-13, 15, step):
        for y in np.arange(-13, 12, step):
            a, b = x + rng.uniform(-0.1, 0.1), y + rng.uniform(-0.1, 0.1)
            if clear(a, b, 0.08):
                z = float(hill(np.array([[a, b, 0]]))[0])
                k.add(f"lawn{rng.integers(4)}", (a, b, z - 0.005), rot(2, rng.uniform(0, 6.28)), rng.uniform(0.8, 1.2), dims=(1, 1, 1))
    for _ in range(420):
        side = rng.random()
        if side < 0.45:  # along the foot of the walls
            t = rng.uniform(X0 - 0.2, 6.0)
            a, b = (t, Y0 - abs(rng.normal(0.10, 0.06))) if rng.random() < 0.8 else (X0 - abs(rng.normal(0.1, 0.06)), rng.uniform(Y0, Y1))
            if abs(a - 0.6) < 0.75 and b < Y0:
                continue
        else:
            a, b = rng.uniform(-13, 14), rng.uniform(-12, 11)
            if not clear(a, b, 0.2) or S.noise(np.array([[a, b, 0]]), 0.35, 2, 3)[0] < 0.1:
                continue
        k.add(f"rough{rng.integers(3)}", (a, b, float(hill(np.array([[a, b, 0]]))[0]) - 0.01), rot(2, rng.uniform(0, 6.28)), rng.uniform(0.35, 0.75), dims=(1, 1, 1))
    if not far:
        return
    for j, (sp, age, places) in enumerate((("oak", None, ((-17, 21), (13, 24), (25, 15), (-31, 30), (3, 38), (33, 40), (-9, 44), (-45, 24))), ("hawthorn", None, ((-10, 11.5), (-13.5, 9), (-7.0, 13), (9.8, 10.5), (12.4, 8.0), (-16.5, 6), (16, 11), (-2.5, 14), (5, 14.5))))):
        for v in range(2):
            g = geometry(plant(preset(sp), age, seed=3 + v, detail=1, budget=26_000), "near")
            k.shapes[f"{sp}{v}"], k.rows[f"{sp}{v}"] = g, []
        for i, (x, y) in enumerate(places):
            k.add(f"{sp}{i % 2}", (x, y, float(hill(np.array([[x, y, 0]]))[0]) - 0.05), rot(2, rng.uniform(0, 6.28)), rng.uniform(0.75, 1.1) * (0.8 if sp == "oak" else 1.0), dims=(1, 1, 1))


def build(fine=1.0, folder=None, seed=3, only=None) -> tuple[Geometry, dict]:
    import time

    k, t = Kit(seed), {}

    def do(name, fn, *a):
        if only is None or name in only:
            t0 = time.perf_counter()
            r = fn(k, *a)
            t[name] = round(time.perf_counter() - t0, 1)
            return r

    do("shapes", make_shapes, fine)
    do("walls", stones_and_walls, fine)
    do("openings", openings, fine)
    do("gables", lambda k: (gable(k, X0, -1, fine), gable(k, X1, 1, fine)))
    do("thatch", thatch, fine)
    do("chimney", chimney, fine)
    do("shed", shed, fine)
    do("inside", inside, fine)
    pr = do("props", props, folder)
    do("path", path)
    do("land", land, fine)
    do("growth", growth, fine)
    g = k.geometry()
    return g, {"parts": k.report(), "props": pr, "seconds": t, "copies": sum(len(r) for r in k.rows.values()), "single_triangles": sum(x.count("prim") for x in k.alone)}
