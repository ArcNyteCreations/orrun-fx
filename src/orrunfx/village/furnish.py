# SPDX-License-Identifier: GPL-3.0-or-later
"""What people keep in their rooms, set by rules: beds along walls, a table where there is light, room to walk to every door.

Everything is made from the same boards, beams and pots as the house, sized for the people who use it. The Library's free jars, bowls,
plates and barrels can stand in for ours (kit.MODELS)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .design import Design, Room
from .kit import GROUND, OAK_IN, Kit, frame, rot

Z = np.array([0, 0, 1.0])
WOOD = OAK_IN * 1.7


@dataclass
class Thing:
    """A piece of furniture: how wide and deep it is, whether it stands at a wall, the free floor before it, and how it is made."""

    wide: float
    deep: float
    make: Callable
    wall: bool = True
    before: float = 0.55
    tall: float = 1.0


class Spot:
    """Where a thing stands: its own x along its front, y towards its back."""

    def __init__(self, k: Kit, place, turn: float, f: float):
        self.k, self.o, self.f = k, np.asarray(place, float), f
        self.R = rot(2, turn)

    def at(self, x, y, z):
        return self.o + self.R @ np.array([x, y, z])

    def way(self, v):
        return self.R @ np.asarray(v, float)

    def beam(self, a, b, wide, high=None, tone=WOOD, up=None):
        d = np.subtract(b, a)
        up = up or ((0, 1, 0) if abs(d[2]) > 0.8 * np.linalg.norm(d) else (0, 0, 1))
        self.k.beam(self.at(*a), self.at(*b), wide, high, self.way(up), tone, 0.0)

    def plank(self, c, along, face, size, tone=WOOD):
        self.k.plank(self.at(*c), self.way(along), self.way(face), size, tone, 0.0)

    def add(self, name, c, turn=None, scale=1.0, tone=(0.3, 0.16, 0.08), dims=None):
        self.k.add(name, self.at(*c), self.R @ (np.eye(3) if turn is None else turn), scale, tone, 0.0, dims or (1, 1, 1))

    def box(self, name, c, size, tone):
        self.k.block(name, self.at(*c), size, self.R, tone)


CLAY = ((0.30, 0.15, 0.07), (0.22, 0.12, 0.06), (0.33, 0.21, 0.11), (0.27, 0.14, 0.07))
WOOL = np.array([[0.30, 0.27, 0.21], [0.16, 0.075, 0.05], [0.10, 0.13, 0.15], [0.20, 0.17, 0.10], [0.12, 0.14, 0.08]])


def table(s: Spot, w=1.5, d=0.75, h=0.74, laid=True):
    r = s.k.rng
    h *= s.f
    n = max(2, round(d / 0.24))
    for i in range(n):
        s.plank((0, d * ((i + 0.5) / n - 0.5), h), (1, 0, 0), (0, 0, 1), (w, d / n - 0.004, 0.045), WOOD * 1.2)
    for x in (-0.39 * w, 0.39 * w):
        s.beam((x, -0.37 * d, h - 0.06), (x, 0.37 * d, h - 0.06), 0.08, 0.07)
        for q in (-1, 1):
            s.beam((x, q * 0.39 * d, 0.0), (x, q * 0.27 * d, h - 0.08), 0.065)
    s.beam((-0.39 * w, 0, 0.22 * h), (0.39 * w, 0, 0.22 * h), 0.05, 0.09)
    if laid:
        for i in range(r.integers(2, 6)):
            s.add(("bowl", "plate", "jar", "bowl")[i % 4], (r.uniform(-0.42, 0.42) * w, r.uniform(-0.32, 0.32) * d, h + 0.023), rot(2, r.uniform(0, 6)), 1.0 if i % 4 != 2 else 0.8, CLAY[r.integers(4)])
        s.add("candle", (r.uniform(-0.2, 0.2) * w, 0.05, h + 0.023), None, 1.0, (0.62, 0.55, 0.38))


def bench(s: Spot, w=1.3, d=0.27, h=0.44):
    h *= s.f
    s.plank((0, 0, h), (1, 0, 0), (0, 0, 1), (w, d, 0.045), WOOD * 1.1)
    for x in (-0.37 * w, 0.37 * w):
        for q in (-1, 1):
            s.beam((x, q * 0.40 * d, 0), (x, q * 0.25 * d, h - 0.02), 0.05)


def stool(s: Spot):
    h = 0.44 * s.f
    s.add("cask", (0, 0, h - 0.045), None, (0.55, 0.55, 0.052), WOOD * 1.1)
    for a in (0.4, 2.5, 4.6):
        s.beam((0.16 * math.cos(a), 0.16 * math.sin(a), 0), (0.10 * math.cos(a), 0.10 * math.sin(a), h - 0.03), 0.04)


def chair(s: Spot):
    f = s.f
    h, w = 0.45 * f, 0.44 * f
    for i in range(3):
        s.plank((0, w * ((i + 0.5) / 3 - 0.5), h), (1, 0, 0), (0, 0, 1), (w, w / 3 - 0.003, 0.03), WOOD)
    for x in (-1, 1):
        s.beam((x * w * 0.45, -w * 0.44, 0), (x * w * 0.45, -w * 0.44, h), 0.045)
        s.beam((x * w * 0.45, w * 0.46, 0), (x * w * 0.45, w * 0.58, 2.15 * h), 0.045)
        s.beam((x * w * 0.45, -w * 0.44, 0.4 * h), (x * w * 0.45, w * 0.46, 0.4 * h), 0.03)
    for z in (1.45, 1.8, 2.05):
        s.plank((0, w * 0.55, h * z), (1, 0, 0), (0, -1, 0), (w * 0.9, 0.085 * f, 0.02), WOOD)


def bed(s: Spot, double=False):
    f = s.f
    long_, w, h = 1.14 * 1.72 * f, (1.35 if double else 0.85) * (0.5 + 0.5 * f), 0.40 * f
    for x in (-1, 1):
        s.plank((x * w / 2, 0, h), (0, 1, 0), (x, 0, 0), (long_, 0.20, 0.035), WOOD)
        for y, top in ((-1, 0.62 * f), (1, 1.0 * f)):
            s.beam((x * w / 2, y * long_ / 2, 0), (x * w / 2, y * long_ / 2, top), 0.075)
    for y, top in ((-1, 0.55 * f), (1, 0.90 * f)):
        for z in np.arange(h, top, 0.19):
            s.plank((0, y * long_ / 2, z), (1, 0, 0), (0, -y, 0), (w, 0.185, 0.03), WOOD)
    tone = WOOL[s.k.rng.integers(len(WOOL))]
    s.box("strawbox", (0, 0, h + 0.05), (w - 0.05, long_ - 0.06, 0.16), (0.42, 0.33, 0.17))
    j = s.k.rng.integers(3)
    s.add(f"cloth{j}", (0, -0.16 * long_, h + 0.13), None, ((w + 0.05), 0.70 * long_ / 2.0, 1.2), tone)
    s.add(f"cloth{(j + 1) % 3}", (0, 0.36 * long_, h + 0.13), rot(2, 0.04), (0.72 * w, 0.17 * long_ / 0.9, 2.2), (0.52, 0.48, 0.39))


def pallet(s: Spot):
    long_, w = 1.12 * 1.72 * s.f, 0.8
    s.box("strawbox", (0, 0, 0.07), (w, long_, 0.15), (0.42, 0.33, 0.17))
    s.add(f"cloth{s.k.rng.integers(3)}", (0, -0.1 * long_, 0.14), rot(2, 0.05), (w * 1.02, 0.75 * long_ / 2, 1.3), WOOL[s.k.rng.integers(len(WOOL))])


def chest(s: Spot):
    f = 0.5 + 0.5 * s.f
    w, d, h = 0.95 * f, 0.46 * f, 0.50 * f
    for y in (-1, 1):
        for i in range(2):
            s.plank((0, y * d / 2, h * (0.27 + 0.45 * i)), (1, 0, 0), (0, y, 0), (w, 0.44 * h, 0.028), WOOD)
    for x in (-1, 1):
        for i in range(2):
            s.plank((x * w / 2, 0, h * (0.27 + 0.45 * i)), (0, 1, 0), (x, 0, 0), (d, 0.44 * h, 0.028), WOOD)
    for i in range(2):
        s.plank((0, d * (0.25 - 0.5 * i), h), (1, 0, 0), (0, 0, 1), (w + 0.05, d / 2 + 0.02, 0.03), WOOD * 1.1)
    s.plank((0, 0, 0.06), (1, 0, 0), (0, 0, 1), (w - 0.04, d - 0.04, 0.03), WOOD * 0.7)
    for x in (-0.33, 0.33):
        s.add("strap", (x * w, -d / 2 - 0.018, 0.5 * h), frame((0, 0, 1), (-1.0, 0, 0)), (0.8 * h / 0.6, 0.9, 1), (0.1, 0.1, 0.1))


def shelf(s: Spot, w=1.3, rows=2, z0=1.25):
    r = s.k.rng
    for i in range(rows):
        z = (z0 + 0.42 * i) * s.f
        s.plank((0, 0.02, z), (1, 0, 0), (0, 0, 1), (w, 0.24, 0.032), WOOD)
        for x in (-0.38 * w, 0.38 * w):
            s.beam((x, -0.08, z - 0.045), (x, 0.15, z - 0.045), 0.045)
            s.beam((x, -0.06, z - 0.05), (x, 0.13, z - 0.24), 0.04)
        x = -0.44 * w
        while x < 0.42 * w:
            n = ("jar", "bowl", "plate", "jar", "bowl")[r.integers(5)]
            q = r.uniform(0.65, 1.0)
            if r.random() < 0.8:
                s.add(n, (x + 0.1, 0.0, z + 0.017), rot(2, r.uniform(0, 6)), q, CLAY[r.integers(4)])
                if n == "bowl":
                    s.add(n, (x + 0.1, 0.0, z + 0.017 + 0.026 * q), rot(2, r.uniform(0, 6)), q * 0.98, CLAY[r.integers(4)])
            x += 0.24


def cupboard(s: Spot, w=1.05, h=1.75):
    f = s.f
    h, d = h * f, 0.42
    for x in (-1, 1):
        for i in range(2):
            s.plank((x * w / 2, d * (0.25 - 0.5 * i), h / 2), (0, 0, 1), (x, 0, 0), (h, d / 2, 0.03), WOOD)
    for z in (0.10, 0.36 * h, 0.55 * h, 0.76 * h, h):
        s.plank((0, 0, z), (1, 0, 0), (0, 0, 1), (w + (0.08 if z == h else -0.03), d, 0.03), WOOD)
    for i in range(5):
        s.plank((w * ((i + 0.5) / 5 - 0.5), d / 2, h / 2), (0, 0, 1), (0, 1, 0), (h, w / 5 + 0.01, 0.02), WOOD * 0.8)
    for i in range(4):
        s.plank((w * ((i + 0.5) / 4 - 0.5), -d / 2, 0.23 * h), (0, 0, 1), (0, -1, 0), (0.30 * h, w / 4 - 0.006, 0.025), WOOD * 1.1)
    for z in (0.36 * h, 0.55 * h, 0.76 * h):
        for x in np.arange(-0.38, 0.4, 0.25):
            if s.k.rng.random() < 0.7:
                s.add(("jar", "bowl", "plate")[s.k.rng.integers(3)], (x * w, -0.04, z + 0.016), None, 0.75, CLAY[s.k.rng.integers(4)])


def cask(s: Spot, many=1):
    r = s.k.rng
    for i in range(many):
        x = (i - 0.5 * (many - 1)) * 0.72
        t = OAK_IN * r.uniform(1.0, 1.6)
        q = r.uniform(0.86, 1.0)
        s.add("cask", (x, 0, 0), rot(2, r.uniform(0, 6)), q, t)
        for z, w in ((0.09, 0.303), (0.27, 0.324), (0.60, 0.322), (0.78, 0.301)):
            s.add("caskhoop", (x, 0, z * q), None, (w * q, w * q, 1.0), (0.1, 0.1, 0.1))


def sack(s: Spot, at, turn=0.0, long_=0.68, wide=0.42, thick=0.25) -> None:
    """A full sack lying down: round in the middle, flat along the seams at its ends, slack and creased."""
    from . import parts as S

    r = s.k.rng
    n, m = 25, 24
    u = np.linspace(-1, 1, n)[:, None]
    a = 2 * np.pi * np.arange(m)[None, :] / m
    c, d = np.cos(a), np.sin(a)
    fat = np.sqrt(np.clip(1 - u**4, 0, 1))
    y = 0.5 * wide * (0.80 + 0.20 * fat + 0.06 * u**8) * np.sign(c) * np.abs(c) ** 0.75
    z = 0.5 * thick * (0.012 + 0.988 * fat) * np.sign(d) * np.abs(d) ** 0.85
    q = np.stack([0.5 * long_ * u + 0 * a, y, z], -1).reshape(-1, 3)
    seed = int(r.integers(1000))
    q[:, 2] *= 1 + 0.30 * S.noise(q, 3.2, 2, seed)
    q[:, 2] += 0.5 * thick - 0.25 * thick * (q[:, 0] / (0.5 * long_)) ** 2 + 0.022 * S.noise(q * (1.0, 0.45, 1.0), 9.0, 3, seed + 1)
    q[:, 2] = np.maximum(q[:, 2], 0.0)
    q[:, 1] *= 1 + 0.16 * S.noise(q, 3.0, 2, seed + 2)
    s.k.sheet("cloth", (s.R @ (q @ rot(2, turn).T + at).T).T + s.o, S.grid_tris(n, m, True)[:, ::-1], np.array([0.40, 0.33, 0.21]) * r.uniform(0.75, 1.15))


def sacks(s: Spot, many=5):
    r = s.k.rng
    for i in range(many):  # three on the ground and the others on top, where two of them meet
        lay = i >= 3
        sack(s, np.array([(i % 3 - (0.5 if lay else 1.0)) * 0.47 + r.normal(0, 0.02), r.normal(0, 0.05), 0.21 * lay]), 0.5 * np.pi + r.normal(0, 0.14), r.uniform(0.62, 0.72), r.uniform(0.40, 0.46), r.uniform(0.23, 0.27))


def crate(s: Spot, many=2):
    r = s.k.rng
    for i in range(many):
        w = r.uniform(0.5, 0.65)
        x, z = ((i % 2) - 0.5) * 0.72 * (many > 1), 0.0 if i < 2 else 0.6
        for a in range(4):
            q = rot(2, a * math.pi / 2)
            for j in range(3):
                s.plank(np.array([x, 0, z + w * (0.18 + 0.32 * j)]) + q @ [0, -w / 2, 0], q @ [1.0, 0, 0], q @ [0, -1.0, 0], (w, 0.27 * w, 0.02), WOOD * 1.2)
        for j in range(3):
            s.plank((x, w * (j / 3 - 1 / 3), z + w), (1, 0, 0), (0, 0, 1), (w + 0.04, w / 3 - 0.01, 0.02), WOOD * 1.2)


def hay(s: Spot, w=1.8, h=1.0):
    n = 40
    U, V = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
    from . import parts as S

    q = np.column_stack([U.ravel(), V.ravel(), 0 * U.ravel()])
    r = np.hypot(q[:, 0], q[:, 1])
    q[:, 2] = h * np.maximum(0, 1 - np.clip(r, 0, 1) ** 2.2) + 0.05 * S.noise(q, 3.0, 3, 2) * (r < 0.97)
    q[:, :2] *= w / 2
    T = S.grid_tris(n, n)
    T = T[(r[T] < 1.02).all(1)]
    s.k.sheet("heap", (s.R @ q.T).T + s.o, T, (0.36, 0.28, 0.13))
    for _ in range(26):
        a, d = s.k.rng.uniform(0, 6.28), math.sqrt(s.k.rng.uniform(0.05, 0.95))
        z = h * (1 - d**2.2)
        out = np.array([math.cos(a), math.sin(a), 0])
        slope = math.atan2(2.2 * h * d**1.2, w / 2)
        y = -out * math.cos(slope) + Z * math.sin(slope)
        nn = out * math.sin(slope) + Z * math.cos(slope)
        s.add(f"thatch{s.k.rng.integers(6)}", (*(out[:2] * d * w / 2), z + 0.01), np.column_stack([np.cross(y, nn), y, nn]), 1.0, (0.33, 0.26, 0.12))


def manger(s: Spot, w=1.6):
    f = s.f
    for y in (-1, 1):
        s.plank((0, 0.22 * y, 0.62 * f), (1, 0, 0), (0, y, -0.35), (w, 0.30, 0.03), WOOD)
    s.plank((0, 0, 0.48 * f), (1, 0, 0), (0, 0, 1), (w, 0.32, 0.03), WOOD)
    for x in (-0.45 * w, 0.45 * w):
        s.beam((x, -0.24, 0), (x, 0.24, 0.8 * f), 0.06, tone=WOOD)
        s.beam((x, 0.24, 0), (x, -0.24, 0.8 * f), 0.06, tone=WOOD)
    s.box("strawbox", (0, 0, 0.60 * f), (w - 0.1, 0.36, 0.2), (0.36, 0.28, 0.13))


def stall(s: Spot, w=1.9):
    h = 1.15 * s.f
    for x in (-w / 2, w / 2):
        for y in (-0.9, 0.9):
            s.beam((x, y, 0), (x, y, h + 0.15), 0.11)
        for z in (0.35, 0.7, 1.02):
            s.plank((x, 0, z * s.f), (0, 1, 0), (1, 0, 0), (1.85, 0.19, 0.03), WOOD)
    s.box("strawbox", (0, 0, 0.03), (w - 0.1, 1.8, 0.09), (0.36, 0.28, 0.13))


def anvil(s: Spot):
    h = 0.44 * s.f
    s.add("cask", (0, 0, 0), None, (0.85, 0.85, h / 0.83), WOOD * 0.7)
    dark = (0.1, 0.1, 0.1)
    s.box("ironbox", (0, 0, h + 0.04), (0.28, 0.22, 0.08), dark)
    s.box("ironbox", (0, 0, h + 0.12), (0.17, 0.12, 0.10), dark)
    s.box("ironbox", (0.03, 0, h + 0.21), (0.44, 0.13, 0.09), dark)
    s.box("ironbox", (-0.27, 0, h + 0.225), (0.18, 0.07, 0.05), dark)
    s.beam((0.05, 0.02, h + 0.275), (0.38, 0.10, h + 0.275), 0.03, tone=WOOD)
    s.box("ironbox", (0.03, 0.015, h + 0.285), (0.06, 0.13, 0.055), dark)


def bellows(s: Spot):
    s.beam((-0.5, 0, 0.62), (0.5, 0, 0.72), 0.44, 0.12, tone=np.array([0.10, 0.05, 0.03]))
    s.plank((0, 0, 0.77), (1, 0, 0.1), (0, 0, 1), (1.1, 0.5, 0.035), WOOD)
    s.plank((0, 0, 0.58), (1, 0, 0.1), (0, 0, 1), (1.1, 0.5, 0.035), WOOD)
    for x in (-0.4, 0.4):
        for y in (-0.2, 0.2):
            s.beam((x, y, 0), (x, y, 0.58), 0.07)


def trough(s: Spot):
    s.box("cut", (0, 0, 0.25), (1.1, 0.55, 0.5), (0.3, 0.28, 0.24))
    s.box("pane", (0, 0, 0.505), (0.92, 0.38, 0.012), (1, 1, 1))


def loom(s: Spot):
    f = s.f
    for x in (-0.7, 0.7):
        for y in (-0.55, 0.55):
            s.beam((x, y, 0), (x, y, 1.65 * f), 0.09)
        s.beam((x, -0.6, 1.65 * f), (x, 0.6, 1.65 * f), 0.09)
        s.beam((x, -0.6, 0.75 * f), (x, 0.6, 0.75 * f), 0.08)
    for y, z in ((-0.55, 0.75), (0.55, 0.78), (0, 1.65), (-0.2, 1.3)):
        s.beam((-0.78, y, z * f), (0.78, y, z * f), 0.09)
    s.add("cloth1", (0, 0, 0.80 * f), None, (1.05, 0.52, 0.35), (0.42, 0.36, 0.25))


def counter(s: Spot, w=1.8):
    h, d = 0.92 * s.f, 0.55
    for i in range(max(3, round(w / 0.22))):
        n = max(3, round(w / 0.22))
        s.plank((w * ((i + 0.5) / n - 0.5), -d / 2 + 0.05, h / 2), (0, 0, 1), (0, -1, 0), (h - 0.03, w / n - 0.004, 0.028), WOOD)
    for i in range(2):
        s.plank((0, d * (i / 2 - 0.25), h), (1, 0, 0), (0, 0, 1), (w + 0.08, d / 2, 0.045), WOOD * 1.2)
    for x in (-0.46 * w, 0.46 * w):
        s.beam((x, d / 2 - 0.05, 0), (x, d / 2 - 0.05, h), 0.07)
    for x in np.arange(-0.4, 0.45, 0.28):
        if s.k.rng.random() < 0.7:
            s.add(("jar", "bowl", "plate")[s.k.rng.integers(3)], (x * w, 0.05, h + 0.023), None, 0.9, CLAY[s.k.rng.integers(4)])


def altar(s: Spot):
    f = s.f
    s.box("cut", (0, 0, 0.45 * f), (1.35 * f, 0.62 * f, 0.90 * f), (0.44, 0.40, 0.32))
    s.box("cut", (0, 0, 0.94 * f), (1.55 * f, 0.78 * f, 0.10), (0.50, 0.46, 0.37))
    s.add("cloth2", (0, 0, 0.985 * f), None, (0.62 * f, 0.40 * f, 0.25), (0.40, 0.07, 0.05))
    for x in (-0.55, -0.40, 0.40, 0.55):
        s.add("candle", (x * f, 0.12, 0.99 * f), None, s.k.rng.uniform(1.0, 1.9), (0.66, 0.60, 0.44))


def pew(s: Spot, w=2.2):
    h = 0.45 * s.f
    s.plank((0, 0, h), (1, 0, 0), (0, 0, 1), (w, 0.36, 0.04), WOOD)
    s.plank((0, 0.17, 1.65 * h), (1, 0, 0), (0, -1, 0.12), (w, 0.36, 0.03), WOOD)
    for x in (-0.48 * w, 0.48 * w):
        s.plank((x, 0, h), (0, 0, 1), (1, 0, 0), (2 * h, 0.40, 0.045), WOOD)


def rack(s: Spot):
    """Spears, shields and staves on a wall rack."""
    f = s.f
    for z in (0.35, 1.25):
        s.beam((-0.65, 0.05, z * f), (0.65, 0.05, z * f), 0.06, 0.08)
    for x in np.arange(-0.55, 0.6, 0.22):
        s.beam((x, -0.06, 0.02), (x + s.k.rng.normal(0, 0.01), 0.0, 1.95 * f), 0.032, tone=WOOD * 1.3)
        s.box("ironbox", (x, 0.0, 2.02 * f), (0.035, 0.012, 0.24), (0.1, 0.1, 0.1))
    s.add("cask", (0.0, -0.08, 0.85 * f), rot(0, math.pi / 2), (1.15, 1.15, 0.05), (0.20, 0.06, 0.04))


def millstones(s: Spot):
    t = np.array([0.34, 0.31, 0.26])
    for z, r in ((0.55, 0.78), (0.74, 0.74)):
        s.add("cask", (0, 0, z), None, (r / 0.29, r / 0.29, 0.19), t)
    s.beam((0, 0, 0.7), (0, 0, 2.4), 0.16)
    for a in range(4):
        q = a * math.pi / 2 + 0.4
        s.beam((0.7 * math.cos(q), 0.7 * math.sin(q), 0), (0.7 * math.cos(q), 0.7 * math.sin(q), 0.55), 0.16)
    s.add("wheel", (0, 0, 1.9), None, (0.7, 0.7, 1.4), WOOD)


def hung(s: Spot):
    """Hams, fish and herbs on a pole."""
    z = 1.9 * s.f
    s.beam((-0.9, 0, z), (0.9, 0, z), 0.05)
    for x in np.arange(-0.8, 0.85, 0.2):
        s.add("jar", (x, 0, z - 0.05), rot(0, math.pi), (0.5, 0.35, 1.0), (0.17, 0.06, 0.035))


def bunk(s: Spot):
    f = s.f
    long_, w = 1.9 * f, 0.85
    for x in (-1, 1):
        for y in (-1, 1):
            s.beam((x * w / 2, y * long_ / 2, 0), (x * w / 2, y * long_ / 2, 1.65 * f), 0.08)
    for z in (0.38 * f, 1.12 * f):
        for x in (-1, 1):
            s.plank((x * w / 2, 0, z), (0, 1, 0), (x, 0, 0), (long_, 0.16, 0.03), WOOD)
        s.box("strawbox", (0, 0, z + 0.05), (w - 0.06, long_ - 0.08, 0.14), (0.42, 0.33, 0.17))
        s.add(f"cloth{s.k.rng.integers(3)}", (0, -0.12 * long_, z + 0.12), None, (w, 0.36 * long_, 1.0), WOOL[s.k.rng.integers(len(WOOL))])


def T(wide, deep, make, wall=True, before=0.55, tall=1.0, /, **kw) -> Thing:
    return Thing(wide, deep, (lambda s: make(s, **kw)) if kw else make, wall, before, tall)


# what a room holds: (thing, how many, only above this wealth)
def _rooms(f: float) -> dict[str, list[tuple[Thing, int, float]]]:
    b = 0.5 + 0.5 * f
    long_ = 2.05 * f
    tab, big = T(1.5, 0.75, table, False, 0.65), T(2.6, 0.85, table, False, 0.7, w=2.6, d=0.85)
    st, ch = T(0.4, 0.4, stool, False, 0.0, 0.5), T(0.5 * f, 0.55 * f, chair, False, 0.0)
    one, two, pal = T(0.98 * b, long_, bed, True, 0.4), T(1.45 * b, long_, lambda s: bed(s, True), True, 0.4), T(0.85, long_, pallet, True, 0.3, 0.3)
    che, she, cup, cas, cas3 = T(1.0 * b, 0.5 * b, chest, True, 0.5, 0.5), T(1.3, 0.28, shelf, True, 0.35, 1.9), T(1.12, 0.45, cupboard, True, 0.5, 1.9), T(0.68, 0.68, cask, True, 0.3), T(2.15, 0.7, cask, True, 0.4, many=3)
    sac, cra, cra3 = T(1.2, 0.65, sacks, True, 0.3, 0.6), T(1.45, 0.68, crate, True, 0.4, 0.7), T(1.45, 0.68, crate, True, 0.4, 1.3, many=4)
    row = lambda n: [(T(2.2, 0.45, pew, False, 0.35), n, 0.0)]  # noqa: E731
    return {
        "hall": [(tab, 1, 0.0), (pal, 1, 0.0), (che, 1, 0.1), (she, 1, 0.15), (cas, 1, 0.0), (cup, 1, 0.45), (st, 2, 0.0)],
        "kitchen": [(tab, 1, 0.0), (she, 1, 0.0), (cup, 1, 0.3), (cas, 2, 0.0), (sac, 1, 0.0), (st, 1, 0.0)],
        "great hall": [(big, 2, 0.0), (che, 2, 0.0), (cas3, 1, 0.0), (cup, 1, 0.3)],
        "bedroom": [(two, 1, 0.35), (one, 1, 0.0), (che, 1, 0.0), (st, 1, 0.0), (she, 1, 0.4)],
        "loft": [(pal, 2, 0.0), (che, 1, 0.0), (sac, 1, 0.0), (cra, 1, 0.0)],
        "parlour": [(tab, 1, 0.0), (ch, 2, 0.0), (cup, 1, 0.0), (che, 1, 0.0)],
        "study": [(tab, 1, 0.0), (ch, 1, 0.0), (cup, 2, 0.0), (che, 1, 0.0)],
        "byre": [(T(2.0, 2.0, stall, True, 0.5), 2, 0.0), (T(1.7, 0.5, manger, True, 0.4), 1, 0.0), (T(1.5, 1.5, hay, True, 0.2, w=1.5, h=0.8), 1, 0.0)],
        "barn": [(T(3.2, 3.2, hay, True, 0.3, w=3.2, h=1.7), 2, 0.0), (sac, 2, 0.0), (cas, 2, 0.0), (cra, 1, 0.0)],
        "store": [(cas3, 2, 0.0), (cra3, 2, 0.0), (sac, 2, 0.0), (cra, 2, 0.0)],
        "granary": [(sac, 5, 0.0), (cas3, 1, 0.0)],
        "smokehouse": [(T(2.0, 0.4, hung, False, 0.0, 2.0), 2, 0.0), (cas, 2, 0.0)],
        "forge": [(T(0.7, 0.6, anvil, False, 0.7), 1, 0.0), (T(1.2, 0.6, bellows, True, 0.3), 1, 0.0), (T(1.2, 0.6, trough, True, 0.4, 0.5), 1, 0.0), (tab, 1, 0.0), (she, 1, 0.0), (cas, 1, 0.0)],
        "bakehouse": [(tab, 2, 0.0), (sac, 2, 0.0), (she, 2, 0.0), (cas, 1, 0.0)],
        "shop": [(T(1.9, 0.6, counter, False, 0.6), 1, 0.0), (she, 2, 0.0), (cra, 1, 0.0), (cas, 1, 0.0)],
        "workshop": [(T(1.7, 1.3, loom, True, 0.6), 1, 0.0), (tab, 1, 0.0), (she, 1, 0.0), (cra, 1, 0.0), (st, 1, 0.0)],
        "taproom": [(T(1.9, 0.6, counter, True, 0.9), 1, 0.0), (tab, 4, 0.0), (cas3, 1, 0.0), (st, 3, 0.0)],
        "mess": [(big, 2, 0.0), (cas3, 1, 0.0), (che, 1, 0.0)],
        "armoury": [(T(1.4, 0.35, rack, True, 0.6, 2.0), 3, 0.0), (che, 2, 0.0), (tab, 1, 0.0)],
        "dormitory": [(T(1.0, long_, bunk, True, 0.5, 1.8), 10, 0.0), (che, 3, 0.0)],
        "guardroom": [(tab, 1, 0.0), (T(1.4, 0.35, rack, True, 0.6, 2.0), 1, 0.0), (st, 2, 0.0)],
        "shrine": [(T(1.6 * f, 0.8 * f, altar, True, 1.0), 1, 0.0), *row(3)],
        "temple": [(T(1.6 * f, 0.8 * f, altar, True, 1.4), 1, 0.0), *row(14)],
        "mill": [(T(1.6, 1.6, millstones, False, 0.5), 1, 0.0), (sac, 2, 0.0)],
        "market": [(T(1.9, 0.6, counter, False, 0.8), 4, 0.0), (cra, 2, 0.0), (cas, 2, 0.0)],
    }  # fmt: skip


SEATED = {"hall": 2, "kitchen": 1, "great hall": 2, "taproom": 2, "mess": 2}


def furnish(k: Kit, d: Design, m) -> None:
    """Fills every room of a building as its people would."""
    sets = _rooms(d.people.scale)
    for i, r in enumerate(d.rooms):
        p = d.parts[r.part]
        loft = r.storey >= len(p.storeys)
        z = p.eaves if loft else p.storeys[r.storey].z
        if r.storey and m.wear.floor(f"{p.name} floor {r.storey}") is not None:
            continue
        k.part("furnish", i, r.use)
        k.now = GROUND if r.storey == 0 else m.ids.get(f"{p.name} floor {r.storey}", GROUND)
        _room(k, d, r, z, sets.get(r.use, []), m)


def blocked(d: Design, r: Room) -> list[tuple[float, float, float, float]]:
    """The floor of a room that must stay clear or is taken: before doors, stairs, hearths."""
    w = 0.5 * d.people.door[0] + 0.12
    go = 0.75 * d.people.scale
    out = []
    for x, y, _ in r.doors:
        side = np.argmin([abs(x - r.x0), abs(x - r.x1), abs(y - r.y0), abs(y - r.y1)])
        out.append({0: (r.x0, y - w, r.x0 + go, y + w), 1: (r.x1 - go, y - w, r.x1, y + w), 2: (x - w, r.y0, x + w, r.y0 + go), 3: (x - w, r.y1 - go, x + w, r.y1)}[int(side)])
    for s in d.stairs:
        if s.part == r.part and s.storey in (r.storey, r.storey - 1):
            out.append((s.x0 - 0.75, s.y0 - 0.1, s.x1 + (0.1 if s.storey == r.storey else 0.75), s.y1 + 0.1))
    for h in d.hearths:
        if h.part == r.part:
            a, b = 0.5 * h.wide + 0.4, {"forge": 1.9, "oven": 2.1, "open": 1.0}.get(h.kind, 1.55) * (0.6 + 0.4 * d.people.scale)
            if r.storey:
                a, b = 0.55, 0.95
            if h.kind == "open":
                if r.storey == 0:
                    out.append((h.x - b, h.y - b, h.x + b, h.y + b))
            elif h.way[0]:
                out.append((min(h.x, h.x + h.way[0] * b), h.y - a, max(h.x, h.x + h.way[0] * b), h.y + a))
            else:
                out.append((h.x - a, min(h.y, h.y + h.way[1] * b), h.x + a, max(h.y, h.y + h.way[1] * b)))
    return out


def _hit(a, b) -> bool:
    return a[0] < b[2] - 1e-6 and a[2] > b[0] + 1e-6 and a[1] < b[3] - 1e-6 and a[3] > b[1] + 1e-6


def walkable(r: Room, taken, body: float, goals) -> bool:
    """Whether someone ``body`` wide gets from each goal to all the others round what is taken."""
    e = 0.12
    nx, ny = max(2, int((r.x1 - r.x0) / e)), max(2, int((r.y1 - r.y0) / e))
    X = r.x0 + (np.arange(nx) + 0.5) * (r.x1 - r.x0) / nx
    Y = r.y0 + (np.arange(ny) + 0.5) * (r.y1 - r.y0) / ny
    g = 0.5 * body
    free = np.ones((nx, ny), bool)
    for b in taken:
        free &= ~(((X > b[0] - g) & (X < b[2] + g))[:, None] & ((Y > b[1] - g) & (Y < b[3] + g))[None])
    spots = []
    for x, y in goals:
        q = np.argwhere(free)
        if not len(q):
            return False
        w = np.hypot(X[q[:, 0]] - x, Y[q[:, 1]] - y)
        j = int(np.argmin(w))
        if w[j] > 0.9:
            return False
        spots.append(tuple(q[j]))
    if len(spots) < 2:
        return True
    seen = np.zeros_like(free)
    seen[spots[0]] = True
    while True:
        n = seen.copy()
        n[1:] |= seen[:-1]
        n[:-1] |= seen[1:]
        n[:, 1:] |= seen[:, :-1]
        n[:, :-1] |= seen[:, 1:]
        n &= free
        if (n == seen).all():
            return all(seen[s] for s in spots)
        seen = n


def _room(k: Kit, d: Design, r: Room, z: float, want, m) -> None:
    rng = k.rng
    keep = blocked(d, r)
    goals = [(x, y) for x, y, _ in r.doors] or [(0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1))]
    taken: list = list(keep)
    things: list = []
    windows = _light(d, r)
    f = d.people.scale
    first_pew = [0]

    def fits(box, before) -> bool:
        if box[0] < r.x0 - 1e-6 or box[1] < r.y0 - 1e-6 or box[2] > r.x1 + 1e-6 or box[3] > r.y1 + 1e-6:
            return False
        if any(_hit(box, t) for t in taken):
            return False
        return not (before and any(_hit(before, t) for t in things)) and walkable(r, [*things, box], 0.8 * d.people.breadth, goals)

    def stand(t: Thing, x, y, turn, box):
        things.append(box)
        taken.append(box)
        t.make(Spot(k, (x, y, z + (0.0 if r.storey else 0.012)), turn, f))

    for t, many, above in want:
        if d.wealth < above:
            continue
        for n in range(many):
            done = False
            if t.make.__name__ == "pew" or t.wide == 2.2 and not t.wall:
                row = first_pew[0]
                w = min(t.wide, 0.5 * (r.x1 - r.x0) - 0.75)
                y = r.y0 + 1.6 * f + 1.05 * f * (row // 2)
                x = (r.x0 + 0.15 + w / 2) if row % 2 == 0 else (r.x1 - 0.15 - w / 2)
                box = (x - w / 2, y - 0.3, x + w / 2, y + 0.3)
                if y < r.y1 - 2.6 * f and w > 0.7 and fits(box, None):
                    things.append(box)
                    taken.append(box)
                    pew(Spot(k, (x, y, z + 0.012), math.pi, f), w)
                first_pew[0] += 1
                continue
            for _ in range(40):
                turn = (0, 1, 2, 3)[rng.integers(4)]
                if t.wall:
                    if t.make.__name__ == "altar":
                        turn, side = 0, 0.5
                    else:
                        side = rng.random()
                    w, dp = (t.wide, t.deep) if turn % 2 == 0 else (t.deep, t.wide)
                    if t.make.__name__ == "altar":
                        x, y = 0.5 * (r.x0 + r.x1), r.y1 - 0.5 * dp - 0.5
                    elif turn % 2 == 0:
                        x = r.x0 + w / 2 + side * (r.x1 - r.x0 - w)
                        y = r.y1 - dp / 2 - 0.03 if turn == 0 else r.y0 + dp / 2 + 0.03
                    else:
                        y = r.y0 + dp / 2 + side * (r.y1 - r.y0 - dp)
                        x = r.x0 + w / 2 + 0.03 if turn == 1 else r.x1 - w / 2 - 0.03
                    if t.tall > 1.05 * f and any(_hit((x - w / 2, y - dp / 2, x + w / 2, y + dp / 2), q) for q in windows):
                        continue
                else:
                    if t.wide > r.x1 - r.x0 - 0.5:
                        turn = 1
                    elif t.wide > r.y1 - r.y0 - 0.5:
                        turn = 0
                    w, dp = (t.wide, t.deep) if turn % 2 == 0 else (t.deep, t.wide)
                    gx, gy = max(0.0, 0.5 * (r.x1 - r.x0 - w) - 0.05), max(0.0, 0.5 * (r.y1 - r.y0 - dp) - 0.05)
                    x, y = 0.5 * (r.x0 + r.x1) + rng.uniform(-1, 1) * gx, 0.5 * (r.y0 + r.y1) + rng.uniform(-1, 1) * gy
                box = (x - w / 2, y - dp / 2, x + w / 2, y + dp / 2)
                front = {0: (box[0], box[1] - t.before, box[2], box[1]), 1: (box[2], box[1], box[2] + t.before, box[3]), 2: (box[0], box[3], box[2], box[3] + t.before), 3: (box[0] - t.before, box[1], box[0], box[3])}[turn]
                if not fits(box, front if t.before else None):
                    continue
                stand(t, x, y, {0: 0.0, 1: math.pi / 2, 2: math.pi, 3: -math.pi / 2}[turn], box)
                done = True
                break
            if done and t.make.__name__ in ("table", "<lambda>") and not t.wall and t.wide in (1.5, 2.6) and t.deep in (0.75, 0.85):
                for s in (-1, 1)[: SEATED.get(r.use, 0)]:  # benches along it
                    off = 0.5 * t.deep + 0.24
                    q = np.array([0, s * off]) if turn % 2 == 0 else np.array([s * off, 0])
                    w, dp = (0.86 * t.wide, 0.28) if turn % 2 == 0 else (0.28, 0.86 * t.wide)
                    b = (x + q[0] - w / 2, y + q[1] - dp / 2, x + q[0] + w / 2, y + q[1] + dp / 2)
                    if fits(b, None):
                        things.append(b)
                        taken.append(b)
                        bench(Spot(k, (x + q[0], y + q[1], z + (0.0 if r.storey else 0.012)), 0.0 if turn % 2 == 0 else math.pi / 2, f), 0.86 * t.wide)


def _light(d: Design, r: Room) -> list[tuple[float, float, float, float]]:
    """The floor before the windows of a room."""
    p = d.parts[r.part]
    out = []
    if r.storey >= len(p.storeys) or p.round_:
        return out
    c = p.corners(r.storey)
    for (i, side), hs in p.holes.items():
        if i != r.storey:
            continue
        a, b = np.array(c[side]), np.array(c[(side + 1) % 4])
        u = (b - a) / np.linalg.norm(b - a)
        inward = np.array([-u[1], u[0]])
        for h in hs:
            q = np.array([a + u * h.a, a + u * h.b + inward * (p.storeys[i].thick + 0.5)])
            out.append((*q.min(0), *q.max(0)))
    return out
