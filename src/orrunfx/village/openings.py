# SPDX-License-Identifier: GPL-3.0-or-later
"""Doors, windows, shutters and lintels, set in a wall's holes. They are made shut; hinges say how they open."""

from __future__ import annotations

import math

import numpy as np

from .kit import OAK_IN, OAK_OUT, Kit, frame, rot, unit
from .walls import Hole, Wall

HEAVY = ("rubble", "ashlar", "brick", "mud")
Z = np.array([0, 0, 1.0])


def lintel(k: Kit, w: Wall, h: Hole, oak=OAK_OUT) -> None:
    """One beam over the outside of a hole and one over all the rest of the wall's thickness, flush with the plaster."""
    if h.arch or w.kind not in HEAVY:
        return
    z = h.hi + 0.078
    k.beam(w.at(h.a - 0.17, z, 0.085), w.at(h.b + 0.17, z, 0.085), 0.16, 0.155, tone=oak)
    if k.rooms:
        deep = w.thick + 0.014 - 0.17
        k.beam(w.at(h.a - 0.16, z, 0.17 + 0.5 * deep), w.at(h.b + 0.16, z, 0.17 + 0.5 * deep), deep, 0.155, tone=OAK_IN)


def deep_of(w: Wall) -> float:
    """How far in the frames sit."""
    return 0.19 if w.kind in HEAVY else 0.5 * w.thick


def head(h: Hole, a, b, n=9):
    x = np.linspace(a, b, n)
    return x, h.top(x)


def window(k: Kit, w: Wall, h: Hole, kind="bars", shutters="both", oak=OAK_OUT, across=2, up=2, metal=False) -> None:
    """``kind``: bars, leaded, casement, slit, open. ``shutters``: none, left, right, both."""
    fy = deep_of(w)
    out = w.out
    if kind == "slit":
        return
    t = 0.075
    wide = h.b - h.a
    spring = h.hi - h.arch
    if metal:
        turn = np.column_stack([w.u, out, Z])
        for x in (h.a, h.b):
            k.block("panel", w.at(x, 0.5 * (h.lo + h.hi), 0.06), (0.07, 0.16, h.hi - h.lo + 0.07), turn, (0.20, 0.21, 0.22))
        for z in (h.lo, h.hi):
            k.block("panel", w.at(0.5 * (h.a + h.b), z, 0.06), (wide, 0.16, 0.07), turn, (0.20, 0.21, 0.22))
        k.block("pane", w.at(0.5 * (h.a + h.b), 0.5 * (h.lo + h.hi), 0.09), (wide, 0.012, h.hi - h.lo), turn, (1, 1, 1))
        return
    for x in (h.a + t / 2 - 0.015, h.b - t / 2 + 0.015):
        k.beam(w.at(x, h.lo - 0.02, fy), w.at(x, spring + 0.01, fy), t + 0.03, 0.10, out, oak)
    if h.arch:
        x, y = head(h, h.a + 0.01, h.b - 0.01)
        for i in range(len(x) - 1):
            k.beam(w.at(x[i], y[i] - 0.015, fy), w.at(x[i + 1], y[i + 1] - 0.015, fy), 0.10, t + 0.03, tone=oak)
    else:
        k.beam(w.at(h.a, h.hi - t / 2 + 0.015, fy), w.at(h.b, h.hi - t / 2 + 0.015, fy), 0.10, t + 0.03, tone=oak)
    k.beam(w.at(h.a, h.lo + t / 2 - 0.015, fy), w.at(h.b, h.lo + t / 2 - 0.015, fy), 0.10, t + 0.03, tone=oak)
    if kind == "bars":
        n = max(1, round(wide / 0.20) - 1)
        for x in np.linspace(h.a + t, h.b - t, n + 2)[1:-1]:
            k.beam(w.at(x, h.lo + t - 0.01, fy), w.at(x, float(h.top(np.array([x]))[0]) - t + 0.01, fy), 0.032, up=unit(w.u + out), tone=oak)
    elif kind in ("leaded", "casement"):
        turn = np.column_stack([w.u, out, Z])
        for i in range(1, across):
            x = h.a + wide * i / across
            k.beam(w.at(x, h.lo + t, fy), w.at(x, float(h.top(np.array([x]))[0]) - t, fy), 0.06, 0.08, out, oak)
        if up > 1 and h.hi - h.lo > 0.9:
            z = h.lo + 0.62 * (h.hi - h.lo)
            k.beam(w.at(h.a, z, fy), w.at(h.b, z, fy), 0.07, 0.055, tone=oak)
        n = across if not h.arch else 5
        for i in range(n):
            a, b = h.a + wide * i / n, h.a + wide * (i + 1) / n
            m = 0.5 * (a + b)
            hi = float(h.top(np.array([m]))[0])
            k.block("pane", w.at(m, 0.5 * (h.lo + hi), fy), (b - a, 0.006, hi - h.lo - 0.02), turn, (1, 1, 1))
        if kind == "leaded" and k.cell < 0.2:
            for x in np.arange(h.a + 0.12, h.b - 0.05, 0.11):
                k.add("bar", w.at(x, 0.5 * (h.lo + h.hi) - 0.25 * h.arch, fy), frame(Z, w.u), (h.hi - h.lo - 0.10 - 0.5 * h.arch, 0.5, 0.5), dims=(1, 1, 1))
            for z in np.arange(h.lo + 0.13, spring - 0.05, 0.14):
                k.add("bar", w.at(0.5 * (h.a + h.b), z, fy), frame(w.u, Z), (wide - 0.10, 0.5, 0.5), dims=(1, 1, 1))
    if shutters == "none" or h.arch:
        return
    each = 0.5 * wide if shutters == "both" else wide
    for side, name in ((1, "left"), (-1, "right")):
        if shutters not in ("both", name):
            continue
        first = len(k.names)
        edge = h.a if side > 0 else h.b
        u = w.u * side
        hinge = w.at(edge, 0.0, -0.012)
        o = w.at(edge, 0.5 * (h.lo + h.hi), -0.018)
        n = max(2, round(each / 0.17))
        for q in range(n):
            k.plank(o + u * (each * (q + 0.5) / n), Z, out, (h.hi - h.lo + 0.03 + 0.02 * k.rng.random(), each / n - 0.005, 0.022), oak)
        for zz in (-0.3, 0.3):
            k.plank(o + u * (each * 0.5) - out * 0.022 + Z * zz * (h.hi - h.lo), u, -out, (each * 0.92, 0.075, 0.02), oak)
            k.add("strap", o + u * (each * 0.42) + out * 0.0145 + Z * zz * (h.hi - h.lo), np.column_stack([u, np.cross(out, u), out]), (each * 0.8 / 0.6, 0.8, 1), dims=(1, 1, 1))
            for q in (0.12, 0.42, 0.72):
                k.add("nail", o + u * (each * q) + out * 0.018 + Z * zz * (h.hi - h.lo), frame(np.cross(Z, out), Z), dims=(1, 1, 1))
        k.hinges.append((first, len(k.names), hinge, Z, -side * math.radians(168), f"shutter {w.name} {h.name} {name}"))


def door(k: Kit, w: Wall, h: Hole, kind="plank", oak=OAK_OUT, leaves=1, metal=False) -> None:
    """``kind``: plank, panel, half (a stable door), open. ``leaves``: 1 or 2."""
    fy = deep_of(w)
    out, u = w.out, w.u
    t = 0.10
    wide = h.b - h.a
    spring = h.hi - h.arch
    turn = np.column_stack([u, out, Z])
    if metal:
        for x in (h.a, h.b):
            k.block("panel", w.at(x, 0.5 * (h.lo + h.hi), 0.06), (0.09, 0.2, h.hi - h.lo), turn, (0.20, 0.21, 0.22))
        k.block("panel", w.at(0.5 * (h.a + h.b), h.hi, 0.06), (wide + 0.09, 0.2, 0.09), turn, (0.20, 0.21, 0.22))
        first = len(k.names)
        k.block("panel", w.at(0.5 * (h.a + h.b), 0.5 * (h.lo + h.hi), 0.10), (wide - 0.06, 0.06, h.hi - h.lo - 0.05), turn, (0.42, 0.20, 0.08))
        k.block("pane", w.at(0.5 * (h.a + h.b), h.lo + 0.72 * (h.hi - h.lo), 0.066), (wide * 0.4, 0.012, 0.3), turn, (1, 1, 1))
        k.block("ironbox", w.at(h.b - 0.16, h.lo + 0.95, 0.05), (0.03, 0.05, 0.22), turn, (0.2, 0.2, 0.2))
        k.hinges.append((first, len(k.names), w.at(h.a + 0.03, 0, 0.10), Z, math.radians(100), f"door {w.name} {h.name}"))
        return
    for x in (h.a + t / 2 - 0.015, h.b - t / 2 + 0.015):
        k.beam(w.at(x, h.lo - 0.02, fy), w.at(x, spring + 0.01, fy), t + 0.03, 0.10, out, oak)
    if h.arch:
        x, y = head(h, h.a + 0.01, h.b - 0.01)
        for i in range(len(x) - 1):
            k.beam(w.at(x[i], y[i] - 0.02, fy), w.at(x[i + 1], y[i + 1] - 0.02, fy), 0.10, 0.10, tone=oak)
    else:
        k.beam(w.at(h.a, h.hi - 0.035, fy), w.at(h.b, h.hi - 0.035, fy), 0.10, t + 0.03, tone=oak)
        for x in (h.a + t / 2, h.b - t / 2):
            k.pegs(w.at(x, h.hi - t / 2, fy - 0.055), u, out)
    if kind == "open":
        return
    clear = wide - 0.17
    each = clear / leaves
    y = fy + 0.062
    halves = ((0.045, 0.52), (0.535, 1.0)) if kind == "half" else ((0.045, 1.0),)
    for leaf in range(leaves):
        side = 1 if leaf == 0 else -1
        edge = h.a + 0.085 if leaf == 0 else h.b - 0.085
        v = u * side
        for no, (f0, f1) in enumerate(halves):
            first = len(k.names)
            lo = h.lo + (0.04 if no == 0 else f0 * (h.hi - h.lo))
            hi = h.lo + f1 * (h.hi - h.lo) - (0.02 if f1 == 1.0 else 0.0)
            o = w.at(edge, 0, y)
            n = max(3, round(each / 0.19))
            ww = k.rng.uniform(0.8, 1.2, n)
            ww *= each / ww.sum()
            x = 0.0
            for q in ww:
                m = edge + side * (x + q / 2)
                top = min(hi, float(h.top(np.array([m]))[0]) - 0.03) if h.arch else hi
                k.plank(o + v * (x + q / 2) + Z * 0.5 * (lo + top), Z, out, (top - lo, q - 0.004, 0.035), oak * 0.9)
                x += q
            H = min(hi, spring) - lo
            for zz, strap in ((0.14, True), (0.52, False), (0.88, True)) if H > 1.2 else ((0.2, True), (0.8, True)):
                z = lo + zz * H
                k.plank(o + v * each / 2 - out * 0.032 + Z * z, v, -out, (each * 0.96, 0.13, 0.03), OAK_IN)
                if strap:
                    k.add("strap", o + v * each * 0.43 + out * 0.021 + Z * z, np.column_stack([v, np.cross(out, v), out]), (each * 0.86 / 0.6, 1.15, 1), dims=(1, 1, 1))
                if k.cell < 0.2:
                    for q in np.linspace(0.08, 0.92, 7):
                        for dz in (0.0,) if strap else (-0.035, 0.035):
                            k.add("nail", o + v * each * q + out * (0.025 if strap else 0.0195) + Z * (z + dz), frame(np.cross(Z, out), Z), (1.25, 1.25, 1.25), dims=(1, 1, 1))
            k.add("hoop", o + v * each * 0.86 + out * 0.03 + Z * (lo + 0.52 * H + 0.1), np.column_stack([u, Z, out]), (0.05, 0.05, 0.35), dims=(1, 1, 1))
            k.hinges.append((first, len(k.names), w.at(edge, 0, y + 0.02), Z, side * math.radians(105), f"door {w.name} {h.name}" + (f" {no}" if kind == "half" else "")))


def step_stone(k: Kit, w: Wall, h: Hole, steps=1, rise=0.17) -> None:
    """The stones before a door, down to the ground."""
    for i in range(max(1, steps)):
        L, D = h.b - h.a + 0.25 + 0.3 * i, 0.55
        z = h.lo - rise * i
        k.add(f"flag{i % 3}", w.at(0.5 * (h.a + h.b), z, -0.10 - 0.36 * i), np.column_stack([w.u, -w.out, Z]) @ rot(2, 0.02), (L / 0.62, D / 0.46, max(1.1, rise * 11)), (0.34, 0.31, 0.25), 0.2, (L, D, 0.11))
