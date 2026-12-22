# SPDX-License-Identifier: GPL-3.0-or-later
"""The fold under a breast, found from the nipple alone (docs/plans/match-points.md).

A plane through the nipple cuts the skin in a line. Walked from the nipple, that line runs down the breast and turns
sharply forward again where the breast meets the ribs: that turn is the fold. Turning the plane about the body's
forward axis traces the fold from its inner to its outer end, at the same named angles on every body.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GUIDES = (-60, -45, -30, -15, 0, 15, 30, 45, 60)  # degrees from straight down, + is outwards; these guide the fit
HELD = (-52, -37, -22, -7, 7, 22, 37, 52)  # these only check it
CLEAR = 20.0  # degrees the skin must turn within 2 cm for the fold to count as found
STEP, WINDOW, START, REACH = 0.001, 10, 0.035, 0.24  # m; the start keeps the tip and its foot out
STRAY = 0.0006  # m the fold may come nearer or go further per degree round the nipple, before it counts against it
PRICE = 2000.0  # degrees of turn that a metre beyond that costs
ROOM = 0.32  # m round the nipple that a walk can need


@dataclass(frozen=True)
class Fold:
    angle: int
    at: np.ndarray  # (3,) metres
    turn: float  # degrees


def frame(left: np.ndarray, right: np.ndarray, navel: np.ndarray, neck: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(out to the body's left, up, forward) of the chest itself, so a leaning or turned body gives the same fold."""
    up = (neck - navel) / np.linalg.norm(neck - navel)
    out = left - right
    out = out - (out @ up) * up
    out /= np.linalg.norm(out)
    return out, up, np.cross(out, up)


def find(V: np.ndarray, F: np.ndarray, nipple: np.ndarray, outwards: np.ndarray, up: np.ndarray, ahead: np.ndarray,
         angles=GUIDES) -> list[Fold]:
    """The fold at each angle where it is clear. ``V`` welded, in metres. ``outwards`` is the side away from the middle."""
    F = F[(np.abs(V[F] - nipple) < ROOM).all((1, 2))]
    peaks: list[list[tuple[float, float, np.ndarray]]] = []  # per angle: (turn, way along the skin, place)
    for a in sorted(angles):
        peaks.append([])
        t = np.radians(a)
        way = np.sin(t) * outwards - np.cos(t) * up
        P = _walk(V, F, nipple, way, np.cross(way, ahead))
        if len(P) <= 2 * WINDOW + int(START / STEP):
            continue
        turn = _turn(P @ way, P @ ahead)
        for i in range(int(START / STEP), len(turn)):
            if turn[i] >= CLEAR and turn[i] == turn[max(i - WINDOW // 2, 0):i + WINDOW // 2 + 1].max() and turn[i] > turn[i - 1]:
                k = _middle(turn, i)
                peaks[-1].append((float(turn[i]), k * STEP, P[k]))
    return _line(sorted(angles), peaks)


def _line(angles: list[int], peaks: list) -> list[Fold]:
    """One fold, not the sharpest spot at each angle: of all the turns found, the run that is sharp and keeps an even
    distance from the nipple. A navel, a rib or the belly's fold is as sharp, but does not lie in line."""
    spots = [(a, *p) for a, ps in zip(angles, peaks, strict=True) for p in ps]
    best, back = [], []
    for j, (a, turn, far, _) in enumerate(spots):
        got, frm = 0.0, -1
        for i in range(j):
            b, _, near, _ = spots[i]
            if b < a:
                v = best[i] - PRICE * max(0.0, abs(far - near) - STRAY * (a - b))
                if v > got:
                    got, frm = v, i
        best.append(turn + got)
        back.append(frm)
    out, j = [], int(np.argmax(best)) if best else -1
    while j >= 0:
        a, turn, _, at = spots[j]
        out.append(Fold(a, at, turn))
        j = back[j]
    return out[::-1]


def _walk(V, F, start, way, normal) -> np.ndarray:
    """The skin's cut through ``start``, a point every STEP metres, leaving in the direction ``way``."""
    s = (V - start) @ normal
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    F = F[(s[F].min(1) < 0) & (s[F].max(1) > 0)]
    if not len(F):
        return np.zeros((0, 3))
    e = np.stack([F, np.roll(F, -1, 1)], -1)
    e = np.sort(e[s[e[..., 0]] * s[e[..., 1]] < 0], 1)  # two crossed edges per triangle, in the triangles' order
    a, b = e.T
    k, inv = np.unique(a * len(V) + b, return_inverse=True)
    Q = np.empty((len(k), 3))
    Q[inv.ravel()] = V[a] + (s[a] / (s[a] - s[b]))[:, None] * (V[b] - V[a])
    beside: dict[int, list[int]] = {}
    for i, j in inv.reshape(-1, 2).tolist():
        beside.setdefault(i, []).append(j)
        beside.setdefault(j, []).append(i)
    at = int(np.argmin(np.linalg.norm(Q - start, axis=1)))
    best, lead = np.zeros((0, 3)), -np.inf
    for j in beside[at]:
        path, seen, length = [at, j], {at, j}, float(np.linalg.norm(Q[j] - Q[at]))
        while length < REACH:
            onward = [x for x in beside[path[-1]] if x not in seen]
            if not onward:
                break
            length += float(np.linalg.norm(Q[onward[0]] - Q[path[-1]]))
            path.append(onward[0])
            seen.add(onward[0])
        L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q[path], axis=0), axis=1))]
        P = np.stack([np.interp(np.arange(0, L[-1], STEP), L, Q[path][:, c]) for c in range(3)], 1)
        ahead = float((P[min(int(START / STEP), len(P) - 1)] - start) @ way) if len(P) else -np.inf
        if ahead > lead:
            best, lead = P, ahead
    return best


def _turn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Degrees the line turns towards +y (the front) at each point, between WINDOW steps before and after."""
    P = np.stack([x, y], 1)
    out = np.zeros(len(P))
    p, q = P[WINDOW:-WINDOW] - P[:-2 * WINDOW], P[2 * WINDOW:] - P[WINDOW:-WINDOW]
    out[WINDOW:-WINDOW] = np.degrees(np.arctan2(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0], np.einsum("ij,ij->i", p, q)))
    return out


def _middle(turn: np.ndarray, i: int) -> int:
    """The middle of the peak at ``i``: on coarse triangles the turn is a plateau, and its first point is off by half
    a triangle."""
    low = np.flatnonzero(turn < 0.7 * turn[i])
    k = int(np.searchsorted(low, i))
    a, b = int(low[k - 1]) + 1 if k else 0, int(low[k]) if k < len(low) else len(turn)
    return int(round(float(np.average(np.arange(a, b), weights=turn[a:b]))))


def _name(side: str, angle: int) -> str:
    return f"{side} fold, " + (f"{abs(angle)}° {'out' if angle > 0 else 'in'}wards" if angle else "straight down")


def lowest(names: list[str], side: str) -> int | None:
    """Which of the names ``pairs`` gave is this side's fold straight below the nipple."""
    n = _name(side, 0)
    return names.index(n) if n in names else None


def pairs(a, b, angles=GUIDES) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(names, A's points, B's points) of the fold where it is clear on both bodies. ``a``, ``b``: (V, F, left nipple,
    right nipple, navel, neck notch), welded and in metres."""
    found = []
    for V, F, left, right, navel, neck in (a, b):
        out, up, ahead = frame(left, right, navel, neck)
        found.append({(side, f.angle): f.at for side, tip, way in (("left", left, out), ("right", right, -out))
                      for f in find(V, F, tip, way, up, ahead, angles)})
    both = [k for k in found[0] if k in found[1]]
    pa, pb = (np.array([f[k] for k in both], np.float64).reshape(-1, 3) for f in found)
    return [_name(side, angle) for side, angle in both], pa, pb
