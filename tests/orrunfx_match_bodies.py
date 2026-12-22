# SPDX-License-Identifier: GPL-3.0-or-later
"""Two plain made-up torsos for the Match Points tests: closed tubes with two mounds, whose true map is known because
every point comes from the same (angle, height) on both. Metres, y up, facing +z."""

from __future__ import annotations

from pathlib import Path

import numpy as np

KEEP = {"mound": 0.030, "wide": 0.150, "deep": 0.105, "twist": 0.0}
TAKE = {"mound": 0.055, "wide": 0.160, "deep": 0.112, "twist": 0.4}
NIPPLE = (0.62, 1.20)  # (angle, height)
# (angle, height) of every point on the chest list, left side
PLACES = {"neck_notch": (0.0, 1.38), "shoulder": (1.45, 1.40), "armpit": (1.35, 1.27), "nipple": NIPPLE,
          "side": (1.15, 1.19), "navel": (0.0, 0.98)}
MIDDLE = ("neck_notch", "navel")


def surface(angle, y, mound=0.03, wide=0.15, deep=0.105, twist=0.0, lump=0.0) -> np.ndarray:
    """Points of the torso; ``lump`` adds a small bump of that height above the left tip."""
    angle, y = np.broadcast_arrays(np.asarray(angle, float), np.asarray(y, float))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi  # the mounds are placed by angles from -pi to pi
    end = np.sqrt(np.clip(1 - ((y - 0.85) / 0.85) ** 8, 0, 1))
    waist = 1 - 0.10 * np.exp(-(((y - 1.03) / 0.10) ** 2))
    rise = np.zeros_like(y)
    for sign in (1.0, -1.0):
        across, over = (angle - sign * NIPPLE[0]) * 0.13, y - NIPPLE[1]
        r2 = (across / 0.050) ** 2 + (over / np.where(over < 0, 0.036, 0.060)) ** 2
        foot = 1 + np.clip(-over / 0.03, 0, 1.5)  # the underside ends in a fold
        rise = rise + mound * np.exp(-r2**foot) + 0.004 * np.exp(-((across / 0.006) ** 2) - (over / 0.006) ** 2)
    rise = rise - 0.004 * np.exp(-((angle / 0.05) ** 2) - ((y - PLACES["navel"][1]) / 0.008) ** 2)
    rise = rise + lump * np.exp(-((((angle - NIPPLE[0]) * 0.15) / 0.006) ** 2) - ((y - NIPPLE[1] - 0.03) / 0.006) ** 2)
    return np.stack([(wide * waist * end + rise) * np.sin(angle), y, (deep * waist * end + rise) * np.cos(angle)], -1)


def torso(step: float, **shape) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles), about ``step`` apart on the chest and coarser elsewhere. ``twist`` moves the grid's
    lines round the body, so two torsos never share their triangles."""
    s = {**KEEP, **shape}
    y = np.concatenate([np.linspace(0.002, 0.9, 40, endpoint=False), np.arange(0.9, 1.45, step),
                        np.linspace(1.45, 1.698, 14)])
    n = int(round(0.85 / step))
    a = (np.arange(n) + s["twist"]) * 2 * np.pi / n
    V = surface(a[None], y[:, None], **s).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(y) - 1), np.arange(n), indexing="ij")
    p, q, r, t = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
    F = np.concatenate([np.stack([p, q, r], -1).reshape(-1, 3), np.stack([p, r, t], -1).reshape(-1, 3)])
    low, high = len(V), len(V) + 1
    V = np.r_[V, [[0, 0.0, 0]], [[0, 1.7, 0]]]
    ring, nxt = np.arange(n), (np.arange(n) + 1) % n
    top = (len(y) - 1) * n
    F = np.r_[F, np.stack([nxt, ring, np.full(n, low)], 1), np.stack([top + ring, top + nxt, np.full(n, high)], 1)]
    return V, F


FACE_KEEP = {"full": 0.004, "wide": 0.024, "tall": 0.009, "twist": 0.0, "slit": True}
FACE_TAKE = {"full": 0.008, "wide": 0.027, "tall": 0.012, "twist": 0.4, "slit": False}  # lips modelled shut
LINE = 1.55  # height of the line between the lips


def face_skin(x, y, full=0.004, wide=0.024, tall=0.009, **_):
    """How far the skin of a made-up face stands forward: nose, chin, and two lips with a groove between them."""
    d = y - LINE
    across = np.clip(1 - (x / wide) ** 2, 0, None)
    lip = full * np.sqrt(across) * np.sin(np.pi * np.clip(np.abs(d) / (tall * np.sqrt(across) + 1e-9), 0, 1)) ** 0.7
    nose = 0.018 * np.exp(-((x / 0.011) ** 2) - ((y - 1.595) / np.where(y < 1.595, 0.010, 0.025)) ** 2)
    chin = 0.008 * np.exp(-((x / 0.018) ** 2) - ((y - 1.508) / 0.012) ** 2)
    return lip + nose + chin


def face(step: float, **shape) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles) of a closed tube with that face. With ``slit`` the lips are two sheets that touch, with a
    12 mm deep pocket behind them; without, the skin just runs through the groove."""
    s = {**FACE_KEEP, **shape}
    y = np.concatenate([np.linspace(0.002, 1.44, 30, endpoint=False), LINE + step * np.arange(round(-0.11 / step), round(0.09 / step)),
                        np.linspace(1.642, 1.698, 12)])
    n = int(round(0.5 / step))
    a = (np.arange(n) + s["twist"]) * 2 * np.pi / n
    end = np.sqrt(np.clip(1 - ((y - 0.85) / 0.85) ** 8, 0, 1))[:, None]
    x, z = 0.08 * end * np.sin(a), 0.09 * end * np.cos(a)
    z = z + np.where(z > 0, face_skin(x, y[:, None], **s), 0)
    V = np.stack([x, np.broadcast_to(y[:, None], x.shape), z], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(y) - 1), np.arange(n), indexing="ij")
    p, q, r, t = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
    F = np.concatenate([np.stack([p, q, r], -1).reshape(-1, 3), np.stack([p, r, t], -1).reshape(-1, 3)])
    if s["slit"]:
        row = int(np.argmin(np.abs(y - LINE)))
        ids = row * n + np.arange(n)
        cut = ids[(V[ids, 2] > 0) & (np.abs(V[ids, 0]) < 0.97 * s["wide"])]
        cut = cut[np.argsort(V[cut, 0])]
        upper = V[cut]
        new = np.arange(len(V), len(V) + len(cut))  # the upper lip's own copy of the line
        above = V[F].mean(1)[:, 1] > LINE
        swap = np.arange(len(V))
        swap[cut] = new
        F[above] = swap[F[above]]
        ends = [cut[0] - 1, cut[-1] + 1] if V[cut[0] - 1, 0] < V[cut[0], 0] else [cut[0] + 1, cut[-1] - 1]
        ends = [int(row * n + e % n) for e in np.array(ends) - row * n]
        back = np.arange(len(V) + len(cut), len(V) + 2 * len(cut))
        V = np.r_[V, upper, upper - [0, 0, 0.012]]
        lo, up, bk = (np.r_[ends[0], k, ends[1]] for k in (cut, new, back))
        quads = [(lo[:-1], bk[:-1], bk[1:], lo[1:]), (bk[:-1], up[:-1], up[1:], bk[1:])]
        for q0, q1, q2, q3 in quads:
            for tri in (np.stack([q0, q1, q2], 1), np.stack([q0, q2, q3], 1)):
                F = np.r_[F, tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]]
    low, high = len(V), len(V) + 1
    V = np.r_[V, [[0, 0.0, 0]], [[0, 1.7, 0]]]
    ring, nxt, top = np.arange(n), (np.arange(n) + 1) % n, (len(y) - 1) * n
    F = np.r_[F, np.stack([nxt, ring, np.full(n, low)], 1), np.stack([top + ring, top + nxt, np.full(n, high)], 1)]
    return V, F


def face_places(**shape) -> dict[str, np.ndarray]:
    s = {**FACE_KEEP, **shape}

    def at(x, y):
        end = np.sqrt(1 - ((y - 0.85) / 0.85) ** 8)
        return np.array([x, y, 0.09 * end * np.sqrt(1 - (x / (0.08 * end)) ** 2) + float(face_skin(np.array(x), np.array(y), **s))])

    return {"left_corner": at(s["wide"], LINE), "right_corner": at(-s["wide"], LINE), "upper_lip": at(0, LINE + s["tall"]),
            "lower_lip": at(0, LINE - s["tall"]), "under_nose": at(0, 1.578), "nose_tip": at(0, 1.595), "chin": at(0, 1.508)}


def places(**shape) -> dict[str, np.ndarray]:
    s = {**KEEP, **shape}
    out = {}
    for k, (a, y) in PLACES.items():
        if k in MIDDLE:
            out[k] = surface(a, y, **s)
        else:
            out[f"left_{k}"], out[f"right_{k}"] = surface(a, y, **s), surface(-a, y, **s)
    return out


def write(path: Path, V: np.ndarray, F: np.ndarray) -> Path:
    path.write_text("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in V)
                    + "".join(f"f {a} {b} {c}\n" for a, b, c in F + 1), encoding="utf-8")
    return path


def match(pa: dict, pb: dict, kind: str = "chest") -> dict:
    side = {"path": "", "sha256": "", "scale": 1.0}
    return {"name": "m", "list": kind, "a": dict(side), "b": dict(side),
            "points": {k: {"a": pa[k].tolist(), "b": pb[k].tolist()} for k in pa}}
